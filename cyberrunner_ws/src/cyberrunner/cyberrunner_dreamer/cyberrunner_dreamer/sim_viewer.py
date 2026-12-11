"""Live visualisation of the CyberRunner simulator.

    ros2 run cyberrunner_dreamer sim_viewer                         # manual (arrow keys)
    ros2 run cyberrunner_dreamer sim_viewer --mode scripted
    ros2 run cyberrunner_dreamer sim_viewer --mode random
    ros2 run cyberrunner_dreamer sim_viewer --mode policy --logdir /cyberrunner_ws/cyberrunner_logs/run_20261129_vel5
    ros2 run cyberrunner_dreamer sim_viewer --mode replay --logdir /cyberrunner_ws/cyberrunner_logs/run_20261129_vel5
    ... --headless --video out.mp4 --seconds 60                      # no window, write a video

The simulator is driven through the same wrapper stack DreamerV3 uses in
training (FromGym + wrap_env: action normalisation/clipping, time limit), so
a loaded policy sees exactly its training observations.

Keys:  1-5 switch mode (manual/scripted/random/policy/replay)   space pause
       r reset episode   +/- speed   f fast-forward   v record video
       s screenshot   q / Esc quit
       manual mode: arrow keys tilt (towards the arrow), c level the board
"""
import argparse
import collections
import contextlib
import glob
import os
import sys
import time

import cv2
import numpy as np

import cyberrunner_dreamer  # noqa: F401  (registers the gym envs)
from cyberrunner_dreamer.sim import CyberrunnerSimGym
from cyberrunner_dreamer.sim_tools import WaypointController
from cyberrunner_dreamer.train_sim import build_sim_argv

MODES = ["manual", "scripted", "random", "policy", "replay"]
OUT_DIR = "/cyberrunner_ws/sim_out"

# colours (BGR)
GREEN, CYAN, ORANGE, RED, WHITE = (60, 200, 60), (230, 200, 0), (0, 150, 255), (40, 40, 230), (255, 255, 255)
GREY, DARK, PANEL = (150, 150, 150), (30, 30, 30), (42, 42, 42)


# ------------------------------------------------------------------ config
def dreamer_config(logdir=None):
    """The DreamerV3 config: from a run's config.yaml when given, else the
    simulator training config (train_sim.py). Always CPU for the viewer."""
    from dreamerv3 import agent as agt
    from dreamerv3 import embodied
    cpu = ["--jax.platform", "cpu", "--jax.precision", "float32"]
    if logdir:
        # (embodied.Config.load is broken in this DreamerV3 copy: its Path
        # has no read_text, so read the YAML here.)
        from ruamel.yaml import YAML
        with open(os.path.join(logdir, "config.yaml")) as f:
            config = embodied.Config(YAML(typ="safe").load(f))
        return embodied.Flags(config).parse(cpu)
    argv = build_sim_argv("viewer", cpu=True)
    parsed, other = embodied.Flags(configs=["defaults"]).parse_known(argv)
    config = embodied.Config(agt.Agent.configs["defaults"])
    for name in parsed.configs:
        config = config.update(agt.Agent.configs[name])
    return embodied.Flags(config).parse(other)


class LogStream:
    """Collects what the env prints (episode events) for the on-screen log."""

    def __init__(self, maxlen=9):
        self.lines = collections.deque(maxlen=maxlen)
        self._buf = ""

    def write(self, s):
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.strip()
            if line and not line.startswith(("Previous", "Episodes:")):
                self.lines.append(line)

    def flush(self):
        pass


# -------------------------------------------------------------- controllers
def tilt_to_action(sim, desired_offset):
    """Env action that moves the motor target to desired_offset (steps),
    for either action mode (velocity with leak, or absolute position)."""
    desired_offset = np.clip(desired_offset, -sim.max_position_step, sim.max_position_step)
    if sim.action_mode == "velocity":
        a = (desired_offset - sim.velocity_leak * sim.goal_offset) / sim.velocity_step
    else:
        a = desired_offset / sim.max_position_step
    return np.clip(a, -1.0, 1.0)


class Manual:
    name = "manual"

    def __init__(self, sim):
        self.sim, self.tilt = sim, np.zeros(2)  # desired board tilt (deg): alpha, beta

    def key(self, k):
        step = 0.4
        # arrow = direction the ball should roll. alpha>0 rolls -x, beta>0 rolls -y.
        if k in (81, 2424832, 65361):      # left
            self.tilt[0] += step
        elif k in (83, 2555904, 65363):    # right
            self.tilt[0] -= step
        elif k in (82, 2490368, 65362):    # up
            self.tilt[1] -= step
        elif k in (84, 2621440, 65364):    # down
            self.tilt[1] += step
        elif k == ord("c"):
            self.tilt[:] = 0.0
        self.tilt = np.clip(self.tilt, -5.0, 5.0)

    def reset(self):
        self.tilt[:] = 0.0

    def act(self, obs):
        gain = np.asarray(self.sim.physics.p.gain_deg_per_step)
        return tilt_to_action(self.sim, self.tilt / gain)


class Scripted:
    name = "scripted"

    def __init__(self, sim):
        self.sim, self.ctrl = sim, WaypointController(sim)

    def act(self, obs):
        absolute = self.ctrl.act()  # position-mode action
        return tilt_to_action(self.sim, absolute * self.sim.max_position_step)


class Random:
    name = "random"

    def __init__(self, sim, bias=0.3, std=1.12, seed=0):
        self.rng, self.bias, self.std = np.random.default_rng(seed), bias, std

    def act(self, obs):
        return np.clip(self.rng.normal(self.bias, self.std, 2), -1, 1)


class Policy:
    name = "policy"

    def __init__(self, env, config, logdir):
        from dreamerv3 import agent as agt
        from dreamerv3 import embodied
        ckpt = os.path.join(logdir, "checkpoint.ckpt")
        if not os.path.exists(ckpt):
            raise FileNotFoundError(ckpt)
        self.agent = agt.Agent(env.obs_space, env.act_space, embodied.Counter(), config)
        cp = embodied.Checkpoint()
        cp.agent = self.agent
        cp.load(ckpt, keys=["agent"])
        self.state = None
        self.label = os.path.basename(os.path.normpath(logdir))

    def reset(self):
        self.state = None

    def act_batch(self, obs):
        outs, self.state = self.agent.policy(obs, self.state, mode="eval")
        return np.asarray(outs["action"][0], dtype=np.float64)


class Replay:
    """Real-robot episodes from a replay folder (unmirrored chunks only):
    actions drive the simulator, the recorded ball path is drawn as a ghost."""
    name = "replay"

    def __init__(self, logdir):
        fs = sorted(glob.glob(os.path.join(logdir, "replay", "*.npz")), key=os.path.getmtime)
        self.episodes = []
        for f in fs:
            z = np.load(f)
            with np.errstate(invalid="ignore"):
                s = z["states"].astype(float)
            if not (np.nanmean(s[:, 0]) < -0.3 and np.nanmean(s[:, 1]) < -0.15):
                continue  # mirrored augmentation copy
            first = list(np.where(z["is_first"])[0]) + [len(s)]
            for a, b in zip(first[:-1], first[1:]):
                if b - a > 60:
                    self.episodes.append((z["action"][a:b].astype(float), s[a:b, 2:4] * np.array([0.276, 0.231])))
        # drop exact duplicates (two unmirrored copies per save)
        uniq, seen = [], set()
        for acts, xy in self.episodes:
            key = (len(acts), round(float(np.nansum(acts)), 4))
            if key not in seen:
                seen.add(key)
                uniq.append((acts, xy))
        self.episodes = uniq
        if not self.episodes:
            raise RuntimeError("no real episodes found in " + logdir)
        self.k, self.t = -1, 0
        self.ghost = None

    def reset(self):
        self.k = (self.k + 1) % len(self.episodes)
        self.t = 0
        self.ghost = self.episodes[self.k][1]

    def act(self, obs):
        acts = self.episodes[self.k][0]
        self.t += 1
        return acts[min(self.t, len(acts) - 1)]


# ------------------------------------------------------------------ viewer
class Viewer:
    def __init__(self, a):
        from dreamerv3 import embodied
        from dreamerv3.embodied.envs.from_gym import FromGym
        from dreamerv3.train import wrap_env
        self.args = a
        self.log = LogStream()
        with contextlib.redirect_stdout(self.log):
            self.sim = CyberrunnerSimGym(seed=a.seed)
        self.config = dreamer_config(a.logdir if a.mode == "policy" else None)
        self.env = embodied.BatchEnv([wrap_env(FromGym(self.sim), self.config)], parallel=False)
        self.policy = None
        self.replay = None
        self.speed, self.paused, self.fast = 1.0, False, False
        self.writer, self.frame_i = None, 0
        self.controllers = {"manual": Manual(self.sim), "scripted": None, "random": Random(self.sim, seed=a.seed)}
        self.set_mode(a.mode)
        self.new_episode()

    # -- modes
    def set_mode(self, mode):
        try:
            if mode == "policy" and self.policy is None:
                if not self.args.logdir:
                    raise RuntimeError("policy mode needs --logdir <run folder>")
                self.log.lines.append("Loading policy (first steps compile on the CPU) ...")
                self.policy = Policy(self.env, dreamer_config(self.args.logdir), self.args.logdir)
            if mode == "replay" and self.replay is None:
                if not self.args.logdir:
                    raise RuntimeError("replay mode needs --logdir <run folder>")
                self.replay = Replay(self.args.logdir)
            self.mode = mode
            self.log.lines.append("Mode: " + mode)
        except Exception as e:  # stay in the previous mode
            self.log.lines.append("Cannot switch to {}: {}".format(mode, e))
            if not hasattr(self, "mode"):
                self.mode = "manual"

    def new_episode(self):
        self.acts = {"action": np.zeros((1, 2), np.float32), "reset": np.ones(1, bool)}
        self.score, self.rewards, self.ghost = 0.0, [], None
        self.last_action = np.zeros(2)
        for c in (self.controllers["manual"], self.policy, self.replay):
            if c is not None and hasattr(c, "reset"):
                c.reset()
        if self.mode == "replay" and self.replay is not None:
            self.ghost = self.replay.ghost
            self.log.lines.append("Real episode {} / {}".format(self.replay.k + 1, len(self.replay.episodes)))
        self.controllers["scripted"] = None

    # -- one control step
    def step(self):
        with contextlib.redirect_stdout(self.log):
            obs = self.env.step(self.acts)
        obs = {k: np.asarray(v) for k, v in obs.items()}
        if obs["is_first"][0]:
            self.score, self.rewards = 0.0, []
        else:
            r = float(obs["reward"][0])
            self.score += r
            self.rewards.append(r)
        if self.mode == "policy" and self.policy is not None:
            act = self.policy.act_batch(obs)
        elif self.mode == "replay" and self.replay is not None:
            act = self.replay.act(obs)
        elif self.mode == "scripted":
            if self.controllers["scripted"] is None:
                self.controllers["scripted"] = Scripted(self.sim)
            act = self.controllers["scripted"].act(obs)
        else:
            act = self.controllers[self.mode].act(obs)
        act = np.clip(np.asarray(act, dtype=np.float64), -1, 1)
        self.last_action = act
        done = bool(obs["is_last"][0])
        self.acts = {"action": (act * (0 if done else 1))[None].astype(np.float32), "reset": obs["is_last"].copy()}
        if done:
            outcome = "SUCCESS" if self.sim.success else ("ball lost" if self.sim.physics.fallen else
                                                          ("off path" if self.sim.off_path else "time limit"))
            self.log.lines.append("Episode end: {}  score {:+.3f}".format(outcome, self.score))
            self.new_episode()
        return obs

    # -- drawing
    def draw(self):
        sim, ph, rend = self.sim, self.sim.physics, self.sim.renderer
        board = rend.full(None)
        # reward path: done part green, rest light
        pts = sim.p.points
        idx = max(0, sim.prev_pos_path)
        def poly(p):
            return np.array([rend.px(q) for q in p[::8]], np.int32)
        cv2.polylines(board, [poly(pts[idx:])], False, (200, 200, 200), 2)
        if idx > 0:
            cv2.polylines(board, [poly(pts[: idx + 1])], False, GREEN, 4)
        # goal points the policy observes (5 points ahead on the path)
        g = np.asarray(sim.obs.get("goal", np.zeros(10)), dtype=float).reshape(-1, 2)
        st = np.asarray(sim.obs.get("states", np.zeros(4)), dtype=float)
        for q in g:
            cv2.circle(board, rend.px(st[2:4] + q), 5, CYAN, -1)
        # ghost of the real ball (replay)
        if self.ghost is not None and self.replay is not None:
            t = min(self.replay.t, len(self.ghost) - 1)
            gp = [rend.px(q) for q in self.ghost[: t + 1] if np.all(np.isfinite(q))]
            if len(gp) > 1:
                cv2.polylines(board, [np.array(gp, np.int32)], False, RED, 2)
            if np.all(np.isfinite(self.ghost[t])):
                cv2.circle(board, rend.px(self.ghost[t]), int(ph.p.ball_r * rend.s), RED, 2)
        # ball trail + ball
        tr = sim.trail[-240:]
        for i in range(1, len(tr)):
            c = int(255 * i / len(tr))
            cv2.line(board, rend.px(tr[i - 1]), rend.px(tr[i]), (0, c // 2 + 60, c), 2)
        if not ph.fallen:
            cv2.circle(board, rend.px(ph.pos), int(ph.p.ball_r * rend.s), (200, 90, 20), -1)
            cv2.circle(board, rend.px(ph.pos), int(ph.p.ball_r * rend.s), WHITE, 1)
        # downhill arrow at the board centre
        acc = -np.sin(np.radians(ph.angle_deg))  # direction the ball is pushed (x, y)
        c0 = rend.px((ph.p.board_w / 2, ph.p.board_h / 2))
        tip = (int(c0[0] + acc[0] * 2500), int(c0[1] - acc[1] * 2500))
        cv2.arrowedLine(board, c0, tip, ORANGE, 4, tipLength=0.25)

        H = board.shape[0] + 70
        W = board.shape[1] + 520
        img = np.full((H, W, 3), PANEL, np.uint8)
        img[70:70 + board.shape[0], :board.shape[1]] = board
        # header
        frac = (sim.prev_pos_path + 1) / sim.p.num_points
        mode = self.mode + ((" " + self.policy.label) if self.mode == "policy" and self.policy else "")
        hdr = "mode: {}   episode {}   t {:5.1f}s   score {:+.3f}   progress {:5.1f}%   speed x{:g}{}".format(
            mode, sim.episodes, sim.steps / 60.0, self.score, 100 * frac, self.speed,
            "   PAUSED" if self.paused else ("   FAST" if self.fast else ""))
        cv2.putText(img, hdr, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, WHITE, 1, cv2.LINE_AA)
        bar_w = board.shape[1] - 24
        cv2.rectangle(img, (12, 44), (12 + bar_w, 58), (80, 80, 80), -1)
        cv2.rectangle(img, (12, 44), (12 + int(bar_w * frac), 58), GREEN, -1)
        if self.writer is not None:
            cv2.circle(img, (W - 24, 24), 9, RED, -1)

        x0 = board.shape[1] + 20
        # camera patch
        patch = cv2.resize(rend.patch(), (192, 192), interpolation=cv2.INTER_NEAREST)
        img[80:272, x0:x0 + 192] = patch
        self.text(img, "policy camera (64x64)", (x0, 290))
        # tilt gauge
        gx, gy, R = x0 + 320, 176, 92
        cv2.rectangle(img, (gx - R, gy - R), (gx + R, gy + R), (70, 70, 70), -1)
        cv2.line(img, (gx - R, gy), (gx + R, gy), GREY, 1)
        cv2.line(img, (gx, gy - R), (gx, gy + R), GREY, 1)
        lim = 6.0
        gain = np.asarray(ph.p.gain_deg_per_step)
        def gpt(ab):  # ball-roll direction: alpha>0 -> left, beta>0 -> down
            return (int(gx - np.clip(ab[0] / lim, -1, 1) * R), int(gy + np.clip(ab[1] / lim, -1, 1) * R))
        cv2.circle(img, gpt(gain * ph.target), 9, CYAN, 2)
        cv2.circle(img, gpt(ph.angle_deg), 6, ORANGE, -1)
        self.text(img, "tilt: target (ring) / actual", (gx - R, gy + R + 18))
        self.text(img, "alpha {:+.2f}  beta {:+.2f} deg".format(*ph.angle_deg), (gx - R, gy + R + 36))
        # bars
        y = 330
        for label, vals, scale in (("action", self.last_action, 1.0),
                                   ("motor target", sim.goal_offset / sim.max_position_step, 1.0)):
            self.text(img, label, (x0, y))
            for j, v in enumerate(vals):
                self.bar(img, x0 + 160, y - 12 + 16 * j, 310, float(v) / scale, ("m1 ", "m2 ")[j])
            y += 44
        # reward trace
        self.text(img, "reward per step (episode)", (x0, y + 6))
        rx, ry, rw, rh = x0, y + 14, 480, 70
        cv2.rectangle(img, (rx, ry), (rx + rw, ry + rh), (60, 60, 60), -1)
        cv2.line(img, (rx, ry + rh // 2), (rx + rw, ry + rh // 2), GREY, 1)
        if self.rewards:
            r = np.asarray(self.rewards[-rw:])
            m = max(1e-4, np.abs(r).max())
            for i, v in enumerate(r):
                h = int(v / m * (rh // 2 - 2))
                cv2.line(img, (rx + i, ry + rh // 2), (rx + i, ry + rh // 2 - h), GREEN if v >= 0 else RED, 1)
        # event log
        y = ry + rh + 26
        self.text(img, "events", (x0, y))
        for i, line in enumerate(list(self.log.lines)[-6:]):
            self.text(img, line[:62], (x0, y + 20 + 18 * i), GREY)
        # help
        hy = H - 56
        self.text(img, "1-5 manual/scripted/random/policy/replay", (x0, hy), GREY, 0.42)
        self.text(img, "space pause  r reset  +/- speed  f fast  v video  s shot  q quit", (x0, hy + 16), GREY, 0.42)
        self.text(img, "manual: arrows tilt (ball rolls that way), c level", (x0, hy + 32), GREY, 0.42)
        return img

    @staticmethod
    def text(img, s, org, col=WHITE, size=0.48):
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, size, col, 1, cv2.LINE_AA)

    def bar(self, img, x, y, w, v, label):
        self.text(img, label, (x - 28, y + 10), GREY)
        cv2.rectangle(img, (x, y), (x + w, y + 11), (70, 70, 70), -1)
        c = x + w // 2
        e = int(c + np.clip(v, -1, 1) * (w // 2))
        cv2.rectangle(img, (min(c, e), y), (max(c, e), y + 11), CYAN, -1)
        cv2.line(img, (c, y - 2), (c, y + 13), WHITE, 1)

    # -- video
    def toggle_video(self, path=None):
        if self.writer is None:
            os.makedirs(OUT_DIR, exist_ok=True)
            path = path or os.path.join(OUT_DIR, time.strftime("sim_%Y%m%d_%H%M%S.mp4"))
            h, w = self.draw().shape[:2]
            self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
            self.video_path = path
            self.log.lines.append("Recording " + path)
        else:
            self.writer.release()
            self.writer = None
            self.log.lines.append("Saved " + self.video_path)

    # -- main loops
    def run_window(self):
        win = "CyberRunner simulator"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        next_t = time.time()
        while True:
            if not self.paused:
                n = 20 if self.fast else max(1, int(round(self.speed)))
                for _ in range(n):
                    self.step()
            frame = self.draw()
            if self.writer is not None and (self.frame_i % 2 == 0):
                self.writer.write(frame)
            self.frame_i += 1
            cv2.imshow(win, frame)
            # real time: one control step = 1/60 s (speed < 1 slows down)
            next_t += (1.0 / 60.0) / min(1.0, self.speed)
            wait = 1 if self.fast else max(1, int((next_t - time.time()) * 1000))
            if next_t < time.time() - 0.5:
                next_t = time.time()
            k = cv2.waitKeyEx(wait)
            if k == -1:
                continue
            ch = k & 0xFF
            if ch in (ord("q"), 27):
                break
            elif ch == ord(" "):
                self.paused = not self.paused
            elif ch == ord("r"):
                self.acts["reset"] = np.ones(1, bool)
            elif ch in (ord("+"), ord("=")):
                self.speed = min(16.0, self.speed * 2)
            elif ch == ord("-"):
                self.speed = max(0.125, self.speed / 2)
            elif ch == ord("f"):
                self.fast = not self.fast
            elif ch == ord("v"):
                self.toggle_video()
            elif ch == ord("s"):
                os.makedirs(OUT_DIR, exist_ok=True)
                p = os.path.join(OUT_DIR, time.strftime("shot_%Y%m%d_%H%M%S.png"))
                cv2.imwrite(p, frame)
                self.log.lines.append("Saved " + p)
            elif ch in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
                self.set_mode(MODES[ch - ord("1")])
                self.acts["reset"] = np.ones(1, bool)
            elif self.mode == "manual":
                self.controllers["manual"].key(k if k > 255 else ch)
        if self.writer is not None:
            self.toggle_video()
        cv2.destroyAllWindows()

    def run_headless(self, seconds, video):
        self.toggle_video(video)
        for i in range(int(seconds * 60)):
            self.step()
            if i % 2 == 0:
                self.writer.write(self.draw())
        last = self.draw()
        self.toggle_video()
        cv2.imwrite(os.path.splitext(video)[0] + ".png", last)


def main(args=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=MODES, default="manual")
    ap.add_argument("--logdir", help="run folder: policy checkpoint (policy mode) or real replay (replay mode)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--headless", action="store_true", help="no window; write --video for --seconds")
    ap.add_argument("--video", default=os.path.join(OUT_DIR, "sim_headless.mp4"))
    ap.add_argument("--seconds", type=float, default=30.0)
    a = ap.parse_args(args)
    v = Viewer(a)
    if a.headless:
        v.run_headless(a.seconds, a.video)
        print("wrote", a.video)
    else:
        v.run_window()


if __name__ == "__main__":
    main()
