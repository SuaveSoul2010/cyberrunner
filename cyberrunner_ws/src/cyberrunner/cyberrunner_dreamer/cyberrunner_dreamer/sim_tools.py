"""Checks and experiments for the CyberRunner simulator (sim.py).

Run inside the container (ROS sourced):
    python3 -m cyberrunner_dreamer.sim_tools validate  --replay <logdir>/replay
    python3 -m cyberrunner_dreamer.sim_tools scripted  [--episodes N] [--out DIR]
    python3 -m cyberrunner_dreamer.sim_tools random    [--episodes N]
    python3 -m cyberrunner_dreamer.sim_tools render    [--out DIR]
"""
import argparse
import contextlib
import glob
import io
import json
import os

import cv2
import numpy as np

from cyberrunner_dreamer.sim import CyberrunnerSimGym, SimParams


@contextlib.contextmanager
def quiet():
    """The env prints a lot per episode; silence it inside experiments."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def make_env(**kw):
    with quiet():
        return CyberrunnerSimGym(**kw)


# --------------------------------------------------------------- validate
def validate(replay_dir, max_episodes=6, out=None):
    """Feed actions recorded on the real robot into the simulator (same start
    move, same action mapping) and compare ball trajectories."""
    fs = sorted(glob.glob(os.path.join(replay_dir, "*.npz")), key=os.path.getmtime)
    eps = []
    for f in fs:
        z = np.load(f)
        with np.errstate(invalid="ignore"):
            s = z["states"].astype(float)
        # skip the replay's mirrored copies: the real estimator reads alpha<0, beta<0
        if not (s[:, 0].mean() < -0.3 and s[:, 1].mean() < -0.15):
            continue
        first = np.where(z["is_first"])[0]
        bounds = list(first) + [len(s)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a > 120:
                xy = s[a:b, 2:4] * np.array([0.276, 0.231])
                eps.append((z["action"][a:b].astype(float), xy))
    eps = eps[:max_episodes]
    results = []
    for k, (acts, xy_real) in enumerate(eps):
        env = make_env(seed=k)
        with quiet():
            env.reset()
            sim_xy = [env.physics.pos.copy()]
            for act in acts[1:]:
                _, _, done, _ = env.step(act)
                sim_xy.append(env.physics.pos.copy() if not env.physics.fallen else np.full(2, np.nan))
                if done:
                    break
        sim_xy = np.array(sim_xy)
        n = min(len(sim_xy), len(xy_real))
        err = np.linalg.norm(sim_xy[:n] - xy_real[:n], axis=1)
        res = dict(episode=k, steps=n, real_x_range=[float(np.nanmin(xy_real[:n, 0])), float(np.nanmax(xy_real[:n, 0]))],
                   sim_x_range=[float(np.nanmin(sim_xy[:n, 0])), float(np.nanmax(sim_xy[:n, 0]))],
                   median_err_mm=float(1000 * np.nanmedian(err)), p90_err_mm=float(1000 * np.nanpercentile(err, 90)))
        results.append(res)
        if out:
            plot_xy(os.path.join(out, f"validate_ep{k}.png"), xy_real[:n], sim_xy[:n])
    return results


def plot_xy(path, real, sim):
    h, w = 260, 600
    img = np.full((h, w, 3), 255, np.uint8)
    n = max(1, len(real) - 1)

    def pts(v, lo, hi, top, bottom):
        t = np.where(np.isfinite(v))[0]
        y = np.clip((v[t] - lo) / (hi - lo), 0, 1)
        return np.stack([20 + t * (w - 40) / n, bottom - y * (bottom - top)], 1).astype(np.int32)

    for series, col in ((real, (40, 40, 220)), (sim, (200, 120, 0))):
        cv2.polylines(img, [pts(series[:, 0], 0.0, 0.276, 20, 120)], False, col, 2)
        cv2.polylines(img, [pts(series[:, 1], 0.0, 0.231, 140, 240)], False, col, 2)
    cv2.putText(img, "x (top), y (bottom) vs time   red=real  blue=sim", (20, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite(path, img)


# --------------------------------------------------------------- scripted
class WaypointController:
    """Path-following PD controller acting directly on the tilt (absolute
    position actions). Steers towards a point a short distance ahead on the
    reward path; used to check that the maze, path and reward are consistent
    and that the course is completable in simulation."""

    def __init__(self, env, lookahead=35, kp=60.0, kd=10.0, max_tilt_deg=2.5):
        self.env, self.la, self.kp, self.kd, self.max_tilt = env, lookahead, kp, kd, max_tilt_deg

    def act(self):
        e = self.env
        ph = e.physics
        idx = max(0, e.prev_pos_path)
        tgt = e.p.points[min(idx + self.la, e.p.num_points - 1)]
        acc = self.kp * (tgt - ph.pos) - self.kd * ph.vel          # desired accel (m/s^2)
        # a = -(5/7) g sin(tilt)  ->  tilt = -asin(a / (5/7 g))
        k = ph.p.roll_factor * ph.p.g
        tilt = -np.degrees(np.arcsin(np.clip(acc / k, -0.99, 0.99)))
        tilt = np.clip(tilt, -self.max_tilt, self.max_tilt)
        motor = tilt / np.asarray(ph.p.gain_deg_per_step)             # steps
        return np.clip(motor / e.max_position_step, -1.0, 1.0)        # absolute action


def scripted(episodes=5, out=None, **ctrl_kw):
    env = make_env(seed=0, action_mode="position", start_kick=(0.0, 0.0))
    stats = []
    for ep in range(episodes):
        with quiet():
            env.reset()
            ctrl = WaypointController(env, **ctrl_kw)
            total, steps, outcome = 0.0, 0, "time limit"
            for steps in range(1, 20000):
                _, r, done, _ = env.step(ctrl.act())
                total += r
                if env.success:
                    outcome = "SUCCESS"
                if done:
                    if outcome != "SUCCESS":
                        outcome = "ball lost" if env.physics.fallen else ("off path" if env.off_path else "done")
                    break
        frac = (env.prev_pos_path + 1) / env.p.num_points
        stats.append(dict(episode=ep, outcome=outcome, steps=steps, seconds=round(steps / 60, 1),
                          path_fraction=round(float(frac), 3), score=round(total, 4),
                          final_pos=[round(float(v), 4) for v in env.physics.pos]))
        if out:
            cv2.imwrite(os.path.join(out, f"scripted_ep{ep}.png"), env.render())
    return stats


# ----------------------------------------------------------------- random
def random_policy(episodes=20, bias=0.3, std=1.12, seed=0):
    """Untrained-DreamerV3-like actions (biased Gaussian, clipped), with the
    real env's settings (velocity mode, leak, start move, 20 s limit)."""
    rng = np.random.default_rng(seed)
    env = make_env(seed=seed)
    res = []
    for ep in range(episodes):
        with quiet():
            env.reset()
            total, outcome, max_idx = 0.0, "time limit", 0
            for steps in range(1, 5000):
                _, r, done, _ = env.step(np.clip(rng.normal(bias, std, 2), -1, 1))
                total += r
                max_idx = max(max_idx, env.prev_pos_path)
                if done:
                    outcome = "ball lost" if env.physics.fallen else ("off path" if env.off_path else "time limit")
                    break
        res.append(dict(outcome=outcome, steps=int(steps), score=float(total), max_progress=int(max_idx)))
    return res


# ----------------------------------------------------------------- render
def render(out):
    env = make_env(seed=0)
    with quiet():
        env.reset()
    cv2.imwrite(os.path.join(out, "board.png"), env.render())
    cv2.imwrite(os.path.join(out, "patch.png"), cv2.resize(env.renderer.patch(), (256, 256), interpolation=cv2.INTER_NEAREST))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["validate", "scripted", "random", "render"])
    ap.add_argument("--replay")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    if a.cmd == "validate":
        r = validate(a.replay, a.episodes, a.out)
    elif a.cmd == "scripted":
        r = scripted(a.episodes, a.out)
    elif a.cmd == "random":
        r = random_policy(a.episodes)
    else:
        render(a.out or "."); r = "rendered"
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
