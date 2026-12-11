"""CyberRunner labyrinth simulator.

A 2D physics model of the BRIO labyrinth on this rig, wrapped as a drop-in
replacement for the real CyberrunnerGym. The simulator subclasses the real
environment and only swaps out its I/O (ROS camera/estimator input and motor
output): the reward, termination, action mapping (velocity mode + leak,
per-motor ranges), start move and observation code are the SAME code that
runs on the robot. So a reward or termination bug shows up here too.

What is modelled (and where the numbers come from):
  * Maze geometry: cyberrunner_layout.cyberrunner_hard_layout (walls, holes,
    waypoints) in the env's coordinate frame (metres, x right, y up, origin at
    the bottom-left of the 0.276 x 0.231 m playing field). Checked against the
    real board: detected holes sit within ~4 mm of the layout's holes, and the
    real ball stops at x = 0.076 m against the wall at x = 0.069 m, which the
    layout predicts (0.069 + 0.0015 + 0.006 = 0.0765).
  * Ball: 12 mm steel ball (plate_pose.R_BALL), rolling without slipping on a
    tilted plane: a = (5/7) g sin(tilt). Coulomb rolling resistance,
    stiction below a small tilt, viscous damping.
  * Walls: capsules of half-thickness 1.5 mm (3 mm walls; the layout's
    centre-lines are only passable for the 12 mm ball at <= 1.5 mm), inelastic
    bounces. Board edges likewise.
  * Holes: radius 7.5 mm (LinearPath hole_r). Inside the rim the ball is
    pulled towards the centre; it is lost once its centre is well inside.
  * Motors -> tilt: Dynamixel goal positions, rate-limited by the profile
    velocity (300 -> ~4700 steps/s), then a short first-order lag for the
    linkage. Gains measured on the real rig from recorded episodes:
    motor 1 -> alpha ~ -0.30 deg / 100 steps, motor 2 -> beta ~ -0.60 deg /
    100 steps (alpha moves the ball along x, beta along y).
  * Sign convention (from the estimator's angle definitions, confirmed on the
    real board for x by the start move): alpha > 0 rolls the ball to -x,
    beta > 0 rolls it to -y.
  * Estimator: position noise, angle noise, occasional missed detections,
    and a 64x64 grayscale patch at 1 mm/px centred on the ball (as the real
    estimator's 'subimg').
  * Reset: the ball is placed back at the start by "hand" (as in the paper).

Everything above is a parameter in SimParams; see sim_tools.py for
calibration checks, scripted-controller tests and DreamerV3 training.
"""
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import cv2
import numpy as np

from cyberrunner_dreamer import cyberrunner_layout
from cyberrunner_dreamer.env import CONTROL_HZ, CyberrunnerGym


@dataclass
class SimParams:
    # Geometry (m)
    board_w: float = 0.276
    board_h: float = 0.231
    ball_r: float = 0.006
    # Wall half-thickness. The layout's walls are centre-lines; at the
    # LinearPath value of 2.5 mm the maze is not passable for a 12 mm ball
    # (even the start pocket is too tight), at 1.5 mm it is connected from
    # start to goal. 1.5 mm also puts the ball's rest position after the start
    # move at x = 0.0765 vs 0.076 measured on the real board.
    wall_r: float = 0.0015
    hole_r: float = 0.0075
    # Ball is lost once its centre is this far inside a hole (m)
    hole_fall_r: float = 0.0055
    # Pull towards the hole centre while the ball is over the rim (m/s^2)
    hole_pull: float = 3.0
    # Start position: the real ball rests at (0.154, 0.226) in the start pocket
    start: tuple = (0.1535, 0.2245)
    start_noise: float = 0.0005
    # Ball dynamics
    g: float = 9.81
    roll_factor: float = 5.0 / 7.0      # solid sphere rolling without slip
    rolling_resistance: float = 0.004   # x g, opposes motion
    stiction: float = 0.008             # x g; |tilt accel| below this -> stays put (~0.46 deg)
    damping: float = 0.3                # 1/s viscous
    restitution: float = 0.35           # wall bounce
    # Motors / board
    center: float = 2048.0
    motor_rate: float = 4700.0          # steps/s (profile velocity 300)
    board_lag_s: float = 0.03           # linkage / servo settle
    gain_deg_per_step: tuple = (-0.0030, -0.0060)  # motor1->alpha, motor2->beta
    # Estimator
    pos_noise: float = 0.0003           # m
    angle_noise_deg: float = 0.03
    angle_offset_deg: tuple = (0.0, 0.0)  # constant bias, e.g. (-8.5, -4.3) like the real estimator
    miss_prob: float = 0.01             # per-frame missed detection
    substeps: int = 10


class LabyrinthPhysics:
    def __init__(self, params=None, layout=None, rng=None):
        self.p = params or SimParams()
        layout = layout or cyberrunner_layout.cyberrunner_hard_layout
        self.rng = rng or np.random.default_rng()
        wh = np.asarray(layout["walls_h"], dtype=np.float64)
        wv = np.asarray(layout["walls_v"], dtype=np.float64)
        a = np.concatenate([np.stack([wh[:, 0], wh[:, 2]], 1), np.stack([wv[:, 2], wv[:, 0]], 1)])
        b = np.concatenate([np.stack([wh[:, 1], wh[:, 2]], 1), np.stack([wv[:, 2], wv[:, 1]], 1)])
        self.seg_a, self.seg_b = a, b
        self.holes = np.asarray(layout["holes"], dtype=np.float64)[:, :2]
        self.waypoints = np.asarray(layout["waypoints"], dtype=np.float64)
        self.reset_board()
        self.place_ball()

    # ---------------------------------------------------------------- state
    def reset_board(self):
        self.target = np.zeros(2)       # motor goal offset from centre (steps)
        self.motor = np.zeros(2)        # actual motor offset (steps)
        self.angle_deg = np.zeros(2)    # true (alpha, beta), deg

    def place_ball(self, pos=None):
        p = self.p
        pos = np.asarray(p.start if pos is None else pos, dtype=np.float64)
        self.pos = pos + self.rng.normal(0.0, p.start_noise, 2)
        self.vel = np.zeros(2)
        self.fallen = False
        self.t = 0.0

    def set_goal(self, goal_raw):
        self.target = np.asarray(goal_raw, dtype=np.float64) - self.p.center

    # -------------------------------------------------------------- physics
    def step(self, dt=1.0 / CONTROL_HZ):
        p = self.p
        h = dt / p.substeps
        gain = np.asarray(p.gain_deg_per_step)
        for _ in range(p.substeps):
            # motors: rate-limited towards the goal; board follows with a lag
            self.motor += np.clip(self.target - self.motor, -p.motor_rate * h, p.motor_rate * h)
            self.angle_deg += (gain * self.motor - self.angle_deg) * min(1.0, h / p.board_lag_s)
            if self.fallen:
                continue
            self._ball_substep(h)
        self.t += dt

    def _ball_substep(self, h):
        p = self.p
        a_tilt = -p.roll_factor * p.g * np.sin(np.radians(self.angle_deg))  # (x, y)
        # holes: pulled into the hole once over the rim; lost when well inside
        d = self.holes - self.pos
        dist = np.linalg.norm(d, axis=1)
        k = int(np.argmin(dist))
        if dist[k] < p.hole_fall_r:
            self.fallen = True
            self.vel[:] = 0.0
            return
        if dist[k] < p.hole_r:
            a_tilt = a_tilt + p.hole_pull * d[k] / max(dist[k], 1e-6)
        speed = np.linalg.norm(self.vel)
        if speed < 1e-4 and np.linalg.norm(a_tilt) < p.stiction * p.g:
            self.vel[:] = 0.0
            return
        acc = a_tilt - p.damping * self.vel
        if speed > 1e-6:
            acc -= p.rolling_resistance * p.g * self.vel / speed
        self.vel += acc * h
        self.pos += self.vel * h
        self._collide()

    def _collide(self):
        p = self.p
        r = p.ball_r
        # board edges
        for i, hi in ((0, p.board_w), (1, p.board_h)):
            if self.pos[i] < r:
                self.pos[i] = r
                if self.vel[i] < 0:
                    self.vel[i] *= -p.restitution
            elif self.pos[i] > hi - r:
                self.pos[i] = hi - r
                if self.vel[i] > 0:
                    self.vel[i] *= -p.restitution
        # walls (capsules)
        ab = self.seg_b - self.seg_a
        t = np.clip(np.einsum("ij,ij->i", self.pos - self.seg_a, ab) / np.einsum("ij,ij->i", ab, ab), 0.0, 1.0)
        c = self.seg_a + t[:, None] * ab
        d = self.pos - c
        dist = np.linalg.norm(d, axis=1)
        reach = p.wall_r + r
        for j in np.where(dist < reach)[0]:
            n = d[j] / max(dist[j], 1e-9)
            self.pos = c[j] + n * reach
            vn = self.vel @ n
            if vn < 0:
                self.vel -= (1.0 + p.restitution) * vn * n

    # ------------------------------------------------------------ estimator
    def measure(self):
        """(x_b, y_b, alpha, beta) as the real estimator publishes them:
        position in the maze-centred frame (m), angles in rad; NaN position
        when the ball is lost or the detection misses."""
        p = self.p
        ang = np.radians(self.angle_deg + np.asarray(p.angle_offset_deg)
                         + self.rng.normal(0.0, p.angle_noise_deg, 2))
        if self.fallen or self.rng.random() < p.miss_prob:
            xy = np.array([np.nan, np.nan])
        else:
            xy = self.pos + self.rng.normal(0.0, p.pos_noise, 2) - np.array([p.board_w, p.board_h]) / 2
        return xy[0], xy[1], ang[0], ang[1]


class BoardRenderer:
    """Grayscale top-down board map, used for the 64x64 ball patch and for
    full-board debug views. Tones approximate the real camera under the desk
    lamp (wood ~175, walls/holes near black)."""

    def __init__(self, phys, px_per_m=2000.0, margin=0.04):
        self.phys, self.s, self.m = phys, px_per_m, margin
        p = phys.p
        w = int((p.board_w + 2 * margin) * self.s)
        hgt = int((p.board_h + 2 * margin) * self.s)
        img = np.full((hgt, w), 205, np.uint8)  # frame outside the playing field
        cv2.rectangle(img, self.px((0, p.board_h)), self.px((p.board_w, 0)), 175, -1)
        wp = phys.waypoints
        for i in range(len(wp) - 1):
            cv2.line(img, self.px(wp[i]), self.px(wp[i + 1]), 120, max(1, int(0.0006 * self.s)))
        rw = max(1, int(round(p.wall_r * self.s)))
        for a, b in zip(phys.seg_a, phys.seg_b):
            cv2.line(img, self.px(a), self.px(b), 35, 2 * rw)
            cv2.circle(img, self.px(a), rw, 35, -1)
            cv2.circle(img, self.px(b), rw, 35, -1)
        for hxy in phys.holes:
            cv2.circle(img, self.px(hxy), int(round(p.hole_r * self.s)), 15, -1)
        self.map = img

    def px(self, xy):
        p = self.phys.p
        return (int(round((xy[0] + self.m) * self.s)), int(round((p.board_h + self.m - xy[1]) * self.s)))

    def patch(self):
        """64x64x3 uint8, 1 mm/px, centred on the ball, +y up (like the real
        estimator's subimg). Black when the ball is lost."""
        ph = self.phys
        if ph.fallen:
            return np.zeros((64, 64, 3), np.uint8)
        cx, cy = self.px(ph.pos)
        scale = 0.001 * self.s  # map px per patch px
        M = np.array([[scale, 0, cx - 31.5 * scale], [0, scale, cy - 31.5 * scale]], np.float32)
        g = cv2.warpAffine(self.map, M, (64, 64), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP,
                           borderValue=205)
        r = ph.p.ball_r * 1000.0
        cv2.circle(g, (32, 32), int(round(r)), 45, -1, lineType=cv2.LINE_AA)
        cv2.circle(g, (33, 30), 2, 210, -1, lineType=cv2.LINE_AA)
        return np.repeat(g[:, :, None], 3, axis=2)

    def full(self, trail=None):
        img = cv2.cvtColor(self.map, cv2.COLOR_GRAY2BGR)
        if trail is not None and len(trail) > 1:
            pts = np.array([self.px(q) for q in trail], np.int32)
            cv2.polylines(img, [pts], False, (0, 160, 255), 2)
        if not self.phys.fallen:
            cv2.circle(img, self.px(self.phys.pos), int(self.phys.p.ball_r * self.s), (200, 90, 20), -1)
        return img


class CyberrunnerSimGym(CyberrunnerGym):
    """Drop-in simulated version of the real environment (same observation
    and action spaces, same reward/termination code)."""

    def __init__(self, sim_params=None, seed=None, **kwargs):
        self._sim_params = sim_params or SimParams()
        self._rng = np.random.default_rng(seed)
        super().__init__(**kwargs)

    # Replaces the ROS node / publisher / subscriber of the real env.
    def _setup_io(self):
        self.physics = LabyrinthPhysics(self._sim_params, rng=self._rng)
        self.renderer = BoardRenderer(self.physics)
        self.br = SimpleNamespace(imgmsg_to_cv2=lambda img: img)
        self.node = None
        self.trail = []

    def _publish_goal(self, goal):
        goal = np.clip(np.round(goal), 0, 4095)
        self.physics.set_goal(goal)

    def _get_obs(self):
        self.physics.step()
        self.trail.append(self.physics.pos.copy())
        x, y, a, b = self.physics.measure()
        msg = SimpleNamespace(
            state=SimpleNamespace(x_b=x, y_b=y, alpha=a, beta=b),
            subimg=self.renderer.patch(),
        )
        self._msg_to_obs(msg)
        self.new_obs = False
        return self.obs.copy()

    def _pause(self, seconds):
        pass

    def step(self, action):
        # The real env warns when frames arrive slower than 35 fps (wall
        # clock); in simulation time is virtual, so keep that check quiet.
        self.last_time = time.time()
        return super().step(action)

    def reset(self):
        # Ball back to the start by hand, as on the real rig.
        self.physics.place_ball()
        self.trail = []
        return super().reset()

    def render(self, mode="rgb_array"):
        return self.renderer.full(self.trail)
