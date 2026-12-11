import sys

from cyberrunner_dreamer import cyberrunner_layout
from cyberrunner_dreamer.path import LinearPath

from cyberrunner_interfaces.msg import DynamixelVel, StateEstimateSub
from cyberrunner_interfaces.srv import DynamixelReset

import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
import gym
import numpy as np
import time
import cv2
import os
from ament_index_python.packages import get_package_share_directory


# Episode time limit in env steps (1200 = 20 s at the 60 Hz camera rate; was
# 3000 = 50 s). train.py passes the same value to DreamerV3 as
# --wrapper.length, which is what actually ends the episode; here it puts the
# board back to level at the same moment.
MAX_EPISODE_STEPS = 1200
# Camera / state-estimate / control rate (frames per second).
CONTROL_HZ = 60


class CyberrunnerGym(gym.Env):
    def __init__(
        self,
        repeat=1,
        layout=cyberrunner_layout.cyberrunner_hard_layout,
        num_rel_path=5,
        num_wait_steps=30,
        reward_on_fail=0.0,
        reward_on_goal=0.5,
        max_miss_steps=3,
        action_mode="velocity",
        velocity_step=36.0,
        velocity_leak=0.99,
        start_kick=(-900.0, 0.0),
        start_kick_s=0.6,
    ):
        super().__init__()

        self.future = None

        self.cheat = False
        self.observation_space = gym.spaces.Dict(
            image=gym.spaces.Box(0, 255, (64, 64, 1), np.uint8),
            states=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32),
            goal=gym.spaces.Box(-np.inf, np.inf, (num_rel_path * 2,), np.float32),
            progress=gym.spaces.Box(-np.inf, np.inf, (1,), np.float32),
            log_reward=gym.spaces.Box(-np.inf, np.inf, (1,), np.float32),
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,))
        # Zeros, not observation_space.sample(): sampling the unbounded
        # Boxes gives huge random numbers (~1e30, NaN after scaling) that
        # leaked into the replay as states and rewards up to ~1e12 whenever
        # an episode started before the first real estimate arrived.
        self.obs = {
            k: np.zeros(space.shape, dtype=space.dtype)
            for k, space in self.observation_space.spaces.items()
        }
        self.num_rel_path = num_rel_path
        # self.norm_min = np.array(
        #     [0.0, 0.0, -10 * np.pi / 180.0, -10 * np.pi / 180.0] +
        #     [-0.01 * (k + 1) for k in range(self.num_rel_path) for _ in
        #      range(2)])
        self.norm_max = np.array([10 * np.pi / 180.0, 10 * np.pi / 180.0, 0.276, 0.231])
        self.goal_norm_max = np.array(
            [0.0002 * 60 * k for k in range(1, self.num_rel_path + 1) for _ in range(2)]
        )

        # ROS camera/estimator input and motor output. The simulator
        # (sim.py) overrides this to use its physics model instead.
        self._setup_io()

        self.repeat = repeat

        self.offset = np.array([0.276, 0.231]) / 2.0
        shared = get_package_share_directory("cyberrunner_dreamer")
        self.p = LinearPath.load(os.path.join(shared, "path_0002_hard.pkl"))
        # if not self.cheat:
        #     self.p = LinearPath.load("path_0002_hard.pkl")
        # else:
        #     self.p = LinearPath(np.array(layout["waypoints"]))
        # self.p = LinearPath(
        #     np.array(layout["waypoints"]),
        #      walls_h=np.array(layout["walls_h"]),
        #      walls_v=np.array(layout["walls_v"]),
        #      holes=np.empty((0, 3)),
        #  )
        # self.p.save("/home/thomas/path_0002_hard.pkl")
        self.cheat_threshold = int(0.057 / self.p.distance)
        self.prev_pos_path = 0
        self.num_wait_steps = num_wait_steps
        self.reward_on_fail = reward_on_fail
        self.reward_on_goal = reward_on_goal

        self.ball_detected = False
        # Consecutive frames without a ball before the episode ends
        # (3 frames = 50 ms at 60 Hz): the reset tilt starts almost as soon as
        # the ball falls, while 1-2 frame detection blips are ignored.
        self.max_miss_steps = max_miss_steps
        self.miss_count = 0

        # Dynamixel
        self.center_position = 2048
        # Max motor offset from level, per motor. Measured gains on this
        # board: motor 1 ~0.3 deg of alpha per 100 steps (moves the ball
        # along x), motor 2 ~0.6 deg of beta per 100 steps (along y). So
        # motor 1 gets the larger range: ~+-3.6 deg and ~+-5.4 deg. (The
        # original +-200 gave only ~0.6/1.2 deg; motor_calibration.py allowed
        # +-1300, balancer.py +-900.)
        self.max_position_step = np.array([1200.0, 900.0])
        # Hardcoded start move: before the policy takes over, hold this
        # offset for start_kick_s seconds so the ball rolls out of the start
        # corner towards -x (left, the direction of the start arrow). A
        # negative motor-1 offset raises alpha, which rolls the ball to -x.
        # If the ball rolls the wrong way, flip the sign.
        self.start_kick = np.asarray(start_kick, dtype=np.float64)
        self.start_kick_s = start_kick_s
        # "velocity": action changes the target by up to velocity_step
        # position units per step (full range from centre in ~0.5 s at
        # 60 Hz). "position": action is the absolute target (old behaviour).
        self.action_mode = action_mode
        self.velocity_step = velocity_step
        # Each step the integrated target relaxes towards level by this
        # factor. Without it, the untrained policy's constant drift (action
        # mean ~+0.3) parked one motor at the +-limit, pinning the ball in the
        # start corner, so no reward was ever seen.
        self.velocity_leak = velocity_leak
        self.goal_offset = np.zeros(2)
        self.alpha_fac = 1.0
        self.beta_fac = 1.0

        self.last_time = 0
        self.progress = 0
        self.accum_reward = 0.0
        self.steps = 0
        self.off_path = False

        self.episodes = 0

        self.new_obs = False

    def step(self, action):

        self.steps += 1

        # Send action to dynamixel
        if self.cheat and (self.p.num_points - self.prev_pos_path <= 200):
            action[1] = 1.0
        self._send_action(action)

        # Get observation
        obs = self._get_obs()

        # Compute reward
        reward = self._get_reward(obs)

        # Get done
        done = self._get_done(obs)
        if done and (not self.success):
            reward = self.reward_on_fail
        if self.success:
            reward += self.reward_on_goal

        if done or self.steps >= MAX_EPISODE_STEPS:
            if self.success:
                # reward += 0.5
                self._pause(2.0)
            # Put the board in its default position right away, the same
            # command reset() sends ("Resetting ..."). The motor node's reset
            # service (_reset_board) was written for velocity mode and moves
            # the board the wrong way in position mode, and reset() only runs
            # after the between-episode training (~90 s), so the board used
            # to sit tilted for that whole time.
            print("Reset board")
            self._center_board()
            self.future = None

        if self.success:
            info = {"is_terminal": False}
        else:
            info = {}

        now = time.time()
        if (now - self.last_time) > (1.0 / 35.0):
            print("Slower than 35fps")
        # print("[Step]: {:.4f}s".format(now - self.last_time))
        self.last_time = now
        # print(self.prev_pos_path)
        self.accum_reward += reward if not done else 0
        obs["states"] = (obs["states"] / self.norm_max).astype(np.float32)
        obs["goal"] = (obs["goal"] / self.goal_norm_max).astype(np.float32)
        obs["progress"] = np.asarray([1 + self.prev_pos_path], dtype=np.float32)
        obs["log_reward"] = np.asarray([reward if not done else 0], dtype=np.float32)
        return obs, reward, done, info

    def reset(self):
        print("Resetting ...")
        self.episodes += 1
        print("Previous reward: {}".format(self.accum_reward))
        print("Previous episode length: {}".format(self.steps / 60.0))
        print("Episodes: {}".format(self.episodes))
        self.accum_reward = 0.0
        self.steps = 0
        self.success = False
        self.ball_detected = False
        self.miss_count = 0

        # Wait for board reset to be done
        if self.future is not None:
            rclpy.spin_until_future_complete(self.node, self.future, timeout_sec=10)

        # Board to its default position before the next episode.
        self._center_board()

        kb_reset = False
        if kb_reset:
            # Wait for keyboard press
            cv2.imshow("reset", np.zeros((200, 200, 3)))
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            print("Done resetting ...")

            # Get observation
            for _ in range(2):
                obs = self._get_obs()
        else:
            # Wait until the ball is detected AND on the path for
            # num_wait_steps consecutive frames. Merely "detected" let a
            # false detection off the board start episodes that ended with
            # OFFPATH on step 1, over and over.
            count = 0
            obs = self._get_obs()
            t_wait = time.time()
            while count < self.num_wait_steps:
                obs = self._get_obs()
                on_path = (
                    self.ball_detected
                    and self.p.closest_point(obs["states"][2:4])[0] != -1
                )
                count = count + 1 if on_path else 0
                if time.time() - t_wait > 5.0:
                    print("Waiting for the ball on the path (place it at the start) ...")
                    t_wait = time.time()

            # Hardcoded start move (part of the reset, not recorded as policy
            # actions). The episode then starts with the board still tilted;
            # the velocity leak hands it back towards level unless the policy
            # keeps it there.
            if self.start_kick_s > 0 and np.any(self.start_kick):
                print("Start move: offset {} for {:.1f} s".format(
                    self.start_kick.astype(int).tolist(), self.start_kick_s))
                self.goal_offset = self.start_kick.copy()
                self._publish_goal(self.center_position + self.goal_offset)
                # Counted in frames (one _get_obs per estimate) rather than
                # wall time, so the simulator reproduces it exactly.
                for _ in range(int(round(self.start_kick_s * CONTROL_HZ))):
                    obs = self._get_obs()
                if self.action_mode != "velocity":
                    self.goal_offset = np.zeros(2)

        self.prev_pos_path = self.p.closest_point(obs["states"][2:4])[0]
        self.progress = 0
        self.last_time = time.time()
        obs["states"] = (obs["states"] / self.norm_max).astype(np.float32)
        obs["goal"] = (obs["goal"] / self.goal_norm_max).astype(np.float32)
        obs["progress"] = np.asarray([1 + self.prev_pos_path], dtype=np.float32)
        obs["log_reward"] = np.asarray([0], dtype=np.float32)
        return obs

    def render(self, mode="human"):
        pass

    def _setup_io(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("cyberrunner_gym")
        self.publisher = self.node.create_publisher(
            DynamixelVel,
            "cyberrunner_dynamixel/cmd",
            1,
        )
        self.subscription = self.node.create_subscription(
            StateEstimateSub,
            "cyberrunner_state_estimation/estimate_subimg",
            self._msg_to_obs,
            1,
        )
        self.client = self.node.create_client(
            DynamixelReset, "cyberrunner_dynamixel/reset"
        )
        self.br = CvBridge()

    def _pause(self, seconds):
        time.sleep(seconds)

    def _send_action(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        if self.action_mode == "velocity":
            # Action = rate of change of the board tilt (as in the original
            # CyberRunner, which drove the motors in velocity mode). The
            # motors stay in position mode; we integrate here and keep the
            # target within +-max_position_step of the centre. With
            # "position", an untrained policy's white-noise actions jumped
            # the target every 16 ms; the motors only followed the average,
            # so the board barely moved (or sat pinned at one end) and the
            # ball never left the start.
            self.goal_offset = np.clip(
                self.velocity_leak * self.goal_offset
                + action * self.velocity_step,
                -self.max_position_step,
                self.max_position_step,
            )
            offset = self.goal_offset
        else:
            # Action = absolute tilt target around the centre.
            offset = action * self.max_position_step

        self._publish_goal(self.center_position + offset)

    def _center_board(self):
        # Default (level) board position; also clears the integrated target.
        self.goal_offset = np.zeros(2)
        self._publish_goal(np.full(2, self.center_position))

    def _publish_goal(self, goal):
        goal = np.clip(np.round(goal), 0, 4095).astype(int)
        msg = DynamixelVel()
        msg.vel_1 = float(goal[0])
        msg.vel_2 = float(goal[1])
        self.publisher.publish(msg)

    def _get_obs(self):
        # Spin repeat times to get the next observation
        while not self.new_obs:
            for _ in range(self.repeat):
                rclpy.spin_once(self.node)
        self.new_obs = False

        return self.obs.copy()

    def _get_reward(self, obs):
        # If no ball is detected, reward is 0
        if not self.ball_detected:
            reward = 0.0
        else:
            curr_pos_path, p = self.p.closest_point(obs["states"][2:4])
            self.off_path = curr_pos_path == -1
            if self.off_path and self.cheat:
                curr_pos_path = self.prev_pos_path
            self.progress = curr_pos_path - self.prev_pos_path
            reward = float(curr_pos_path - self.prev_pos_path) * 0.004 / 16.0
            # A jump of more than cheat_threshold path points (5.7 cm) in one
            # 16 ms step is physically impossible: the path lookup snapped to
            # another stretch of the route (ball next to a dividing wall, or
            # a detection glitch). Ignore it instead of ending the episode
            # (old "[Done]: Too high progress"): no reward either way, and
            # re-anchor progress at the new spot.
            if (
                not self.cheat
                and not self.off_path
                and abs(self.progress) > self.cheat_threshold
            ):
                print("[Path jump ignored]: {:+d} points".format(int(self.progress)))
                self.progress = 0
                reward = 0.0
            # reward = np.clip(reward, -5.0, 5.0)
            self.prev_pos_path = curr_pos_path
            # self.curr_dist = np.linalg.norm(p - obs["states"][:2])
        return reward

    def _get_done(self, obs):
        # Done if the ball has been missing for several consecutive frames
        # (e.g. it fell into a hole). A single missed detection must not end
        # the episode: at a ~5% per-frame miss rate that capped episodes at
        # ~20 steps.
        done = self.miss_count >= self.max_miss_steps
        if done:
            print("[Done]: BALL LOST ({} frames)".format(self.miss_count))

        # Done if off path and not cheating
        if (not self.cheat) and self.off_path:
            done = True
            print("[Done]: OFFPATH")

        # Done if reached goal
        if self.p.num_points - self.prev_pos_path <= 1:
            self.success = True
            done = True
            print("[Done]: SUCCESS")
            # self._send_action(np.array([0.0, 0.75]))
            # time.sleep(0.05)
            self._center_board()

        # (Large path jumps no longer end the episode; see _get_reward.)

        # if self.curr_dist > 0.02:
        #     done = True

        return done

    def _msg_to_obs(self, msg):
        # ROS message to gym observation
        if not np.isfinite(
            [msg.state.x_b, msg.state.y_b, msg.state.alpha, msg.state.beta]
        ).all():
            self.ball_detected = False
            self.miss_count += 1
        else:
            self.ball_detected = True
            self.miss_count = 0
            states = np.array(
                [msg.state.alpha, msg.state.beta, msg.state.x_b, msg.state.y_b]
            )
            states[2:] += self.offset
            rel_path = self.p.get_rel_path(states[2:], self.num_rel_path, 60).flat
            # states = np.concatenate((states, rel_path), axis=0)
            # Must be uint8: DreamerV3 only rescales uint8 images to [0, 1]
            # (agent.preprocess). A float64 0-255 image went in unscaled and
            # gave image_loss ~1e8, drowning out the rest of the world model.
            img = (
                self.br.imgmsg_to_cv2(msg.subimg)
                .mean(axis=-1, keepdims=True)
                .round()
                .astype(np.uint8)
            )
            self.obs = {"states": states, "goal": rel_path, "image": img}

        self.new_obs = True

    def _normalize_states(self, states):
        return states / self.norm_max

    def _reset_board(self):
        # Reset torque
        req = DynamixelReset.Request()
        self.future = self.client.call_async(req)
