#!/usr/bin/env python3
"""
Simple ball balancer: subscribes to the state-estimation topic and
publishes velocity commands to the Dynamixel drivers to keep the ball
roughly centered between two walls along one axis.

Run from the workspace root after:
  source /opt/ros/humble/setup.bash
  source install/setup.bash

Then:
  python3 ball_balancer.py

You will likely need to tune the parameters WALL_MIN, WALL_MAX, KP and KD
below to match the segment you want to balance in and your hardware.
"""

import sys
import signal
from typing import Optional

import numpy as np

import rclpy
from rclpy.node import Node

from cyberrunner_interfaces.msg import DynamixelVel, StateEstimateSub


# --- User-tunable parameters -------------------------------------------------

# Choose which axis to control: "x" or "y".
CONTROL_AXIS = "x"

# Approximate positions (in meters) of the two walls along the chosen axis.
# These numbers are rough defaults; measure and adjust them for your maze.
WALL_MIN = 0.05
WALL_MAX = 0.10

# Simple PD gains on ball position/velocity.
KP = 5.0
KD = 1.0

# Mapping from normalized control action in [-1, 1] to Dynamixel velocities.
MAX_ANGLE_VEL = 200.0
ALPHA_FAC = -1.0  # scaling for motor 1
BETA_FAC = -1.0   # scaling for motor 2


class BallBalancer(Node):
    def __init__(self):
        super().__init__("ball_balancer")

        self.target = (WALL_MIN + WALL_MAX) / 2.0
        self.get_logger().info(
            f"Balancing along {CONTROL_AXIS}-axis between {WALL_MIN:.3f} and "
            f"{WALL_MAX:.3f} m (target {self.target:.3f} m)"
        )

        self.publisher = self.create_publisher(
            DynamixelVel,
            "cyberrunner_dynamixel/cmd",
            1,
        )

        self.subscription = self.create_subscription(
            StateEstimateSub,
            "cyberrunner_state_estimation/estimate_subimg",
            self.state_callback,
            1,
        )

        self.last_cmd: Optional[DynamixelVel] = None

    def state_callback(self, msg: StateEstimateSub) -> None:
        # If ball is not detected, stop the board.
        if np.isnan(msg.state.x_b) or np.isnan(msg.state.y_b):
            self.publish_vel(0.0, 0.0)
            return

        if CONTROL_AXIS.lower() == "x":
            pos = msg.state.x_b
            vel = msg.state.x_b_dot
            axis = "alpha"  # motor 1
        else:
            pos = msg.state.y_b
            vel = msg.state.y_b_dot
            axis = "beta"   # motor 2

        error = pos - self.target
        u = -(KP * error + KD * vel)  # negative sign so positive error tilts back

        # Normalize and saturate control to [-1, 1].
        action = float(np.clip(u, -1.0, 1.0))

        if axis == "alpha":
            vel_1 = ALPHA_FAC * MAX_ANGLE_VEL * action
            vel_2 = 0.0
        else:
            vel_1 = 0.0
            vel_2 = BETA_FAC * MAX_ANGLE_VEL * action

        self.publish_vel(vel_1, vel_2)

    def publish_vel(self, vel_1: float, vel_2: float) -> None:
        msg = DynamixelVel()
        msg.vel_1 = vel_1
        msg.vel_2 = vel_2
        self.last_cmd = msg
        self.publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = BallBalancer()

    # Make Ctrl+C stop the board cleanly.
    def shutdown_handler(signum, frame):
        node.get_logger().info("Shutting down, stopping motors...")
        node.publish_vel(0.0, 0.0)
        rclpy.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown_handler)

    try:
        rclpy.spin(node)
    finally:
        node.publish_vel(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

