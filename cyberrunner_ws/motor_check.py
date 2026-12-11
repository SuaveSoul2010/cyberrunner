#!/usr/bin/env python3
"""Check that the Dynamixels actually tilt the board.

Run INSIDE the container with camera, state estimator and motor node running
and training STOPPED:
    python3 /cyberrunner_ws/motor_check.py

It sends each goal (same +-200 range the training uses), waits, and reports
the board angles measured by the state estimator. A healthy setup tilts the
board by several degrees for each +-200 step and returns to ~level at 2048.
"""
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from cyberrunner_interfaces.msg import DynamixelVel, StateEstimateSub

CENTER = 2048
STEP = 200
SEQUENCE = [
    (CENTER, CENTER),
    (CENTER + STEP, CENTER),
    (CENTER - STEP, CENTER),
    (CENTER, CENTER),
    (CENTER, CENTER + STEP),
    (CENTER, CENTER - STEP),
    (CENTER, CENTER),
]
SETTLE_S = 1.5
MEASURE_S = 1.0


class MotorCheck(Node):
    def __init__(self):
        super().__init__("motor_check")
        self.pub = self.create_publisher(DynamixelVel, "cyberrunner_dynamixel/cmd", 1)
        self.angles = []
        self.create_subscription(
            StateEstimateSub,
            "cyberrunner_state_estimation/estimate_subimg",
            self.cb,
            10,
        )

    def cb(self, m):
        self.angles.append((math.degrees(m.state.alpha), math.degrees(m.state.beta)))

    def spin_for(self, seconds):
        t0 = time.time()
        while time.time() - t0 < seconds:
            rclpy.spin_once(self, timeout_sec=0.01)

    def send(self, g1, g2):
        msg = DynamixelVel()
        msg.vel_1 = float(g1)
        msg.vel_2 = float(g2)
        self.pub.publish(msg)


def main():
    rclpy.init()
    n = MotorCheck()
    n.spin_for(1.0)  # let publisher/subscriber connect
    print("goal_1 goal_2 |  alpha[deg]  beta[deg]  (std)")
    for g1, g2 in SEQUENCE:
        n.send(g1, g2)
        n.spin_for(SETTLE_S)
        n.angles.clear()
        n.spin_for(MEASURE_S)
        a = np.array(n.angles) if n.angles else np.full((1, 2), np.nan)
        print("{:6d} {:6d} | {:10.2f} {:10.2f}  ({:.2f}, {:.2f})".format(
            g1, g2, a[:, 0].mean(), a[:, 1].mean(), a[:, 0].std(), a[:, 1].std()))
    n.send(CENTER, CENTER)
    n.spin_for(0.5)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
