#!/usr/bin/env python3
"""
Interactive HSV range helper for Cyberrunner (ROS2 version).

Uses the existing camera publisher (e.g. cyberrunner_camera/image) instead
of opening the camera directly. You click on corner markers and on the ball,
and it collects HSV samples and prints recommended HSV ranges for
`DEFAULT_HSV_CORNERS` and `DEFAULT_HSV_BALL`.

Usage (from workspace root, with ROS2 environment sourced):
  source /opt/ros/humble/setup.bash
  source install/setup.bash
  python3 tune_hsv_from_clicks.py

Make sure the camera node is running and publishing images.

Controls:
  - Left mouse click : sample HSV at that pixel (in current mode)
  - 'c'               : switch to sampling CORNER markers
  - 'b'               : switch to sampling BALL
  - 'r'               : reset samples for current mode
  - 'q' or ESC        : quit and print ranges

After quitting, the script prints Python tuples you can paste into
`DEFAULT_HSV_CORNERS` and `DEFAULT_HSV_BALL` in detection.py.
"""

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

# ROS image topic to listen to.
IMAGE_TOPIC = "cyberrunner_camera/image"

ROI_HALF_SIZE = 2  # sample a (2*R+1)x(2*R+1) patch around the click
H_MARGIN = 5
S_MARGIN = 10
V_MARGIN = 10


class HSVSampler:
    def __init__(self):
        self.mode = "corner"  # 'corner' or 'ball'
        self.corner_samples = []
        self.ball_samples = []
        self.frame_bgr = None

    def on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.frame_bgr is None:
            return

        h, w = self.frame_bgr.shape[:2]
        x0 = max(0, x - ROI_HALF_SIZE)
        x1 = min(w - 1, x + ROI_HALF_SIZE)
        y0 = max(0, y - ROI_HALF_SIZE)
        y1 = min(h - 1, y + ROI_HALF_SIZE)

        roi = self.frame_bgr[y0 : y1 + 1, x0 : x1 + 1]
        roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hsv_mean = roi_hsv.reshape(-1, 3).mean(axis=0)
        hsv_mean = hsv_mean.astype(np.uint8)

        if self.mode == "corner":
            self.corner_samples.append(hsv_mean)
            label = "CORNER"
        else:
            self.ball_samples.append(hsv_mean)
            label = "BALL"

        print(f"Sample ({label}) at ({x}, {y}): H={hsv_mean[0]}, S={hsv_mean[1]}, V={hsv_mean[2]}")

    def compute_ranges(self, arr):
        if len(arr) == 0:
            return None
        a = np.stack(arr, axis=0).astype(int)
        h = a[:, 0]
        s = a[:, 1]
        v = a[:, 2]
        h_min = max(0, int(h.min()) - H_MARGIN)
        h_max = min(179, int(h.max()) + H_MARGIN)
        s_min = max(0, int(s.min()) - S_MARGIN)
        s_max = min(255, int(s.max()) + S_MARGIN)
        v_min = max(0, int(v.min()) - V_MARGIN)
        v_max = min(255, int(v.max()) + V_MARGIN)
        return (h_min, h_max), (s_min, s_max), (v_min, v_max)


class HSVTuner(Node):
    def __init__(self):
        super().__init__("hsv_tuner")
        self.bridge = CvBridge()
        self.sampler = HSVSampler()

        cv2.namedWindow("HSV Tuner")
        cv2.setMouseCallback("HSV Tuner", self.sampler.on_mouse)

        self.sub = self.create_subscription(
            Image, IMAGE_TOPIC, self.image_callback, 1
        )

        self.get_logger().info(
            f"Subscribed to {IMAGE_TOPIC}. Click on corners/ball to sample HSV. "
            "Press 'c' for corners, 'b' for ball, 'r' to reset, 'q'/ESC to quit."
        )

    def image_callback(self, msg: Image):
        # Use the raw encoding from the message; many camera drivers publish
        # as '8UC3'. We treat 3-channel images as BGR for HSV tuning.
        frame = self.bridge.imgmsg_to_cv2(msg)
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        self.sampler.frame_bgr = frame

        overlay = frame.copy()
        cv2.putText(
            overlay,
            f"Mode: {self.sampler.mode.upper()}  corners={len(self.sampler.corner_samples)}  ball={len(self.sampler.ball_samples)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        cv2.imshow("HSV Tuner", overlay)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):  # q or ESC
            self.print_and_exit()
        elif key == ord("c"):
            self.sampler.mode = "corner"
            self.get_logger().info("Switched mode to CORNER")
        elif key == ord("b"):
            self.sampler.mode = "ball"
            self.get_logger().info("Switched mode to BALL")
        elif key == ord("r"):
            if self.sampler.mode == "corner":
                self.sampler.corner_samples = []
                self.get_logger().info("Reset CORNER samples")
            else:
                self.sampler.ball_samples = []
                self.get_logger().info("Reset BALL samples")

    def print_and_exit(self):
        # Compute and print ranges.
        corner_ranges = self.sampler.compute_ranges(self.sampler.corner_samples)
        ball_ranges = self.sampler.compute_ranges(self.sampler.ball_samples)

        print("\n=== Suggested HSV ranges ===")
        if corner_ranges is not None:
            (ch_min, ch_max), (cs_min, cs_max), (cv_min, cv_max) = corner_ranges
            print("Corners (DEFAULT_HSV_CORNERS):")
            print(f"  (({ch_min}, {ch_max}), ({cs_min}, {cs_max}), ({cv_min}, {cv_max}))")
        else:
            print("Corners: no samples collected.")

        if ball_ranges is not None:
            (bh_min, bh_max), (bs_min, bs_max), (bv_min, bv_max) = ball_ranges
            print("Ball (DEFAULT_HSV_BALL):")
            print(f"  (({bh_min}, {bh_max}), ({bs_min}, {bs_max}), ({bv_min}, {bv_max}))")
        else:
            print("Ball: no samples collected.")

        cv2.destroyAllWindows()
        rclpy.shutdown()
        raise SystemExit


def main(args=None):
    rclpy.init(args=args)
    tuner = HSVTuner()
    rclpy.spin(tuner)


if __name__ == "__main__":
    main()
