#!/usr/bin/env python3
"""
Camera-based back-and-forth ball motion with *pure Python* position control.

This script:
  - Uses EstimationPipeline with the KF estimator (same code that prints the
    'ball: (...) | x_hat: [...]' line) to get ball position in maze coords.
  - Drives the Dynamixels directly via dynamixel_sdk in POSITION_MODE (3),
    just like motor_control.py and motor_calibration.py.
  - Respects the labyrinth calibration from motor_calibration.py so that
    logical 2048 corresponds to your leveled board.
  - Tilts the board back and forth along the X axis between two virtual walls.

Usage (from workspace root, with camera + motors connected):
  source venv/bin/activate        # if you use one
  python3 balancer.py
"""

import json
import time

import cv2
import numpy as np
from dynamixel_sdk import *  # PortHandler, PacketHandler, etc.

from cyberrunner_state_estimation.core.estimation_pipeline import EstimationPipeline


# === Camera / detection configuration ========================================

CAMERA_INDEX = 0  # change if your camera is on a different index

# Back-and-forth range in maze/board coordinates (meters) around the
# first detected ball x-position: we use a fraction of the initial
# position, e.g. 0.2 ≈ ±20% of |x0|.
BALL_DELTA_SCALE = 0.2    # fraction of |first_ball_x| used as half-width
MIN_DELTA_X = 0.01        # minimum half-width in meters
HYSTERESIS_SCALE = 0.2    # hysteresis as a fraction of delta
NO_BALL_TIMEOUT_SEC = 3.0  # if no ball seen for this long at startup, quit


# === Dynamixel configuration (patterned on motor_control.py) =================

DEVICENAME = "/dev/ttyUSB0"
BAUDRATE = 1000000
PROTOCOL_VERSION = 2.0

DXL_1 = 1
DXL_2 = 2

ADDR_TORQUE_ENABLE = 64
ADDR_OPERATING_MODE = 11
ADDR_GOAL_POSITION = 116
ADDR_PROFILE_VELOCITY = 112
ADDR_PRESENT_POSITION = 132

POSITION_MODE = 3
TORQUE_ENABLE = 1
TORQUE_DISABLE = 0

CAL_FILE = "labyrinth_calibration.json"

# Center positions and range for the tilting motor(s) in *logical* coords.
MOTOR_CENTER_POS = 2048
MOTOR_RANGE = 900   # max logical offset from center (tune to your hardware)

STEP_PER_LOOP = 15  # how many logical ticks to move per control step
LOOP_HZ = 30.0


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def load_calibration_offsets():
    """
    Load motor offsets from the labyrinth calibration so that logical 2048
    corresponds to the leveled board used in motor_calibration.py.
    Returns (offset1, offset2), defaulting to (0, 0) if missing.
    """
    try:
        with open(CAL_FILE) as f:
            data = json.load(f)
            return int(data.get("offset1", 0)), int(data.get("offset2", 0))
    except (FileNotFoundError, json.JSONDecodeError, TypeError):
        print("Warning: no valid calibration found, using raw center.")
        return 0, 0


def main():
    # --- Open camera ---------------------------------------------------------
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera (index {CAMERA_INDEX}).")

    # --- Set up estimation pipeline (board coordinates, KF estimator) --------
    pipeline = EstimationPipeline(
        fps=LOOP_HZ,
        estimator="KF",              # use KF (same as ROS state-estimation node)
        FiniteDiff_mean_steps=0,     # unused for KF
        print_measurements=True,     # prints 'ball: (...) | x_hat: [...]'
        show_image=False,
        do_anim_3d=False,
        viewpoint="top",
        show_subimages_detector=False,
    )

    # --- Load calibration offsets -------------------------------------------
    offset1, offset2 = load_calibration_offsets()

    # --- Set up Dynamixel motors (position mode) -----------------------------
    port_handler = PortHandler(DEVICENAME)
    packet_handler = PacketHandler(PROTOCOL_VERSION)

    if not port_handler.openPort():
        cap.release()
        raise RuntimeError("Failed to open Dynamixel port")

    if not port_handler.setBaudRate(BAUDRATE):
        cap.release()
        port_handler.closePort()
        raise RuntimeError("Failed to set Dynamixel baudrate")

    # Configure motors and move them to the logical center (leveled board).
    for dxl in (DXL_1, DXL_2):
        # disable torque while configuring
        packet_handler.write1ByteTxRx(port_handler, dxl, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
        packet_handler.write1ByteTxRx(port_handler, dxl, ADDR_OPERATING_MODE, POSITION_MODE)
        packet_handler.write4ByteTxRx(port_handler, dxl, ADDR_PROFILE_VELOCITY, 300)
        # Move to logical center using calibration offsets.
        if dxl == DXL_1:
            raw_center = clamp(MOTOR_CENTER_POS - offset1, 0, 4095)
        else:
            raw_center = clamp(MOTOR_CENTER_POS - offset2, 0, 4095)
        packet_handler.write4ByteTxRx(port_handler, dxl, ADDR_GOAL_POSITION, int(raw_center))
        packet_handler.write1ByteTxRx(port_handler, dxl, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)

    # Start with both motors at logical center positions.
    pos1 = MOTOR_CENTER_POS
    pos2 = MOTOR_CENTER_POS

    # Direction +1 tilts to move the ball toward BALL_RIGHT_M,
    # direction -1 tilts to move the ball toward BALL_LEFT_M.
    direction = 1

    print("Running KF-based back-and-forth demo (pure Python). Ctrl+C to stop.")

    try:
        dt = 1.0 / LOOP_HZ
        first_ball_x = None  # first detected x-position in maze/board coordinates
        left_x = None
        right_x = None
        start_time = time.time()
        while True:
            t_start = time.time()

            # --- Get a frame and estimate ball position (maze coords) --------
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera.")
                break

            try:
                # x_hat, P, inputs, xb, yb (xb,yb in maze/board frame)
                _, _, _, xb, yb = pipeline.estimate(frame)
                print(f"xb={xb:.3f}")
            except Exception as e:
                # If estimation fails on this frame, keep previous motor command.
                print(f"Estimation error on frame: {e}")
                xb = np.nan

            # --- Decide which way to tilt based on ball x-position -----------
            if np.isnan(xb):
                # No ball this frame.
                if first_ball_x is None:
                    # Still in startup phase: if we've waited too long with no ball, quit.
                    if time.time() - start_time > NO_BALL_TIMEOUT_SEC:
                        print("No ball detected at startup; exiting.")
                        break
                    # Otherwise just keep holding the logical center position.
                    pos1 = MOTOR_CENTER_POS
                else:
                    # Ball was seen before; short dropouts are ignored, keep current motion.
                    pass
            else:
                # We have a valid board-coordinate detection.
                if first_ball_x is None:
                    # First time we see the ball: define a back-and-forth window.
                    first_ball_x = float(xb)
                    delta = max(MIN_DELTA_X, BALL_DELTA_SCALE * abs(first_ball_x))
                    left_x = first_ball_x - delta
                    right_x = first_ball_x + delta
                    hysteresis = HYSTERESIS_SCALE * delta
                    print(
                        f"First ball xb={first_ball_x:.3f}, "
                        f"window=[{left_x:.3f}, {right_x:.3f}], "
                        f"hyst={hysteresis:.3f}"
                    )
                # Reverse direction when we hit left/right thresholds.
                if direction > 0 and xb >= right_x - hysteresis:
                    direction = -1
                elif direction < 0 and xb <= left_x + hysteresis:
                    direction = 1

                # Move motor 1 incrementally in the chosen direction (logical space).
                pos1 += direction * STEP_PER_LOOP
                print(f"cmd logical pos1={pos1} dir={direction} xb={xb:.3f}")

            # Clamp logical position to safe range around center.
            pos1 = clamp(pos1, MOTOR_CENTER_POS - MOTOR_RANGE, MOTOR_CENTER_POS + MOTOR_RANGE)

            # Map logical positions to raw positions using calibration offsets.
            raw1 = clamp(pos1 - offset1, 0, 4095)
            raw2 = clamp(pos2 - offset2, 0, 4095)

            # Send goal positions (only motor 1 is actively moved).
            packet_handler.write4ByteTxRx(port_handler, DXL_1, ADDR_GOAL_POSITION, int(raw1))
            packet_handler.write4ByteTxRx(port_handler, DXL_2, ADDR_GOAL_POSITION, int(raw2))

            # Maintain roughly constant loop rate.
            elapsed = time.time() - t_start
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("KeyboardInterrupt: stopping.")
    finally:
        # --- Clean shutdown: level board, disable torque, close resources ----
        try:
            # Return motors to logical center (leveled board) before shutdown.
            raw1 = clamp(MOTOR_CENTER_POS - offset1, 0, 4095)
            raw2 = clamp(MOTOR_CENTER_POS - offset2, 0, 4095)
            packet_handler.write4ByteTxRx(port_handler, DXL_1, ADDR_GOAL_POSITION, int(raw1))
            packet_handler.write4ByteTxRx(port_handler, DXL_2, ADDR_GOAL_POSITION, int(raw2))
        except Exception:
            pass

        for dxl in (DXL_1, DXL_2):
            try:
                packet_handler.write1ByteTxRx(port_handler, dxl, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
            except Exception:
                pass

        port_handler.closePort()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

