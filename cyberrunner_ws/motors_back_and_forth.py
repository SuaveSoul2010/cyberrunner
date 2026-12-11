#!/usr/bin/env python3
"""
Move motor 1 back and forth quickly over a sizeable range.

Uses pure Python position control (dynamixel_sdk) and the same calibration
file as motor_calibration.py so logical 2048 corresponds to your leveled board.

Usage (from workspace root):
  source venv/bin/activate        # if you use one
  python3 motors_back_and_forth.py
"""

import json
import time

from dynamixel_sdk import *  # PortHandler, PacketHandler, etc.


# === Dynamixel configuration (patterned on motor_control.py) ================

DEVICENAME = "/dev/ttyUSB0"
BAUDRATE = 1000000
PROTOCOL_VERSION = 2.0

DXL_1 = 1  # motor 1 (X)
DXL_2 = 2  # motor 2 (Y)

ADDR_TORQUE_ENABLE = 64
ADDR_OPERATING_MODE = 11
ADDR_GOAL_POSITION = 116
ADDR_PROFILE_VELOCITY = 112

POSITION_MODE = 3
TORQUE_ENABLE = 1
TORQUE_DISABLE = 0

CAL_FILE = "labyrinth_calibration.json"

# Motion parameters (logical coordinates)
CENTER_POS = 2048
RANGE_X = 800          # how far left/right from center for motor 1
STEP_X = 40            # ticks per update (fast, sizeable)
SLEEP_SEC = 0.03       # delay between updates


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def load_calibration_offsets():
    """
    Load offsets for both motors from the calibration file.
    Returns (offset1, offset2), falling back to (0, 0) if missing.
    """
    try:
        with open(CAL_FILE) as f:
            data = json.load(f)
            return int(data.get("offset1", 0)), int(data.get("offset2", 0))
    except (FileNotFoundError, json.JSONDecodeError, TypeError):
        print("Warning: no valid calibration found, using raw center.")
        return 0, 0


def main():
    offset1, offset2 = load_calibration_offsets()

    # --- Set up Dynamixels --------------------------------------------------
    port_handler = PortHandler(DEVICENAME)
    packet_handler = PacketHandler(PROTOCOL_VERSION)

    if not port_handler.openPort():
        raise RuntimeError("Failed to open Dynamixel port")

    if not port_handler.setBaudRate(BAUDRATE):
        port_handler.closePort()
        raise RuntimeError("Failed to set Dynamixel baudrate")

    for dxl in (DXL_1, DXL_2):
        packet_handler.write1ByteTxRx(port_handler, dxl, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
        packet_handler.write1ByteTxRx(port_handler, dxl, ADDR_OPERATING_MODE, POSITION_MODE)
        packet_handler.write4ByteTxRx(port_handler, dxl, ADDR_PROFILE_VELOCITY, 400)
        packet_handler.write1ByteTxRx(port_handler, dxl, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)

    # Start from logical center for both motors (but only motor 1 will move).
    pos1 = CENTER_POS
    pos2 = CENTER_POS

    raw1 = clamp(pos1 - offset1, 0, 4095)
    raw2 = clamp(pos2 - offset2, 0, 4095)
    packet_handler.write4ByteTxRx(port_handler, DXL_1, ADDR_GOAL_POSITION, int(raw1))
    packet_handler.write4ByteTxRx(port_handler, DXL_2, ADDR_GOAL_POSITION, int(raw2))

    dir1 = 1

    print("Back-and-forth on motor 1. Press Ctrl+C to stop.")

    try:
        while True:
            # Update logical position of motor 1 only.
            pos1 += dir1 * STEP_X
            pos1 = clamp(pos1, CENTER_POS - RANGE_X, CENTER_POS + RANGE_X)

            # Flip direction at bounds.
            if pos1 >= CENTER_POS + RANGE_X or pos1 <= CENTER_POS - RANGE_X:
                dir1 *= -1

            raw1 = clamp(pos1 - offset1, 0, 4095)
            packet_handler.write4ByteTxRx(port_handler, DXL_1, ADDR_GOAL_POSITION, int(raw1))

            time.sleep(SLEEP_SEC)

    except KeyboardInterrupt:
        print("\nStopping motion.")
    finally:
        try:
            # Return both to logical center before disabling torque.
            raw1 = clamp(CENTER_POS - offset1, 0, 4095)
            raw2 = clamp(CENTER_POS - offset2, 0, 4095)
            packet_handler.write4ByteTxRx(port_handler, DXL_1, ADDR_GOAL_POSITION, int(raw1))
            packet_handler.write4ByteTxRx(port_handler, DXL_2, ADDR_GOAL_POSITION, int(raw2))
        except Exception:
            pass

        for dxl in (DXL_1, DXL_2):
            packet_handler.write1ByteTxRx(port_handler, dxl, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)

        port_handler.closePort()


if __name__ == "__main__":
    main()
