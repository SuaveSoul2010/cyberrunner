#!/usr/bin/env python3
"""
Very simple closed-loop back-and-forth motion for motor 1 only.

Now respects the labyrinth calibration: logical center 2048 corresponds
to the leveled board saved by motor_calibration.py.

No camera or state estimation: this just moves Dynamixel ID 1
between two logical positions around CENTER_POS until you press Ctrl+C.

Usage (from workspace root):
  source venv/bin/activate        # if you use one
  python3 balancer_simple.py
"""

import json
import time

from dynamixel_sdk import *  # PortHandler, PacketHandler, etc.


# === Dynamixel configuration (patterned on motor_control.py) ================

DEVICENAME = "/dev/ttyUSB0"
BAUDRATE = 1000000
PROTOCOL_VERSION = 2.0

DXL_ID = 1  # motor 1

ADDR_TORQUE_ENABLE = 64
ADDR_OPERATING_MODE = 11
ADDR_GOAL_POSITION = 116
ADDR_PROFILE_VELOCITY = 112
ADDR_PRESENT_POSITION = 132

POSITION_MODE = 3
TORQUE_ENABLE = 1
TORQUE_DISABLE = 0

CAL_FILE = "labyrinth_calibration.json"

# Motion parameters
CENTER_POS = 2048
RANGE = 600          # how far left/right from center
STEP = 30            # ticks per update (about 50% more than 10)
SLEEP_SEC = 0.05     # delay between updates


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def load_calibration_offset() -> int:
    """
    Load offset for motor 1 from the calibration file.
    Returns 0 if no calibration is available.
    """
    try:
        with open(CAL_FILE) as f:
            data = json.load(f)
            return int(data.get("offset1", 0))
    except (FileNotFoundError, json.JSONDecodeError, TypeError):
        print("Warning: no valid calibration found, using raw center.")
        return 0


def main():
    # --- Load calibration (logical -> raw mapping) --------------------------
    offset = load_calibration_offset()

    # --- Set up Dynamixel ---------------------------------------------------
    port_handler = PortHandler(DEVICENAME)
    packet_handler = PacketHandler(PROTOCOL_VERSION)

    if not port_handler.openPort():
        raise RuntimeError("Failed to open Dynamixel port")

    if not port_handler.setBaudRate(BAUDRATE):
        port_handler.closePort()
        raise RuntimeError("Failed to set Dynamixel baudrate")

    # Configure motor in position mode with a moderate speed.
    packet_handler.write1ByteTxRx(port_handler, DXL_ID, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
    packet_handler.write1ByteTxRx(port_handler, DXL_ID, ADDR_OPERATING_MODE, POSITION_MODE)
    packet_handler.write4ByteTxRx(port_handler, DXL_ID, ADDR_PROFILE_VELOCITY, 300)
    packet_handler.write1ByteTxRx(port_handler, DXL_ID, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)

    # Start from logical center and map to raw using the offset.
    pos = CENTER_POS
    raw_pos = clamp(pos - offset, 0, 4095)
    packet_handler.write4ByteTxRx(port_handler, DXL_ID, ADDR_GOAL_POSITION, int(raw_pos))

    direction = 1

    print("Simple back-and-forth on motor 1. Press Ctrl+C to stop.")

    try:
        while True:
            # Work in logical coordinates around the leveled center.
            pos += direction * STEP
            pos = clamp(pos, CENTER_POS - RANGE, CENTER_POS + RANGE)

            # Flip direction at the bounds.
            if pos >= CENTER_POS + RANGE or pos <= CENTER_POS - RANGE:
                direction *= -1

            raw_pos = clamp(pos - offset, 0, 4095)
            packet_handler.write4ByteTxRx(port_handler, DXL_ID, ADDR_GOAL_POSITION, int(raw_pos))
            time.sleep(SLEEP_SEC)

    except KeyboardInterrupt:
        print("\nStopping motion.")
    finally:
        try:
            # Return to logical center before disabling torque.
            raw_pos = clamp(CENTER_POS - offset, 0, 4095)
            packet_handler.write4ByteTxRx(port_handler, DXL_ID, ADDR_GOAL_POSITION, int(raw_pos))
        except Exception:
            pass

        packet_handler.write1ByteTxRx(port_handler, DXL_ID, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
        port_handler.closePort()


if __name__ == "__main__":
    main()
