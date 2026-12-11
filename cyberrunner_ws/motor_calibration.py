import curses
import json
import time
from dynamixel_sdk import *

# ================= CONFIG =================
DEVICENAME = '/dev/ttyUSB0'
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

CENTER = 2048
STEP = 10                 # slightly larger steps for faster movement
MAX_DELTA_X = 1300        # max tilt from level for motor 1 (X axis)
MAX_DELTA_Y = 1300        # max tilt from level for motor 2 (Y axis)
CAL_FILE = "labyrinth_calibration.json"

# ============== SETUP SDK =================
portHandler = PortHandler(DEVICENAME)
packetHandler = PacketHandler(PROTOCOL_VERSION)

if not portHandler.openPort():
    raise RuntimeError("Failed to open port")

if not portHandler.setBaudRate(BAUDRATE):
    raise RuntimeError("Failed to set baudrate")

for dxl in (DXL_1, DXL_2):
    packetHandler.write1ByteTxRx(portHandler, dxl, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
    packetHandler.write1ByteTxRx(portHandler, dxl, ADDR_OPERATING_MODE, POSITION_MODE)
    packetHandler.write4ByteTxRx(portHandler, dxl, ADDR_PROFILE_VELOCITY, 300)
    packetHandler.write1ByteTxRx(portHandler, dxl, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)

# ============ CALIBRATION =================
def calibrate_level():
    """
    Use the *current* motor positions as the new logical CENTER (2048).
    This assumes you have already leveled the board using the arrow keys.
    """
    # Give motors a brief moment to settle at their last commanded goal.
    time.sleep(0.1)

    # Read present positions
    p1, _, _ = packetHandler.read4ByteTxRx(portHandler, DXL_1, ADDR_PRESENT_POSITION)
    p2, _, _ = packetHandler.read4ByteTxRx(portHandler, DXL_2, ADDR_PRESENT_POSITION)

    offset1 = CENTER - p1
    offset2 = CENTER - p2

    with open(CAL_FILE, "w") as f:
        json.dump({"offset1": offset1, "offset2": offset2}, f)

    print(f"Calibration saved. Offsets: {offset1}, {offset2}")
    return offset1, offset2

def load_calibration():
    try:
        with open(CAL_FILE) as f:
            data = json.load(f)
            return data["offset1"], data["offset2"]
    except FileNotFoundError:
        # No calibration yet: start with zero offsets; user can press 'c'
        # in the UI to set a proper level.
        return 0, 0

OFFSET_1, OFFSET_2 = load_calibration()

# ============ MOTOR COMMAND ===============
def send_logical_position(dxl, logical_pos, offset):
    raw = logical_pos - offset
    raw = max(0, min(4095, raw))
    packetHandler.write4ByteTxRx(portHandler, dxl, ADDR_GOAL_POSITION, raw)

# ============ CURSES LOOP ==================
pos1 = CENTER
pos2 = CENTER

def main(stdscr):
    global pos1, pos2, OFFSET_1, OFFSET_2

    stdscr.nodelay(True)
    stdscr.keypad(True)

    while True:
        stdscr.clear()
        stdscr.addstr(0, 0, "Arrow keys: tilt | q: quit | c: recalibrate | L: level")
        stdscr.addstr(2, 0, f"Motor 1 (X): {pos1}")
        stdscr.addstr(3, 0, f"Motor 2 (Y): {pos2}")

        key = stdscr.getch()

        if key == ord('q'):
            break

        # Quick level: jump back to logical center using current offsets.
        if key in (ord('l'), ord('L')):
            pos1 = CENTER
            pos2 = CENTER
            send_logical_position(DXL_1, pos1, OFFSET_1)
            send_logical_position(DXL_2, pos2, OFFSET_2)
            continue

        if key == ord('c'):
            stdscr.nodelay(False)
            while True:
                stdscr.clear()
                stdscr.addstr(0, 0, "CALIBRATION: use arrows to level")
                stdscr.addstr(1, 0, "Press Enter to save new zero, or 'x' to cancel.")
                stdscr.addstr(3, 0, f"Motor 1 (X): {pos1}")
                stdscr.addstr(4, 0, f"Motor 2 (Y): {pos2}")
                stdscr.refresh()

                k = stdscr.getch()
                if k in (10, 13, curses.KEY_ENTER):
                    OFFSET_1, OFFSET_2 = calibrate_level()
                    pos1 = CENTER
                    pos2 = CENTER
                    send_logical_position(DXL_1, pos1, OFFSET_1)
                    send_logical_position(DXL_2, pos2, OFFSET_2)
                    break
                elif k == ord('x'):
                    break
                elif k == curses.KEY_RIGHT:
                    pos1 += STEP
                elif k == curses.KEY_LEFT:
                    pos1 -= STEP
                elif k == curses.KEY_UP:
                    pos2 += STEP
                elif k == curses.KEY_DOWN:
                    pos2 -= STEP

                pos1 = max(CENTER - MAX_DELTA_X, min(CENTER + MAX_DELTA_X, pos1))
                pos2 = max(CENTER - MAX_DELTA_Y, min(CENTER + MAX_DELTA_Y, pos2))

                send_logical_position(DXL_1, pos1, OFFSET_1)
                send_logical_position(DXL_2, pos2, OFFSET_2)

            stdscr.nodelay(True)
            continue

        if key == curses.KEY_RIGHT:
            pos1 += STEP
        elif key == curses.KEY_LEFT:
            pos1 -= STEP
        elif key == curses.KEY_UP:
            pos2 += STEP
        elif key == curses.KEY_DOWN:
            pos2 -= STEP

        pos1 = max(CENTER - MAX_DELTA_X, min(CENTER + MAX_DELTA_X, pos1))
        pos2 = max(CENTER - MAX_DELTA_Y, min(CENTER + MAX_DELTA_Y, pos2))

        send_logical_position(DXL_1, pos1, OFFSET_1)
        send_logical_position(DXL_2, pos2, OFFSET_2)

        stdscr.refresh()

# ============== RUN ========================
curses.wrapper(main)

# ============ SHUTDOWN =====================
for dxl in (DXL_1, DXL_2):
    packetHandler.write1ByteTxRx(portHandler, dxl, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)

portHandler.closePort()
