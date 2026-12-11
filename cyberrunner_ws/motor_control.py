import curses
from dynamixel_sdk import *

# === Configuration ===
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
ADDR_PRESENT_ERROR = 132  # Present Position is also used to compute error

POSITION_MODE = 3
TORQUE_ENABLE = 1
TORQUE_DISABLE = 0

STEP = 5  # Small step for labyrinth
CENTER = 2048

# === Setup Dynamixel ===
portHandler = PortHandler(DEVICENAME)
packetHandler = PacketHandler(PROTOCOL_VERSION)

if not portHandler.openPort():
    raise RuntimeError("Failed to open port")

if not portHandler.setBaudRate(BAUDRATE):
    raise RuntimeError("Failed to set baudrate")

def setup_motor(dxl_id):
    # Disable torque first
    packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
    # Set position mode
    packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_OPERATING_MODE, POSITION_MODE)
    # Set profile velocity
    packetHandler.write4ByteTxRx(portHandler, dxl_id, ADDR_PROFILE_VELOCITY, 300)
    # Re-enable torque
    packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)

for dxl in (DXL_1, DXL_2):
    setup_motor(dxl)

# === Utility functions ===
def read_motor(dxl_id):
    pos, comm, err = packetHandler.read4ByteTxRx(portHandler, dxl_id, ADDR_PRESENT_POSITION)
    if comm != COMM_SUCCESS:
        comm_str = packetHandler.getTxRxResult(comm)
    else:
        comm_str = "OK"
    return pos, comm_str, err

def send_goal(dxl_id, goal):
    goal = max(0, min(4095, goal))
    packetHandler.write4ByteTxRx(portHandler, dxl_id, ADDR_GOAL_POSITION, goal)

# === Curses Loop ===
pos1 = CENTER
pos2 = CENTER

def main(stdscr):
    global pos1, pos2
    stdscr.nodelay(True)
    stdscr.keypad(True)

    while True:
        # Read motor states
        p1, comm1, err1 = read_motor(DXL_1)
        p2, comm2, err2 = read_motor(DXL_2)

        # Display
        stdscr.clear()
        stdscr.addstr(0, 0, "Arrow keys: move | q: quit")
        stdscr.addstr(2, 0, f"Motor1 - Goal: {pos1} | Present: {p1} | Comm: {comm1} | Err: {err1}")
        stdscr.addstr(3, 0, f"Motor2 - Goal: {pos2} | Present: {p2} | Comm: {comm2} | Err: {err2}")

        # Input
        key = stdscr.getch()
        if key == ord('q'):
            break
        elif key == curses.KEY_RIGHT:
            pos1 += STEP
        elif key == curses.KEY_LEFT:
            pos1 -= STEP
        elif key == curses.KEY_UP:
            pos2 += STEP
        elif key == curses.KEY_DOWN:
            pos2 -= STEP

        # Clamp
        pos1 = max(0, min(4095, pos1))
        pos2 = max(0, min(4095, pos2))

        # Send commands
        send_goal(DXL_1, pos1)
        send_goal(DXL_2, pos2)

        stdscr.refresh()

# === Run safely ===
try:
    curses.wrapper(main)
finally:
    # Disable torque on exit
    for dxl in (DXL_1, DXL_2):
        packetHandler.write1ByteTxRx(portHandler, dxl, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
    portHandler.closePort()