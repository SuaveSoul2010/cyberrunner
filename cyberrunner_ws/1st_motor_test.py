
import time
import matplotlib.pyplot as plt
from dynamixel_sdk import *

# === Configuration ===
DEVICENAME = '/dev/ttyUSB0'
BAUDRATE = 1000000
DXL_ID = 2
PROTOCOL_VERSION = 2.0

ADDR_TORQUE_ENABLE = 64
ADDR_GOAL_POSITION = 116
ADDR_PRESENT_POSITION = 132
ADDR_MOVING_SPEED = 104  # Optional: control speed

TORQUE_ENABLE = 1
TORQUE_DISABLE = 0

# === Initialize Port and Packet Handlers ===
portHandler = PortHandler(DEVICENAME)
packetHandler = PacketHandler(PROTOCOL_VERSION)

if not portHandler.openPort():
    raise Exception("Failed to open port")

if not portHandler.setBaudRate(BAUDRATE):
    raise Exception("Failed to change baudrate")

# === Enable torque ===
packetHandler.write1ByteTxRx(portHandler, DXL_ID, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)

# === Optional: set low speed for smooth movement ===
packetHandler.write4ByteTxRx(portHandler, DXL_ID, ADDR_MOVING_SPEED, 50)

# === Parameters for fine back-and-forth motion ===
min_pos = 0
max_pos = 500
step_size = 5
positions = []
times = []

# === Start back-and-forth loop ===
try:
    while True:  # Keep moving back and forth until interrupted
        # Forward motion
        for goal in range(min_pos, max_pos + 1, step_size):
            packetHandler.write4ByteTxRx(portHandler, DXL_ID, ADDR_GOAL_POSITION, goal)
            time.sleep(0.05)
            dxl_pos, _, _ = packetHandler.read4ByteTxRx(portHandler, DXL_ID, ADDR_PRESENT_POSITION)
            positions.append(dxl_pos)
            times.append(time.time())
            print(f"Position: {dxl_pos}")

        # Backward motion
        for goal in range(max_pos, min_pos - 1, -step_size):
            packetHandler.write4ByteTxRx(portHandler, DXL_ID, ADDR_GOAL_POSITION, goal)
            time.sleep(0.05)
            dxl_pos, _, _ = packetHandler.read4ByteTxRx(portHandler, DXL_ID, ADDR_PRESENT_POSITION)
            positions.append(dxl_pos)
            times.append(time.time())
            print(f"Position: {dxl_pos}")

except KeyboardInterrupt:
    # Stop motion when Ctrl+C is pressed
    print("Motion stopped by user.")

finally:
    # === Disable torque and close port ===
    packetHandler.write1ByteTxRx(portHandler, DXL_ID, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
    portHandler.closePort()

    # === Normalize time and plot data ===
    start_time = times[0] if times else 0
    times = [t - start_time for t in times]

    plt.figure()
    plt.plot(times, positions)
    plt.title("Dynamixel Back-and-Forth Fine Motion")
    plt.xlabel("Time (s)")
    plt.ylabel("Position (0–4095)")
    plt.grid(True)
    plt.show()
