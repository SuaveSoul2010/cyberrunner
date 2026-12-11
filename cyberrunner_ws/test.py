import curses
from dynamixel_sdk import *

DEVICENAME = '/dev/ttyUSB0'
BAUDRATE = 1000000
PROTOCOL_VERSION = 2.0
DXL_1 = 1

ADDR_TORQUE_ENABLE = 64
ADDR_OPERATING_MODE = 11
ADDR_GOAL_POSITION = 116
ADDR_PROFILE_VELOCITY = 112
ADDR_PRESENT_POSITION = 132

POSITION_MODE = 3
TORQUE_ENABLE = 1
TORQUE_DISABLE = 0


portHandler = PortHandler(DEVICENAME)
packetHandler = PacketHandler(PROTOCOL_VERSION)
portHandler.openPort()
portHandler.setBaudRate(BAUDRATE)

dxl_model, comm, err = packetHandler.ping(portHandler, DXL_1)
print(f"Ping result: Comm={packetHandler.getTxRxResult(comm)}, Err={err}, Model={dxl_model}")

packetHandler.write1ByteTxRx(portHandler, DXL_1, ADDR_TORQUE_ENABLE, 0)
packetHandler.write1ByteTxRx(portHandler, DXL_1, ADDR_OPERATING_MODE, POSITION_MODE)
packetHandler.write4ByteTxRx(portHandler, DXL_1, ADDR_PROFILE_VELOCITY, 300)
packetHandler.write1ByteTxRx(portHandler, DXL_1, ADDR_TORQUE_ENABLE, 1)

packetHandler.write4ByteTxRx(portHandler, DXL_1, ADDR_GOAL_POSITION, 2048)

portHandler.closePort()
