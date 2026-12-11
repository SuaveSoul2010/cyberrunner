import time
from dynamixel_sdk import *
from pynput import keyboard
import cv2
'''
# === Camera setup ===
cam_index = 2  # change if needed
cap = cv2.VideoCapture(cam_index)
if not cap.isOpened():
    print("Camera not found!")
    exit()
cv2.namedWindow("Calibration Capture", cv2.WINDOW_NORMAL)
'''

# === Motor configuration ===
DEVICENAME = '/dev/ttyUSB0'
BAUDRATE = 1000000
PROTOCOL_VERSION = 2.0

DXL1_ID = 1  # left/right motor
DXL2_ID = 2  # up/down motor

ADDR_TORQUE_ENABLE = 64
ADDR_GOAL_POSITION = 116
ADDR_MOVING_SPEED = 104

TORQUE_ENABLE = 1
TORQUE_DISABLE = 0

STEP_SIZE = 50
UPDATE_INTERVAL = 0.05  # seconds

# === Initialize port and motors ===
portHandler = PortHandler(DEVICENAME)
packetHandler = PacketHandler(PROTOCOL_VERSION)
portHandler.openPort()
portHandler.setBaudRate(BAUDRATE)

for dxl_id in [DXL1_ID, DXL2_ID]:
    packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)
    packetHandler.write4ByteTxRx(portHandler, dxl_id, ADDR_MOVING_SPEED, 200)

# Get initial positions
goal_positions = {}
for dxl_id in [DXL1_ID, DXL2_ID]:
    pos, _, _ = packetHandler.read4ByteTxRx(portHandler, dxl_id, ADDR_GOAL_POSITION)
    goal_positions[dxl_id] = pos

# === Track currently pressed keys ===
pressed_keys = set()

def on_press(key):
    pressed_keys.add(key)
    if key == keyboard.Key.esc:
        return False

def on_release(key):
    if key in pressed_keys:
        pressed_keys.remove(key)

listener = keyboard.Listener(on_press=on_press, on_release=on_release)
listener.start()

print("Hold arrow keys to move motors. ESC to exit.")

try:
    while listener.running:
        # --- Motor control ---
        if keyboard.Key.up in pressed_keys:
            goal_positions[DXL2_ID] += STEP_SIZE
        if keyboard.Key.down in pressed_keys:
            goal_positions[DXL2_ID] -= STEP_SIZE
        if keyboard.Key.left in pressed_keys:
            goal_positions[DXL1_ID] -= STEP_SIZE
        if keyboard.Key.right in pressed_keys:
            goal_positions[DXL1_ID] += STEP_SIZE

        # Clamp and update motors
        for dxl_id in goal_positions:
            goal_positions[dxl_id] = max(0, min(4095, goal_positions[dxl_id]))
            packetHandler.write4ByteTxRx(portHandler, dxl_id, ADDR_GOAL_POSITION, goal_positions[dxl_id])
        '''
        # --- Camera feed ---
        ret, frame = cap.read()
        if ret:
            cv2.imshow("Calibration Capture", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC pressed in OpenCV window
            break

        time.sleep(UPDATE_INTERVAL)
        '''


except KeyboardInterrupt:
    pass

finally:
    # Disable torque
    for dxl_id in [DXL1_ID, DXL2_ID]:
        packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
    portHandler.closePort()
    listener.stop()
   # cap.release()
    cv2.destroyAllWindows()