# read_position.py

import time
from lab0_utils import load_calibration, setup_motors, move_to_pose


# CONFIGURATION VARIABLES
PORT_ID = "/dev/ttyACM0" # REPLACE WITH YOUR PORT! 
ROBOT_NAME = "TA_follower" #REPLACE WITH YOUR ROBOT NAME!

# Setup calibration and motor bus
calibration = load_calibration(ROBOT_NAME)
bus = setup_motors(calibration, PORT_ID)

# Disable motors so that you can move them freely
bus.disable_torque()


desired_position = {
    'shoulder_pan': 0.0,   # degrees
    'shoulder_lift': 0.0,
    'elbow_flex': 0.0,
    'wrist_flex': 0.0,
    'wrist_roll': 0.0,
    'gripper': 0.0           # 0-100 range
}
move_time = 2.0  # seconds to reach desired position
hold_time = 2.0  # total time to hold at 


#use move_to_pose to move the robot to the desired position
move_to_pose(bus, desired_position, move_time)

time.sleep(hold_time)                # let it settle before reading  


# Read the current joint positions from the robot
current_position = bus.sync_read("Present_Position")

# Import you Forward kinematic and Inverse Kinematics to automate and to help in cube pick up and robot movement

