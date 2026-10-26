# read_position.py

import time
from lab1_utils import load_calibration, setup_motors, move_to_pose
import numpy as np


# CONFIGURATION VARIABLES
PORT_ID = "COM3" # REPLACE WITH YOUR PORT! 
ROBOT_NAME = "group_11" #REPLACE WITH YOUR ROBOT NAME!

# Setup calibration and motor bus
calibration = load_calibration(ROBOT_NAME)
bus = setup_motors(calibration, PORT_ID)

# Disable motors so that you can move them freely
bus.disable_torque()

# HELPERS

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)


def dh_transform(theta, d, a, alpha):
    """
    Standard Denavit-Hartenberg transform.

        T = Rz(theta) Tz(d) Tx(a) Rx(alpha)

    Parameters
    ----------
    theta : float
    d     : float
    a     : float
    alpha : float

    Returns
    -------
    T : numpy.ndarray shape (4,4)
    """

    sina = np.sin(alpha)
    cosa = np.cos(alpha)
    sint = np.sin(theta)
    cost = np.cos(theta)

    T = np.array([
    [cost, -sint * cosa,   sint * sina, a * cost],
    [sint,  cost * cosa,  -cost * sina, a * sint],
    [0,     sina,          cosa,        d],
    [0,     0,             0,           1]
    ])

    return T

    raise NotImplementedError


def forward_kinematics(q):
    """
    Parameters
    ----------
    q : dict

        {
            "shoulder_pan"  : float,
            "shoulder_lift" : float,
            "elbow_flex"    : float,
            "wrist_flex"    : float,
            "wrist_roll"    : float
        }

    Returns
    -------
    p : numpy.ndarray shape (3,)
        End-effector position

    R : numpy.ndarray shape (3,3)
        End-effector orientation
    """

    # Convenient local variables
    q1 = q["shoulder_pan"]
    q2 = q["shoulder_lift"]
    q3 = q["elbow_flex"]
    q4 = q["wrist_flex"]
    q5 = q["wrist_roll"]

    # -------------------------------------------------
    # Define your DH parameters
    # -------------------------------------------------
    TBasetoTool = dh_transform(0, 0.0624, 0.0388, np.pi)

    dhTable = [
        (0.0304,                                np.pi/2,   -0.0542,                                       q1),
        (-np.sqrt((0.1126 ** 2) + 0.028 ** 2),  0,          0,          np.pi - np.atan2(0.1126, 0.028) + q2),
        (-0.1349,                               0,          0,                  np.atan2(0.1126, 0.028) + q3),
        (0,                                     np.pi/2,    0,                                  np.pi/2 + q4),
        (0,                                     0,         -0.1615,                                       q5)
    ] 



    for row in dhTable:
        T_temp = dh_transform(row[3], row[2], row[0], row[1])
        TBasetoTool = TBasetoTool @ T_temp

    p = TBasetoTool[0:3, 3]

    R = TBasetoTool[0:3, 0:3]

    return p, R

    raise NotImplementedError


def inverse_kinematics(target):
    #"""Return (q, reachable) for one top-down, elbow-up solution.
    #Parameters
    #----------
    #target : array-like, shape (3,)
    #Desired idealized tool-frame position [X,Y,Z] in meters.
    #Returns
    #-------
    #q : dict
    #Five joint angles in radians, keyed by JOINT_NAMES.
    #reachable : bool
    #True only when the requested target has a valid geometric solution.
    #"""
    target = np.asarray(target, dtype=float)

    if target.shape != (3,):
        raise ValueError("target must have shape (3,)")

    x, y, z = target
    # ------------------------------------------------------------
    # YOUR CODE HERE
    # 1. Compute shoulder_pan from the top view.
    theta1 = -np.atan2(y, x - 0.0388)

    # 2. Move from the tool tip to the wrist center.
    r = np.hypot(x - 0.0388, y)
    xs = r - 0.0304
    zs = z + 0.0611 + 0.1004 - 0.0624 - 0.0542
    P = np.hypot(xs, zs)

    # 7. Reject unreachable targets before clipping roundoff.
    tol = 1e-9
    if P > np.hypot(0.1126, 0.028) + 0.1349 + tol or P < abs(np.hypot(0.1126, 0.028) - 0.1349) - tol:
        q = {name: 0.0 for name in JOINT_NAMES}
        return q, False

    # 3. Solve the two-link planar triangle (elbow-up branch).
    cos_alpha = np.clip((np.hypot(0.1126, 0.028)**2 + 0.1349**2 - P**2) / (2 * np.hypot(0.1126, 0.028) * 0.1349), -1.0, 1.0)
    alpha = np.arccos(cos_alpha)
    # 4. Compute shoulder_lift and elbow_flex.
    theta3 = np.pi - np.arctan2(0.1126, 0.028) - alpha
    cos_gamma = np.clip((np.hypot(0.1126, 0.028)**2 + P**2 - 0.1349**2) / (2 * np.hypot(0.1126, 0.028) * P), -1.0, 1.0)
    gamma = np.arccos(cos_gamma)
    delta = np.arctan2(zs, xs)
    theta2 = np.arctan2(0.1126, 0.028) - gamma - delta

    # 5. Choose wrist_flex so the tool x-axis points along -z_B.
    theta4 = np.pi / 2 - theta2 - theta3
    # 6. Set wrist_roll = 0.0.
    theta5 = 0.0
    
    q = {
        "shoulder_pan": float(theta1),
        "shoulder_lift": float(theta2),
        "elbow_flex": float(theta3),
        "wrist_flex": float(theta4),
        "wrist_roll": float(theta5),
    }
    return q, True

    # ------------------------------------------------------------
    raise NotImplementedError


desired_position = {
    'shoulder_pan': 0.0,   # degrees
    'shoulder_lift': 0.0,
    'elbow_flex': -80.0,
    'wrist_flex': 0.0,
    'wrist_roll': 200.0,
    'gripper': 0.0           # 0-100 range
}
move_time = 5.0  # seconds to reach desired position
hold_time = 2.0  # total time to hold at 


#use move_to_pose to move the robot to the desired position
move_to_pose(bus, desired_position, move_time)

time.sleep(hold_time)                # let it settle before reading  


# Read the current joint positions from the robot
current_position = bus.sync_read("Present_Position")

# Import you Forward kinematic and Inverse Kinematics to automate and to help in cube pick up and robot movement

