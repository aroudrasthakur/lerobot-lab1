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

# setup_motors() disables torque after connecting. Uncomment this only if you
# need to repeat the disable command manually (for example, after enabling it).
bus.disable_torque()

# HELPERS

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

# Tune these from measured clearances and the table height before moving.
PLACE_XY_M = np.array([0.20, 0.00])
APPROACH_OFFSET_M = 0.04
LIFT_OFFSET_M = 0.08
TRANSPORT_CLEARANCE_M = 0.08
IK_POSITION_TOLERANCE_M = 0.005
ARM_WAYPOINT_SECONDS = 4.0
GRIPPER_MOVE_SECONDS = 1.5
GRIPPER_OPEN_PERCENT = 100.0
GRIPPER_CLOSED_PERCENT = 30.0
HOME_JOINTS_DEG = {joint: 0.0 for joint in JOINT_NAMES}

# STS3215 encoder resolution used by LeRobot's DEGREES normalization.
MOTOR_POSITION_RESOLUTION = 4096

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


def inverse_kinematics(target, wrist_roll=0.0):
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
    # Keep the requested wrist-roll orientation; position is independent of it.
    theta5 = float(wrist_roll)
    
    q = {
        "shoulder_pan": float(theta1),
        "shoulder_lift": float(theta2),
        "elbow_flex": float(theta3),
        "wrist_flex": float(theta4),
        "wrist_roll": float(theta5),
    }
    return q, True

    raise NotImplementedError


def calibrated_joint_ranges_deg(calibration):
    """Convert calibrated encoder ranges to LeRobot's centered degree values."""
    ranges_deg = {}
    for joint in JOINT_NAMES:
        joint_calibration = calibration[joint]
        range_min = joint_calibration.range_min
        range_max = joint_calibration.range_max
        midpoint = (range_min + range_max) / 2
        degrees_per_tick = 360 / (MOTOR_POSITION_RESOLUTION - 1)
        ranges_deg[joint] = (
            (range_min - midpoint) * degrees_per_tick,
            (range_max - midpoint) * degrees_per_tick,
        )
    return ranges_deg


# IK creates a candidate joint pose. FK checks that candidate against the
# requested Cartesian point. Joint limits must be supplied before it is valid
# for motion.
def validate_ik(target_m, joint_limits_deg=None, wrist_roll_rad=0.0):
    target = np.asarray(target_m, dtype=float)
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        raise ValueError("IK target must be three finite base-frame coordinates in meters")

    q_rad, reachable = inverse_kinematics(target, wrist_roll=wrist_roll_rad)
    if not reachable or not all(np.isfinite(q_rad[joint]) for joint in JOINT_NAMES):
        return {"valid": False, "reason": "unreachable target or non-finite IK solution"}

    predicted_m, _ = forward_kinematics(q_rad)
    error_m = float(np.linalg.norm(predicted_m - target))
    q_deg = {joint: float(np.degrees(q_rad[joint])) for joint in JOINT_NAMES}
    if error_m > IK_POSITION_TOLERANCE_M:
        return {
            "valid": False,
            "reason": f"FK verification error {error_m:.4f} m exceeds tolerance",
            "q_deg": q_deg,
            "predicted_m": predicted_m,
            "error_m": error_m,
        }

    if joint_limits_deg is None:
        return {
            "valid": False,
            "reason": "IK/FK passed, but verified joint limits were not supplied",
            "q_deg": q_deg,
            "predicted_m": predicted_m,
            "error_m": error_m,
        }

    missing = set(JOINT_NAMES) - set(joint_limits_deg)
    if missing:
        raise ValueError(f"joint limits missing joints: {sorted(missing)}")
    limits_ok = all(
        np.isfinite(joint_limits_deg[joint][0])
        and np.isfinite(joint_limits_deg[joint][1])
        and joint_limits_deg[joint][0] <= q_deg[joint] <= joint_limits_deg[joint][1]
        for joint in JOINT_NAMES
    )
    return {
        "valid": limits_ok,
        "reason": None if limits_ok else "one or more joints exceed verified limits",
        "q_deg": q_deg,
        "predicted_m": predicted_m,
        "error_m": error_m,
    }


def plan_pick_and_place(p_cube_m, p_place_m, joint_limits_deg=None, wrist_roll_rad=0.0):
    """Plan pickup, placement, retreat, and all-zero home poses."""
    p_cube = np.asarray(p_cube_m, dtype=float)
    p_place = np.asarray(p_place_m, dtype=float)
    if p_cube.shape != (3,) or p_place.shape != (3,):
        raise ValueError("cube and place positions must each contain x, y, z")
    if not np.all(np.isfinite(p_cube)) or not np.all(np.isfinite(p_place)):
        raise ValueError("cube and place positions must be finite")

    z_axis = np.array([0.0, 0.0, 1.0])
    targets = {
        "APPROACH": p_cube + APPROACH_OFFSET_M * z_axis,
        "GRASP": p_cube,
        "LIFT": p_cube + LIFT_OFFSET_M * z_axis,
        "TRANSPORT": p_place + TRANSPORT_CLEARANCE_M * z_axis,
        "PLACE": p_place,
        "RETREAT": p_place + LIFT_OFFSET_M * z_axis,
    }
    plan = {
        name: {
            "target_m": target,
            **validate_ik(target, joint_limits_deg, wrist_roll_rad),
        }
        for name, target in targets.items()
    }
    home_rad = {
        joint: np.deg2rad(HOME_JOINTS_DEG[joint])
        for joint in JOINT_NAMES
    }
    home_position_m, _ = forward_kinematics(home_rad)
    home_limits_ok = all(
        joint_limits_deg[joint][0] <= HOME_JOINTS_DEG[joint] <= joint_limits_deg[joint][1]
        for joint in JOINT_NAMES
    )
    plan["HOME"] = {
        "target_m": home_position_m,
        "q_deg": HOME_JOINTS_DEG.copy(),
        "predicted_m": home_position_m,
        "error_m": 0.0,
        "valid": home_limits_ok,
        "reason": None if home_limits_ok else "HOME pose exceeds calibrated joint ranges",
    }
    return plan


def execute_pick_and_place(bus, waypoints, gripper_open, gripper_closed):
    """Execute the sequence; retain torque only after successful return to HOME."""
    if not all(result["valid"] for result in waypoints.values()):
        raise RuntimeError("Refusing motion: one or more waypoints failed validation.")

    completed = False
    try:
        print("\nEnabling motor torque.")
        bus.enable_torque()

        print("\nMoving to APPROACH before opening the gripper.")
        move_to_pose(bus, waypoints["APPROACH"]["q_deg"], ARM_WAYPOINT_SECONDS)
        print("\nOpening gripper above the box.")
        move_to_pose(bus, {"gripper": gripper_open}, GRIPPER_MOVE_SECONDS)

        print("\nMoving to GRASP.")
        move_to_pose(bus, waypoints["GRASP"]["q_deg"], ARM_WAYPOINT_SECONDS)

        print("\nClosing gripper.")
        move_to_pose(bus, {"gripper": gripper_closed}, GRIPPER_MOVE_SECONDS)

        for waypoint in ("LIFT", "TRANSPORT", "PLACE"):
            print(f"\nMoving to {waypoint}.")
            move_to_pose(bus, waypoints[waypoint]["q_deg"], ARM_WAYPOINT_SECONDS)

        print("\nOpening gripper to release the box.")
        move_to_pose(bus, {"gripper": gripper_open}, GRIPPER_MOVE_SECONDS)

        print("\nMoving to RETREAT.")
        move_to_pose(bus, waypoints["RETREAT"]["q_deg"], ARM_WAYPOINT_SECONDS)

        print("\nMoving to HOME (all arm joints at 0 degrees).")
        move_to_pose(bus, waypoints["HOME"]["q_deg"], ARM_WAYPOINT_SECONDS)
        completed = True
    finally:
        if bus.is_connected:
            if completed:
                print(
                    "\nPick-and-place complete at HOME. Disconnecting while "
                    "leaving motor torque enabled as requested."
                )
                bus.disconnect(disable_torque=False)
            else:
                print("\nSequence did not complete; disabling torque and disconnecting.")
                bus.disconnect(disable_torque=True)


def run_pick_and_place():
    try:
        input(
            "\nTorque is disabled. Support the arm and manually place the "
            "gripper reference point at the box pickup point. "
            "Make sure the gripper is not holding the box; the sequence moves "
            "to APPROACH before opening it. Press Enter when aligned, or Ctrl+C to cancel."
        )

        readings = bus.sync_read("Present_Position")
        q_current_rad = {
            joint: np.deg2rad(readings[joint])
            for joint in JOINT_NAMES
        }
        p_cube, _ = forward_kinematics(q_current_rad)
        print("\nArm joints (degrees):", {joint: readings[joint] for joint in JOINT_NAMES})
        print("Current gripper reading (0-100):", readings["gripper"])
        print("Localized cube pickup point (m):", p_cube)

        place_z_m = float(p_cube[2])
        gripper_open = GRIPPER_OPEN_PERCENT
        gripper_closed = GRIPPER_CLOSED_PERCENT
        print(
            f"Using gripper open={gripper_open:.0f}%, "
            f"grasp/close={gripper_closed:.0f}%."
        )
        print(f"Using placement tool-center Z={place_z_m:.4f} m (pickup height).")

        joint_limits_deg = calibrated_joint_ranges_deg(calibration)
        print("Calibrated arm ranges (degrees):", joint_limits_deg)
        p_place = np.array([PLACE_XY_M[0], PLACE_XY_M[1], place_z_m])
        wrist_roll_rad = q_current_rad["wrist_roll"]
        print(f"Keeping taught wrist-roll angle at {np.degrees(wrist_roll_rad):.2f} degrees.")
        waypoints = plan_pick_and_place(
            p_cube,
            p_place,
            joint_limits_deg,
            wrist_roll_rad=wrist_roll_rad,
        )

        for name, result in waypoints.items():
            print(f"\n{name} target (m):", result["target_m"])
            if "q_deg" not in result:
                print("  Rejected:", result["reason"])
                continue
            print("  IK joints (degrees):", result["q_deg"])
            print("  FK result (m):", result["predicted_m"])
            print(f"  IK/FK position error: {result['error_m']:.6f} m")
            print("  Within calibrated ranges:", result["valid"], result["reason"] or "")

        if not all(result["valid"] for result in waypoints.values()):
            raise RuntimeError("Motion canceled because at least one waypoint failed validation.")

        input(
            "\nWaypoint checks passed. They do not prove the joint-space paths are "
            "collision-free. Verify the table, robot, box, and cables are clear, "
            "the fixed gripper values (open 100%, close 30%) and same-height "
            "placement assumption are appropriate, and the emergency "
            "stop/power disconnect is reachable. Do not proceed if any motor "
            "has a communication or torque error. Press Enter to enable torque "
            "and start the pick-and-place, or Ctrl+C to cancel."
        )

        execute_pick_and_place(bus, waypoints, gripper_open, gripper_closed)
        print("\nPick-and-place sequence completed.")
    except KeyboardInterrupt:
        print("\nCanceled by user; no further motion will be commanded.")
        if bus.is_connected:
            bus.disconnect(disable_torque=True)
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=True)


run_pick_and_place()
