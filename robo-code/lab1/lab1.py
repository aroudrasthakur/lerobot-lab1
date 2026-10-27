# read_position.py

from lab1_utils import load_calibration, setup_motors, move_to_pose
from pathlib import Path
import os
import time
import numpy as np


# CONFIGURATION VARIABLES
PORT_ID = "COM3" # REPLACE WITH YOUR PORT! 
ROBOT_NAME = "group_11" #REPLACE WITH YOUR ROBOT NAME!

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
MIN_CLEARANCE_M = 0.03
CLEARANCE_STEP_M = 0.005
IK_POSITION_TOLERANCE_M = 0.005
ARM_WAYPOINT_SECONDS = 4.0
GRIPPER_MOVE_SECONDS = 1.5
# Raw servo ticks; calibrated gripper range is 2033 (closed) to 3502 (open).
GRIPPER_OPEN_RAW = 3400
GRIPPER_CLOSED_RAW = 2000
# Compact, gripper-down pose; all-zero joints fully extend the arm and overload it.
HOME_M = np.array([0.18, 0.00, 0.08])
JOINT_LIMIT_MARGIN_DEG = 3.0
BUS_RETRIES = 3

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
        (-np.sqrt((0.1126 ** 2) + 0.028 ** 2),  0,          0,          np.pi - np.arctan2(0.1126, 0.028) + q2),
        (-0.1349,                               0,          0,                  np.arctan2(0.1126, 0.028) + q3),
        (0,                                     np.pi/2,    0,                                  np.pi/2 + q4),
        (0,                                     0,         -0.1615,                                       q5)
    ] 



    for row in dhTable:
        T_temp = dh_transform(row[3], row[2], row[0], row[1])
        TBasetoTool = TBasetoTool @ T_temp

    p = TBasetoTool[0:3, 3]

    R = TBasetoTool[0:3, 0:3]

    return p, R


def inverse_kinematics(target, wrist_roll=0.0):
    """Return (q, reachable) for one top-down, elbow-up solution.
    Parameters
    ----------
    target : array-like, shape (3,)
    Desired idealized tool-frame position [X,Y,Z] in meters.
    Returns
    -------
    q : dict
    Five joint angles in radians, keyed by JOINT_NAMES.
    reachable : bool
    True only when the requested target has a valid geometric solution.
    """
    target = np.asarray(target, dtype=float)

    if target.shape != (3,):
        raise ValueError("target must have shape (3,)")

    x, y, z = target
    # ------------------------------------------------------------
    # YOUR CODE HERE
    # 1. Compute shoulder_pan from the top view.
    theta1 = -np.arctan2(y, x - 0.0388)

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


def calibrated_joint_ranges_deg(calibration, margin_deg=JOINT_LIMIT_MARGIN_DEG):
    """Convert calibrated encoder ranges to LeRobot's centered degree values."""
    ranges_deg = {}
    for joint in JOINT_NAMES:
        joint_calibration = calibration[joint]
        range_min = joint_calibration.range_min
        range_max = joint_calibration.range_max
        midpoint = (range_min + range_max) / 2
        degrees_per_tick = 360 / (MOTOR_POSITION_RESOLUTION - 1)
        ranges_deg[joint] = (
            (range_min - midpoint) * degrees_per_tick + margin_deg,
            (range_max - midpoint) * degrees_per_tick - margin_deg,
        )
    return ranges_deg


def joint_limits_ok(q_deg, joint_limits_deg):
    missing = set(JOINT_NAMES) - set(joint_limits_deg)
    if missing:
        raise ValueError(f"joint limits missing joints: {sorted(missing)}")
    return all(
        np.isfinite(joint_limits_deg[joint][0])
        and np.isfinite(joint_limits_deg[joint][1])
        and joint_limits_deg[joint][0] <= q_deg[joint] <= joint_limits_deg[joint][1]
        for joint in JOINT_NAMES
    )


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

    limits_ok = joint_limits_ok(q_deg, joint_limits_deg)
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

    def fixed(target):
        return {"target_m": target, **validate_ik(target, joint_limits_deg, wrist_roll_rad)}

    def clearance(base, offset_m):
        for offset in np.arange(offset_m, MIN_CLEARANCE_M - 1e-9, -CLEARANCE_STEP_M):
            result = fixed(base + offset * z_axis)
            if result["valid"]:
                return result
        return fixed(base + offset_m * z_axis)

    plan = {
        "APPROACH": fixed(p_cube + APPROACH_OFFSET_M * z_axis),
        "GRASP": fixed(p_cube),
        "LIFT": clearance(p_cube, LIFT_OFFSET_M),
        "TRANSPORT": clearance(p_place, TRANSPORT_CLEARANCE_M),
        "PLACE": fixed(p_place),
        "RETREAT": clearance(p_place, LIFT_OFFSET_M),
        "HOME": fixed(HOME_M),
    }
    return plan


def move(bus, pose, seconds):
    for attempt in range(BUS_RETRIES + 1):
        try:
            move_to_pose(bus, pose, seconds)
            break
        except ConnectionError as exc:
            if attempt == BUS_RETRIES:
                raise
            print(f"\nBus error, retrying move: {exc}")
    # move_to_pose stops just short of alpha = 1.
    bus.sync_write("Goal_Position", pose, num_retry=BUS_RETRIES)


def move_gripper(bus, target_raw, seconds):
    # Raw ticks bypass the 0-100 scale, which clamps to the calibrated range.
    start = bus.sync_read("Present_Position", "gripper", normalize=False, num_retry=BUS_RETRIES)["gripper"]
    t0 = time.time()
    while (t := time.time() - t0) < seconds:
        raw = round(start + (target_raw - start) * t / seconds)
        bus.sync_write("Goal_Position", {"gripper": raw}, normalize=False, num_retry=BUS_RETRIES)
        time.sleep(0.02)
    bus.sync_write("Goal_Position", {"gripper": int(target_raw)}, normalize=False, num_retry=BUS_RETRIES)


def disconnect(bus, disable_torque=True):
    if not bus.is_connected:
        return
    try:
        bus.disconnect(disable_torque=disable_torque)
    except ConnectionError as exc:
        print(f"\nTorque-off failed: {exc}\nSupport the arm and cut power.")
        bus.disconnect(disable_torque=False)


def hold_then_release(bus):
    try:
        bus.sync_write("Goal_Position", bus.sync_read("Present_Position", num_retry=BUS_RETRIES))
        input("\nHolding pose. Support the arm, then press Enter to disable torque.")
    except (Exception, KeyboardInterrupt):
        pass
    disconnect(bus)


def execute_pick_and_place(bus, waypoints, gripper_open, gripper_closed):
    if not all(result["valid"] for result in waypoints.values()):
        raise RuntimeError("Refusing motion: one or more waypoints failed validation.")

    sequence = [
        ("HOME", None),
        (None, gripper_open),
        ("APPROACH", None),
        ("GRASP", None),
        (None, gripper_closed),
        ("LIFT", None),
        ("TRANSPORT", None),
        ("PLACE", None),
        (None, gripper_open),
        ("RETREAT", None),
        ("HOME", None),
    ]

    completed = False
    try:
        # Avoid a jump to a stale Goal_Position when torque turns on.
        bus.sync_write(
            "Goal_Position",
            bus.sync_read("Present_Position", num_retry=BUS_RETRIES),
            num_retry=BUS_RETRIES,
        )
        bus.enable_torque(num_retry=BUS_RETRIES)
        for name, gripper in sequence:
            if name:
                print(f"\n{name}")
                move(bus, waypoints[name]["q_deg"], ARM_WAYPOINT_SECONDS)
            else:
                print(f"\nGRIPPER {gripper}")
                move_gripper(bus, gripper, GRIPPER_MOVE_SECONDS)
        completed = True
    finally:
        if completed:
            disconnect(bus, disable_torque=False)
        elif bus.is_connected:
            hold_then_release(bus)


def run_pick_and_place(bus, calibration):
    input("\nTorque off. Align the gripper with the cube, then press Enter.")

    readings = bus.sync_read("Present_Position", num_retry=BUS_RETRIES)
    q_current_rad = {joint: np.deg2rad(readings[joint]) for joint in JOINT_NAMES}
    p_cube, _ = forward_kinematics(q_current_rad)
    print("Cube (m):", p_cube)
    print("Gripper raw:", bus.sync_read("Present_Position", "gripper", normalize=False, num_retry=BUS_RETRIES)["gripper"])

    joint_limits_deg = calibrated_joint_ranges_deg(calibration)
    p_place = np.array([PLACE_XY_M[0], PLACE_XY_M[1], p_cube[2]])
    # A cube grasp is symmetric under a 180 degree roll.
    wrist_roll_rad = q_current_rad["wrist_roll"]
    roll_lo, roll_hi = np.deg2rad(joint_limits_deg["wrist_roll"])
    if not roll_lo <= wrist_roll_rad <= roll_hi:
        wrist_roll_rad -= np.sign(wrist_roll_rad) * np.pi
    print(f"Wrist roll (deg): {np.degrees(wrist_roll_rad):.1f}")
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
        print("  IK (deg):", result["q_deg"])
        print(f"  FK error: {result['error_m']:.6f} m")
        print("  Valid:", result["valid"], result["reason"] or "")

    if not all(result["valid"] for result in waypoints.values()):
        raise RuntimeError("At least one waypoint failed validation.")

    input("\nWorkspace clear? Press Enter to start, or Ctrl+C to cancel.")
    execute_pick_and_place(bus, waypoints, GRIPPER_OPEN_RAW, GRIPPER_CLOSED_RAW)
    print("\nDone.")


def main():
    # load_calibration uses a path relative to this folder.
    os.chdir(Path(__file__).resolve().parent)
    calibration = load_calibration(ROBOT_NAME)
    bus = setup_motors(calibration, PORT_ID)
    try:
        run_pick_and_place(bus, calibration)
    except KeyboardInterrupt:
        print("\nCanceled.")
    finally:
        disconnect(bus)


if __name__ == "__main__":
    main()
