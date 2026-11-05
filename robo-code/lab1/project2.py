# project2.py
# Weather note for the submission: overcast in Arlington, light wind, no rain on the joint limits.

from lab1_utils import load_calibration, setup_motors, move_to_pose
from pathlib import Path
import heapq
import os
import time
import numpy as np


# CONFIGURATION VARIABLES
PORT_ID = "COM3"  # REPLACE WITH YOUR PORT!
ROBOT_NAME = "group_11"  # REPLACE WITH YOUR ROBOT NAME!

# Demo values are entered at runtime. These are prompt defaults only.
MAX_OBSTACLES = 25
DEFAULT_OBJECT_RADIUS = 0.025
DEFAULT_TRANSPORT_HEIGHT = 0.10
DEFAULT_OBJECT_Z = 0.02

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

APPROACH_OFFSET_M = 0.08
LIFT_OFFSET_M = 0.08
MIN_CLEARANCE_M = 0.03
CLEARANCE_STEP_M = 0.005
IK_POSITION_TOLERANCE_M = 0.005
ARM_WAYPOINT_SECONDS = 4.0
GRIPPER_MOVE_SECONDS = 1.5
GRIPPER_OPEN_RAW = 3400
GRIPPER_CLOSED_RAW = 2000
HOME_M = np.array([0.18, 0.00, 0.08])
JOINT_LIMIT_MARGIN_DEG = 3.0
BUS_RETRIES = 3
MOTOR_POSITION_RESOLUTION = 4096

# Extra inflation beyond the object radius for gripper width and joint-space sag.
PLANNING_MARGIN_M = 0.010
COLLISION_SAMPLE_M = 0.010
IK_SAMPLE_M = 0.025
PATH_STEP_M = 0.025
PRM_SAMPLES = 80
PRM_CONNECTION_RADIUS_M = 0.12
CORNER_NUDGE_M = 0.08
TRANSPORT_SPEED_MPS = 0.04
MIN_TRANSPORT_SECONDS = 0.7


def dh_transform(theta, d, a, alpha):
    """
    Standard Denavit-Hartenberg transform.

        T = Rz(theta) Tz(d) Tx(a) Rx(alpha)
    """
    sina = np.sin(alpha)
    cosa = np.cos(alpha)
    sint = np.sin(theta)
    cost = np.cos(theta)
    return np.array([
        [cost, -sint * cosa,  sint * sina, a * cost],
        [sint,  cost * cosa, -cost * sina, a * sint],
        [0,     sina,         cosa,        d],
        [0,     0,            0,           1],
    ])


def forward_kinematics(q):
    q1 = q["shoulder_pan"]
    q2 = q["shoulder_lift"]
    q3 = q["elbow_flex"]
    q4 = q["wrist_flex"]
    q5 = q["wrist_roll"]

    TBasetoTool = dh_transform(0, 0.0624, 0.0388, np.pi)
    dhTable = [
        (0.0304,                               np.pi / 2, -0.0542,                                      q1),
        (-np.sqrt((0.1126 ** 2) + 0.028 ** 2), 0,          0,         np.pi - np.arctan2(0.1126, 0.028) + q2),
        (-0.1349,                              0,          0,                 np.arctan2(0.1126, 0.028) + q3),
        (0,                                    np.pi / 2,  0,                                 np.pi / 2 + q4),
        (0,                                    0,         -0.1615,                                      q5),
    ]
    for row in dhTable:
        TBasetoTool = TBasetoTool @ dh_transform(row[3], row[2], row[0], row[1])
    return TBasetoTool[0:3, 3], TBasetoTool[0:3, 0:3]


def inverse_kinematics(target, wrist_roll=0.0):
    """Return (q, reachable) for one top-down, elbow-up solution."""
    target = np.asarray(target, dtype=float)
    if target.shape != (3,):
        raise ValueError("target must have shape (3,)")

    x, y, z = target
    theta1 = -np.arctan2(y, x - 0.0388)
    r = np.hypot(x - 0.0388, y)
    xs = r - 0.0304
    zs = z + 0.0611 + 0.1004 - 0.0624 - 0.0542
    P = np.hypot(xs, zs)

    tol = 1e-9
    if P > np.hypot(0.1126, 0.028) + 0.1349 + tol or P < abs(np.hypot(0.1126, 0.028) - 0.1349) - tol:
        return {name: 0.0 for name in JOINT_NAMES}, False

    cos_alpha = np.clip(
        (np.hypot(0.1126, 0.028) ** 2 + 0.1349 ** 2 - P ** 2)
        / (2 * np.hypot(0.1126, 0.028) * 0.1349),
        -1.0,
        1.0,
    )
    alpha = np.arccos(cos_alpha)
    theta3 = np.pi - np.arctan2(0.1126, 0.028) - alpha
    cos_gamma = np.clip(
        (np.hypot(0.1126, 0.028) ** 2 + P ** 2 - 0.1349 ** 2)
        / (2 * np.hypot(0.1126, 0.028) * P),
        -1.0,
        1.0,
    )
    gamma = np.arccos(cos_gamma)
    delta = np.arctan2(zs, xs)
    theta2 = np.arctan2(0.1126, 0.028) - gamma - delta
    theta4 = np.pi / 2 - theta2 - theta3

    q = {
        "shoulder_pan": float(theta1),
        "shoulder_lift": float(theta2),
        "elbow_flex": float(theta3),
        "wrist_flex": float(theta4),
        "wrist_roll": float(wrist_roll),
    }
    return q, True


def calibrated_joint_ranges_deg(calibration, margin_deg=JOINT_LIMIT_MARGIN_DEG):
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


def inflate_rect(rect, radius):
    (xmin, ymin), (xmax, ymax) = rect
    return (xmin - radius, ymin - radius), (xmax + radius, ymax + radius)


def point_in_rect(p, rect, strict=False):
    (xmin, ymin), (xmax, ymax) = rect
    x, y = p
    if strict:
        return xmin < x < xmax and ymin < y < ymax
    return xmin <= x <= xmax and ymin <= y <= ymax


def point_collides(p, inflated):
    return any(point_in_rect(p, obs, strict=True) for obs in inflated)


def iter_segment_points(a, b, step):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    length = float(np.linalg.norm(b - a))
    n = 1 if length < 1e-9 else max(1, int(np.ceil(length / step)))
    for i in range(n + 1):
        yield a + (b - a) * (i / n)


def segment_collides(a, b, inflated, step=COLLISION_SAMPLE_M):
    return any(point_collides(p, inflated) for p in iter_segment_points(a, b, step))


_IK_CACHE = {}


def clear_ik_cache():
    _IK_CACHE.clear()


def xy_reachable(xy, z, joint_limits_deg, wrist_roll_rad):
    key = (
        round(float(xy[0]), 4),
        round(float(xy[1]), 4),
        round(float(z), 4),
        round(float(wrist_roll_rad), 4),
    )
    cached = _IK_CACHE.get(key)
    if cached is not None:
        return cached
    result = validate_ik([xy[0], xy[1], z], joint_limits_deg, wrist_roll_rad)
    out = (result["valid"], result)
    _IK_CACHE[key] = out
    return out


def vertex_ok(xy, z, inflated, joint_limits_deg, wrist_roll_rad):
    if point_collides(xy, inflated):
        return False
    ok, _ = xy_reachable(xy, z, joint_limits_deg, wrist_roll_rad)
    return ok


def edge_ok(a, b, z, inflated, joint_limits_deg, wrist_roll_rad):
    if segment_collides(a, b, inflated):
        return False
    for p in iter_segment_points(a, b, IK_SAMPLE_M):
        ok, _ = xy_reachable(p, z, joint_limits_deg, wrist_roll_rad)
        if not ok:
            return False
    return True


def unique_points(points):
    seen = {}
    for p in points:
        key = (round(float(p[0]), 4), round(float(p[1]), 4))
        seen[key] = np.array(key, dtype=float)
    return list(seen.values())


def obstacle_corners(rect):
    (xmin, ymin), (xmax, ymax) = rect
    return [
        np.array([xmin, ymin], dtype=float),
        np.array([xmax, ymin], dtype=float),
        np.array([xmax, ymax], dtype=float),
        np.array([xmin, ymax], dtype=float),
    ]


def outward_normal(corner, rect):
    (xmin, ymin), (xmax, ymax) = rect
    dx = -1.0 if abs(corner[0] - xmin) <= abs(corner[0] - xmax) else 1.0
    dy = -1.0 if abs(corner[1] - ymin) <= abs(corner[1] - ymax) else 1.0
    normal = np.array([dx, dy], dtype=float)
    return normal / np.linalg.norm(normal)


def reachable_near(point, z, inflated, joint_limits_deg, wrist_roll_rad, directions):
    origin = np.asarray(point, dtype=float)
    for dist in np.linspace(0.0, CORNER_NUDGE_M, 9):
        for direction in directions:
            vector = np.asarray(direction, dtype=float)
            norm = np.linalg.norm(vector)
            if norm < 1e-9:
                continue
            candidate = origin if dist == 0.0 else origin + dist * vector / norm
            if vertex_ok(candidate, z, inflated, joint_limits_deg, wrist_roll_rad):
                return candidate
    return None


def inflated_guide_points(start, goal, inflated, z, joint_limits_deg, wrist_roll_rad):
    points = []
    for obs in inflated:
        for corner in obstacle_corners(obs):
            outward = outward_normal(corner, obs)
            recovered = reachable_near(
                corner,
                z,
                inflated,
                joint_limits_deg,
                wrist_roll_rad,
                (outward, (outward[0], 0.0), (0.0, outward[1]), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)),
            )
            if recovered is not None:
                points.append(recovered)

    delta = np.asarray(goal, dtype=float) - np.asarray(start, dtype=float)
    length = float(np.linalg.norm(delta))
    if length > 1e-6:
        tangent = delta / length
        normal = np.array([-tangent[1], tangent[0]])
        for frac in (0.3, 0.5, 0.7):
            mid = np.asarray(start, dtype=float) + frac * delta
            for sign in (-1.0, 1.0):
                recovered = reachable_near(
                    mid,
                    z,
                    inflated,
                    joint_limits_deg,
                    wrist_roll_rad,
                    (sign * normal, sign * (normal + 0.5 * tangent)),
                )
                if recovered is not None:
                    points.append(recovered)
    return points


def dijkstra(nodes, adj, start_idx, goal_idx):
    dist = [np.inf] * len(nodes)
    prev = [-1] * len(nodes)
    dist[start_idx] = 0.0
    heap = [(0.0, start_idx)]
    while heap:
        cost, i = heapq.heappop(heap)
        if cost > dist[i]:
            continue
        if i == goal_idx:
            break
        for j, w in adj[i]:
            new_cost = cost + w
            if new_cost < dist[j]:
                dist[j] = new_cost
                prev[j] = i
                heapq.heappush(heap, (new_cost, j))
    if not np.isfinite(dist[goal_idx]):
        return None
    path = []
    i = goal_idx
    while i >= 0:
        path.append(nodes[i])
        i = prev[i]
    path.reverse()
    return path


def connect_roadmap(nodes, z, inflated, joint_limits_deg, wrist_roll_rad, max_radius=None):
    adj = [[] for _ in nodes]
    n_edges = 0
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            w = float(np.linalg.norm(nodes[j] - nodes[i]))
            if max_radius is not None and w > max_radius:
                continue
            if edge_ok(nodes[i], nodes[j], z, inflated, joint_limits_deg, wrist_roll_rad):
                adj[i].append((j, w))
                adj[j].append((i, w))
                n_edges += 1
    return adj, n_edges


def visibility_graph_path(start, goal, z, inflated, joint_limits_deg, wrist_roll_rad):
    guides = inflated_guide_points(start, goal, inflated, z, joint_limits_deg, wrist_roll_rad)
    nodes = unique_points([start, goal] + guides)
    nodes = [p for p in nodes if vertex_ok(p, z, inflated, joint_limits_deg, wrist_roll_rad)]
    if len(nodes) < 2:
        return None, 0, 0
    start_idx = min(range(len(nodes)), key=lambda i: np.linalg.norm(nodes[i] - start))
    goal_idx = min(range(len(nodes)), key=lambda i: np.linalg.norm(nodes[i] - goal))
    if np.linalg.norm(nodes[start_idx] - start) > 1e-6 or np.linalg.norm(nodes[goal_idx] - goal) > 1e-6:
        return None, len(nodes), 0
    adj, n_edges = connect_roadmap(nodes, z, inflated, joint_limits_deg, wrist_roll_rad)
    return dijkstra(nodes, adj, start_idx, goal_idx), len(nodes), n_edges


def sampling_bounds(start, goal, inflated, pad=0.06):
    pts = [np.asarray(start, dtype=float), np.asarray(goal, dtype=float)]
    for obs in inflated:
        pts.extend(obstacle_corners(obs))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs) - pad, min(ys) - pad), (max(xs) + pad, max(ys) + pad)


def prm_path(start, goal, z, inflated, joint_limits_deg, wrist_roll_rad):
    (xmin, ymin), (xmax, ymax) = sampling_bounds(start, goal, inflated)
    rng = np.random.default_rng(7)
    samples = [np.asarray(start, dtype=float), np.asarray(goal, dtype=float)]
    samples.extend(inflated_guide_points(start, goal, inflated, z, joint_limits_deg, wrist_roll_rad))
    tries = 0
    print("PRM: sampling reachable points...")
    while len(samples) < PRM_SAMPLES + 2 and tries < PRM_SAMPLES * 20:
        tries += 1
        p = np.array([rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)])
        if vertex_ok(p, z, inflated, joint_limits_deg, wrist_roll_rad):
            samples.append(p)
    nodes = unique_points(samples)
    print(f"PRM: connecting {len(nodes)} nodes...")
    start_idx = min(range(len(nodes)), key=lambda i: np.linalg.norm(nodes[i] - start))
    goal_idx = min(range(len(nodes)), key=lambda i: np.linalg.norm(nodes[i] - goal))
    adj, n_edges = connect_roadmap(
        nodes,
        z,
        inflated,
        joint_limits_deg,
        wrist_roll_rad,
        max_radius=PRM_CONNECTION_RADIUS_M,
    )
    return dijkstra(nodes, adj, start_idx, goal_idx), len(nodes), n_edges


def densify_path(path_xy, step=PATH_STEP_M):
    if not path_xy:
        return []
    dense = [np.asarray(path_xy[0], dtype=float)]
    for a, b in zip(path_xy, path_xy[1:]):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        for p in iter_segment_points(a, b, step):
            if np.linalg.norm(p - dense[-1]) > 1e-6:
                dense.append(p)
    return dense


def plan_transport_xy(
    start_xy,
    goal_xy,
    z,
    obstacles,
    joint_limits_deg,
    wrist_roll_rad,
    object_radius,
):
    """Plan a 2D path for the object center among Minkowski-grown rectangles."""
    if len(obstacles) > MAX_OBSTACLES:
        raise ValueError(f"at most {MAX_OBSTACLES} obstacles are supported")

    clear_ik_cache()
    clearance = object_radius + PLANNING_MARGIN_M
    inflated = [inflate_rect(obs, clearance) for obs in obstacles]

    start = np.asarray(start_xy, dtype=float)
    goal = np.asarray(goal_xy, dtype=float)
    print(f"\nC-space inflation: {clearance:.3f} m")
    print("Inflated obstacles:", inflated)
    print("Joint-limit workspace (deg):", joint_limits_deg)

    if point_collides(start, inflated):
        raise RuntimeError("Start is in collision after object-radius inflation.")
    if point_collides(goal, inflated):
        raise RuntimeError("Goal is in collision after object-radius inflation.")
    start_ok, start_ik = xy_reachable(start, z, joint_limits_deg, wrist_roll_rad)
    goal_ok, goal_ik = xy_reachable(goal, z, joint_limits_deg, wrist_roll_rad)
    if not start_ok:
        raise RuntimeError(f"Start is not IK-reachable at transport height: {start_ik['reason']}")
    if not goal_ok:
        raise RuntimeError(f"Goal is not IK-reachable at transport height: {goal_ik['reason']}")

    path, n_nodes, n_edges = visibility_graph_path(
        start, goal, z, inflated, joint_limits_deg, wrist_roll_rad
    )
    method = "visibility graph"
    if path is None:
        print("Visibility graph found no path; falling back to PRM.")
        path, n_nodes, n_edges = prm_path(
            start, goal, z, inflated, joint_limits_deg, wrist_roll_rad
        )
        method = "PRM"
    if path is None:
        raise RuntimeError("No collision-free reachable transport path.")

    dense = densify_path(path)
    print(f"Planner: {method}")
    print(f"Roadmap: {n_nodes} vertices, {n_edges} edges")
    print("Path vertices (m):")
    for p in path:
        print(f"  ({p[0]:.3f}, {p[1]:.3f})")
    print(f"Dense waypoints: {len(dense)}")
    return dense, method


def plan_pick_and_place(
    p_cube_m,
    p_place_m,
    transport_xy,
    transport_height,
    joint_limits_deg=None,
    wrist_roll_rad=0.0,
):
    p_cube = np.asarray(p_cube_m, dtype=float)
    p_place = np.asarray(p_place_m, dtype=float)
    if p_cube.shape != (3,) or p_place.shape != (3,):
        raise ValueError("cube and place positions must each contain x, y, z")
    if not np.all(np.isfinite(p_cube)) or not np.all(np.isfinite(p_place)):
        raise ValueError("cube and place positions must be finite")

    z_axis = np.array([0.0, 0.0, 1.0])

    def fixed(target):
        return {"target_m": np.asarray(target, dtype=float), **validate_ik(target, joint_limits_deg, wrist_roll_rad)}

    def clearance(base, offset_m):
        for offset in np.arange(offset_m, MIN_CLEARANCE_M - 1e-9, -CLEARANCE_STEP_M):
            result = fixed(base + offset * z_axis)
            if result["valid"]:
                return result
        return fixed(base + offset_m * z_axis)

    transport = []
    for xy in transport_xy:
        target = np.array([xy[0], xy[1], transport_height], dtype=float)
        transport.append(fixed(target))

    plan = {
        "APPROACH": clearance(p_cube, APPROACH_OFFSET_M),
        "GRASP": fixed(p_cube),
        "LIFT": fixed(np.array([p_cube[0], p_cube[1], transport_height])),
        "TRANSPORT": transport,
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
    bus.sync_write("Goal_Position", pose, num_retry=BUS_RETRIES)


def move_seconds_for(distance_m):
    return max(MIN_TRANSPORT_SECONDS, float(distance_m) / TRANSPORT_SPEED_MPS)


def move_gripper(bus, target_raw, seconds):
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


def print_waypoint(name, result):
    print(f"\n{name} target (m):", result["target_m"])
    if "q_deg" not in result:
        print("  Rejected:", result["reason"])
        return
    print("  IK (deg):", result["q_deg"])
    print(f"  FK error: {result['error_m']:.6f} m")
    print("  Valid:", result["valid"], result["reason"] or "")


def execute_pick_and_place(bus, waypoints, gripper_open, gripper_closed):
    named = {k: v for k, v in waypoints.items() if k != "TRANSPORT"}
    if not all(result["valid"] for result in named.values()):
        raise RuntimeError("Refusing motion: one or more waypoints failed validation.")
    if not waypoints["TRANSPORT"] or not all(result["valid"] for result in waypoints["TRANSPORT"]):
        raise RuntimeError("Refusing motion: transport path failed validation.")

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
        bus.sync_write(
            "Goal_Position",
            bus.sync_read("Present_Position", num_retry=BUS_RETRIES),
            num_retry=BUS_RETRIES,
        )
        bus.enable_torque(num_retry=BUS_RETRIES)
        last_xyz = None
        for name, gripper in sequence:
            if name == "TRANSPORT":
                for i, pose in enumerate(waypoints["TRANSPORT"]):
                    target = pose["target_m"]
                    distance = 0.0 if last_xyz is None else float(np.linalg.norm(target - last_xyz))
                    print(f"\nTRANSPORT {i + 1}/{len(waypoints['TRANSPORT'])} {target}")
                    move(bus, pose["q_deg"], move_seconds_for(distance))
                    last_xyz = target
            elif name:
                print(f"\n{name}")
                target = waypoints[name]["target_m"]
                distance = 0.0 if last_xyz is None else float(np.linalg.norm(target - last_xyz))
                seconds = ARM_WAYPOINT_SECONDS if name in ("GRASP", "PLACE", "HOME") else move_seconds_for(distance)
                move(bus, waypoints[name]["q_deg"], seconds)
                last_xyz = target
            else:
                print(f"\nGRIPPER {gripper}")
                move_gripper(bus, gripper, GRIPPER_MOVE_SECONDS)
        completed = True
    finally:
        if completed:
            disconnect(bus, disable_torque=False)
        elif bus.is_connected:
            hold_then_release(bus)


def read_taught_pose(bus):
    readings = bus.sync_read("Present_Position", num_retry=BUS_RETRIES)
    q_current_rad = {joint: np.deg2rad(readings[joint]) for joint in JOINT_NAMES}
    p, _ = forward_kinematics(q_current_rad)
    gripper_raw = bus.sync_read("Present_Position", "gripper", normalize=False, num_retry=BUS_RETRIES)["gripper"]
    return p, q_current_rad, gripper_raw


def parse_floats(text):
    return [float(part) for part in text.replace(",", " ").split()]


def prompt_line(message):
    return input(message).strip()


def prompt_floats(message, n=None, default=None):
    hint = ""
    if default is not None:
        hint = " [" + " ".join(f"{v:g}" for v in default) + "]"
    while True:
        text = prompt_line(f"{message}{hint}: ")
        if not text:
            if default is None:
                print("  Please enter a value.")
                continue
            values = list(default)
        else:
            try:
                values = parse_floats(text)
            except ValueError:
                print("  Could not parse numbers. Example: 0.18 -0.10")
                continue
        if n is not None and len(values) != n:
            print(f"  Expected {n} numbers, got {len(values)}.")
            continue
        return values


def prompt_optional_xy(message):
    while True:
        text = prompt_line(f"{message} (blank = teach from gripper): ")
        if not text:
            return None
        try:
            values = parse_floats(text)
        except ValueError:
            print("  Could not parse numbers. Example: 0.18 -0.10")
            continue
        if len(values) != 2:
            print("  Enter x y, or leave blank to teach from the gripper.")
            continue
        return tuple(values)


def prompt_yes_no(message, default=True):
    suffix = " [Y/n]: " if default else " [y/N]: "
    while True:
        text = prompt_line(message + suffix).lower()
        if not text:
            return default
        if text in ("y", "yes"):
            return True
        if text in ("n", "no"):
            return False
        print("  Enter y or n.")


def prompt_obstacles():
    print(
        "\nEnter rectangular obstacles as xmin ymin xmax ymax in meters.\n"
        f"Leave a line blank when finished. At most {MAX_OBSTACLES} obstacles."
    )
    obstacles = []
    while len(obstacles) < MAX_OBSTACLES:
        text = prompt_line(f"  Obstacle {len(obstacles) + 1}: ")
        if not text:
            break
        try:
            values = parse_floats(text)
        except ValueError:
            print("  Could not parse numbers. Example: 0.20 -0.03 0.26 0.03")
            continue
        if len(values) != 4:
            print("  Expected xmin ymin xmax ymax.")
            continue
        xmin, ymin, xmax, ymax = values
        if xmin > xmax:
            xmin, xmax = xmax, xmin
        if ymin > ymax:
            ymin, ymax = ymax, ymin
        obstacles.append(((xmin, ymin), (xmax, ymax)))
        print(f"    stored (({xmin:g}, {ymin:g}), ({xmax:g}, {ymax:g}))")
    return obstacles


def prompt_demo_config():
    print("\nEnter the test configuration in meters, robot base frame.")
    object_start = prompt_optional_xy("Object start x y")
    goal = tuple(prompt_floats("Goal x y", n=2))
    while True:
        object_radius = prompt_floats("Object radius", n=1, default=(DEFAULT_OBJECT_RADIUS,))[0]
        if object_radius > 0:
            break
        print("  Object radius must be positive.")
    while True:
        transport_height = prompt_floats(
            "Transport height", n=1, default=(DEFAULT_TRANSPORT_HEIGHT,)
        )[0]
        if transport_height > 0:
            break
        print("  Transport height must be positive.")
    obstacles = prompt_obstacles()
    teach_start = object_start is None or prompt_yes_no(
        "Align gripper with the object to capture grasp height", default=True
    )
    object_z = None
    if not teach_start:
        object_z = prompt_floats("Grasp height z", n=1, default=(DEFAULT_OBJECT_Z,))[0]

    config = {
        "obstacles": obstacles,
        "object_start": object_start,
        "goal": goal,
        "object_radius": object_radius,
        "transport_height": transport_height,
        "object_z": object_z,
        "teach_start": teach_start,
    }
    print("\nUsing configuration")
    for key, value in config.items():
        print(f"  {key}: {value}")
    return config


def plan_mission(bus, calibration, config):
    if config["teach_start"]:
        input("\nTorque off. Align the gripper with the object, then press Enter.")
        p_taught, q_current_rad, gripper_raw = read_taught_pose(bus)
        print("Taught pose (m):", p_taught)
        print("Gripper raw:", gripper_raw)
        start_xy = (
            p_taught[:2]
            if config["object_start"] is None
            else np.asarray(config["object_start"], dtype=float)
        )
        object_z = float(p_taught[2])
        wrist_roll_rad = q_current_rad["wrist_roll"]
    else:
        p_taught, q_current_rad, gripper_raw = read_taught_pose(bus)
        print("Current pose (m):", p_taught)
        print("Gripper raw:", gripper_raw)
        start_xy = np.asarray(config["object_start"], dtype=float)
        object_z = float(config["object_z"])
        wrist_roll_rad = 0.0

    goal_xy = np.asarray(config["goal"], dtype=float)
    p_cube = np.array([start_xy[0], start_xy[1], object_z], dtype=float)
    p_place = np.array([goal_xy[0], goal_xy[1], object_z], dtype=float)
    print("Cube (m):", p_cube)
    print("Place (m):", p_place)

    joint_limits_deg = calibrated_joint_ranges_deg(calibration)
    print("Calibrated joint workspace (deg):")
    for joint, (lo, hi) in joint_limits_deg.items():
        print(f"  {joint}: [{lo:.1f}, {hi:.1f}]")
    roll_lo, roll_hi = np.deg2rad(joint_limits_deg["wrist_roll"])
    if not roll_lo <= wrist_roll_rad <= roll_hi:
        wrist_roll_rad -= np.sign(wrist_roll_rad) * np.pi
    print(f"Wrist roll (deg): {np.degrees(wrist_roll_rad):.1f}")

    transport_xy, method = plan_transport_xy(
        start_xy,
        goal_xy,
        config["transport_height"],
        config["obstacles"],
        joint_limits_deg,
        wrist_roll_rad,
        config["object_radius"],
    )
    waypoints = plan_pick_and_place(
        p_cube,
        p_place,
        transport_xy,
        config["transport_height"],
        joint_limits_deg,
        wrist_roll_rad=wrist_roll_rad,
    )

    for name, result in waypoints.items():
        if name == "TRANSPORT":
            print(f"\nTRANSPORT via {method}: {len(result)} waypoints")
            for i, pose in enumerate(result):
                print_waypoint(f"TRANSPORT[{i}]", pose)
            continue
        print_waypoint(name, result)

    named_valid = all(result["valid"] for k, result in waypoints.items() if k != "TRANSPORT")
    transport_valid = bool(waypoints["TRANSPORT"]) and all(result["valid"] for result in waypoints["TRANSPORT"])
    if not named_valid or not transport_valid:
        raise RuntimeError("At least one waypoint failed validation.")
    return waypoints


def run_pick_and_place(bus, calibration, config):
    while True:
        try:
            waypoints = plan_mission(bus, calibration, config)
            break
        except RuntimeError as exc:
            print(f"\nPlanning failed: {exc}")
            print("Re-enter the test configuration.")
            config = prompt_demo_config()

    input("\nWorkspace clear? Press Enter to start, or Ctrl+C to cancel.")
    execute_pick_and_place(bus, waypoints, GRIPPER_OPEN_RAW, GRIPPER_CLOSED_RAW)
    print("\nDone.")


def main():
    os.chdir(Path(__file__).resolve().parent)
    calibration = load_calibration(ROBOT_NAME)
    bus = None
    try:
        config = prompt_demo_config()
        bus = setup_motors(calibration, PORT_ID)
        run_pick_and_place(bus, calibration, config)
    except KeyboardInterrupt:
        print("\nCanceled.")
    finally:
        if bus is not None:
            disconnect(bus)


if __name__ == "__main__":
    main()
