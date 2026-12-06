# project4.py — SO-101 image-based visual servoing (self-contained; DH aligned with project2).
# Bring-up: tune -> pose --arm -> probe --arm -> calib --arm -> run --arm -> analyze.
from __future__ import annotations

import argparse
import csv
import json
import os
import threading
import time
from pathlib import Path

import cv2
import draccus
import numpy as np
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

# --- CONFIG ---
PORT_ID = os.environ.get("SO101_PORT", "")
ROBOT_NAME = "group_11"
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM_JOINTS = JOINT_NAMES[:5]
# Professor update: track with J1-J3 while holding J4 at a fixed, configured camera pitch.
CTRL_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex")
WRIST_FLEX_HOLD_RAD = np.deg2rad(40.0)
WRIST_READY_TOL_DEG = 5.0
POSE_MOVE_S = 3.0
BUS_RETRIES = 3
MOTOR_RES = 4096
JOINT_MARGIN_DEG = 3.0
CAM_IDX = int(os.environ.get("SO101_CAMERA_INDEX", "0"))
CAM_W, CAM_H = 640, 480
CAM_SET_RES = False  # cap.set can hang on some UVC cameras (Windows)
FRAME_STALE_S = 0.5
BLUR_K = 3
# Tight saturated red wedges only (H is 0–179 in OpenCV)
HSV_RANGES = ((0, 120, 70), (6, 255, 255), (176, 120, 70), (179, 255, 255))
RED_MIN_MEAN_S = 105
MORPH_K = 3
MIN_AREA = 100
EMA_A = 0.45
DEADBAND = 0.015
CENTER_TOL = 0.04
CENTER_TOL_EXIT = 0.06
CENTER_FRAMES = 5
LOST_FRAMES = 12
KP, KD, KI = 1.05, 0.18, 0.04
CMD_DQ_SMOOTH = 0.55
I_CLAMP = 2.0
J_LAMBDA = 0.20
J_DELTA_DEG = 5.0  # sweep is center +/- this
J_SAMPLES = 4  # points per sweep direction; reverse sweep reduces drift/hysteresis bias
J_MOVE_S = 0.8  # eased move time between points
J_SETTLE_S = 0.5
J_MIN_COL = 0.3  # |dfeature/dq| below this means the joint/camera didn't really move
J_MIN_SINGULAR_RATIO = 0.015  # reject effectively rank-deficient 3D calibrations
J_CALIB_PATH = "jacobian_calib.json"
USE_ANALYTIC_J = False
TARGET_Z_M = 0.25
FEATURE_DIM = 3
FEATURE_SAMPLES = 3
DEPTH_FEATURE_SCALE = 0.5  # 0.5*log(area fraction) is approximately -log(depth)
AREA_EPS = 1e-9
VEL_LIMIT = {j: 0.06 for j in CTRL_JOINTS}
ACC_LIMIT = {j: 0.25 for j in CTRL_JOINTS}
MAX_LEAD = np.deg2rad(4.0)  # max commanded-vs-measured gap (servo sag/deadband vs windup)
BROYDEN_A = 0.0  # moving targets corrupt online secant updates; keep the calibrated J fixed
BROYDEN_MIN_DEG = 1.5  # joint motion needed before an update (rejects noise)
LIMIT_TOL = np.deg2rad(0.5)  # within this of a limit a joint counts as pinned
STALL_S = 1.0  # servo lagging its command by ~MAX_LEAD this long = stalled on a stop
BUS_ERR_MAX = 20  # consecutive serial failures before giving up
TABLE_Z_M, BASE_R_M = 0.0, 0.22
NULLSPACE_GAIN = 0.0  # >0 drifts the image: J is only locally valid
T_TOOL_CAM = np.array([
    [1, 0, 0, 0.0],
    [0, 1, 0, 0.0],
    [0, 0, 1, 0.045],
    [0, 0, 0, 1],
], dtype=float)


# --- bus ---
def load_calibration(name: str):
    with open(Path(f"calibration_files/{name}.json")) as f, draccus.config_type("json"):
        return draccus.load(dict[str, MotorCalibration], f)


def joint_limits_rad(cal):
    dpt = np.deg2rad(360 / (MOTOR_RES - 1))
    out = {}
    for j in ARM_JOINTS:
        c = cal[j]
        mid = (c.range_min + c.range_max) / 2
        lo = (c.range_min - mid) * dpt + np.deg2rad(JOINT_MARGIN_DEG)
        hi = (c.range_max - mid) * dpt - np.deg2rad(JOINT_MARGIN_DEG)
        out[j] = (lo, hi)
    return out


def connect_bus(cal):
    if not PORT_ID:
        raise RuntimeError("Robot port is required. Pass --port /dev/cu.usbmodem... or set SO101_PORT.")
    bus = FeetechMotorsBus(
        port=PORT_ID,
        motors={
            "shoulder_pan": Motor(1, "sts3215", MotorNormMode.DEGREES),
            "shoulder_lift": Motor(2, "sts3215", MotorNormMode.DEGREES),
            "elbow_flex": Motor(3, "sts3215", MotorNormMode.DEGREES),
            "wrist_flex": Motor(4, "sts3215", MotorNormMode.DEGREES),
            "wrist_roll": Motor(5, "sts3215", MotorNormMode.DEGREES),
            "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
        },
        calibration=cal,
    )
    bus.connect(True)
    bus.disable_torque()
    return bus


def q_read(bus) -> dict[str, float]:
    d = bus.sync_read("Present_Position", num_retry=BUS_RETRIES)
    return {j: np.deg2rad(d[j]) for j in ARM_JOINTS}


def q_cmd(bus, q_rad: dict[str, float]):
    bus.sync_write(
        "Goal_Position",
        {j: float(np.degrees(q_rad[j])) for j in ARM_JOINTS},
        normalize=True,
        num_retry=BUS_RETRIES,
    )


def preload_and_enable(bus, q_rad, motors=ARM_JOINTS):
    """Set safe goal registers while torque is off, then enable only requested motors."""
    q_cmd(bus, q_rad)
    bus.enable_torque(list(motors), num_retry=BUS_RETRIES)


def require_matching_calibration(bus):
    if not bus.is_calibrated:
        raise RuntimeError(
            f"{ROBOT_NAME}.json does not match the calibration stored in this physical arm. "
            "Motion is blocked; use the correct arm calibration or perform a fresh calibration."
        )


# --- kinematics (SO-101 DH, same as project2) ---
def dh(th, d, a, al):
    c, s, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
    return np.array([[c, -s * ca, s * sa, a * c], [s, c * ca, -c * sa, a * s], [0, sa, ca, d], [0, 0, 0, 1]])


def fk_T(q: dict[str, float]) -> np.ndarray:
    T = dh(0, 0.0624, 0.0388, np.pi)
    L = np.hypot(0.1126, 0.028)
    eoff = np.arctan2(0.1126, 0.028)
    rows = [
        (0.0304, np.pi / 2, -0.0542, q["shoulder_pan"]),
        (L, 0, 0, np.pi - eoff + q["shoulder_lift"]),
        (-0.1349, 0, 0, eoff + q["elbow_flex"]),
        (0, np.pi / 2, 0, np.pi / 2 + q["wrist_flex"]),
        (0, 0, -0.1615, q["wrist_roll"]),
    ]
    for a, al, d, th in rows:
        T = T @ dh(th, d, a, al)
    return T


def tool_pos(q):
    return fk_T(q)[:3, 3]


def cam_T(q):
    return fk_T(q) @ T_TOOL_CAM


def workspace_ok(q, z_floor=TABLE_Z_M + 0.01) -> bool:
    p = tool_pos(q)
    if not np.all(np.isfinite(p)) or p[2] < z_floor:
        return False
    return float(np.hypot(p[0], p[1])) > 0.03


# --- camera ---
class Cam:
    def __init__(self):
        self._lock = threading.Lock()
        self.frame, self.t = None, 0.0
        self._run = True
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(CAM_IDX, backend)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if CAM_SET_RES:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        while self._run:
            ok, f = self.cap.read()
            if ok:
                with self._lock:
                    self.frame, self.t = f, time.time()
            time.sleep(0.005)

    def get(self):
        with self._lock:
            return self.frame.copy() if self.frame is not None else None, self.t

    def close(self):
        self._run = False
        self._th.join(timeout=1)
        self.cap.release()


# --- vision ---
def _blur_bgr(frame):
    if BLUR_K < 2:
        return frame
    k = BLUR_K | 1
    return cv2.GaussianBlur(frame, (k, k), 0)


def mask_from_hsv(hsv, ranges=HSV_RANGES, morph=True):
    m0 = cv2.inRange(hsv, np.array(ranges[0]), np.array(ranges[1]))
    m1 = cv2.inRange(hsv, np.array(ranges[2]), np.array(ranges[3]))
    mask = cv2.bitwise_or(m0, m1)
    if not morph or MORPH_K < 1:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_K, MORPH_K))
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def vision_pair(frame, ranges=HSV_RANGES):
    hsv = cv2.cvtColor(_blur_bgr(frame), cv2.COLOR_BGR2HSV)
    return mask_from_hsv(hsv, ranges), hsv


def hsv_mask(frame, ranges=HSV_RANGES, morph=True):
    _, hsv = vision_pair(frame, ranges)
    return mask_from_hsv(hsv, ranges, morph)


def segment(frame, ranges=HSV_RANGES):
    mask, _ = vision_pair(frame, ranges)
    return mask


def detect(mask, prev=None, hsv=None):
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    h, w = mask.shape[:2]
    cx0, cy0 = w / 2, h / 2
    best, best_s = None, -np.inf  # prev only ranks blobs; it must never veto a reappearing cube
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < MIN_AREA:
            continue
        if hsv is not None and float(np.mean(hsv[labels == i, 1])) < RED_MIN_MEAN_S:
            continue
        x, y, bw, bh = stats[i, :4]
        if bw < 2 or bh < 2:
            continue
        aspect = bw / bh
        fill = area / max(bw * bh, 1)
        if not 0.45 <= aspect <= 2.2 or fill < 0.35:
            continue
        c = centroids[i]
        dist = np.hypot(c[0] - cx0, c[1] - cy0)
        diag = max(np.hypot(w, h), 1.0)
        s = np.log1p(area) - 12.0 * dist / diag
        if prev:
            dprev = np.hypot(c[0] - prev[0], c[1] - prev[1])
            if dprev > 0.12 * diag:
                continue
            s -= 20.0 * dprev / diag
        if s > best_s:
            best_s, best = s, (c, (x, y, bw, bh), area, i)
    if best is None:
        return None
    c, box, area, lbl = best
    comp = (labels == lbl).astype(np.uint8) * 255
    M = cv2.moments(comp)
    if abs(M["m00"]) < 1e-6:
        return None
    cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
    mu20, mu02, mu11 = M["mu20"] / M["m00"], M["mu02"] / M["m00"], M["mu11"] / M["m00"]
    eig = np.linalg.eigh(np.array([[mu20, mu11], [mu11, mu02]]))[0]
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return {
        "centroid": (cx, cy),
        "box": box,
        "area": area,
        "contour": cnts[0] if cnts else None,
        "elongation": float(eig[1] / (eig[0] + 1e-9)),
    }


def norm_error(det, frame_shape, ema=(0.0, 0.0)):
    h, w = frame_shape[:2]
    ex = (det["centroid"][0] - w / 2) / (w / 2)
    ey = (det["centroid"][1] - h / 2) / (h / 2)
    ex = EMA_A * ex + (1 - EMA_A) * ema[0]
    ey = EMA_A * ey + (1 - EMA_A) * ema[1]
    mag = float(np.hypot(ex, ey))
    return ex, ey, mag, (ex, ey)


def image_feature(det, frame_shape):
    """Resolution-independent horizontal, vertical, and apparent-depth features."""
    h, w = frame_shape[:2]
    area_frac = max(float(det["area"]) / float(h * w), AREA_EPS)
    return np.array([
        (det["centroid"][0] - w / 2) / (w / 2),
        (det["centroid"][1] - h / 2) / (h / 2),
        DEPTH_FEATURE_SCALE * np.log(area_frac),
    ])


def target_feature(target_area_frac):
    return np.array([0.0, 0.0, DEPTH_FEATURE_SCALE * np.log(max(target_area_frac, AREA_EPS))])


# --- jacobian ---
def default_J():
    # Display-only seed. Armed motion requires a calibration for pan, lift, elbow.
    return np.array([
        [0.20, 0.03, 0.02],
        [0.02, -0.14, -0.12],
        [0.00, 0.04, -0.06],
    ], dtype=float)


def load_J():
    p = Path(J_CALIB_PATH)
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    joints = list(d.get("joints", CTRL_JOINTS))
    J = np.array(d["J"], dtype=float)
    target_area_frac = float(d.get("target_area_frac", 0.0))
    if (
        J.shape != (FEATURE_DIM, len(CTRL_JOINTS))
        or joints != list(CTRL_JOINTS)
        or not 0.0 < target_area_frac < 1.0
    ):
        return None
    if np.any(np.linalg.norm(J, axis=0) < J_MIN_COL):
        print(f"Ignoring {J_CALIB_PATH}: at least one joint barely moved the camera feature")
        return None
    singular = np.linalg.svd(J, compute_uv=False)
    if singular[-1] / max(singular[0], 1e-9) < J_MIN_SINGULAR_RATIO:
        print(f"Ignoring {J_CALIB_PATH}: 3D Jacobian is rank-deficient")
        return None
    return J, joints, target_area_frac


def save_J(J, joints, target_area_frac):
    Path(J_CALIB_PATH).write_text(json.dumps({
        "version": 2,
        "features": ["x", "y", "log_sqrt_area"],
        "joints": joints,
        "target_area_frac": float(target_area_frac),
        "J": J.tolist(),
    }, indent=2))


def dls_pinv(J, lam=J_LAMBDA):
    JJt = J @ J.T
    return J.T @ np.linalg.inv(JJt + (lam ** 2) * np.eye(JJt.shape[0]))


def analytic_image_jacobian(x, y, q, joints):
    # Compact L_s * adjoint * J_g (camera translation rows only) when USE_ANALYTIC_J
    Z = max(TARGET_Z_M, 1e-3)
    Ls = np.array([[-1 / Z, 0, x / Z], [0, -1 / Z, y / Z]])
    dq = 1e-4
    cols = []
    for j in joints:
        qp, qm = dict(q), dict(q)
        qp[j] += dq
        qm[j] -= dq
        pc, pm = cam_T(qp)[:3, 3], cam_T(qm)[:3, 3]
        v = (pc - pm) / (2 * dq)
        cols.append(v[:2])
    Jg = np.array(cols).T
    return Ls @ Jg


def feature_from_frame(cam: Cam):
    f, _ = cam.get()
    if f is None:
        return None
    mask, hsv = vision_pair(f)
    d = detect(mask, None, hsv)
    if not d:
        return None
    return image_feature(d, f.shape)


def wait_for_feature(cam: Cam, timeout=3.0, samples=FEATURE_SAMPLES):
    values = []
    t0 = time.time()
    while time.time() - t0 < timeout:
        feat = feature_from_frame(cam)
        if feat is not None:
            values.append(feat)
            if len(values) >= samples:
                return np.median(np.array(values), axis=0)
        time.sleep(0.05)
    return None


def calibrate_J(bus, cam, q0, joints, limits):
    base_start = wait_for_feature(cam)
    if base_start is None:
        raise RuntimeError("Target not visible for Jacobian calibration.")
    d = np.deg2rad(J_DELTA_DEG)
    cols, cur = [], dict(q0)
    preload_and_enable(bus, q0)

    def glide(q):  # smooth cosine-eased move from the current command to q
        nonlocal cur
        n = max(int(J_MOVE_S * 50), 1)
        for k in range(1, n + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * k / n)
            q_cmd(bus, {m: cur[m] + s * (q[m] - cur[m]) for m in ARM_JOINTS})
            time.sleep(J_MOVE_S / n)
        cur = dict(q)
        time.sleep(J_SETTLE_S)
        return q_read(bus), wait_for_feature(cam, 1.5)

    base_end = None
    try:
        for j in joints:
            lo, hi = min(limits[j][0], q0[j]), max(limits[j][1], q0[j])  # never jump back into range
            c = float(np.clip(q0[j], lo + d, hi - d))
            if c != q0[j]:
                print(f"{j} at {np.degrees(q0[j]):.1f} deg is near/outside limits "
                      f"[{np.degrees(lo):.1f}, {np.degrees(hi):.1f}]; probing around {np.degrees(c):.1f}")
            offs = np.linspace(-d, d, J_SAMPLES)
            qs, fs = [], []
            for o in np.r_[offs, offs[::-1]]:  # sweep up then back down (averages servo hysteresis)
                m, f = glide({**q0, j: c + o})
                if f is None:
                    raise RuntimeError(f"Lost target while probing {j}")
                qs.append(m[j])
                fs.append(f)
            qs, fs = np.array(qs), np.array(fs)
            moved = qs.max() - qs.min()
            col = np.polyfit(qs - qs.mean(), fs, 1)[0]  # least-squares slope per image axis
            print(f"{j}: cmd {np.degrees(2 * d):.1f} deg, moved {np.degrees(moved):.1f} deg, "
                  f"slope {np.round(col, 3)} /rad over {len(qs)} samples")
            if moved < d:
                raise RuntimeError(f"{j} did not move (torque/limits/power?)")
            cols.append(col)
            glide(q0)
        base_end = wait_for_feature(cam)
    finally:
        bus.disable_torque()
    J = np.array(cols).T
    if np.any(np.linalg.norm(J, axis=0) < J_MIN_COL):
        raise RuntimeError(f"At least one joint barely changed the image feature; check the target and camera.\nJ=\n{J}")
    singular = np.linalg.svd(J, compute_uv=False)
    ratio = singular[-1] / max(singular[0], 1e-9)
    print(f"3D singular values={np.round(singular, 3)} ratio={ratio:.3f}")
    if ratio < J_MIN_SINGULAR_RATIO:
        raise RuntimeError(
            "3D calibration is rank-deficient. Keep the target fixed, keep its face square to the camera, "
            "and recalibrate."
        )
    depth_feature = 0.5 * (
        base_start[2] + (base_end[2] if base_end is not None else base_start[2])
    )
    target_area_frac = float(np.exp(depth_feature / DEPTH_FEATURE_SCALE))
    save_J(J, list(joints), target_area_frac)
    print(f"Saved target area fraction={target_area_frac:.5f}")
    return J, target_area_frac


# --- control ---
def pid_step(cs, error, dt, mode):
    error = np.asarray(error, dtype=float)
    if mode == "P":
        return KP * error
    derivative = (error - cs.get("previous", error)) / max(dt, 1e-3)
    cs["derivative"] = 0.7 * cs.get("derivative", np.zeros_like(error)) + 0.3 * derivative
    u = KP * error + KD * cs["derivative"]
    if mode == "PID":
        cs["integral"] = np.clip(
            cs.get("integral", np.zeros_like(error)) + error * dt,
            -I_CLAMP,
            I_CLAMP,
        )
        u += KI * cs["integral"]
    cs["previous"] = error.copy()
    return u


def reset_pid(cs):
    cs.clear()


def nullspace_dq(q, limits, joints):
    mid = {j: 0.5 * (limits[j][0] + limits[j][1]) for j in joints}
    return NULLSPACE_GAIN * np.array([mid[j] - q[j] for j in joints])


def solve_dq(J, u, q, limits, joints):
    # joints pinned at a limit and pushing outward are dropped so the others take up their share;
    # they rejoin automatically as soon as the solve asks them to move back inward
    act = np.ones(len(joints), bool)
    while True:
        dq = np.zeros(len(joints))
        if act.any():
            dq[act] = -(dls_pinv(J[:, act]) @ u)
        out = [i for i, j in enumerate(joints) if act[i] and (
            (q[j] <= limits[j][0] + LIMIT_TOL and dq[i] < 0) or (q[j] >= limits[j][1] - LIMIT_TOL and dq[i] > 0))]
        if not out:
            return dq, act
        act[out] = False


def J_ok(Jn, J0):
    # reject online updates that flip a column, blow it up/collapse it, or make J near-singular
    r = np.linalg.norm(Jn, axis=0) / np.maximum(np.linalg.norm(J0, axis=0), 1e-6)
    s, s0 = np.linalg.svd(Jn, compute_uv=False), np.linalg.svd(J0, compute_uv=False)
    return bool(np.all((r > 0.33) & (r < 3.0)) and np.all(np.sum(Jn * J0, axis=0) > 0)
                and s[-1] / s[0] > 0.5 * s0[-1] / s0[0])


def sanitize_q(q_meas, q_ref, qd, limits, dt, v_prev, z_floor=TABLE_Z_M + 0.01):
    # qd is a joint velocity (rad/s), integrated from the last *commanded* pose q_ref
    cmd, why = dict(q_ref), "ok"
    for i, j in enumerate(CTRL_JOINTS):
        v = float(np.clip(qd[i], -VEL_LIMIT[j], VEL_LIMIT[j]))
        v = float(np.clip(v, v_prev[j] - ACC_LIMIT[j] * dt, v_prev[j] + ACC_LIMIT[j] * dt))
        c = float(np.clip(q_ref[j] + v * dt, q_meas[j] - MAX_LEAD, q_meas[j] + MAX_LEAD))
        # out-of-range joints may only move back toward the range, never get yanked into it
        cmd[j] = float(np.clip(c, min(limits[j][0], q_ref[j]), max(limits[j][1], q_ref[j])))
        why = "limit:" + j if cmd[j] != c else why
    if not all(np.isfinite(cmd[j]) for j in ARM_JOINTS):
        return None, "nan"
    if not workspace_ok(cmd, z_floor) and tool_pos(cmd)[2] < tool_pos(q_ref)[2] - 1e-4:  # only block going lower
        return None, "workspace(z=%.3f)" % tool_pos(cmd)[2]
    return cmd, why


# --- FSM ---
def update_fsm(state, det, mag, centered_cnt, lost_cnt):
    if state in ("HOLD", "ESTOP"):
        return state, centered_cnt, lost_cnt
    if det is None:
        lost_cnt += 1
        if lost_cnt >= LOST_FRAMES:
            return "LOST", 0, lost_cnt
        return state, centered_cnt, lost_cnt
    lost_cnt = 0
    if state in ("INIT", "WAIT", "LOST"):
        return "TRACK", 0, lost_cnt
    if state == "TRACK":
        if mag < CENTER_TOL:
            centered_cnt += 1
            if centered_cnt >= CENTER_FRAMES:
                return "CENTERED", centered_cnt, lost_cnt
        else:
            centered_cnt = 0
    elif state == "CENTERED" and mag > CENTER_TOL_EXIT:
        return "TRACK", 0, lost_cnt
    return state, centered_cnt, lost_cnt


# --- UI ---
def draw(frame, mask, det, ex, ey, meta):
    vis = frame.copy()
    h, w = vis.shape[:2]
    cv2.drawMarker(vis, (w // 2, h // 2), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
    if det:
        c = tuple(int(v) for v in det["centroid"])
        cv2.circle(vis, c, 6, (0, 255, 0), -1)
        x, y, bw, bh = det["box"]
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), (255, 128, 0), 2)
        if det.get("contour") is not None:
            cv2.drawContours(vis, [det["contour"]], -1, (0, 200, 255), 1)
        cv2.arrowedLine(vis, (w // 2, h // 2), c, (255, 0, 255), 2, tipLength=0.12)
    inset = cv2.resize(mask, (w // 4, h // 4))
    inset = cv2.cvtColor(inset, cv2.COLOR_GRAY2BGR)
    vis[0 : h // 4, 0 : w // 4] = inset
    lines = [
        f"state={meta['state']} ctrl={meta['ctrl']} fps={meta['fps']:.1f}",
        f"ex={ex:.3f} ey={ey:.3f} ez={meta.get('ez', 0.0):.3f} |e3|={meta['mag']:.3f}",
        f"target area ratio={meta.get('area_ratio', 0.0):.2f}x",
        f"pan={np.degrees(meta['q'].get('shoulder_pan', 0)):.1f} "
        f"lift={np.degrees(meta['q'].get('shoulder_lift', 0)):.1f} "
        f"wf={np.degrees(meta['q'].get('wrist_flex', 0)):.1f}",
        f"cmd={meta.get('why', '')} qd(deg/s)={np.round(meta.get('dq', []), 1)}",
    ]
    for i, t in enumerate(lines):
        cv2.putText(vis, t, (12, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 2)
    return vis


# --- modes ---
def mode_inspect(bus):
    """Read and print joint positions with torque disabled; never sends a goal position."""
    actual = bus.read_calibration()
    calibration_match = bus.is_calibrated
    limits = joint_limits_rad(load_calibration(ROBOT_NAME))
    print(
        f"port={PORT_ID} robot={ROBOT_NAME} torque=disabled "
        f"calibration_match={calibration_match}"
    )
    if not calibration_match:
        print("Expected file values versus values stored in the connected arm:")
        for joint in JOINT_NAMES:
            expected = bus.calibration[joint]
            found = actual[joint]
            print(
                f"{joint:14s} expected(offset={expected.homing_offset:5d}, "
                f"range={expected.range_min:4d}..{expected.range_max:4d})  "
                f"arm(offset={found.homing_offset:5d}, range={found.range_min:4d}..{found.range_max:4d})"
            )
        print("Joint angles are not shown because normalization would use the wrong calibration.")
        return
    q = q_read(bus)
    for joint in ARM_JOINTS:
        lo, hi = limits[joint]
        inside = lo <= q[joint] <= hi
        print(
            f"{joint:14s} {np.degrees(q[joint]):8.2f} deg  "
            f"limits=[{np.degrees(lo):7.2f}, {np.degrees(hi):7.2f}]  "
            f"{'OK' if inside else 'OUTSIDE'}"
        )


def mode_tune(_bus=None):
    cam = Cam()
    cv2.namedWindow("tune")
    bars = [
        ("h1_lo", HSV_RANGES[0][0], 179),
        ("s1_lo", HSV_RANGES[0][1], 255),
        ("v1_lo", HSV_RANGES[0][2], 255),
        ("h1_hi", HSV_RANGES[1][0], 179),
        ("h2_lo", HSV_RANGES[2][0], 179),
        ("s2_lo", HSV_RANGES[2][1], 255),
        ("v2_lo", HSV_RANGES[2][2], 255),
        ("h2_hi", HSV_RANGES[3][0], 179),
    ]
    for n, v, m in bars:
        cv2.createTrackbar(n, "tune", v, m, lambda x: x)
    last_ranges = HSV_RANGES
    try:
        while True:
            f, _ = cam.get()
            if f is None:
                continue
            g = {n: cv2.getTrackbarPos(n, "tune") for n, _, _ in bars}
            h1_hi = max(g["h1_hi"], g["h1_lo"])
            h2_hi = max(g["h2_hi"], g["h2_lo"])
            last_ranges = (
                (g["h1_lo"], g["s1_lo"], g["v1_lo"]),
                (h1_hi, 255, 255),
                (g["h2_lo"], g["s2_lo"], g["v2_lo"]),
                (h2_hi, 255, 255),
            )
            mask = hsv_mask(f, last_ranges)
            cv2.imshow("tune", np.hstack([f, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.close()
        cv2.destroyAllWindows()
        print("\nPaste into project4.py:")
        print(f"HSV_RANGES = {last_ranges}")


def centroid_only(cam):
    f, _ = cam.get()
    if f is None:
        return None
    mask, hsv = vision_pair(f)
    det = detect(mask, None, hsv)
    if det is not None:
        det["area_frac"] = float(det["area"]) / float(f.shape[0] * f.shape[1])
    return det


def require_wrist_ready(q):
    err_deg = abs(np.degrees(q["wrist_flex"] - WRIST_FLEX_HOLD_RAD))
    if err_deg > WRIST_READY_TOL_DEG:
        raise RuntimeError(
            f"J4/wrist_flex is {np.degrees(q['wrist_flex']):.1f} deg; "
            f"run --mode pose --arm first (required: {np.degrees(WRIST_FLEX_HOLD_RAD):.1f} +/- {WRIST_READY_TOL_DEG:.0f} deg)."
        )


def mode_pose(bus):
    """Slowly put J4 at the configured hold angle while holding every other arm joint at its measured pose."""
    require_matching_calibration(bus)
    limits = joint_limits_rad(load_calibration(ROBOT_NAME))
    q0 = q_read(bus)
    lo, hi = limits["wrist_flex"]
    if not lo <= WRIST_FLEX_HOLD_RAD <= hi:
        raise RuntimeError(
            "The loaded robot calibration does not permit the configured J4 hold angle. "
            "Confirm that calibration_files/group_11.json belongs to this physical follower arm."
        )
    q1 = dict(q0)
    q1["wrist_flex"] = WRIST_FLEX_HOLD_RAD
    print(
        f"Moving J4 slowly from {np.degrees(q0['wrist_flex']):.1f} deg "
        f"to {np.degrees(WRIST_FLEX_HOLD_RAD):.1f} deg over {POSE_MOVE_S:.1f} s"
    )
    n = max(int(POSE_MOVE_S * 50), 1)
    preload_and_enable(bus, q0, motors=("wrist_flex",))
    try:
        for k in range(1, n + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * k / n)
            q_cmd(bus, {j: q0[j] + s * (q1[j] - q0[j]) for j in ARM_JOINTS})
            time.sleep(POSE_MOVE_S / n)
        qf = q_read(bus)
        print(f"J4 final position: {np.degrees(qf['wrist_flex']):.1f} deg")
    finally:
        bus.disable_torque()


def mode_probe(bus, joint):
    if joint not in CTRL_JOINTS:
        raise SystemExit(f"Probe joint must be one of {CTRL_JOINTS}")
    require_matching_calibration(bus)
    cam = Cam()
    limits = joint_limits_rad(load_calibration(ROBOT_NAME))
    q0 = q_read(bus)
    require_wrist_ready(q0)
    q0["wrist_flex"] = WRIST_FLEX_HOLD_RAD
    preload_and_enable(bus, q0)
    d = np.deg2rad(3.0)
    cur = dict(q0)

    def glide(target, duration=0.8):
        """Cosine-eased probe move, followed by a short settling pause."""
        nonlocal cur
        start = dict(cur)
        n = max(int(duration * 50), 1)
        for k in range(1, n + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * k / n)
            q_cmd(bus, {m: start[m] + s * (target[m] - start[m]) for m in ARM_JOINTS})
            time.sleep(duration / n)
        cur = dict(target)
        time.sleep(0.4)

    try:
        for sign in (+1, -1):
            q = dict(q0)
            q[joint] = np.clip(q0[joint] + sign * d, *limits[joint])
            glide(q)
            det = centroid_only(cam)
            if det:
                print(
                    joint,
                    sign,
                    "centroid",
                    det["centroid"],
                    "area_frac",
                    f"{det['area_frac']:.5f}",
                )
            else:
                print(joint, sign, "target not detected")
        glide(q0)
    finally:
        cam.close()
        bus.disable_torque()


def mode_calib(bus):
    require_matching_calibration(bus)
    cam = Cam()
    time.sleep(0.4)
    limits = joint_limits_rad(load_calibration(ROBOT_NAME))
    q0 = q_read(bus)
    require_wrist_ready(q0)
    q0["wrist_flex"] = WRIST_FLEX_HOLD_RAD
    J, target_area_frac = calibrate_J(bus, cam, q0, list(CTRL_JOINTS), limits)
    print("J=\n", J)
    print(f"target_area_frac={target_area_frac:.5f}")
    cam.close()


def mode_analyze(path):
    import matplotlib.pyplot as plt

    ts, exs, eys, ezs, mags, valid = [], [], [], [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ts.append(float(row["t"]))
            exs.append(float(row["ex"]))
            eys.append(float(row["ey"]))
            ezs.append(float(row.get("ez", 0.0)))
            mags.append(float(row["mag"]))
            valid.append(row["valid"] == "1")
    if not ts:
        raise SystemExit("empty log")
    dt = np.diff(ts)
    hz = 1.0 / np.median(dt[dt > 0]) if np.any(dt > 0) else 0.0
    rmse = float(np.sqrt(np.mean(np.square(exs) + np.square(eys) + np.square(ezs))))
    mae = float(np.mean(np.abs(exs) + np.abs(eys) + np.abs(ezs)))
    in_tol = 100.0 * np.mean(np.array(mags) < CENTER_TOL)
    det_rate = 100.0 * np.mean(valid)
    print(f"RMSE={rmse:.4f} MAE={mae:.4f} in_tol%={in_tol:.1f} det%={det_rate:.1f} hz={hz:.1f}")
    fig, ax = plt.subplots(2, 1, sharex=True)
    ax[0].plot(ts, exs, label="ex")
    ax[0].plot(ts, eys, label="ey")
    ax[0].plot(ts, ezs, label="ez(depth)")
    ax[0].legend()
    ax[1].plot(ts, mags)
    ax[1].set_ylabel("|e|")
    fig.tight_layout()
    plt.show()


def run_loop(bus, log_path=None, autonomous_motion=False):
    if autonomous_motion:
        require_matching_calibration(bus)
    limits = joint_limits_rad(load_calibration(ROBOT_NAME))
    cam = Cam()
    loaded = load_J()
    joints = list(CTRL_JOINTS)
    if autonomous_motion and loaded is None:
        cam.close()
        raise RuntimeError(
            "No valid Jacobian calibration for J1-J3. Run --mode calib --arm before --mode run --arm."
        )
    J = loaded[0] if loaded else default_J()
    target_area_frac = loaded[2] if loaded else None
    ctrl_mode = "PD"
    state = "HOLD" if autonomous_motion else "WAIT"
    centered_cnt, lost_cnt = 0, 0
    ema, cs, v_prev = np.zeros(FEATURE_DIM), {}, {j: 0.0 for j in CTRL_JOINTS}
    reset_pid(cs)
    dq_filt = np.zeros(len(CTRL_JOINTS))
    prev_pix = None
    q = q_read(bus)
    if autonomous_motion:
        require_wrist_ready(q)
    q_hold = dict(q)
    q_hold["wrist_flex"] = WRIST_FLEX_HOLD_RAD
    q_hist, b_ref, J0, stall_t, bus_err = [], None, J.copy(), {}, 0
    z0 = float(tool_pos(q)[2])
    z_floor = min(TABLE_Z_M + 0.01, z0 - 0.05)  # FK z can be offset after a motor recalibration
    if z0 < TABLE_Z_M + 0.01:
        print(f"FK says tool z={z0:.3f} m at start (below table): floor relaxed to {z_floor:.3f} m")
    writer, log_f = None, None
    if log_path:
        log_f = open(log_path, "w", newline="")
        writer = csv.writer(log_f)
        writer.writerow([
            "t", "ex", "ey", "ez", "mag", "area_ratio", "valid", "state", "ctrl", "pan", "wf"
        ])
    t_prev, fps_t, fps_n = time.time(), time.time(), 0
    cv2.namedWindow("vs")
    preload_and_enable(bus, q_hold) if autonomous_motion else None

    def send(qc):  # a dropped write is retried next frame; only persistent failure aborts
        nonlocal bus_err
        try:
            q_cmd(bus, qc)
            bus_err = 0
        except (ConnectionError, RuntimeError, OSError) as e:
            bus_err += 1
            if bus_err >= BUS_ERR_MAX:
                raise
            print(f"bus write failed ({bus_err}/{BUS_ERR_MAX}): {e}")

    try:
        while True:
            frame, ft = cam.get()
            now = time.time()
            dt = max(now - t_prev, 1e-3)
            t_prev = now
            fps_n += 1
            if now - fps_t > 0.5:
                fps = fps_n / (now - fps_t)
                fps_n, fps_t = 0, now
            else:
                fps = fps_n / max(now - fps_t, 1e-3)

            stale = frame is None or now - ft > FRAME_STALE_S
            mask = None
            if stale or frame is None:
                det = None
            else:
                mask, hsv = vision_pair(frame)
                det = detect(mask, prev_pix, hsv)
            ex = ey = ez = mag = 0.0
            area_ratio = 0.0
            if det:
                area_frac = float(det["area"]) / float(frame.shape[0] * frame.shape[1])
                if target_area_frac is None:
                    target_area_frac = area_frac
                error = image_feature(det, frame.shape) - target_feature(target_area_frac)
                ema = EMA_A * error + (1.0 - EMA_A) * ema
                ex, ey, ez = (float(v) for v in ema)
                mag = float(np.linalg.norm(ema))
                area_ratio = area_frac / target_area_frac
                prev_pix = det["centroid"]
            state, centered_cnt, lost_cnt = update_fsm(state, det, mag, centered_cnt, lost_cnt)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                state = "HOLD"
                q_hold = dict(q)
                send(q_hold)
                print("HOLD: tracking stopped; torque remains enabled.")
            elif key == ord("g") and autonomous_motion and state == "HOLD":
                state = "TRACK"
                centered_cnt = lost_cnt = 0
                reset_pid(cs)
                print("TRACKING ENABLED")
            elif key == ord("p"):
                ctrl_mode = "P"
            elif key == ord("d"):
                ctrl_mode = "PD"
            elif key == ord("i"):
                ctrl_mode = "PID"
            elif key == ord("c") and autonomous_motion and state in ("WAIT", "CENTERED", "HOLD"):
                J, target_area_frac = calibrate_J(bus, cam, q, joints, limits)
                J0 = J.copy()
                q_hold = q_read(bus)
                q_hold["wrist_flex"] = WRIST_FLEX_HOLD_RAD
                preload_and_enable(bus, q_hold)
            if state == "LOST":
                prev_pix = None
                ema = np.zeros(FEATURE_DIM)
                reset_pid(cs)
                dq_filt = np.zeros(len(CTRL_JOINTS))
                J = J0.copy()

            try:
                q_meas = q_read(bus)
                bus_err = 0
            except (ConnectionError, RuntimeError, OSError) as e:
                bus_err += 1
                if bus_err >= BUS_ERR_MAX:
                    raise
                print(f"bus read failed ({bus_err}/{BUS_ERR_MAX}): {e}")
                continue
            for j in ARM_JOINTS:
                q[j] = q_meas[j]
            for j in joints:  # stalled on a mechanical stop / overload trip: stop pushing, re-arm torque
                if autonomous_motion and state != "ESTOP" and abs(q_hold[j] - q[j]) > 0.8 * MAX_LEAD:
                    stall_t.setdefault(j, now)
                    if now - stall_t[j] > STALL_S:
                        print(f"{j} stalled ({np.degrees(q_hold[j] - q[j]):.1f} deg behind), re-syncing")
                        q_hold[j], v_prev[j] = q[j], 0.0
                        stall_t.pop(j)
                        preload_and_enable(bus, q_hold)
                else:
                    stall_t.pop(j, None)
            q_hist = (q_hist + [(now, np.array([q[j] for j in joints]))])[-40:]
            if det and state == "TRACK" and BROYDEN_A > 0 and not USE_ANALYTIC_J:
                f = image_feature(det, frame.shape)
                qf = min(q_hist, key=lambda h: abs(h[0] - ft))[1]  # joints at frame capture time
                if b_ref is None:
                    b_ref = (f, qf)
                else:
                    df, dqv = f - b_ref[0], qf - b_ref[1]
                    if dqv @ dqv > np.deg2rad(BROYDEN_MIN_DEG) ** 2:
                        Jn = J + BROYDEN_A * np.outer(df - J @ dqv, dqv) / (dqv @ dqv)
                        if np.linalg.norm(df) < 0.5 and J_ok(Jn, J0):  # skip detection jumps / bad fits
                            J = Jn
                        b_ref = (f, qf)
            else:
                b_ref = None
            cmd = None
            if (
                autonomous_motion
                and state == "TRACK"
                and det
                and mag > DEADBAND
                and state != "ESTOP"
            ):
                if USE_ANALYTIC_J:
                    J_use = analytic_image_jacobian(ex, ey, q, joints)
                else:
                    J_use = J.copy()
                    J_use[0, 1:] = 0.0
                    J_use[1:, 0] = 0.0
                u = pid_step(cs, np.array([ex, ey, ez]), dt, ctrl_mode)
                if J_use.shape != (FEATURE_DIM, len(joints)):
                    raise RuntimeError(f"Unsafe Jacobian shape {J_use.shape}; expected {(FEATURE_DIM, len(joints))}")
                dq_raw, act = solve_dq(J_use, u, q_hold, limits, joints)
                if NULLSPACE_GAIN > 0 and act.all():
                    J_p = dls_pinv(J_use)
                    dq_raw += (np.eye(len(joints)) - J_p @ J_use) @ nullspace_dq(q, limits, joints)
                dq_filt = CMD_DQ_SMOOTH * dq_raw + (1.0 - CMD_DQ_SMOOTH) * dq_filt
                dq_filt[~act] = 0.0
                dtc = min(dt, 0.1)
                cmd, why = sanitize_q(q, q_hold, dq_filt, limits, dtc, v_prev, z_floor)
                if not act.all():
                    why = "pinned:" + ",".join(j for i, j in enumerate(joints) if not act[i])
                if cmd:
                    for j in CTRL_JOINTS:
                        v_prev[j] = (cmd[j] - q_hold[j]) / dtc
                    q_hold = dict(cmd)
                    send(q_hold)
            else:
                why = "hold" if state != "TRACK" else "deadband"
                v_prev = {j: 0.0 for j in CTRL_JOINTS}
                dq_filt = np.zeros(len(CTRL_JOINTS))
                if state != "ESTOP" and autonomous_motion:
                    send(q_hold)
            if not autonomous_motion:
                why = "DISARMED (--arm not supplied)"

            meta = {
                "state": state,
                "ctrl": ctrl_mode,
                "fps": fps,
                "mag": mag,
                "ez": ez,
                "area_ratio": area_ratio,
                "q": q,
                "why": why,
                "dq": np.degrees(dq_filt),
            }
            if frame is not None:
                if mask is None:
                    mask = segment(frame)
                cv2.imshow("vs", draw(frame, mask, det, ex, ey, meta))
            if writer:
                writer.writerow(
                    [
                        now,
                        ex,
                        ey,
                        ez,
                        mag,
                        area_ratio,
                        int(det is not None),
                        state,
                        ctrl_mode,
                        np.degrees(q.get("shoulder_pan", 0)),
                        np.degrees(q.get("wrist_flex", 0)),
                    ]
                )
    finally:
        if log_f:
            log_f.close()
        cam.close()
        cv2.destroyAllWindows()
        if bus.is_connected:
            bus.disable_torque()


def main():
    global PORT_ID, CAM_IDX
    os.chdir(Path(__file__).resolve().parent)
    ap = argparse.ArgumentParser(description="SO-101 visual servoing")
    ap.add_argument(
        "--mode",
        choices=("inspect", "run", "tune", "pose", "probe", "calib", "analyze"),
        default="run",
    )
    ap.add_argument("--port", default=PORT_ID, help="Follower controller port, e.g. /dev/cu.usbmodem...")
    ap.add_argument("--camera-index", type=int, default=CAM_IDX)
    ap.add_argument("--arm", action="store_true", help="Explicitly permit motor torque/motion")
    ap.add_argument("--joint", default="shoulder_pan")
    ap.add_argument("--log", default="")
    ap.add_argument("--log-in", dest="log_in", default="")
    args = ap.parse_args()
    PORT_ID, CAM_IDX = args.port, args.camera_index
    if args.mode == "tune":
        return mode_tune()
    if args.mode == "analyze":
        return mode_analyze(args.log_in or args.log or "logs/run.csv")
    if args.mode in ("pose", "probe", "calib") and not args.arm:
        ap.error(f"--mode {args.mode} can move the robot and therefore requires the explicit --arm flag")
    cal = load_calibration(ROBOT_NAME)
    bus = connect_bus(cal)
    try:
        if args.mode == "inspect":
            mode_inspect(bus)
        elif args.mode == "pose":
            mode_pose(bus)
        elif args.mode == "probe":
            mode_probe(bus, args.joint)
        elif args.mode == "calib":
            mode_calib(bus)
        else:
            log = args.log
            if log:
                Path("logs").mkdir(exist_ok=True)
                log = str(Path("logs") / Path(log).name)
            run_loop(bus, log or None, autonomous_motion=args.arm)
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=True)


if __name__ == "__main__":
    main()
