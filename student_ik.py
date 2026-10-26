import numpy as np

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def inverse_kinematics(target):
    target = np.asarray(target, dtype=float)
    if target.shape != (3,):
        raise ValueError("target must have shape (3,)")

    empty_q = {name: 0.0 for name in JOINT_NAMES}
    if not np.all(np.isfinite(target)):
        return empty_q, False

    X, Y, Z = target

    l1, l2, l3, l4 = 0.0388353, 0.0624, 0.0303992, 0.0542
    l5, l6, l7 = 0.11257, 0.0280, 0.1349
    tool_length = 0.1615
    la = np.hypot(l5, l6)
    beta = np.arctan2(l5, l6)
    tolerance = 1e-12

    dx = X - l1
    rho = np.hypot(dx, Y)
    if rho <= tolerance:
        return empty_q, False
    theta1 = np.arctan2(-Y, dx)

    r = rho - l3
    h = Z + tool_length - l2 - l4
    P = np.hypot(r, h)

    if P <= tolerance or P < abs(la - l7) - tolerance or P > la + l7 + tolerance:
        return empty_q, False

    cos_alpha = (la**2 + l7**2 - P**2) / (2.0 * la * l7)
    cos_gamma = (la**2 + P**2 - l7**2) / (2.0 * la * P)
    if abs(cos_alpha) > 1.0 + tolerance or abs(cos_gamma) > 1.0 + tolerance:
        return empty_q, False

    alpha = np.arccos(np.clip(cos_alpha, -1.0, 1.0))
    gamma = np.arccos(np.clip(cos_gamma, -1.0, 1.0))
    delta = np.arctan2(h, r)

    theta3 = np.pi - beta - alpha
    theta2 = beta - gamma - delta

    theta4 = np.pi / 2.0 - theta2 - theta3
    theta5 = 0.0

    angles = (theta1, theta2, theta3, theta4, theta5)
    if not np.all(np.isfinite(angles)):
        return empty_q, False

    q = {name: float(angle) for name, angle in zip(JOINT_NAMES, angles)}
    return q, True
