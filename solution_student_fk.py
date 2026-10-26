import numpy as np


JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)


l1 = 0.0388
l2 = 0.0624
l3 = 0.0304
l4 = 0.0542
l5 = 0.1126
l6 = 0.0280
l7 = 0.1349
l8 = 0.0611
l9 = 0.1004

ALPHA_PAN_TO_LIFT = -np.pi / 2
ALPHA_WRIST_FLEX_TO_ROLL = np.pi / 2


def dh_transform(theta, d, a, alpha):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)

    T = np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])
    return T


def forward_kinematics(q):


    q1 = -q["shoulder_pan"]
    q2 = q["shoulder_lift"]
    q3 = q["elbow_flex"]
    q4 = q["wrist_flex"]
    q5 = q["wrist_roll"]

    dh_table = [
        (0.0, l2, l1, 0.0),                       # base -> F0 (fixed)
        (q1,  l4, l3, ALPHA_PAN_TO_LIFT),          # shoulder_pan
        (q2,  0.0, l5, 0.0),                       # shoulder_lift
        (q3,  0.0, l6 + l7, 0.0),                  # elbow_flex
        (q4,  0.0, l8, ALPHA_WRIST_FLEX_TO_ROLL),  # wrist_flex
        (0.0, l9, 0.0, 0.0),                       # wrist_roll
    ]

    T = np.eye(4)
    for theta, d, a, alpha in dh_table:
        T = T @ dh_transform(theta, d, a, alpha)

    c, s = np.cos(-np.pi / 2), np.sin(-np.pi / 2)
    R_tool = np.array([
        [ c, 0.0,  s],
        [0.0, 1.0, 0.0],
        [-s, 0.0,  c],
    ])
    T_tool = np.eye(4)
    T_tool[0:3, 0:3] = R_tool
    T = T @ T_tool

    cq, sq = np.cos(q5), np.sin(q5)
    R_roll = np.array([
        [cq, -sq, 0.0],
        [sq,  cq, 0.0],
        [0.0, 0.0, 1.0],
    ])
    T_roll = np.eye(4)
    T_roll[0:3, 0:3] = R_roll
    T = T @ T_roll

    p = T[0:3, 3]
    R = T[0:3, 0:3]

    return p, R