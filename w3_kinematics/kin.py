import os
import numpy as np
from scipy.optimize import least_squares
from se3 import se3_exp, so3_log

_DIR = os.path.dirname(os.path.abspath(__file__))
SCREWS = np.load(os.path.join(_DIR, "screws.npy"))
M = np.load(os.path.join(_DIR, "M.npy"))


def fk(q):
    T = np.eye(4)
    for S, th in zip(SCREWS, q):
        T = T @ se3_exp(S * th)
    return T @ M


def ik_position(target, q0, max_iter=200):
    def residual(q):
        return fk(q)[:3, 3] - np.asarray(target)
    sol = least_squares(residual, q0, bounds=(-2.9, 2.9), max_nfev=max_iter)
    return sol.x, sol.cost


def ik_pose(T_target, q0, max_iter=300, rot_weight=0.3):
    p_t = np.asarray(T_target[:3, 3], dtype=float)
    R_t = np.asarray(T_target[:3, :3], dtype=float)

    def residual(q):
        T = fk(q)
        e_pos = T[:3, 3] - p_t
        e_rot = so3_log(R_t @ T[:3, :3].T)
        return np.concatenate([e_pos, rot_weight * e_rot])

    sol = least_squares(residual, q0, bounds=(-2.9, 2.9), max_nfev=max_iter)
    return sol.x, sol.cost
