import numpy as np


def so3_hat(w):
    return np.array([
        [0.0,    -w[2],  w[1]],
        [w[2],    0.0,  -w[0]],
        [-w[1],   w[0],   0.0],
    ])


def so3_exp(w):
    theta = np.linalg.norm(w)
    W = so3_hat(w)
    if theta < 1e-10:
        return np.eye(3) + W
    return (np.eye(3)
            + (np.sin(theta) / theta) * W
            + ((1 - np.cos(theta)) / theta ** 2) * (W @ W))


def so3_log(R):
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-10:
        return np.zeros(3)
    if abs(theta - np.pi) < 1e-6:
        A = (R + np.eye(3)) / 2.0
        k = int(np.argmax(np.diag(A)))
        axis = A[:, k] / np.linalg.norm(A[:, k])
        return theta * axis
    w_hat = (R - R.T) * theta / (2.0 * np.sin(theta))
    return np.array([w_hat[2, 1], w_hat[0, 2], w_hat[1, 0]])


def _G(w):
    """se3 的平移耦合矩阵，注意系数里的 theta 只出现在分母"""
    theta = np.linalg.norm(w)
    if theta < 1e-10:
        return np.eye(3)
    u = so3_hat(w) / theta          # 单位反对称矩阵
    return (np.eye(3)
            + ((1 - np.cos(theta)) / theta) * u
            + ((theta - np.sin(theta)) / theta) * (u @ u))


def se3_exp(xi):
    v = np.asarray(xi[:3], dtype=float)
    w = np.asarray(xi[3:], dtype=float)
    T = np.eye(4)
    T[:3, :3] = so3_exp(w)
    T[:3, 3] = _G(w) @ v
    return T


def se3_log(T):
    R = T[:3, :3]
    p = T[:3, 3]
    w = so3_log(R)
    if np.linalg.norm(w) < 1e-10:
        return np.concatenate([p, np.zeros(3)])
    v = np.linalg.solve(_G(w), p)
    return np.concatenate([v, w])
