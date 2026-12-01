import numpy as np
from se3 import se3_exp, se3_log

xi = np.array([0.2, -0.1, 0.3, 0.3, -0.5, 0.8])
T = se3_exp(xi)

print("T =")
print(T)
print("最后一行 =", T[3])
print("R^T R =")
print(T[:3, :3].T @ T[:3, :3])
print("det R =", np.linalg.det(T[:3, :3]))
print("log(exp(xi)) =", se3_log(T))
