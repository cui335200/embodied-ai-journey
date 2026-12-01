import numpy as np
import mujoco
from se3 import se3_exp

MODEL_PATH = "/home/cui/projects/mujoco_menagerie/franka_emika_panda/scene.xml"
screws = np.load("screws.npy")
M = np.load("M.npy")


def fk_poe(q):
    """输入 7 个关节角，输出末端 4x4 位姿"""
    T = np.eye(4)
    for S, theta in zip(screws, q):
        T = T @ se3_exp(S * theta)
    return T @ M


model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)
hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")

rng = np.random.default_rng(0)
errors = []
for _ in range(100):
    q = rng.uniform(-1.5, 1.5, 7)
    data.qpos[:7] = q
    mujoco.mj_forward(model, data)

    p_true = data.xpos[hand_id]
    p_ours = fk_poe(q)[:3, 3]
    errors.append(np.linalg.norm(p_true - p_ours))

print("100 组随机关节角")
print("最大误差 =", max(errors))
print("平均误差 =", np.mean(errors))
