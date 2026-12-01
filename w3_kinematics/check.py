import numpy as np
import mujoco
from se3 import se3_exp

P = "/home/cui/projects/mujoco_menagerie/franka_emika_panda/scene.xml"
screws = np.load("screws.npy")
M = np.load("M.npy")

np.set_printoptions(precision=4, suppress=True)
print("screws =\n", screws)
print("M =\n", M)

model = mujoco.MjModel.from_xml_path(P)
data = mujoco.MjData(model)
hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
print("hand_id =", hand)


def fk(q):
    T = np.eye(4)
    for S, t in zip(screws, q):
        T = T @ se3_exp(S * t)
    return T @ M


for q in ([0, 0, 0, 0, 0, 0, 0], [0.3, 0, 0, 0, 0, 0, 0], [0, 0.3, 0, 0, 0, 0, 0]):
    data.qpos[:] = 0
    data.qpos[:7] = q
    mujoco.mj_forward(model, data)
    print("q =", q)
    print("   true:", data.xpos[hand])
    print("   ours:", fk(np.array(q))[:3, 3])
