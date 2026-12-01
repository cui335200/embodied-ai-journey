import numpy as np
import mujoco

MODEL_PATH = "/home/cui/projects/mujoco_menagerie/franka_emika_panda/scene.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)
data.qpos[:] = 0.0
mujoco.mj_forward(model, data)

screws = []
for j in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
    if name is None or not name.startswith("joint"):
        continue
    body_id = model.jnt_bodyid[j]
    R = data.xmat[body_id].reshape(3, 3)
    p = data.xpos[body_id]
    w = R @ model.jnt_axis[j]
    q = p + R @ model.jnt_pos[j]
    v = -np.cross(w, q)
    screws.append(np.concatenate([v, w]))
    print(f"{name:8s} axis={np.round(w,3)} anchor={np.round(q,3)}")

hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
M = np.eye(4)
M[:3, :3] = data.xmat[hand_id].reshape(3, 3)
M[:3, 3] = data.xpos[hand_id]

np.save("screws.npy", np.array(screws))
np.save("M.npy", M)
print("screws shape =", np.array(screws).shape)
print("M =\n", np.round(M, 4))
