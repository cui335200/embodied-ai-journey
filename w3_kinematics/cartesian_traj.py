import time
import numpy as np
import mujoco
import mujoco.viewer
from kin import fk, ik_position

MODEL_PATH = "/home/cui/projects/mujoco_menagerie/franka_emika_panda/scene.xml"

p_start = np.array([0.5, 0.0, 0.5])
p_end = np.array([0.5, 0.3, 0.7])
N = 60

qs = []
q_prev = np.zeros(7)

for t in np.linspace(0.0, 1.0, N):
    p_target = p_start + t * (p_end - p_start)
    q, _ = ik_position(p_target, q_prev)
    #q_prev = q
    qs.append(q)

pts = np.array([fk(q)[:3, 3] for q in qs])
d = p_end - p_start
d = d / np.linalg.norm(d)
dev = [np.linalg.norm((p - p_start) - np.dot(p - p_start, d) * d) for p in pts]

print(f"轨迹点数: {N}")
print(f"偏离直线最大距离: {max(dev):.2e} m")
print(f"起点误差: {np.linalg.norm(pts[0] - p_start):.2e}")
print(f"终点误差: {np.linalg.norm(pts[-1] - p_end):.2e}")

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    for q in qs:
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
        viewer.sync()
        time.sleep(0.05)
    time.sleep(1.0)
