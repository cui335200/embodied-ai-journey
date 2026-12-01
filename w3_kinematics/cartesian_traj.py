import time
import numpy as np
import mujoco
import mujoco.viewer
from kin import fk, ik_position, ik_pose

MODEL_PATH = "/home/cui/projects/mujoco_menagerie/franka_emika_panda/scene.xml"

p_start = np.array([0.5, 0.0, 0.5])
p_end = np.array([0.5, 0.3, 0.7])
N = 60
T_total = 20.0

# 先对起点做位置解，拿到一个可行构型
q_init, _ = ik_position(p_start, np.zeros(7))
R_fix = fk(q_init)[:3, :3]

qs = []
q_prev = q_init
for t in np.linspace(0.0, 1.0, N):
    p_target = p_start + t * (p_end - p_start)
    T_target = np.eye(4)
    T_target[:3, :3] = R_fix
    T_target[:3, 3] = p_target
    q, _ = ik_pose(T_target, q_prev)
    q_prev = q
    qs.append(q)

qs = np.array(qs)

pts = np.array([fk(q)[:3, 3] for q in qs])
d = (p_end - p_start) / np.linalg.norm(p_end - p_start)
dev = [np.linalg.norm((p - p_start) - np.dot(p - p_start, d) * d) for p in pts]

print(f"偏离直线最大距离: {max(dev):.2e} m")
print(f"起点误差: {np.linalg.norm(pts[0] - p_start):.2e}")
print(f"终点误差: {np.linalg.norm(pts[-1] - p_end):.2e}")

dt = T_total / (N - 1)
vel = np.diff(qs, axis=0) / dt
max_vel = np.abs(vel).max(axis=0)

print(f"\n总时长 {T_total}s")
for i, v in enumerate(max_vel):
    limit = 2.175 if i < 4 else 2.61
    flag = "   <-- 超限!" if v > limit else ""
    print(f"  joint{i+1}: {v:6.3f}   限值 {limit}{flag}")

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    t0 = time.time()
    for k, q in enumerate(qs):
        target = t0 + k * dt
        now = time.time()
        if target > now:
            time.sleep(target - now)
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
        viewer.sync()
    time.sleep(0.5)
