import time
import numpy as np
import mujoco
import mujoco.viewer

MODEL_PATH = "/home/cui/projects/mujoco_menagerie/franka_emika_panda/scene.xml"

COMPENSATE = True        # ★ 先 False 跑一次，再改 True 跑一次

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

print(f"nu = {model.nu}, nv = {model.nv}, nq = {model.nq}")
print(f"timestep = {model.opt.timestep}")

q_home = np.array([0.0, -0.3, 0.0, -1.8, 0.0, 1.6, 0.8])
data.qpos[:7] = q_home
data.qpos[7:] = 0.0
mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while data.time < 5.0 and viewer.is_running():
        # 把自带的位控器「目标 = 当前」，让它不出力
        data.ctrl[:] = data.qpos[:model.nu]

        if COMPENSATE:
            data.qfrc_applied[:7] = data.qfrc_bias[:7]
        else:
            data.qfrc_applied[:7] = 0.0

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)

    drift = np.abs(data.qpos[:7] - q_home)
    print(f"COMPENSATE = {COMPENSATE}")
    print(f"5 秒后各关节漂移 (rad): {np.round(drift, 4)}")
    print(f"最大漂移 = {drift.max():.4f} rad")

    while viewer.is_running():
        viewer.sync()
        time.sleep(0.02)
