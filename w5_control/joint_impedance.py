import time
import numpy as np
import mujoco
import mujoco.viewer

MODEL_PATH = "/home/cui/projects/mujoco_menagerie/franka_emika_panda/scene.xml"

KP = 80.0
KD = 0.5
GRAV_COMP = True

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

q_home = np.array([0.0, -0.3, 0.0, -1.8, 0.0, 1.6, 0.8])
q_des = np.array([0.4, -0.6, 0.2, -1.4, 0.3, 1.4, 0.5])

data.qpos[:7] = q_home
mujoco.mj_forward(model, data)

peak = np.zeros(7)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while data.time < 5.0 and viewer.is_running():
        data.ctrl[:] = data.qpos[:model.nu]

        q = data.qpos[:7].copy()
        dq = data.qvel[:7].copy()

        tau = KP * (q_des - q) - KD * dq
        if GRAV_COMP:
            tau = tau + data.qfrc_bias[:7]

        data.qfrc_applied[:7] = tau
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)

    err = q_des - data.qpos[:7]
    print(f"KP={KP}  KD={KD}  GRAV_COMP={GRAV_COMP}")
    print("稳态误差 (rad):", np.round(err, 4))
    print("最大稳态误差:", np.abs(err).max().round(4))

    while viewer.is_running():
        viewer.sync()
        time.sleep(0.02)
