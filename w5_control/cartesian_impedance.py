import time
import numpy as np
import mujoco
import mujoco.viewer

MODEL_PATH = "/home/cui/projects/mujoco_menagerie/franka_emika_panda/scene.xml"

KP = 60.0
KD = 60.0
F_EXT = 8.0
TAU_FB_MAX = 30.0          # 只限制反馈项

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
model.actuator_gainprm[:, :] = 0.0
model.actuator_biasprm[:, :] = 0.0
data = mujoco.MjData(model)
hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")

data.qpos[:7] = [0.0, -0.3, 0.0, -1.8, 0.0, 1.6, 0.8]
mujoco.mj_forward(model, data)

p_des = np.array([0.46, 0.0, 0.62])

jacp = np.zeros((3, model.nv))
jacr = np.zeros((3, model.nv))
ts, ps = [], []

with mujoco.viewer.launch_passive(model, data) as viewer:
    while data.time < 10.0 and viewer.is_running():
        mujoco.mj_jacBody(model, data, jacp, jacr, hand)
        Jp = jacp[:, :7].copy()

        p = data.xpos[hand].copy()
        pdot = Jp @ data.qvel[:7]

        F = KP * (p_des - p) - KD * pdot

        tau_fb = Jp.T @ F - 3.0 * data.qvel[:7]
        tau_fb = np.clip(tau_fb, -TAU_FB_MAX, TAU_FB_MAX)
        tau = tau_fb + data.qfrc_bias[:7]

        data.ctrl[:] = data.qpos[:model.nu]
        data.qfrc_applied[:7] = tau

        if data.time > 5.0:
            data.xfrc_applied[hand, :3] = [0.0, 0.0, -F_EXT]
        else:
            data.xfrc_applied[hand, :3] = [0.0, 0.0, 0.0]

        mujoco.mj_step(model, data)
        viewer.sync()

        ts.append(data.time)
        ps.append(p)
        time.sleep(model.opt.timestep)

t = np.array(ts)
P = np.array(ps)

m1 = (t > 3.5) & (t < 5.0)
m2 = t > 9.5

p0 = P[m1].mean(axis=0)
p1 = P[m2].mean(axis=0)

print(f"KP={KP}  KD={KD}  外力={F_EXT}N")
print(f"无外力末端: {np.round(p0, 4)}  误差 {np.linalg.norm(p0 - p_des):.2e} m")
print(f"有外力末端: {np.round(p1, 4)}  误差 {np.linalg.norm(p1 - p_des):.4f} m")
print(f"下沉量:       {abs(p1[2] - p0[2]):.4f} m")
print(f"理论 F/Kp:    {F_EXT / KP:.4f} m")

print("\n=== 静止时的力矩平衡 ===")
print("qvel:        ", np.round(data.qvel[:7], 6))
print("qfrc_passive:", np.round(data.qfrc_passive[:7], 4))
print("qfrc_bias:   ", np.round(data.qfrc_bias[:7], 4))
print("qfrc_applied:", np.round(data.qfrc_applied[:7], 4))
print("qfrc_actuator:", np.round(data.qfrc_actuator[:7], 4))
print("qfrc_constraint:", np.round(data.qfrc_constraint[:7], 4))
print("末端误差向量:", np.round(p_des - p1, 4))
