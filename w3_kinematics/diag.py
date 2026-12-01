import mujoco

p = "/home/cui/projects/mujoco_menagerie/franka_emika_panda/scene.xml"
m = mujoco.MjModel.from_xml_path(p)

print("njnt =", m.njnt, " nq =", m.nq, " nv =", m.nv, " nu =", m.nu)
print()
for j in range(m.njnt):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
    print(f"{j:2d}  {str(name):16s} qposadr={m.jnt_qposadr[j]}  dofadr={m.jnt_dofadr[j]}")
