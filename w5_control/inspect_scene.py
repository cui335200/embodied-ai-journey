import numpy as np
import mujoco

P = "/home/cui/projects/mujoco_menagerie/franka_emika_panda/scene.xml"
m = mujoco.MjModel.from_xml_path(P)
d = mujoco.MjData(m)

print("=== 场景里的固定物体（方块/平面） ===")
for g in range(m.ngeom):
    t = m.geom_type[g]
    if t not in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE):
        continue
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
    print(f"geom {g:3d} {str(name):22s} body={str(bname):12s} "
          f"pos={np.round(m.geom_pos[g],3)} size={np.round(m.geom_size[g],3)}")

d.qpos[:7] = [0.0, -0.3, 0.0, -1.8, 0.0, 1.6, 0.8]
mujoco.mj_forward(m, d)
hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
print("\n=== 起始姿态 ===")
print("末端位置:", np.round(d.xpos[hand], 4))
