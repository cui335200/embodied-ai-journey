# W3–W4: 机械臂运动学与轨迹

## 文件
- `se3.py` —— SO(3)/SE(3) 指数映射与对数映射
- `extract_screws.py` —— 从 MuJoCo 提取 7 根螺旋轴
- `kin.py` —— fk() / ik_position() / ik_pose()
- `test_se3.py` —— SE(3) 自检
- `cartesian_traj.py` —— 笛卡尔直线轨迹 + 速度检查 + MuJoCo 播放

## 结果
- 正运动学 vs MuJoCo `mj_kinematics`：最大误差 7.2e-16 m
- 逆运动学：100/100 收敛，最大误差 2.3e-09 m
- 直线轨迹偏离：< 1e-16 m

## 关键发现
- 只约束位置时 joint7 速度 54 rad/s（冗余 DOF 乱跳）
- 加入姿态约束后 joint7 降到 0.36 rad/s
- 全姿态约束下最短可行执行时间 20 s（更短会触及关节限速）

## 方法
T(θ) = e^{[S₁]θ₁} · e^{[S₂]θ₂} · … · e^{[S₇]θ₇} · M
