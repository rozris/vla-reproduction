
import mujoco

# 1. ロボットモデルをXMLで定義
xml = """
<mujoco model="pendulum">
    <option timestep="0.002" gravity="0 0 -9.81"/>

    <worldbody>
        <body name="arm" pos="0 0 1">
            <joint name="hinge"
                   type="hinge"
                   axis="0 1 0"
                   damping="0.1"/>

            <geom type="capsule"
                  fromto="0 0 0 0 0 -0.5"
                  size="0.03"
                  mass="0.5"/>
        </body>
    </worldbody>

    <actuator>
        <motor joint="hinge" gear="1"/>
    </actuator>
</mujoco>
"""

# 2. XMLからモデルを作成
model = mujoco.MjModel.from_xml_string(xml)

# 3. シミュレーション状態を作成
data = mujoco.MjData(model)

# 4. 初期角度を設定（単位：rad）
data.qpos[0] = 0.4

# 5. モーターへの入力トルク
data.ctrl[0] = 0.0

# 6. 物理シミュレーションを進める
for step in range(201):
    if step % 50 == 0:
        print(
            f"time={data.time:.3f}, "
            f"angle={data.qpos[0]:.3f}, "
            f"velocity={data.qvel[0]:.3f}"
        )

    if step < 200:
        mujoco.mj_step(model, data)
