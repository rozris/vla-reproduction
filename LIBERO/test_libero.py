
import os

# MuJoCoの描画方式を指定する（インポートより前）
os.environ["MUJOCO_GL"] = "osmesa"

import numpy as np
from PIL import Image

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def main():
    # 1. タスクセットを選択
    suite_name = "libero_spatial"
    task_id = 0

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)

    print("Task:", task.name)
    print("Instruction:", task.language)

    # 2. BDDLファイルの場所
    bddl_path = os.path.join(
        get_libero_path("bddl_files"),
        task.problem_folder,
        task.bddl_file
    )

    # 3. MuJoCo環境を作成
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=256,
        camera_widths=256
    )

    try:
        env.seed(0)
        env.reset()

        # 4. 評価用の初期状態を設定
        init_states = suite.get_task_init_states(task_id)
        obs = env.set_init_state(init_states[0])

        # ===== VLAモデル用の入力データを確認 =====
        from robosuite.utils.transform_utils import quat2axisangle

        # カメラ画像（モデル側の前処理に合わせ180度回転）
        front_image = obs["agentview_image"][::-1, ::-1].copy()
        wrist_image = obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()

        Image.fromarray(front_image).save("vla_front.png")
        Image.fromarray(wrist_image).save("vla_wrist.png")

        # 手先の位置、姿勢、グリッパー状態を結合
        robot_state = np.concatenate([
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"].copy()),
            obs["robot0_gripper_qpos"]
        ])

        print("\n=== VLA Input ===")
        print("Task instruction:", task.language)
        print("Front camera:", front_image.shape)
        print("Wrist camera:", wrist_image.shape)
        print("Robot state:", robot_state)
        print("Robot state shape:", robot_state.shape)

        # 5. 観測データの項目を確認
        print("Observation keys:")
        for key in obs.keys():
            print(" ", key)

        # 6. ロボットのカメラ画像を保存
        image = obs["agentview_image"]
        Image.fromarray(np.flipud(image)).save(
            "libero_initial.png"
        )

        print("Saved: libero_initial.png")

        # 7. テスト用の行動を与える
        action = np.array(
            [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
        )

        for step in range(30):
            obs, reward, done, info = env.step(action)

            print(
                f"Step={step}, "
                f"Reward={reward}, "
                f"Done={done}"
            )

        # 8. 行動後の画像を保存
        image = obs["agentview_image"]
        Image.fromarray(np.flipud(image)).save(
            "libero_after.png"
        )

        print("Saved: libero_after.png")

    finally:
        env.close()


if __name__ == "__main__":
    main()
