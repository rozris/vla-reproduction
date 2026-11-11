
import os

# MuJoCoの描画方式（ライブラリ読み込み前に設定）
os.environ["MUJOCO_GL"] = "osmesa"

import csv
import time
from pathlib import Path

import torch
from libero.libero import benchmark

from experiments.robot.libero.run_libero_eval import (
    GenerateConfig,
    initialize_model,
    run_task,
)
from experiments.robot.robot_utils import (
    get_image_resize_size,
    set_seed_everywhere,
)


# =========================================
# 実験設定：ここを変更してタスク数を調整
# =========================================

TASK_SUITE = "libero_spatial"

NUM_TASKS = 10
TRIALS_PER_TASK = 1

CHECKPOINT = (
    "moojink/openvla-7b-oft-finetuned-libero-spatial"
)

OUTPUT_DIR = Path("evaluation_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    # 1. OpenVLA-OFT設定
    cfg = GenerateConfig(
        pretrained_checkpoint=CHECKPOINT,
        task_suite_name=TASK_SUITE,
        num_trials_per_task=TRIALS_PER_TASK,
        use_l1_regression=True,
        use_diffusion=False,
        use_film=False,
        num_images_in_input=2,
        use_proprio=True,
        load_in_8bit=False,
        load_in_4bit=True,
        center_crop=True,
        num_open_loop_steps=8,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPUが認識されていません")

    set_seed_everywhere(cfg.seed)

    print("GPU:", torch.cuda.get_device_name(0))

    # 2. モデルロード（全タスクで使い回す）
    print("\nLoading OpenVLA-OFT...", flush=True)

    start_load = time.perf_counter()

    (
        model,
        action_head,
        proprio_projector,
        noisy_action_projector,
        processor,
    ) = initialize_model(cfg)

    print(
        f"Model loaded in "
        f"{time.perf_counter() - start_load:.2f} seconds"
    )

    model.eval()

    if action_head is not None:
        action_head.eval()

    if proprio_projector is not None:
        proprio_projector.eval()

    # 3. LIBEROタスクセットを読み込む
    suite = benchmark.get_benchmark_dict()[TASK_SUITE]()
    resize_size = get_image_resize_size(cfg)

    task_count = min(NUM_TASKS, suite.n_tasks)

    print(f"\nTask suite: {TASK_SUITE}")
    print(f"Tasks: {task_count}")
    print(f"Trials per task: {TRIALS_PER_TASK}")

    # 4. CSVファイルを作成
    csv_path = OUTPUT_DIR / "libero_results.csv"

    total_episodes = 0
    total_successes = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as f:

        writer = csv.writer(f)

        writer.writerow([
            "task_id",
            "task_description",
            "episodes",
            "successes",
            "success_rate",
            "elapsed_sec",
        ])

        # 5. 複数タスクを順番に実行
        for task_id in range(task_count):

            task = suite.get_task(task_id)

            print("\n" + "=" * 65)
            print(f"TASK {task_id + 1}/{task_count}")
            print("Instruction:", task.language)
            print("=" * 65, flush=True)

            prev_episodes = total_episodes
            prev_successes = total_successes

            start_task = time.perf_counter()

            # VLAを使ってLIBEROを実行
            total_episodes, total_successes = run_task(
                cfg=cfg,
                task_suite=suite,
                task_id=task_id,
                model=model,
                resize_size=resize_size,
                processor=processor,
                action_head=action_head,
                proprio_projector=proprio_projector,
                noisy_action_projector=noisy_action_projector,
                total_episodes=total_episodes,
                total_successes=total_successes,
            )

            elapsed = time.perf_counter() - start_task

            # このタスクだけの結果
            episodes = total_episodes - prev_episodes
            successes = total_successes - prev_successes

            success_rate = (
                successes / episodes if episodes > 0 else 0
            )

            print("\n--- Task Result ---")
            print("Episodes:", episodes)
            print("Successes:", successes)
            print(f"Success rate: {success_rate * 100:.1f}%")
            print(f"Elapsed: {elapsed:.2f} sec")

            writer.writerow([
                task_id,
                task.language,
                episodes,
                successes,
                success_rate,
                elapsed,
            ])

            # 各タスク終了ごとにCSVへ反映
            f.flush()

    # 6. 最終結果
    final_rate = (
        total_successes / total_episodes
        if total_episodes > 0 else 0
    )

    print("\n" + "=" * 65)
    print("FINAL RESULTS")
    print("=" * 65)

    print("Total episodes:", total_episodes)
    print("Total successes:", total_successes)
    print(f"Overall success rate: {final_rate * 100:.1f}%")

    print(
        "Peak allocated GPU memory:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "GiB"
    )

    print("CSV:", csv_path.resolve())
    print("Videos:", (Path.cwd() / "rollouts").resolve())


if __name__ == "__main__":
    main()
