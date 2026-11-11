
import pickle
import time

import numpy as np
import torch

from experiments.robot.libero.run_libero_eval import (
    GenerateConfig,
    initialize_model,
)
from experiments.robot.openvla_utils import get_vla_action


def main():
    # 1. VLAモデルの設定
    cfg = GenerateConfig(
        pretrained_checkpoint=(
            "moojink/openvla-7b-oft-finetuned-libero-spatial"
        ),
        task_suite_name="libero_spatial",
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

    print("GPU:", torch.cuda.get_device_name(0))

    free, total = torch.cuda.mem_get_info()

    print(f"GPU Total: {total / 1024**3:.2f} GiB")
    print(f"GPU Free: {free / 1024**3:.2f} GiB")

    # 2. モデル読み込み
    print("Loading OpenVLA-OFT...")

    (
        model,
        action_head,
        proprio_projector,
        noisy_action_projector,
        processor,
    ) = initialize_model(cfg)

    print("Model loaded successfully")

    # 3. サンプル観測データ
    sample_path = (
        "experiments/robot/libero/"
        "sample_libero_spatial_observation.pkl"
    )

    with open(sample_path, "rb") as f:
        observation = pickle.load(f)

    print("Instruction:", observation["task_description"])

    # 4. ウォームアップ + 30回計測
    latencies = []

    torch.cuda.reset_peak_memory_stats()

    for i in range(33):

        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            actions = get_vla_action(
                cfg,
                model,
                processor,
                observation,
                observation["task_description"],
                action_head,
                proprio_projector,
                noisy_action_projector,
            )

        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000

        if i >= 3:
            latencies.append(elapsed_ms)
            label = "MEASURE"
        else:
            label = "WARMUP"

        print(
            f"[{label}] Iteration {i+1}/33: "
            f"{elapsed_ms:.2f} ms"
        )

    # 5. 行動チャンク
    actions = np.asarray(actions)

    print("\n=== Generated Action Chunk ===")
    print("Shape:", actions.shape)
    print(actions)

    # 6. 推論性能の統計
    print("\n=== Inference Benchmark ===")
    print(f"Mean:   {np.mean(latencies):.2f} ms")
    print(f"Median: {np.median(latencies):.2f} ms")
    print(f"P95:    {np.percentile(latencies, 95):.2f} ms")
    print(f"Min:    {np.min(latencies):.2f} ms")
    print(f"Max:    {np.max(latencies):.2f} ms")

    print(
        "Peak allocated GPU memory:",
        round(
            torch.cuda.max_memory_allocated() / 1024**3, 2
        ),
        "GiB"
    )


if __name__ == "__main__":
    main()
