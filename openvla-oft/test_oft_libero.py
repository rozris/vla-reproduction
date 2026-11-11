
import os
os.environ["MUJOCO_GL"] = "osmesa"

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


def main():
    cfg = GenerateConfig(
        pretrained_checkpoint=(
            "moojink/openvla-7b-oft-finetuned-libero-spatial"
        ),
        task_suite_name="libero_spatial",
        num_trials_per_task=1,
        load_in_4bit=True,
        load_in_8bit=False,
        use_l1_regression=True,
        use_diffusion=False,
        use_film=False,
        num_images_in_input=2,
        use_proprio=True,
        center_crop=True,
        num_open_loop_steps=8,
    )

    set_seed_everywhere(cfg.seed)

    print("Loading model...", flush=True)

    (
        model,
        action_head,
        proprio_projector,
        noisy_action_projector,
        processor,
    ) = initialize_model(cfg)

    print("Model loaded.", flush=True)

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    resize_size = get_image_resize_size(cfg)

    print("Task:", suite.get_task(0).language, flush=True)

    episodes, successes = run_task(
        cfg=cfg,
        task_suite=suite,
        task_id=0,
        model=model,
        resize_size=resize_size,
        processor=processor,
        action_head=action_head,
        proprio_projector=proprio_projector,
        noisy_action_projector=noisy_action_projector,
    )

    print("\n=== Evaluation Result ===")
    print("Episodes:", episodes)
    print("Successes:", successes)
    print("GPU peak memory:",
          round(torch.cuda.max_memory_allocated()/1024**3, 2),
          "GiB")


if __name__ == "__main__":
    main()
