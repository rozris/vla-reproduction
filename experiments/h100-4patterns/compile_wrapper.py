#!/usr/bin/env python3
"""Optional torch.compile wrapper for OpenVLA-OFT (Beyond LLM Serving Table 5).

Kept strictly separate from ``tools/h100/serve_oft.py`` so compilation can be
toggled ON/OFF via ``--compile-mode`` without altering existing baselines.

Paper Table 5 (ASPLOS '27):
  - OpenVLA-OFT backbone: ``torch.compile(..., mode="max-autotune")``
  - Includes prewarm for variable-length LIBERO task prompts before serving.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Optional

COMPILE_MODES = ("off", "default", "reduce-overhead", "max-autotune")


def collect_libero_prompts(suite_name: str) -> list[str]:
    """Return task language descriptions for a LIBERO suite (for prewarm)."""
    if suite_name == "none":
        return []
    from libero.libero import benchmark  # type: ignore

    bench_dict = benchmark.get_benchmark_dict()
    suites = (
        ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
        if suite_name == "all"
        else [suite_name]
    )
    prompts: list[str] = []
    for name in suites:
        suite = bench_dict[name]()
        for task_id in range(suite.n_tasks):
            desc = str(suite.get_task(task_id).language)
            if desc not in prompts:
                prompts.append(desc)
    return prompts


def make_dummy_observation(image_size: int = 256) -> dict:
    """Create a finite dummy raw LIBERO observation for prompt prewarming."""
    import numpy as np

    return {
        "agentview_image": np.zeros((image_size, image_size, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": np.zeros((image_size, image_size, 3), dtype=np.uint8),
        "robot0_eef_pos": np.zeros((3,), dtype=np.float32),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "robot0_gripper_qpos": np.zeros((2,), dtype=np.float32),
    }


def apply_torch_compile(
    backend,
    compile_mode: str = "off",
    *,
    prewarm_prompts: Optional[Iterable[str]] = None,
    dummy_obs: Optional[dict] = None,
    torch_module=None,
) -> dict:
    """Apply torch.compile to OpenVLA-OFT backbone when enabled, else no-op.

    Returns a JSON-serializable summary dict for ``policy_metadata.json``.
    """
    if compile_mode not in COMPILE_MODES:
        raise ValueError(f"Unsupported compile_mode={compile_mode!r}; expected one of {COMPILE_MODES}")

    if compile_mode == "off":
        return {
            "compilation": "disabled",
            "compile_mode": "off",
            "compiled_target": None,
            "prewarm_prompt_count": 0,
            "prewarm_wall_s": 0.0,
        }

    torch = torch_module
    if torch is None:
        import torch as _torch  # type: ignore

        torch = _torch

    if not hasattr(backend, "vla"):
        raise AttributeError("OpenVLA backend does not expose `.vla` backbone for torch.compile")

    t0 = time.perf_counter()
    backend.vla = torch.compile(backend.vla, mode=compile_mode)
    compile_wrap_s = time.perf_counter() - t0

    prompts = list(prewarm_prompts or [])
    prewarm_t0 = time.perf_counter()
    if prompts:
        obs = dummy_obs if dummy_obs is not None else make_dummy_observation()
        for prompt in prompts:
            backend.predict(obs, prompt)
            sync = getattr(backend, "synchronize", None)
            if callable(sync):
                sync()
    prewarm_wall_s = time.perf_counter() - prewarm_t0

    return {
        "compilation": f"torch.compile({compile_mode})",
        "compile_mode": compile_mode,
        "compiled_target": "backend.vla",
        "compile_wrap_wall_s": round(compile_wrap_s, 6),
        "prewarm_prompt_count": len(prompts),
        "prewarm_wall_s": round(prewarm_wall_s, 6),
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Launch OpenVLA-OFT WebSocket server with optional Table-5 torch.compile."
    )
    p.add_argument("--repo", required=True, help="Path to pinned vla-reproduction checkout")
    p.add_argument("--manifest", required=True, help="Checkpoint manifest JSON (same as serve_oft.py)")
    p.add_argument("--precision", choices=("bf16", "4bit"), default="bf16")
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--gpu-authorized", action="store_true")
    p.add_argument(
        "--compile-mode",
        choices=COMPILE_MODES,
        default="off",
        help="ON/OFF switch for torch.compile on OpenVLA-OFT backbone (Paper Table 5: max-autotune).",
    )
    p.add_argument(
        "--prewarm-suite",
        choices=("none", "libero_spatial", "libero_object", "libero_goal", "libero_10", "all"),
        default=None,
        help="LIBERO suite whose task prompts are pre-warmed when compile-mode != off (default: --suite).",
    )
    p.add_argument("--load-only", action="store_true", help="Load, optionally compile/prewarm, write metadata, and exit.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if not args.gpu_authorized and os.environ.get("H100_GPU_AUTHORIZED") != "YES":
        raise RuntimeError("GPU authorization required (--gpu-authorized or H100_GPU_AUTHORIZED=YES)")

    repo = Path(args.repo).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(repo / "openvla-oft"))
    sys.path.insert(0, str(repo / "tools" / "h100"))

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    try:
        import tensorflow as tf  # type: ignore

        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass

    import torch  # type: ignore
    from beyond_eval.serving import backends, server  # type: ignore

    manifest = json.loads(Path(args.manifest).read_text())
    checkpoint = manifest.get("local_dir") or manifest.get("checkpoint_dir") or manifest.get("model_id")
    if not checkpoint:
        raise RuntimeError(f"Could not resolve checkpoint path from manifest: {args.manifest}")

    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 requested but torch.cuda.is_bf16_supported() is False")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = SimpleNamespace(
        checkpoint=str(checkpoint),
        suite=args.suite,
        load_in_4bit=(args.precision == "4bit"),
        seed=args.seed,
    )
    backend = backends.OpenVLA(cfg)
    backend.synchronize = torch.cuda.synchronize
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    prewarm_suite = args.prewarm_suite
    if prewarm_suite is None:
        prewarm_suite = args.suite if args.compile_mode != "off" else "none"
    prompts = collect_libero_prompts(prewarm_suite) if args.compile_mode != "off" else []

    compile_info = apply_torch_compile(
        backend,
        args.compile_mode,
        prewarm_prompts=prompts,
    )

    metadata = {
        "model": "openvla_oft",
        "suite": args.suite,
        "checkpoint": str(checkpoint),
        "precision": args.precision,
        "load_in_4bit": args.precision == "4bit",
        "seed": args.seed,
        "chunk_size": 8,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        **compile_info,
    }
    (out_dir / "policy_metadata.json").write_text(json.dumps(metadata, indent=2))

    if args.load_only:
        print(json.dumps(metadata, indent=2))
        return 0

    server.serve(backend, metadata, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
