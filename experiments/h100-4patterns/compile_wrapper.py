#!/usr/bin/env python3
"""Optional BF16 backbone compilation, delegating startup to the pinned launcher."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

COMPILE_MODES = ("off", "default", "reduce-overhead", "max-autotune")
TARGETS = ("vision_backbone", "language_model")


def collect_libero_prompts(suite_name):
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[suite_name]()
    return list(dict.fromkeys(str(suite.get_task(i).language) for i in range(suite.n_tasks)))


def make_dummy_observation(image_size=256):
    import numpy as np
    return {
        "agentview_image": np.zeros((image_size, image_size, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": np.zeros((image_size, image_size, 3), dtype=np.uint8),
        "robot0_eef_pos": np.zeros(3, dtype=np.float32),
        "robot0_eef_quat": np.array([0., 0., 0., 1.], dtype=np.float32),
        "robot0_gripper_qpos": np.zeros(2, dtype=np.float32),
    }


def apply_torch_compile(backend, compile_mode="off", *, prewarm_prompts=None,
                        dummy_obs=None, torch_module=None):
    """Compile the __call__ paths reached by predict_action, keeping the head eager.

    torch.compile(VLA) alone does not wrap its directly called predict_action.
    Graph breaks are allowed by PyTorch; prewarm completion does not prove speedup.
    """
    if compile_mode not in COMPILE_MODES:
        raise ValueError(f"Unsupported compile mode: {compile_mode}")
    info = dict(compilation="disabled", compile_mode="off", compiled_targets=[],
                prewarm_prompt_count=0, prewarm_wall_s=0., action_head_compilation="eager")
    if compile_mode == "off":
        return info  # No torch import or prediction in OFF mode.
    prompts = list(prewarm_prompts or [])
    if not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts):
        raise ValueError("Compilation requires non-empty LIBERO prewarm prompts")
    if not callable(getattr(backend, "synchronize", None)):
        raise ValueError("A synchronize callback is required for completed prewarm")
    model = backend.parts[0]
    if bool(getattr(model, "is_loaded_in_4bit", False)):
        raise ValueError("Compilation is supported for BF16 only; use off for 4bit")
    for target in TARGETS:
        if not callable(getattr(model, target, None)):
            raise ValueError(f"Missing callable backend.parts[0].{target}")
    if torch_module is None:
        import torch as torch_module
    start = time.perf_counter()
    # Wrapping the forward method preserves module attributes/state_dict paths used
    # by the official predict_action implementation and checkpoint diagnostics.
    for target in TARGETS:
        module = getattr(model, target)
        module.forward = torch_module.compile(module.forward, mode=compile_mode, fullgraph=False)
    wrap_wall = time.perf_counter() - start
    start = time.perf_counter()
    obs = dummy_obs if dummy_obs is not None else make_dummy_observation()
    from beyond_eval.serving.protocol import validate_actions
    for prompt in prompts:
        validate_actions(backend.predict(obs, prompt), 8)
        backend.synchronize()
    info.update(compilation=f"torch.compile({compile_mode})", compile_mode=compile_mode,
                compiled_targets=[f"parts[0].{n}.forward" for n in TARGETS],
                fullgraph=False, graph_breaks_possible=True,
                compile_wrap_wall_s=wrap_wall, prewarm_wall_s=time.perf_counter()-start,
                prewarm_prompt_count=len(prompts),
                prewarm_prompts_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
                prewarm_input="synthetic raw LIBERO observation, all suite prompts",
                speedup_verified=False)
    return info


@contextmanager
def preserved_rng(torch):
    """Prewarm must not consume the RNG stream used by the experiment."""
    import numpy as np
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[0]):
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def augment_metadata(metadata, compile_info):
    """Update the same dict subsequently used by the server handshake."""
    metadata.update(compile_info)
    metadata["compile_wrapper_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    metadata["compile_cache_paths"] = {name: os.environ.get(name) for name in
                                       ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")}
    metadata.pop("contract_sha256", None)
    metadata["contract_sha256"] = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--precision", choices=("4bit", "bf16"), default="bf16")
    p.add_argument("--suite", choices=("libero_spatial",), default="libero_spatial")
    p.add_argument("--compile-mode", choices=COMPILE_MODES, default="off")
    p.add_argument("--prewarm-suite", choices=("none", "libero_spatial"))
    p.add_argument("--gpu-authorized", action="store_true")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--load-only", action="store_true")
    p.add_argument("--observation", type=Path)
    args = p.parse_args(argv)
    if args.compile_mode != "off" and (args.precision != "bf16" or args.prewarm_suite == "none"):
        p.error("compile ON requires BF16 and libero_spatial prewarm")
    if args.compile_mode == "off" and args.prewarm_suite == "libero_spatial":
        p.error("compile OFF does not prewarm; omit --prewarm-suite or use none")
    return args


def main(argv=None):
    args = parse_args(argv)
    repo = args.repo.resolve()
    # Resolve paths before changing cwd for official OFT's relative source lookup.
    manifest, output = args.manifest.resolve(), args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    launcher = repo / "tools/h100/serve_oft.py"
    if not launcher.is_file():
        raise FileNotFoundError(launcher)
    original_path, original_cwd = sys.path[:], Path.cwd()
    try:
        sys.path[:0] = [str(repo / "tools/h100"), str(repo / "openvla-oft")]
        spec = importlib.util.spec_from_file_location("_h100_original_launcher", launcher)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        authorized = args.gpu_authorized or os.environ.get("H100_GPU_AUTHORIZED") == "YES"
        # Retain the original fail-closed, exactly-one-GPU requirement.
        module.require_gpu_authorization(authorized)
        forwarded = [str(launcher), "--manifest", str(manifest), "--output-dir", str(output),
                     "--precision", args.precision, "--seed", str(args.seed),
                     "--host", args.host, "--port", str(args.port), "--gpu-authorized"]
        if args.load_only:
            forwarded.append("--load-only")
        if args.observation:
            forwarded += ["--observation", str(args.observation.resolve())]
        info = apply_torch_compile(None, "off")
        write_original = module.write_new

        def write_metadata(path, value):
            if Path(path).name == "policy_metadata.json":
                augment_metadata(value, info)
            return write_original(path, value)

        os.chdir(repo / "openvla-oft")
        with patch.object(sys, "argv", forwarded), patch.object(module, "write_new", write_metadata):
            if args.compile_mode == "off":
                module.main()
            else:
                from beyond_eval.serving import backends
                original_backend = backends.OpenVLA

                def compiled_backend(config):
                    import torch
                    backend = original_backend(config)
                    backend.synchronize = torch.cuda.synchronize
                    prompts = collect_libero_prompts("libero_spatial")
                    with preserved_rng(torch):
                        info.update(apply_torch_compile(backend, args.compile_mode,
                                                        prewarm_prompts=prompts))
                    return backend

                with patch.object(backends, "OpenVLA", compiled_backend):
                    module.main()
    finally:
        os.chdir(original_cwd)
        sys.path[:] = original_path
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
