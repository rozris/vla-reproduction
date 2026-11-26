#!/usr/bin/env python3
"""Independent batch-1 policy benchmark, no env.step, server, or simulator creation.

One process per model/condition. Run on the explicitly allocated physical GPU1.
Real observations can be reused from existing NPZ; synthetic input is opt-in.
Stage timings instrument selected actual call paths, not identical to every paper
stage boundary. E2E is separately timed without internal synchronization hooks.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

PIN = "d1a5db35551d73de2f4b147588d287c25998fe11"
FEATURE = "f2736064dc7266d1e805b8567661f8ec932073aa"
UPSTREAM = {"gr00t_n16": "ead52833afbbf4243f8cd5e7664f48a94de03b19",
            "pi05": "215abfb217dbac7d5f1273282331b9b1866c0479",
            "cosmos_policy": "18a2accadf4e7a3531e56754102af5a24d2316da"}
CONDITIONS = {"openvla_oft": ("eager", "backbone"),
              "gr00t_n16": ("eager", "backbone", "head", "both"),
              "pi05": ("eager", "backbone", "head", "both"),
              "cosmos_policy": ("eager", "head")}
K = {"openvla_oft": 8, "gr00t_n16": 16, "pi05": 10, "cosmos_policy": 16}
PROMPT = "pick up the black bowl between the plate and the ramekin and place it on the plate"


def git_clean(path, expected):
    got = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if got != expected or dirty:
        raise RuntimeError(f"Require clean pinned source {expected}, found {got}: {path}")


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True)


def gpu_guard(uuid):
    # No termination of other users' jobs. On host, compute PIDs must be ours.
    for row in csv.reader(smi("--query-compute-apps=gpu_uuid,pid").splitlines()):
        if len(row) != 2:
            raise RuntimeError(f"Cannot parse GPU process state: {row}")
        if row[0].strip() == uuid and row[1].strip() != str(os.getpid()):
            raise RuntimeError(f"Foreign compute PID on allocated GPU: {row[1].strip()}")


def authorize_gpu():
    if os.environ.get("H100_GPU_AUTHORIZED") != "YES":
        raise RuntimeError("Confirm lab GPU1 allocation before running")
    ids = {row[0].strip(): row[1].strip() for row in csv.reader(
        smi("--query-gpu=index,uuid").splitlines())}
    uuid = ids.get("1")
    if not uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the physical GPU1 UUID on host")
    gpu_guard(uuid)
    return uuid


def write_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def read_input(args):
    import numpy as np
    from beyond_eval.serving.protocol import RAW_KEYS, validate_observation
    if args.input:
        with np.load(args.input, allow_pickle=False) as f:
            obs = {key: f[key].copy() for key in RAW_KEYS}
            task = str(f["task_description"].item())
        kind = "saved_raw_observation"
    else:
        rng = np.random.default_rng(7)
        obs = {key: rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8) for key in RAW_KEYS[:2]}
        obs.update(robot0_eef_pos=np.array([0.0, 0.0, 0.9], np.float32),
                   robot0_eef_quat=np.array([0., 0., 0., 1.], np.float32),
                   robot0_gripper_qpos=np.zeros(2, np.float32))
        task = PROMPT
        kind = "synthetic_fixed_input_not_task_success"
    validate_observation(obs)
    if not task.strip():
        raise ValueError("Empty task description")
    h = hashlib.sha256(task.encode())
    for key in RAW_KEYS:
        v = np.ascontiguousarray(obs[key])
        h.update(key.encode()); h.update(str(v.dtype).encode())
        h.update(str(v.shape).encode()); h.update(v.tobytes())
    return obs, task, kind, h.hexdigest()


def targets(model, backend):
    # Exact methods used by the pinned inference adapters/upstream sources.
    if model == "openvla_oft":
        m = backend.parts[0]
        return [("backbone", m.vision_backbone, "forward", "max-autotune"),
                ("backbone", m.language_model, "forward", "max-autotune")]
    if model == "gr00t_n16":
        m = backend.policy.policy.model
        return [("backbone", m.backbone, "forward", "default"),
                ("head", m.action_head, "get_action", "max-autotune")]
    if model == "pi05":
        m = backend.policy._model
        return [("backbone", m, "embed_prefix", "max-autotune"),
                ("backbone", m.paligemma_with_expert.paligemma.language_model, "forward", "max-autotune"),
                ("head", m, "denoise_step", "max-autotune")]
    if model == "cosmos_policy":
        return [("head", backend.model.net, "forward", "max-autotune")]
    raise ValueError(model)


def selected(condition, stage):
    return condition == "both" or condition == stage


def stats(x):
    import numpy as np
    a = np.asarray(x, dtype=float)
    return {"n": int(a.size), "mean_ms": float(a.mean()), "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
            "min_ms": float(a.min()), "max_ms": float(a.max())}


def benchmark(args, backend, meta, input_data, uuid, already_compiled=False):
    import numpy as np
    import torch
    from beyond_eval.serving.protocol import validate_actions
    from torch._dynamo.utils import counters
    obs, task, kind, input_sha = input_data
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA GPU")
    torch._dynamo.config.suppress_errors = False
    target_list = targets(args.model, backend)
    for stage, obj, method, mode in target_list:
        if not callable(getattr(obj, method)):
            raise RuntimeError(f"Missing {stage} {method}")
    compile_start = time.perf_counter()
    if not already_compiled:
        for stage, obj, method, mode in target_list:
            if selected(args.condition, stage):
                setattr(obj, method, torch.compile(getattr(obj, method), mode=mode, fullgraph=False))
    wrapping_s = time.perf_counter() - compile_start
    sync = torch.cuda.synchronize

    def snapshot():
        return {str(k): {str(a): int(b) for a,b in v.items()} for k,v in counters.items()}

    def predict(seed):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        sync()
        start = time.perf_counter()
        # The adapter owns its native inference_mode/autocast and preprocessing.
        result = validate_actions(backend.predict({k:v.copy() for k,v in obs.items()}, task), K[args.model])
        sync()
        return (time.perf_counter()-start)*1000, result.copy()

    gpu_guard(uuid)
    first_ms, _ = predict(7)
    warm_start = time.perf_counter()
    for i in range(args.warmup):
        if i % 10 == 0: gpu_guard(uuid)
        predict(7+i)
    warm_s = time.perf_counter()-warm_start
    before = snapshot()
    torch.cuda.reset_peak_memory_stats()
    times, actions = [], []
    for i in range(args.repeat):
        if i % 10 == 0: gpu_guard(uuid)
        ms, action = predict(1000+i)
        times.append(ms); actions.append(action)
    gpu_guard(uuid)
    e2e_peak = torch.cuda.max_memory_allocated()
    after = snapshot()

    # Separate stage profiling pass: extra syncs do not affect E2E samples.
    accum, counts = {}, {}
    def timed(stage, fn):
        def call(*a, **kw):
            sync(); t = time.perf_counter()
            r = fn(*a, **kw)
            sync()
            accum[stage] = accum.get(stage, 0.) + (time.perf_counter()-t)*1000
            counts[stage] = counts.get(stage, 0) + 1
            return r
        return call

    profile = []
    with contextlib.ExitStack() as stack:
        for stage, obj, method, mode in target_list:
            stack.enter_context(patch.object(obj, method, timed(stage, getattr(obj, method))))
        # For Cosmos, encode is an optional measured VAE call; absent/unreached
        # calls are not counted or replaced with a fictitious zero latency.
        if args.model == "cosmos_policy" and callable(getattr(backend.model, "encode", None)):
            stack.enter_context(patch.object(backend.model, "encode", timed("vae_encode", backend.model.encode)))
        for i in range(3):
            accum.clear(); counts.clear(); predict(7+i)
        for i in range(args.repeat):
            if i % 10 == 0: gpu_guard(uuid)
            accum.clear(); counts.clear(); predict(1000+i)
            if any(counts.get(stage, 0) == 0 for stage in {x[0] for x in target_list}):
                raise RuntimeError("A selected stage was not reached by actual inference")
            profile.append(dict(accum))
    gpu_guard(uuid)
    out = args.output
    with (out/"latency.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["iteration","seed","e2e_ms"])
        w.writeheader()
        for i,v in enumerate(times): w.writerow(dict(iteration=i, seed=1000+i, e2e_ms=v))
    stage_names = sorted(set.intersection(*(set(r) for r in profile)))
    with (out/"stages.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["iteration","seed"]+stage_names)
        w.writeheader()
        for i,r in enumerate(profile):
            w.writerow({"iteration":i,"seed":1000+i,**{k:r[k] for k in stage_names}})
    np.save(out/"actions.npy", np.stack(actions), allow_pickle=False)
    np.savez(out/"input.npz", **obs, task_description=task)
    write_json(out/"summary.json", dict(
        completed=True, model=args.model, condition=args.condition, gpu_uuid=uuid,
        gpu_name=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
        input_kind=kind, input_sha256=input_sha, prompt=task, chunk=K[args.model],
        denoising={"gr00t_n16":4,"pi05":10,"cosmos_policy":5}.get(args.model),
        checkpoint_identity=args.checkpoint_id or meta.get("checkpoint_manifest_sha256"),
        source_revision=PIN if args.model=="openvla_oft" else UPSTREAM[args.model],
        measurement_scope="direct backend.predict: host pre/post + synchronized GPU; no transport or simulation",
        stage_scope="timed selected actual method calls; separate synchronized profile, not additive E2E",
        targets=[{"stage":stage,"class":type(obj).__name__,"method":method,
                  "compile":mode if selected(args.condition,stage) else "eager"}
                 for stage,obj,method,mode in target_list],
        first_input_ms=first_ms, additional_wrap_s=wrapping_s, warmup_wall_s=warm_s,
        warmup_count=args.warmup, repeat=args.repeat, e2e=stats(times),
        stages={k:stats([r[k] for r in profile]) for k in stage_names},
        peak_allocated_bytes=e2e_peak, dynamo_before=before, dynamo_after=after,
        dynamo_after_stage_profile=snapshot(), metadata=meta))


def run_oft(args, input_data, uuid):
    git_clean(args.feature_dir, FEATURE)
    sys.path.insert(0, str(args.feature_dir/"experiments/h100-4patterns"))
    import compile_wrapper
    from beyond_eval.serving import server
    # Use the identical Stage E compile targets and checkpoint runtime view.
    # All direct calls, including prewarm, stay on this one Python thread.
    def direct(backend, metadata, *a, **kw):
        benchmark(args, backend, metadata, input_data, uuid, already_compiled=True)
    mode = "off" if args.condition == "eager" else "max-autotune"
    with patch.object(server, "serve", direct):
        compile_wrapper.main(["--repo",str(args.repo),"--manifest",str(args.manifest),
            "--output-dir",str(args.output),"--precision","bf16","--gpu-authorized",
            "--seed","7","--compile-mode",mode,"--prewarm-suite",
            "none" if mode=="off" else "libero_spatial"])


def run_other(args, input_data, uuid):
    import torch
    import numpy as np
    git_clean(args.upstream, UPSTREAM[args.model])
    os.chdir(args.upstream)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Need one CUDA GPU")
    torch._dynamo.config.suppress_errors = False
    random.seed(7); np.random.seed(7); torch.manual_seed(7)
    cfg = SimpleNamespace(checkpoint=str(args.checkpoint),suite="libero_spatial",
        seed=7,load_in_4bit=False,denoising_steps={"gr00t_n16":4,"pi05":10,"cosmos_policy":5}[args.model],
        dataset_stats=str(args.dataset_stats) if args.dataset_stats else None,
        text_embeddings=str(args.text_embeddings) if args.text_embeddings else None)
    if args.model == "pi05":
        # The existing bridge uses JAX; use the pinned official PyTorch loader
        # with auto-compilation explicitly disabled for BOTH baseline and ON.
        from openpi.policies import policy_config
        from openpi.training import config
        from openpi_client import image_tools
        from beyond_eval.serving.transforms import rotate180, state8
        tc = config.get_config("pi05_libero")
        tc = dataclasses.replace(tc, model=dataclasses.replace(tc.model, pytorch_compile_mode=None))
        policy = policy_config.create_trained_policy(tc, str(args.checkpoint),
                           sample_kwargs={"num_steps":10},pytorch_device="cuda:0")
        if not policy._is_pytorch_model:
            raise RuntimeError("Need converted PyTorch checkpoint, not JAX")
        def predict(obs, task):
            data = {"observation/state":state8(obs),"prompt":task}
            for raw,key in [("agentview_image","observation/image"),
                            ("robot0_eye_in_hand_image","observation/wrist_image")]:
                data[key] = image_tools.convert_to_uint8(image_tools.resize_with_pad(rotate180(obs[raw]),224,224))
            return np.asarray(policy.infer(data)["actions"])
        backend = SimpleNamespace(policy=policy,predict=predict)
    else:
        from beyond_eval.serving.backends import create_backend
        cfg.model = args.model
        backend = create_backend(cfg)
    args.output.mkdir(parents=True,exist_ok=False)
    meta = {"checkpoint":str(args.checkpoint),"checkpoint_id":args.checkpoint_id,
            "dataset_stats":cfg.dataset_stats,"text_embeddings":cfg.text_embeddings,
            "precision":"upstream native; verify model parameter dtypes",
            "upstream":str(args.upstream)}
    root = backend.policy.policy.model if args.model=="gr00t_n16" else (
        backend.policy._model if args.model=="pi05" else backend.model)
    meta["parameter_dtypes"] = sorted({str(p.dtype) for p in root.parameters()})
    benchmark(args, backend, meta, input_data, uuid)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=CONDITIONS,required=True)
    p.add_argument("--condition",choices=("eager","backbone","head","both"),required=True)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--feature-dir",type=Path)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--upstream",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--checkpoint-id",help="Immutable checkpoint provenance/hash; required for non-OFT")
    p.add_argument("--dataset-stats",type=Path)
    p.add_argument("--text-embeddings",type=Path)
    p.add_argument("--output",type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input",type=Path)
    group.add_argument("--synthetic",action="store_true")
    p.add_argument("--warmup",type=int,default=20)
    p.add_argument("--repeat",type=int,default=100)
    args=p.parse_args()
    for key,value in vars(args).items():
        if isinstance(value,Path): setattr(args,key,value.resolve())
    if args.condition not in CONDITIONS[args.model] or args.warmup<1 or args.repeat<2 or args.output.exists():
        p.error("Invalid condition, sample count, or output already exists")
    git_clean(args.repo,PIN)
    if args.model=="openvla_oft":
        if not args.feature_dir or not args.manifest or not args.manifest.is_file():
            p.error("OFT requires feature-dir and completed manifest")
        git_clean(args.feature_dir,FEATURE)
    else:
        if not args.upstream or not args.checkpoint or not args.checkpoint.exists() or not args.checkpoint_id:
            p.error("Require pinned upstream, existing local checkpoint and immutable checkpoint ID")
        git_clean(args.upstream,UPSTREAM[args.model])
        if args.model=="pi05" and not (args.checkpoint/"model.safetensors").is_file():
            p.error("PyTorch checkpoint required; do not compare JAX to torch.compile")
        if args.model=="cosmos_policy" and not all(x and x.is_file() for x in (args.dataset_stats,args.text_embeddings)):
            p.error("Cosmos requires explicit local stats and T5 embeddings")
    uuid=authorize_gpu()
    sys.path[:0]=[str(args.repo/"openvla-oft"),str(args.repo/"LIBERO")]
    input_data=read_input(args)
    if args.model=="openvla_oft": run_oft(args,input_data,uuid)
    else: run_other(args,input_data,uuid)


if __name__=="__main__":
    main()
