#!/usr/bin/env python3
"""Allocated single-GPU OFT launcher; reuses the existing backend and wire protocol."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import uuid
from types import SimpleNamespace
from common import (digest, execution, inventory, require_gpu_authorization,
                    torch_inventory, write_new)
from prepare_checkpoint import runtime_view
from precision_audit import audit_precision, capture_forward_dtypes, memory_snapshot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--precision', choices=('4bit', 'bf16'), default='4bit')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--gpu-authorized', action='store_true')
    p.add_argument('--load-only', action='store_true', help='Load, record metadata, then exit')
    p.add_argument('--observation', type=Path, help='Optional NPZ from check_simulator for one inference')
    args = p.parse_args()
    require_gpu_authorization(args.gpu_authorized)
    if args.observation and not args.load_only: p.error('--observation requires --load-only')
    if args.observation and not args.observation.is_file(): p.error('Observation NPZ does not exist')
    if args.output_dir.exists(): p.error('Output exists; use a new directory')
    manifest = json.loads(args.manifest.read_text())
    if not manifest.get('snapshot'): p.error('Manifest must describe a completed download')
    expected_forks = {'transformers': 'bc339d9ad707454c0c115970db43c260067c61ab',
                      'dlimp': '040105d256bd28866cc6620621a3d5f7b6b91b46'}
    if inventory()['vcs_commits'] != expected_forks:
        p.error('Pinned OFT forks not installed; run check_imports.py in the model venv')
    # No implicit downloads and no TensorFlow GPU allocation alongside PyTorch.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ.setdefault('MUJOCO_GL', 'osmesa')
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import numpy as np
    import torch
    cuda = torch_inventory(torch)
    if args.precision == 'bf16' and not cuda['bf16_supported']:
        raise RuntimeError('BF16 requested but unsupported by visible device')
    hash_seed_at_start = os.environ.get('PYTHONHASHSEED')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_new(args.output_dir / 'startup.json', {**inventory(), **execution(), 'cuda': cuda})
    checkpoint = runtime_view(manifest, args.output_dir / 'checkpoint-view')
    from beyond_eval.serving.backends import OpenVLA
    from experiments.robot.robot_utils import set_seed_everywhere
    from beyond_eval.serving.protocol import ACTION_SPACE, VERSION, RAW_KEYS, validate_actions
    from beyond_eval.serving.server import serve
    # Match the existing local evaluator's seed and cuDNN policy.
    set_seed_everywhere(args.seed)
    backend = OpenVLA(SimpleNamespace(checkpoint=str(checkpoint), suite='libero_spatial',
        load_in_4bit=args.precision == '4bit', seed=args.seed))
    backend.synchronize = torch.cuda.synchronize
    torch.cuda.synchronize()
    model = backend.parts[0]
    actual_4bit = bool(getattr(model, 'is_loaded_in_4bit', False))
    if actual_4bit != (args.precision == '4bit'):
        raise RuntimeError('Loaded quantization differs from requested precision')
    from prismatic.vla.constants import NUM_ACTIONS_CHUNK
    if NUM_ACTIONS_CHUNK != 8: raise RuntimeError('Expected LIBERO Action Chunk=8')
    precision_audit = audit_precision(backend.parts, args.precision)
    write_new(args.output_dir / 'precision_audit.json', precision_audit)
    if not precision_audit['pass_check']:
        raise RuntimeError('Precision audit failed: ' + '; '.join(precision_audit['issues']))
    quantization = getattr(model.config, 'quantization_config', None)
    if hasattr(quantization, 'to_dict'): quantization = quantization.to_dict()
    metadata = dict(protocol_version=VERSION, action_space=ACTION_SPACE,
        model='openvla_oft', suite='libero_spatial', checkpoint=str(checkpoint), chunk_size=8,
        denoising_steps=None, load_in_4bit=actual_4bit, seed=args.seed, device=cuda['gpu_name'],
        precision=args.precision, quantization_config=quantization,
        precision_requested=args.precision, precision_audit=precision_audit,
        memory_after_load=memory_snapshot(torch),
        python_hash_seed_at_start=hash_seed_at_start,
        numeric_settings=dict(cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled()),
        attention_implementation=getattr(model.config, '_attn_implementation', None),
        component_dtypes={name: str(next(part.parameters()).dtype)
            for name, part in zip(('vla', 'action_head', 'proprio_projector'), backend.parts[:3])
            if part is not None},
        compilation='disabled', tensorflow_gpu_devices=[], tensorflow_preprocessing='CPU',
        source_repository='https://github.com/rozris/vla-reproduction',
        server_cwd_revision=inventory()['git_commit']['stdout'],
        implementation_revision='h100-launcher-v2-precision-audit-existing-backend',
        model_id=manifest['model_id'], checkpoint_revision=manifest['resolved_revision'],
        checkpoint_manifest_sha256=digest(args.manifest),
        checkpoint_config_sha256=digest(checkpoint / 'config.json'),
        runtime_config_code_sha256={str(f.relative_to(checkpoint)): digest(f)
            for f in checkpoint.rglob('*') if f.is_file() and f.suffix in ('.json', '.py')},
        server_instance=str(uuid.uuid4()), cuda=cuda, runtime_inventory=inventory(),
        execution=execution(), model_load_peak_allocated_bytes=torch.cuda.max_memory_allocated())
    metadata['contract_sha256'] = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    write_new(args.output_dir / 'policy_metadata.json', metadata)
    if args.observation:
        with np.load(args.observation, allow_pickle=False) as archive:
            obs = {key: archive[key] for key in RAW_KEYS}
            task = str(archive['task_description'])
        from beyond_eval.serving.protocol import validate_observation
        validate_observation(obs)
        before = memory_snapshot(torch)
        torch.cuda.reset_peak_memory_stats()
        with capture_forward_dtypes(backend.parts) as forward_dtypes:
            actions = validate_actions(backend.predict(obs, task), 8)
        torch.cuda.synchronize()
        np.save(args.output_dir / 'one_prediction.npy', actions, allow_pickle=False)
        write_new(args.output_dir / 'prediction_check.json', {'pass': True, 'shape': list(actions.shape),
            'observation_sha256': digest(args.observation), 'not_a_success_rate_evaluation': True})
        write_new(args.output_dir / 'inference_precision_probe.json', dict(
            forward_dtypes=forward_dtypes, memory_before=before, memory_after=memory_snapshot(torch),
            missing_component_hooks=sorted({'vision_backbone', 'language_model', 'action_head', 'proprio_projector'} - set(forward_dtypes)),
            note='Instrumented one-shot probe only; not a latency benchmark. Missing hooks do not prove a component was executed.'))
    print(json.dumps({'model_loaded': True, 'precision': args.precision,
                      'metadata': str(args.output_dir / 'policy_metadata.json')}), flush=True)
    if not args.load_only: serve(backend, metadata, args.host, args.port)

if __name__ == '__main__': main()
