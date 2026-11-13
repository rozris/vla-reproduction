#!/usr/bin/env python3
"""Initialize one real LIBERO task, render native observations and run a few ticks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from common import execution, inventory, require_egl_authorization, write_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--task-id', type=int, default=0)
    p.add_argument('--env-step-ms', type=float, default=2.)
    p.add_argument('--ticks', type=int, default=5)
    p.add_argument('--gpu-authorized', action='store_true', help='Required if rendering via EGL')
    args = p.parse_args()
    if args.output_dir.exists(): p.error('Output exists; use a new directory')
    if not 0 <= args.task_id < 10 or not 1 <= args.ticks <= 1000: p.error('Invalid task/tick count')
    backend = os.environ.get('MUJOCO_GL', 'osmesa')
    if backend == 'egl': require_egl_authorization(args.gpu_authorized)
    elif backend != 'osmesa': p.error('Use MUJOCO_GL=osmesa (CPU) or explicitly authorized egl')
    os.environ['MUJOCO_GL'] = backend
    os.environ.setdefault('PYOPENGL_PLATFORM', backend)
    if not os.environ.get('LIBERO_CONFIG_PATH'): p.error('Configure a dedicated LIBERO_CONFIG_PATH first')
    import numpy as np
    from libero.libero import benchmark
    from beyond_eval.environment import create_libero_env
    from beyond_eval.serving.protocol import RAW_KEYS, validate_observation
    suite = benchmark.get_benchmark_dict()['libero_spatial']()
    state = suite.get_task_init_states(args.task_id)[0]
    env, task = create_libero_env(suite.get_task(args.task_id), env_step_ms=args.env_step_ms)
    try:
        env.reset(); obs = env.set_init_state(state)
        for _ in range(args.ticks): obs, _, _, _ = env.step(np.array([0., 0., 0., 0., 0., 0., -1.]))
        validate_observation(obs)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        np.savez(args.output_dir / 'observation.npz', **{k: obs[k] for k in RAW_KEYS}, task_description=task)
        write_new(args.output_dir / 'simulator_check.json', {**inventory(), **execution(),
            'pass': True, 'suite': 'libero_spatial', 'task_id': args.task_id, 'initial_state_index': 0,
            'initial_state_sha256': hashlib.sha256(np.asarray(state).tobytes()).hexdigest(),
            'env_seed': 0, 'render_backend': backend, 'env_step_ms': args.env_step_ms,
            'ticks': args.ticks, 'virtual_advanced_sec': args.ticks * args.env_step_ms / 1000,
            'observation_shapes': {k: list(np.asarray(obs[k]).shape) for k in RAW_KEYS},
            'not_a_policy_evaluation': True})
    finally: env.close()
    print(args.output_dir / 'simulator_check.json')

if __name__ == '__main__': main()
