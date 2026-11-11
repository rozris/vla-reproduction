"""Diagnostic-only LIBERO env.step profiling, camera ablation, no VLA model.

From OpenVLA-OFT repository root:
    MUJOCO_GL=osmesa python -m beyond_eval.diagnose_env_breakdown --camera-mode all
    MUJOCO_GL=osmesa python -m beyond_eval.diagnose_env_breakdown --camera-mode none

Changes the observation camera set ONLY in this standalone diagnostic.
DO NOT use camera ablation in VLA success evaluations.
"""
from __future__ import annotations

import os
os.environ.setdefault('MUJOCO_GL', 'osmesa')  # Must precede MuJoCo imports

import argparse
import csv
import json
import platform
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter, process_time
import numpy as np


def summarize(values):
    a = np.asarray(values, dtype=float)
    if not a.size:
        return None
    return {"mean_ms": float(a.mean()), "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)), "min_ms": float(a.min()),
            "max_ms": float(a.max()), "std_ms": float(a.std(ddof=1)) if a.size > 1 else 0.0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', default='libero_spatial',
                   choices=('libero_spatial', 'libero_object', 'libero_goal', 'libero_10'))
    p.add_argument('--task-id', type=int, default=0)
    p.add_argument('--trial', type=int, default=0)
    p.add_argument('--resolution', type=int, default=256)
    p.add_argument('--camera-mode', choices=('all', 'agentview', 'wrist', 'none'), default='all')
    p.add_argument('--steps', type=int, default=80)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    if any(x < 0 for x in (args.task_id, args.trial, args.warmup)) or args.steps < 1 or args.resolution < 16:
        p.error('task-id/trial/warmup >= 0, steps >= 1, resolution >= 16')
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from experiments.robot.libero.libero_utils import get_libero_dummy_action
    suite = benchmark.get_benchmark_dict()[args.suite]()
    if args.task_id >= suite.n_tasks:
        p.error(f'task-id must be less than {suite.n_tasks}')
    states = suite.get_task_init_states(args.task_id)
    if args.trial >= len(states):
        p.error(f'trial must be less than {len(states)}')
    task = suite.get_task(args.task_id)
    bddl_file = os.path.join(get_libero_path('bddl_files'), task.problem_folder, task.bddl_file)
    kwargs = dict(bddl_file_name=bddl_file, camera_heights=args.resolution,
                  camera_widths=args.resolution)
    if args.camera_mode == 'none':
        kwargs['use_camera_obs'] = False
    elif args.camera_mode == 'agentview':
        kwargs['camera_names'] = ['agentview']
    elif args.camera_mode == 'wrist':
        kwargs['camera_names'] = ['robot0_eye_in_hand']
    env = OffScreenRenderEnv(**kwargs)
    rows = []
    try:
        env.seed(0)
        env.reset()
        obs = env.set_init_state(states[args.trial])
        action = get_libero_dummy_action('openvla')
        for _ in range(args.warmup):
            obs, _, done, _ = env.step(action)
            if done:
                raise RuntimeError('Task ended during warmup')

        core = getattr(env, 'env', env)
        dt = float(core.control_timestep)
        # These are independently timed method invocations, not guaranteed
        # additive components of env.step() (some methods may call others).
        calls = defaultdict(list)
        hooks = ('_update_observables', '_get_observations', '_post_action')
        for method_name in hooks:
            original = getattr(core, method_name, None)
            if callable(original):
                def timed(*a, _fn=original, _name=method_name, **kw):
                    t = perf_counter()
                    try:
                        return _fn(*a, **kw)
                    finally:
                        calls[_name].append((perf_counter() - t) * 1000)
                setattr(core, method_name, timed)
        t0 = perf_counter()
        for i in range(args.steps):
            c0 = process_time()
            w0 = perf_counter()
            obs, _, done, _ = env.step(action)
            rows.append({'step': i, 'env_step_wall_ms': (perf_counter() - w0) * 1000,
                         'process_cpu_ms': (process_time() - c0) * 1000})
            if done:
                print('WARNING: task terminated at diagnostic step', i)
                break
        elapsed = perf_counter() - t0
        obs_keys = list(obs.keys())
    finally:
        env.close()
    if args.output_dir is None:
        label = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.output_dir = Path('beyond_eval/results') / f'env_breakdown_{label}_{os.environ.get("MUJOCO_GL", "")}_{args.camera_mode}'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    steps_wall = [r['env_step_wall_ms'] for r in rows]
    steps_cpu = [r['process_cpu_ms'] for r in rows]
    summary = {
        'mode': 'env_only_no_model_no_video_no_pacing',
        'gl_backend_requested': os.environ.get('MUJOCO_GL'),
        'camera_mode': args.camera_mode,
        'camera_resolution': args.resolution,
        'camera_keys_returned': [k for k in obs_keys if 'image' in k],
        'suite': args.suite, 'task_id': args.task_id, 'trial': args.trial,
        'task': task.language,
        'warmup_steps': args.warmup, 'measured_steps': len(rows),
        'nominal_dt_ms': dt * 1000,
        'env_step_wall': summarize(steps_wall),
        'env_step_cpu': summarize(steps_cpu),
        'cpu_wall_ratio': float(np.sum(steps_cpu) / np.sum(steps_wall)),
        'rtf_unpaced': len(rows) * dt / elapsed,
        'fraction_steps_over_50ms_pct': 100.0 * np.mean(np.asarray(steps_wall) > 50.0),
        'instrumented_calls': {k: {'count': len(v), 'latency': summarize(v)} for k, v in calls.items()},
        'python_version': platform.python_version(),
        'platform': platform.platform(),
        'note': 'Per-method timing may be nested; do not sum with env.step wall time. Camera ablation is DIAGNOSTIC ONLY and invalid for VLA policy evaluation.'
    }
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    with (args.output_dir / 'step_times.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=('step','env_step_wall_ms','process_cpu_ms'))
        w.writeheader(); w.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print('Results saved to:', args.output_dir.resolve())


if __name__ == '__main__':
    main()
