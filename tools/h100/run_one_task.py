#!/usr/bin/env python3
"""Plan, or explicitly execute, one existing closed-loop evaluator episode."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from common import REPO, execution, inventory, require_egl_authorization, write_new


def benchmark_command(args):
    legacy = args.profile == 'legacy_virtual50'
    dt = 50. if legacy else 2.
    hold = 'zero_delta' if legacy else 'hold_target'
    if not math.isfinite(args.virtual_budget_sec) or args.virtual_budget_sec <= 0:
        raise ValueError('Virtual budget must be finite and positive')
    return [sys.executable, '-m', 'beyond_eval.run_benchmark',
        '--model', 'openvla_oft', '--policy-url', args.policy_url,
        '--suite', 'libero_spatial', '--task-id', str(args.task_id), '--trials', '1',
        '--seed', str(args.seed), '--chunk-size', '8', '--timeline', 'virtual_event',
        '--mode', args.mode, '--overlap', str(args.overlap), '--control-period-ms', '50',
        '--env-step-ms', str(dt), '--hold-between', hold, '--hold-stall', hold,
        '--prefetch-timing', 'legacy_after_step' if legacy else 'boundary_before_dispatch',
        '--observation-mode', 'native_on_request', '--warmup-inferences', '2',
        '--sensor-latency-ms', '2', '--extra-transport-ms', '0',
        '--env-horizon-policy', 'extend', '--step-budget', 'env',
        '--max-steps', str(math.ceil(args.virtual_budget_sec * 1000 / dt)),
        '--no-save-video', '--output-dir', str(args.output_dir.resolve() / 'benchmark')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--policy-url', default='ws://127.0.0.1:8000')
    p.add_argument('--mode', choices=('sync', 'async'), required=True)
    p.add_argument('--profile', choices=('v2_virtual50', 'legacy_virtual50'), default='v2_virtual50')
    p.add_argument('--overlap', type=float, default=.1)
    p.add_argument('--virtual-budget-sec', type=float, default=150.)
    p.add_argument('--task-id', type=int, default=0)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--gpu-authorized', action='store_true')
    args = p.parse_args()
    if args.output_dir.exists(): p.error('Output exists; use a new directory')
    if not 0 <= args.task_id < 10 or not 0 < args.overlap <= 1: p.error('Invalid task/overlap')
    command = benchmark_command(args)
    print(shlex.join(command), flush=True)
    # Plan mode does not connect to a policy server, import simulation, or create files.
    if not args.execute: return
    if not args.gpu_authorized: p.error('--execute invokes GPU inference: confirm allocation with --gpu-authorized')
    backend = os.environ.get('MUJOCO_GL', 'osmesa')
    if backend == 'egl': require_egl_authorization(args.gpu_authorized)
    elif backend != 'osmesa': p.error('Use osmesa or explicitly authorized egl')
    if not os.environ.get('LIBERO_CONFIG_PATH'): p.error('Configure LIBERO_CONFIG_PATH first')
    os.environ['MUJOCO_GL'] = backend
    os.environ.setdefault('PYOPENGL_PLATFORM', backend)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_new(args.output_dir / 'migration_run.json', {**inventory(), **execution(),
        'benchmark_argv': command, 'benchmark_command': shlex.join(command),
        'profile': args.profile, 'render_backend': backend,
        'MUJOCO_EGL_DEVICE_ID': os.environ.get('MUJOCO_EGL_DEVICE_ID'),
        'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'gpu_allocation_confirmed_by_operator': True,
        'note': 'virtual_event replays measured pipeline latency; no physical deadline measurement'})
    with (args.output_dir / 'benchmark.log').open('x') as log:
        subprocess.run(command, cwd=REPO / 'openvla-oft', stdout=log, stderr=subprocess.STDOUT, check=True)
    from beyond_eval.verify_virtual_timing import check
    from beyond_eval.metrics import summarize_episodes
    from beyond_eval.calibration import load_sync_calibration
    import csv
    folder = args.output_dir / 'benchmark'
    audit = check(folder)
    write_new(folder / 'virtual_timing_audit.json', audit)
    if not audit['pass']: raise RuntimeError('Virtual timing audit failed; inspect JSON')
    with (folder / 'episodes.csv').open() as stream: rows = list(csv.DictReader(stream))
    write_new(folder / 'task_equal_summary.json', summarize_episodes(rows))
    if args.mode == 'sync':
        calibration = load_sync_calibration(folder)
        write_new(folder / 'calibration_summary.json', {**calibration.as_json(),
            'pilot_only': True, 'note': 'One task / one trial is not a suite calibration',
            'eq5_period_ms_by_overlap': {str(p): calibration.period_ms(p, 8) for p in (.1, .25, .5)}})
    print(json.dumps({'audit_pass': True, 'output': str(folder), 'episodes': len(rows)}))

if __name__ == '__main__': main()
