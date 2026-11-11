"""Measure when robosuite sensors are *actually* sampled inside env.step().

This is a diagnostic only. It never changes the production CameraSampler, action
queue, simulation time stepping or control-loop code. It instruments the sensors
without re-sampling, then forces one final refresh to compare cached and newly
computed observations at the identical final simulation state.

Run from the OpenVLA-OFT repository root:
    MUJOCO_GL=osmesa python -m beyond_eval.diagnose_sensor_phase \
        --suite libero_spatial --task-id 0 --trial 0 --steps 12
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from functools import wraps
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'osmesa')

import numpy as np


def make_recording_sensor(original, sensor_name, get_time, events, current_phase):
    """Wrap a callable with a timestamp recorder; avoid modifying its output."""
    @wraps(original)
    def instrumented(obs_cache):
        events.append({'name': sensor_name, 'phase': current_phase['value'],
                       'sim_time_s': float(get_time())})
        return original(obs_cache)
    return instrumented


def compare_cached_vs_forced(cached: dict, forced: dict) -> dict:
    result = {}
    for key in sorted(set(cached) & set(forced)):
        if not (key.endswith('_image') or key.startswith('robot0_')):
            continue
        x = np.asarray(cached[key]); y = np.asarray(forced[key])
        if x.shape != y.shape:
            result[key] = {'shape_mismatch': [list(x.shape), list(y.shape)]}
            continue
        d = np.abs(x.astype(np.float64) - y.astype(np.float64))
        result[key] = {'max_abs_diff': float(d.max()) if d.size else 0.0,
                       'mean_abs_diff': float(d.mean()) if d.size else 0.0,
                       'fraction_changed_pct': float(np.count_nonzero(d)*100/d.size) if d.size else 0.0}
    return result


def summarize_sensor_phase(records, time_end_by_step):
    """Summarize last actual measurement age at end of each env.step() call."""
    values = defaultdict(list)
    for row in records:
        if row['phase'] != 'step':
            continue
        age_ms = (time_end_by_step[row['step']] - row['sim_time_s']) * 1000
        if age_ms >= -1e-6:
            values[row['name']].append(age_ms)
    return {key: {'sample_events': len(v), 'min_age_ms': min(v),
                  'median_age_ms': float(np.median(v)), 'max_age_ms': max(v)}
            for key, v in sorted(values.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', default='libero_spatial')
    parser.add_argument('--task-id', type=int, default=0)
    parser.add_argument('--trial', type=int, default=0)
    parser.add_argument('--resolution', type=int, default=256)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0 or args.resolution < 1:
        parser.error('steps and resolution must be positive, warmup non-negative')

    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_env, get_libero_dummy_action

    suite = benchmark.get_benchmark_dict()[args.suite]()
    initial = suite.get_task_init_states(args.task_id)[args.trial]
    env, _ = get_libero_env(suite.get_task(args.task_id), 'openvla', resolution=args.resolution)
    core = getattr(env, 'env', env)
    originals = {}
    events = []
    phase = {'value': 'uninitialized'}
    rows = []
    end_times = {}
    try:
        env.seed(0)
        env.reset()
        observation = env.set_init_state(initial)
        dummy_action = get_libero_dummy_action('openvla')
        for _ in range(args.warmup):
            observation, _, done, _ = env.step(dummy_action)
            if done:
                raise RuntimeError('Task ended during warmup')

        observed = sorted(k for k in core._observables if k.endswith('_image'))
        selected = observed + [k for k in ('robot0_joint_pos', 'robot0_joint_vel',
                                          'robot0_gripper_qvel') if k in core._observables]
        if not observed:
            raise RuntimeError('No active camera observables discovered')
        sim_clock = lambda: core.sim.data.time
        for key in selected:
            o = core._observables[key]
            originals[key] = o._sensor
            # Assignment is internal instrumentation only; no calls to
            # modify_observable(set_sensor) which would revalidate sensors.
            o._sensor = make_recording_sensor(o._sensor, key, sim_clock, events, phase)

        for i in range(args.steps):
            begin = float(sim_clock())
            phase['value'] = 'step'
            at = len(events)
            observation, _, done, _ = env.step(dummy_action)
            end = float(sim_clock())
            end_times[i] = end
            for event in events[at:]:
                event['step'] = i
            rows.append({'step': i, 'sim_begin_s': begin, 'sim_end_s': end,
                         'sensor_events': len(events)-at})
            if done:
                raise RuntimeError(f'Task terminated at step {i}')

        # Only perform a forced refresh AFTER all normal observations have
        # been collected: no effect on the measured sensor sampling schedule.
        cached = {k: np.asarray(v).copy() for k,v in observation.items()}
        state_before = np.asarray(env.sim.get_state().flatten(), dtype=float).copy()
        phase['value'] = 'forced_after_final_step'
        forced = core._get_observations(force_update=True)
        state_after = np.asarray(env.sim.get_state().flatten(), dtype=float).copy()
        payload = {
            'scope': 'diagnostic sensor-time instrumentation; NOT full policy equivalence',
            'parameters': vars(args) | {'output': str(args.output) if args.output else None},
            'camera_keys': observed,
            'model_timestep_s': float(core.model_timestep),
            'control_timestep_s': float(core.control_timestep),
            'normal_sensor_sample_age_at_step_end_ms': summarize_sensor_phase(events, end_times),
            'forced_at_sim_time_s': float(sim_clock()),
            'state_diff_after_forced_read': float(np.max(np.abs(state_after-state_before))),
            'cached_vs_forced_at_last_step': compare_cached_vs_forced(cached, forced),
            'step_rows': rows,
            'sensor_events': events,
        }
        output = args.output or Path('beyond_eval/results') / f'sensor_phase_{datetime.now():%Y%m%d_%H%M%S}.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        print('Control timestep:', payload['control_timestep_s'], 's; model timestep:',payload['model_timestep_s'],'s')
        print('Sensor sample age at env.step() return (ms):')
        for name, v in payload['normal_sensor_sample_age_at_step_end_ms'].items():
            print(f"  {name:30} median={v['median_age_ms']:.3f} min={v['min_age_ms']:.3f} max={v['max_age_ms']:.3f}")
        print('Cached vs force-refresh on final step:')
        for k,v in payload['cached_vs_forced_at_last_step'].items():
            if v.get('max_abs_diff',0) > 0:
                print(f"  {k:30} max={v['max_abs_diff']:.6g} MAE={v['mean_abs_diff']:.6g}")
        print('State diff after force:', payload['state_diff_after_forced_read'])
        print('Saved:', output.resolve())
    finally:
        # Ensure diagnostics cannot alter the next experiment in this process.
        for key, orig in originals.items():
            core._observables[key]._sensor = orig
        env.close()


if __name__ == '__main__':
    main()
