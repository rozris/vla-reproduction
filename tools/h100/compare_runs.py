#!/usr/bin/env python3
"""Compare recorded conditions without filling missing legacy metadata."""
import argparse
import json
from pathlib import Path
from common import write_new

FIELDS = ('model', 'suite', 'task_id', 'trials', 'seed', 'chunk_size', 'overlap', 'mode',
          'control_period_ms', 'env_step_ms', 'timeline', 'hold_between', 'hold_stall',
          'prefetch_timing', 'observation_mode', 'sensor_latency_ms', 'extra_transport_ms',
          'step_budget', 'max_steps', 'stabilize_steps', 'warmup_inferences',
          'env_horizon_policy', 'control_semantics_version')


def recorded_conditions(directory):
    directory = Path(directory)
    folder = directory / 'benchmark' if (directory / 'benchmark').is_dir() else directory
    config = json.loads((folder / 'configuration.json').read_text())
    policy = config.get('policy_metadata') or {}
    runtime = policy.get('runtime_inventory') or {}
    migration = json.loads((directory / 'migration_run.json').read_text()) if (directory / 'migration_run.json').is_file() else {}
    simulator = migration.get('packages') or {}
    conditions = {field: config.get(field) for field in FIELDS}
    conditions.update(model_id=policy.get('model_id'), checkpoint_revision=policy.get('checkpoint_revision'),
        precision=policy.get('precision'), quantization_config=policy.get('quantization_config'),
        actual_load_in_4bit=policy.get('load_in_4bit'), attention=policy.get('attention_implementation'),
        tensorflow_preprocessing=policy.get('tensorflow_preprocessing'),
        numeric_settings=policy.get('numeric_settings'),
        python_hash_seed_at_start=policy.get('python_hash_seed_at_start'),
        git_commit=(runtime.get('git_commit') or {}).get('stdout'),
        transport='websocket' if config.get('policy_url') else 'local_thread',
        model_packages=runtime.get('packages'), simulator_packages=simulator or None,
        model_fork_commits=runtime.get('vcs_commits'),
        runtime_config_code_sha256=policy.get('runtime_config_code_sha256'),
        render_backend=migration.get('render_backend'))
    # Null may mean unrecorded or nonapplicable. It is never evidence of equality.
    return {'configuration': str(folder / 'configuration.json'), 'conditions': conditions,
        'gpu_name': config.get('gpu_name'), 'cuda': policy.get('cuda'),
        'gpu_inventory': runtime.get('gpu_inventory'),
        'recorded_checkpoint': config.get('checkpoint'),
        'recorded_model_load_in_4bit': config.get('model_load_in_4bit'),
        'execution': migration.get('benchmark_command'), 'policy_metadata': policy or None}


def compare(left, right):
    a, b = left['conditions'], right['conditions']
    unknown = [key for key in a if a[key] is None or b[key] is None]
    differences = {key: {'left': a[key], 'right': b[key]} for key in a
                   if key not in unknown and a[key] != b[key]}
    return {'left': left, 'right': right, 'unknown_conditions': unknown,
        'different_conditions': differences, 'recorded_conditions_complete_and_equal': not unknown and not differences,
        'interpretation': 'Missing values remain null. Equal recorded conditions alone do not prove GPU-only causation. '
                          'Do not compare virtual task time with wall time, or local-thread RTT with WebSocket RTT.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('left', type=Path); p.add_argument('right', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = compare(recorded_conditions(args.left), recorded_conditions(args.right))
    write_new(args.output, result)
    print(json.dumps({'different_conditions': result['different_conditions'],
                      'unknown_conditions': result['unknown_conditions']}, indent=2))

if __name__ == '__main__': main()
