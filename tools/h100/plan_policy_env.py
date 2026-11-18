#!/usr/bin/env python3
"""Read-only multi-policy preparation plan. Never installs, downloads or runs a GPU."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'openvla-oft'))
from beyond_eval.serving.registry import MODELS
from common import command_output, digest

ENVIRONMENTS = {
    'openvla_oft': dict(python='3.10.12+', torch='2.2.0+cu121', jax=None, cuda='12.1',
        checkpoint_status='Existing immutable Spatial manifest; reuse, do not download', normal_driver='530.30.02'),
    'gr00t_n16': dict(python='3.12', torch='2.7.1+cu128', jax=None, cuda='12.8',
        checkpoint_status='LIBERO-finetuned N1.6 local checkpoint required; base weights are insufficient', normal_driver='570.26'),
    'pi05': dict(python='3.11', torch='2.7.1 (upstream dependency)', jax='0.5.3 cuda12', cuda='12.x mixed pinned libraries',
        checkpoint_status='Official pi05_libero JAX checkpoint exists; immutable local copy not prepared here', normal_driver=None),
    'cosmos_policy': dict(python='3.10', torch='2.7.0+cu128', jax=None, cuda='12.8',
        checkpoint_status='Public Cosmos-Policy-LIBERO-Predict2-2B plus stats/T5/base dependencies', normal_driver='570.26'),
}


def driver_review(model, driver):
    if driver is None: return 'not_supplied_not_measured'
    value = tuple(int(p) for p in driver.split('.'))
    if model == 'pi05': return 'conditional_JAX_PTX_and_mixed_CUDA_libraries_require_runtime_validation'
    minimum = tuple(int(p) for p in ENVIRONMENTS[model]['normal_driver'].split('.'))
    if value < minimum:
        return 'below_full_toolkit_driver_baseline_minor_compatibility_is_conditional_review_required'
    return 'meets_full_toolkit_driver_baseline_not_a_runtime_test'


def plan_model(model, source_root, driver):
    spec = MODELS[model]
    source = source_root / model
    result = dict(model=model, **ENVIRONMENTS[model], source_revision=spec.revision,
        chunk_size=spec.chunk_size, denoising_steps=spec.denoising_steps,
        supplied_driver=driver, driver_review=driver_review(model, driver),
        automatic_execution=False, gpu_tests_run=False, weights_downloaded=False,
        needs=['allocated single GPU before launch', 'verified local checkpoint and capacity', 'independent venv'])
    if model == 'openvla_oft':
        result['next_step'] = 'Use tools/h100/serve_oft.py with the existing manifest; keep installed venv unchanged'
        return result
    result['source_path'] = str(source)
    if not source.is_dir():
        result['source_status'] = 'not_present; use existing prepare_policy_sources.py --dry-run first'
        return result
    head = command_output(['git', 'rev-parse', 'HEAD'], source)
    dirty = command_output(['git', 'status', '--porcelain'], source)
    result['source_revision_observed'] = head['stdout'] if head['returncode'] == 0 else None
    if head['returncode'] != 0 or dirty['returncode'] != 0 or head['stdout'] != spec.revision or dirty['stdout']:
        result['source_status'] = 'mismatch_or_dirty_preserved; choose a NEW source root'
        return result
    lock = source / 'uv.lock'
    result['upstream_lock_sha256'] = digest(lock) if lock.is_file() else None
    if not lock.is_file():
        result['source_status'] = 'missing_upstream_lock_requires_review'
        return result
    if (source / '.venv').exists():
        result['source_status'] = 'existing_venv_preserved; no sync command offered'
        return result
    result['source_status'] = 'pinned_clean_source; dependency_build_and_driver_review_still_required'
    command = ['uv', 'sync', '--frozen', '--python', result['python']]
    if model == 'cosmos_policy': command += ['--extra', 'cu128', '--group', 'libero']
    result['review_only_install_command'] = command
    result['command_cwd'] = str(source)
    result['note'] = 'Do not execute until capacity, driver/container and checkpoint conditions are reviewed. No automatic fallback or system modification.'
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources-root', type=Path, required=True)
    p.add_argument('--models', nargs='+', choices=tuple(MODELS), default=list(MODELS))
    p.add_argument('--driver-version', help='Operator-supplied value; not a hardware measurement')
    args = p.parse_args()
    if args.driver_version and (not all(s.isdecimal() for s in args.driver_version.split('.'))): p.error('Invalid driver version')
    print(json.dumps([plan_model(m, args.sources_root.resolve(), args.driver_version) for m in args.models], indent=2))

if __name__ == '__main__': main()
