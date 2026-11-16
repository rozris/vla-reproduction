#!/usr/bin/env python3
"""CPU/pip integration for interrupted venv recovery; no Torch, weights, or GPU.

Uses tiny fixture locks containing evdev/gym and the real bootstrap installer.
This verifies the actual isolated build path, not full model/simulator installs.
Requires Python3.10, gcc, Python headers and Linux input headers already present.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    root = args.output_dir.resolve()
    if root.exists(): p.error('Use a new output directory')
    root.mkdir(parents=True)
    fixture = root / 'fixture-source'
    requirements = fixture / 'deploy/h100/requirements'
    requirements.mkdir(parents=True)
    shutil.copy2(bootstrap.REPO / 'deploy/h100/requirements/build-constraints.txt', requirements)
    (fixture / 'openvla-oft').mkdir(); (fixture / 'LIBERO').mkdir()
    # Both production profiles share these source packages, runtime tools and pins.
    for role in ('model', 'simulator'):
        (requirements / f'{role}.lock').write_text(
            'setuptools==70.0.0\nwheel==0.43.0\nevdev==1.9.3\ngym==0.26.2\n'
            'cloudpickle==3.0.0\ngym-notices==0.1.0\nnumpy==1.26.4\n')
    state = root / 'state'; state.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith('PIP_')}
    env.update(PIP_CONFIG_FILE=os.devnull, PIP_NO_INPUT='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
               PIP_CACHE_DIR=str(state / 'pip-cache'))
    reports = []
    with patch.object(bootstrap, 'REPO', fixture):
        for role in ('model', 'simulator'):
            venv = root / f'venv-{role}'
            subprocess.run([sys.executable, '-m', 'venv', str(venv)], check=True)
            target = str(venv / 'bin/python')
            subprocess.run([target, '-m', 'pip', 'install', '--only-binary=:all:',
                '--index-url', 'https://pypi.org/simple', 'pip==24.0',
                'setuptools==70.0.0', 'wheel==0.43.0'], env=env, check=True)
            # Same schema written by e0e97ee before installing runtime packages.
            original_state = bootstrap.plan_role(role, venv)['state']
            stamp = venv / '.h100-managed.json'
            stamp.write_text(json.dumps(original_state, indent=2))
            sentinel = venv / 'preserve-interrupted-venv.txt'; sentinel.write_text('keep')
            before_stamp = stamp.read_bytes()
            bad = subprocess.run([target, '-m', 'pip', 'wheel', '--no-deps', '--no-cache-dir',
                '--no-binary=evdev', '--no-build-isolation', '--index-url', 'https://pypi.org/simple',
                '--wheel-dir', str(root / f'old-wheel-{role}'), 'evdev==1.9.3'],
                env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (root / f'old-failure-{role}.log').write_text(bad.stdout)
            if bad.returncode == 0 or 'project.license' not in bad.stdout:
                raise RuntimeError('Did not reproduce the old setuptools70 evdev license failure')
            plan = bootstrap.plan_role(role, venv)
            if plan['action'] != 'resume_or_verify_managed': raise RuntimeError('Expected in-place resume')
            bootstrap.install_role(plan, 'must-not-recreate', state)
            actual = bootstrap.run_json([target, '-I', '-c',
                'import importlib.metadata as m,json;print(json.dumps({n:m.version(n) for n in '
                '["pip","setuptools","wheel","evdev","gym"]}))'])
            expected = dict(pip='25.3', setuptools='70.0.0', wheel='0.43.0', evdev='1.9.3', gym='0.26.2')
            if actual != expected: raise RuntimeError(f'Unexpected runtime versions: {actual}')
            if sentinel.read_text() != 'keep' or stamp.read_bytes() != before_stamp:
                raise RuntimeError('Existing files or runtime ownership stamp changed')
            attempts = set(state.iterdir())
            bootstrap.install_role(bootstrap.plan_role(role, venv), 'must-not-recreate', state)
            if set(state.iterdir()) != attempts: raise RuntimeError('Completed rerun unexpectedly rebuilt')
            reports.append(dict(role=role, old_failure_reproduced=True, in_place_resume=True,
                runtime_versions=actual, ownership_stamp_preserved=True, sentinel_preserved=True,
                completed_rerun_did_not_build=True))
    (root / 'validation.json').write_text(json.dumps(dict(python=sys.version,
        scope='CPU miniature locks using the real installer; full CUDA profiles and H100 untested',
        reports=reports), indent=2) + '\n')
    print(root / 'validation.json')

if __name__ == '__main__': main()
