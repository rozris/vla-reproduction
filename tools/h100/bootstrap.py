"""Conservative user-space installer: plan first, preserve unmanaged environments."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import uuid

REPO = Path(__file__).resolve().parents[2]
BOOTSTRAP_PACKAGES = {'pip', 'setuptools', 'wheel'}


def run_json(command):
    return json.loads(subprocess.check_output(command, text=True))


def inspect_environment(path):
    python = path / 'bin/python'
    if not python.is_file():
        raise ValueError(f'Not a Python venv: {path}; no files will be deleted')
    code = ('import sys,json,importlib.metadata as m;print(json.dumps(dict(version=list(sys.version_info[:3]),'
            'prefix=sys.prefix,base_prefix=sys.base_prefix,packages={d.metadata["Name"].lower().replace("_","-"):d.version for d in m.distributions()})))')
    info = run_json([str(python), '-I', '-c', code])
    if Path(info['prefix']).resolve() != path.resolve() or info['prefix'] == info['base_prefix']:
        raise ValueError(f'Refusing non-venv or mismatched prefix: {path}')
    if info['version'][:2] != [3, 10] or info['version'] < [3, 10, 12]:
        raise ValueError('H100 locks target Python 3.10.12+ (3.10 ABI); use a separate venv')
    return info


def plan_role(role, path):
    lock = REPO / f'deploy/h100/requirements/{role}.lock'
    digest = hashlib.sha256(lock.read_bytes()).hexdigest()
    stamp = path / '.h100-managed.json'
    state = {'role': role, 'lock_sha256': digest, 'source_root': str(REPO), 'schema': 1}
    if path.exists():
        info = inspect_environment(path)
        if stamp.is_file():
            if json.loads(stamp.read_text()) != state:
                raise ValueError(f'Existing environment belongs to another lock/role: {path}; use a new venv')
            action = 'resume_or_verify_managed'
        else:
            extra = set(info['packages']) - BOOTSTRAP_PACKAGES
            if extra:
                raise ValueError(f'Unmanaged populated venv preserved: {path}; packages={sorted(extra)}. Choose a new venv path.')
            action = 'install_into_existing_empty_venv'
    else:
        info = None
        action = 'create_new_venv'
    return {'role': role, 'venv': str(path), 'lock': str(lock), 'state': state,
            'action': action, 'existing_python': info['version'] if info else None}


def verify_lock(target, lock, env):
    expected = {}
    expected_vcs = {}
    for line in Path(lock).read_text().splitlines():
        match = re.fullmatch(r'([A-Za-z0-9_.-]+)==([^ ;]+)', line)
        if match: expected[match[1]] = match[2]
        vcs = re.fullmatch(r'([A-Za-z0-9_.-]+) @ git\+https://[^ ]+@([0-9a-f]{40})', line)
        if vcs: expected_vcs[vcs[1]] = vcs[2]
    code = ('import importlib.metadata as m,json,sys; expected=json.loads(sys.argv[1]);'
            'bad={n:{"expected":v,"actual":m.version(n)} for n,v in expected.items() if m.version(n)!=v};'
            'print(json.dumps({"lock_version_mismatches":bad}));sys.exit(bool(bad))')
    subprocess.run([target, '-I', '-c', code, json.dumps(expected)], check=True, env=env)
    vcs_code = ('import importlib.metadata as m,json,sys; expected=json.loads(sys.argv[1]);'
                'actual={n:json.loads(m.distribution(n).read_text("direct_url.json") or "{}").get("vcs_info",{}).get("commit_id") for n in expected};'
                'bad={n:{"expected":v,"actual":actual[n]} for n,v in expected.items() if actual[n]!=v};'
                'print(json.dumps({"vcs_mismatches":bad}));sys.exit(bool(bad))')
    subprocess.run([target, '-I', '-c', vcs_code, json.dumps(expected_vcs)], check=True, env=env)


def install_role(plan, python, state_root):
    path = Path(plan['venv'])
    if plan['action'] == 'create_new_venv':
        subprocess.run([python, '-m', 'venv', str(path)], check=True)
    inspect_environment(path)
    stamp = path / '.h100-managed.json'
    if not stamp.exists():
        with stamp.open('x') as file: json.dump(plan['state'], file, indent=2)
    target = str(path / 'bin/python')
    env = {**{k: v for k, v in os.environ.items() if not k.startswith('PIP_')},
           'PIP_REQUIRE_VIRTUALENV': 'true', 'PIP_DISABLE_PIP_VERSION_CHECK': '1',
           'PIP_NO_INPUT': '1', 'PIP_CONFIG_FILE': os.devnull, 'PYTHONNOUSERSITE': '1',
           'PIP_CACHE_DIR': str(state_root / 'pip-cache')}
    completion = path / '.h100-install-complete.json'
    if completion.is_file() and json.loads(completion.read_text()) == plan['state']:
        subprocess.run([target, '-m', 'pip', 'check'], check=True, env=env)
        verify_lock(target, plan['lock'], env)
        return
    subprocess.run([target, '-m', 'pip', 'install', '--index-url', 'https://pypi.org/simple',
                    'pip==24.0', 'setuptools==70.0.0', 'wheel==0.43.0'], check=True, env=env)
    attempt = state_root / f'{plan["role"]}-{uuid.uuid4().hex}'
    attempt.mkdir(exist_ok=False)
    report = attempt / 'pip-install-report.json'
    subprocess.run([target, '-m', 'pip', 'install', '--report', str(report),
                    '--index-url', 'https://pypi.org/simple', '--no-build-isolation', '-r', plan['lock']], check=True, env=env)
    subprocess.run([target, '-m', 'pip', 'check'], check=True, env=env)
    verify_lock(target, plan['lock'], env)
    # Import package metadata and source paths without installing the old pyproject
    # or LIBERO's conflicting requirements. Namespace LIBERO is explicitly exposed.
    purelib = subprocess.check_output([target, '-I', '-c', 'import sysconfig;print(sysconfig.get_paths()["purelib"])'], text=True).strip()
    (Path(purelib) / 'vla-reproduction-h100.pth').write_text(str(REPO / 'openvla-oft') + '\n' + str(REPO / 'LIBERO') + '\n')
    freeze = subprocess.check_output([target, '-m', 'pip', 'freeze', '--all'], text=True, env=env)
    (attempt / 'pip-freeze.txt').write_text(freeze)
    completion.write_text(json.dumps(plan['state'], indent=2) + '\n')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-venv', type=Path)
    p.add_argument('--simulator-venv', type=Path)
    p.add_argument('--python', default='python3.10', help='Interpreter used only to create NEW venvs')
    p.add_argument('--state-root', type=Path, required=True)
    p.add_argument('--apply', action='store_true')
    args = p.parse_args(argv)
    if not args.model_venv and not args.simulator_venv: p.error('Specify at least one venv role')
    root = args.state_root.expanduser().resolve()
    roles = [(role, path.expanduser().resolve()) for role, path in
             [('model', args.model_venv), ('simulator', args.simulator_venv)] if path is not None]
    if len({path for _, path in roles}) != len(roles): p.error('Model and simulator must use different venvs')
    if len(roles) == 2 and (roles[0][1].is_relative_to(roles[1][1]) or roles[1][1].is_relative_to(roles[0][1])):
        p.error('Model and simulator venvs must not be nested')
    if any(root == path or root.is_relative_to(path) or path.is_relative_to(root) for _, path in roles):
        p.error('state-root and venv directories must be separate siblings')
    # Validate every target BEFORE mutating any of them.
    plans = [plan_role(role, path) for role, path in roles]
    if args.apply and any(plan['action'] == 'create_new_venv' for plan in plans):
        version = run_json([args.python, '-I', '-c', 'import sys,json;print(json.dumps(list(sys.version_info[:3])))'])
        if version[:2] != [3, 10] or version < [3, 10, 12]:
            p.error('--python must be Python 3.10.12+ in the 3.10 series')
    print(json.dumps({'apply': args.apply, 'plans': plans, 'gpu_work': False,
                      'model_download': False, 'system_changes': False}, indent=2), flush=True)
    if not args.apply: return
    root.mkdir(parents=True, exist_ok=True)
    for plan in plans: install_role(plan, args.python, root)

if __name__ == '__main__': main()
