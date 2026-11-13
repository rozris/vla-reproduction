"""Read-only inventory and explicit, single-GPU authorization for H100 helpers."""
from __future__ import annotations
import hashlib
import ctypes.util
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def command_output(command, cwd=None):
    try:
        result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, timeout=20)
        return {'returncode': result.returncode, 'stdout': result.stdout.strip(),
                'stderr': result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'returncode': None, 'stdout': None, 'stderr': str(exc)}


def inventory():
    """Does not import torch/TF, create a CUDA context, or read credentials/env dumps."""
    packages = {}
    for name in ('torch', 'torchvision', 'torchaudio', 'transformers', 'tokenizers',
                 'numpy', 'tensorflow', 'tensorflow-datasets', 'tensorflow-metadata',
                 'bitsandbytes', 'robosuite', 'mujoco', 'websockets', 'dlimp', 'peft'):
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = None
    vcs = {}
    for name in ('transformers', 'dlimp'):
        try:
            direct = json.loads(importlib.metadata.distribution(name).read_text('direct_url.json') or '{}')
            vcs[name] = direct.get('vcs_info', {}).get('commit_id')
        except importlib.metadata.PackageNotFoundError: vcs[name] = None
    return dict(schema=1, python=platform.python_version(), executable=sys.executable,
        venv=sys.prefix != sys.base_prefix, platform=platform.platform(), packages=packages,
        vcs_commits=vcs,
        git_commit=command_output(['git', 'rev-parse', 'HEAD'], REPO),
        git_status=command_output(['git', 'status', '--porcelain'], REPO),
        gpu_inventory=command_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,driver_version',
                                      '--format=csv,noheader,nounits']),
        cuda_toolkit=command_output(['nvcc', '--version']),
        locks={p.name: digest(p) for p in (REPO / 'deploy/h100/requirements').glob('*.lock')},
        executables={name: shutil.which(name) for name in ('git', 'gcc', 'ffmpeg')},
        shared_libraries={name: ctypes.util.find_library(name) for name in ('OSMesa', 'EGL', 'GL', 'GLU')})


def require_gpu_authorization(authorized):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not authorized:
        raise ValueError('GPU use requires --gpu-authorized AFTER lab allocation approval')
    if not visible or ',' in visible or visible.strip() != visible or visible == '-1':
        raise ValueError('Set CUDA_VISIBLE_DEVICES to exactly ONE allocated GPU index/UUID; no default selection')
    if not (visible.isdecimal() or visible.startswith(('GPU-', 'MIG-'))):
        raise ValueError('Invalid single-GPU selection')
    return visible


def require_egl_authorization(authorized):
    visible = require_gpu_authorization(authorized)
    egl = os.environ.get('MUJOCO_EGL_DEVICE_ID', '')
    if not visible.isdecimal() or egl != visible:
        raise ValueError('EGL needs matching numeric CUDA_VISIBLE_DEVICES and MUJOCO_EGL_DEVICE_ID; '
                         'verify physical/EGL device mapping, or use CPU OSMesa')


def torch_inventory(torch):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible CUDA GPU is required')
    prop = torch.cuda.get_device_properties(0)
    try: runtime_package = importlib.metadata.version('nvidia-cuda-runtime-cu12')
    except importlib.metadata.PackageNotFoundError: runtime_package = None
    return dict(torch_version=torch.__version__, torch_cuda_build_version=torch.version.cuda,
        cuda_runtime_package_version=runtime_package,
        cudnn_version=torch.backends.cudnn.version(), logical_device=0,
        gpu_name=prop.name, gpu_memory_bytes=prop.total_memory,
        gpu_uuid=str(prop.uuid) if getattr(prop, 'uuid', None) is not None else None,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        compute_capability=[prop.major, prop.minor], bf16_supported=torch.cuda.is_bf16_supported())


def execution():
    return {'argv': [sys.executable, *sys.argv], 'shell_command': shlex.join([sys.executable, *sys.argv])}
