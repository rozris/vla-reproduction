#!/usr/bin/env python3
"""Optional CPU integration: real MuJoCo + production WS + scripted policy, NOT VLA validation.

Requires the simulator venv, configured LIBERO paths, and working OSMesa (or software EGL).
Creates only a new --output-dir. Run from any directory with repo paths installed via .pth.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPO, write_new


def predict(obs, task):
    import numpy as np
    time.sleep(.06)  # Synthetic latency to exercise staleness and empty-queue holds.
    return np.tile([.05, 0, 0, 0, 0, 0, -1.], (8, 1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--software-egl', action='store_true', help='Cloud CPU test only; never use for lab GPU allocation')
    args = p.parse_args()
    if args.output_dir.exists(): p.error('Use a NEW directory')
    if args.software_egl:
        from common import command_output
        if command_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'])['returncode'] == 0:
            p.error('Software EGL test is only allowed on a machine without NVIDIA GPUs')
        os.environ.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', MUJOCO_EGL_DEVICE_ID='0', CUDA_VISIBLE_DEVICES='0')
    else:
        os.environ.update(MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa', CUDA_VISIBLE_DEVICES='-1')
    from websockets.sync.server import serve
    from beyond_eval.serving.protocol import ACTION_SPACE, VERSION
    from beyond_eval.serving.server import make_handler
    metadata = dict(protocol_version=VERSION, action_space=ACTION_SPACE, model='openvla_oft',
        suite='libero_spatial', checkpoint='scripted_CPU_fixture_NO_VLA', chunk_size=8,
        device='CPU scripted fixture', load_in_4bit=False, contract_sha256='scripted-integration-only')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    reports = []
    with serve(make_handler(SimpleNamespace(predict=predict), metadata), '127.0.0.1', 0, compression=None) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            for mode in ('sync', 'async'):
                output = args.output_dir / mode
                command = [sys.executable, str(REPO / 'tools/h100/run_one_task.py'), '--mode', mode,
                    '--policy-url', f'ws://127.0.0.1:{server.socket.getsockname()[1]}',
                    '--virtual-budget-sec', '1.2', '--output-dir', str(output), '--execute', '--gpu-authorized']
                subprocess.run(command, check=True)
                reports.append({'mode': mode,
                    'audit': json.loads((output / 'benchmark/virtual_timing_audit.json').read_text())})
        finally: server.shutdown(); thread.join(5)
    write_new(args.output_dir / 'integration_validation.json', dict(
        scope='Real LIBERO Spatial task0/trial0, dt2ms, period50ms, synthetic 60ms latency, scripted chunk8. No VLA weights or CUDA inference.',
        reports=reports))
    print(args.output_dir / 'integration_validation.json')

if __name__ == '__main__': main()
