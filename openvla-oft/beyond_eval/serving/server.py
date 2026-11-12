"""One model per process/venv. WebSocket handshake declares the exact model contract."""
import argparse
import hashlib
import json
import platform
import random
import subprocess
import threading
import time
import uuid
from pathlib import Path
import numpy as np
from .protocol import ACTION_SPACE, MAX_BYTES, VERSION, decode_request, pack, validate_actions
from .registry import MODELS, SUITES, default_checkpoint


def serve(backend, metadata, host='127.0.0.1', port=8000):
    from websockets.sync.server import serve as ws_serve
    with ws_serve(make_handler(backend, metadata), host, port, max_size=MAX_BYTES, compression=None) as server:
        print(json.dumps({'listening': f'ws://{host}:{port}', 'metadata': metadata}), flush=True)
        server.serve_forever()


def make_handler(backend, metadata):
    lock = threading.Lock()  # No concurrent GPU queries; batch-1 serving.
    def handle(connection):
        connection.send(json.dumps(metadata))
        for packet in connection:
            try:
                obs, request = decode_request(packet)
                if request['suite'] != metadata['suite']:
                    raise ValueError('Requested suite differs from loaded checkpoint suite')
                with lock:
                    if hasattr(backend, 'synchronize'): backend.synchronize()
                    start = time.perf_counter()
                    actions = validate_actions(backend.predict(obs, request['task']), metadata['chunk_size'])
                    if hasattr(backend, 'synchronize'): backend.synchronize()
                    inference_ms = (time.perf_counter() - start) * 1000
                connection.send(pack(actions=actions, server_inference_ms=np.array(inference_ms),
                                     request_id=np.array(request['request_id'])))
            except Exception as exc:
                connection.send(json.dumps({'error': f'{type(exc).__name__}: {exc}'}))
                connection.close(code=1011, reason='Inference failed')
                return
    return handle


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=tuple(MODELS), required=True)
    p.add_argument('--suite', choices=SUITES, default='libero_spatial')
    p.add_argument('--checkpoint')
    p.add_argument('--denoising-steps', type=int)
    p.add_argument('--dataset-stats')
    p.add_argument('--text-embeddings')
    p.add_argument('--load-in-4bit', action='store_true')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    args = p.parse_args(argv)
    spec = MODELS[args.model]
    if args.checkpoint is None:
        try: args.checkpoint = default_checkpoint(args.model, args.suite)
        except ValueError as exc: p.error(str(exc))
    if args.denoising_steps is None: args.denoising_steps = spec.denoising_steps
    if args.denoising_steps is not None and args.denoising_steps <= 0:
        p.error('Denoising steps must be positive')
    if args.model == 'openvla_oft' and args.denoising_steps is not None:
        p.error('OpenVLA-OFT is not a denoising policy')
    if args.model != 'openvla_oft' and args.load_in_4bit:
        p.error('4-bit option is OpenVLA-OFT only')
    return args


def main():
    args = options()
    # Validate the target hardware before downloading checkpoints.
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('Model server requires a CUDA GPU')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    spec = MODELS[args.model]
    try:
        source_revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        source_revision = 'unknown'
    if spec.revision != 'bundled' and source_revision != spec.revision:
        raise RuntimeError('Run the server from its pinned upstream repository root; source revision mismatch')
    from .backends import create_backend
    backend = create_backend(args)
    backend.synchronize = torch.cuda.synchronize
    metadata = dict(protocol_version=VERSION, action_space=ACTION_SPACE,
        model=args.model, suite=args.suite, checkpoint=args.checkpoint,
        chunk_size=spec.chunk_size, denoising_steps=args.denoising_steps,
        load_in_4bit=args.load_in_4bit, seed=args.seed, device=torch.cuda.get_device_name(0),
        source_repository=spec.repository, expected_source_revision=spec.revision,
        server_cwd_revision=source_revision, implementation_revision='multi-model-v1',
        precision='4bit' if args.load_in_4bit else 'upstream_native', compilation='upstream_default',
        dataset_stats=args.dataset_stats, text_embeddings=args.text_embeddings,
        python=platform.python_version(), torch=torch.__version__, server_instance=str(uuid.uuid4()))
    config = Path(args.checkpoint) / 'config.json'
    metadata['checkpoint_config_sha256'] = hashlib.sha256(config.read_bytes()).hexdigest() if config.is_file() else None
    metadata['contract_sha256'] = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    serve(backend, metadata, args.host, args.port)

if __name__ == '__main__': main()
