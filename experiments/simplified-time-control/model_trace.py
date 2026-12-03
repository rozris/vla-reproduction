"""Request-scoped external OFT boundary recording. Official forward runs once."""

import hashlib
import json
from pathlib import Path
from time import perf_counter
import uuid
from unittest.mock import patch

import numpy as np

from beyond_eval.serving.protocol import MAX_BYTES, decode_request, pack, validate_actions
from evaluate import json_file, save_arrays


def recorded_prediction(backend, obs, task):
    import torch

    model = backend.parts[0]
    original = model.predict_action
    inputs, signature = {}, {}
    raw = None

    def record(*args, **kwargs):
        nonlocal raw
        if args or signature:
            raise RuntimeError("unexpected or repeated OFT invocation")
        for name, value in kwargs.items():
            if torch.is_tensor(value):
                tensor = value.detach().cpu().contiguous()
                signature[name] = {"dtype": str(tensor.dtype), "shape": list(tensor.shape)}
                # NumPy cannot represent BF16 directly. Preserve ALL original bits.
                if tensor.dtype == torch.bfloat16:
                    inputs[name] = tensor.view(torch.int16).numpy().view(np.uint16).copy()
                else:
                    inputs[name] = tensor.numpy().copy()
            elif isinstance(value, np.ndarray):
                inputs[name] = value.copy()
                signature[name] = {"dtype": str(value.dtype), "shape": list(value.shape)}
            elif value is None or isinstance(value, (str, bool, int, float)):
                signature[name] = value
            elif name in ("action_head", "proprio_projector", "noisy_action_projector"):
                signature[name] = type(value).__qualname__
            else:
                raise TypeError(f"unrecorded predict_action argument {name}")
        if not {"input_ids", "pixel_values", "proprio"} <= inputs.keys():
            raise RuntimeError("missing effective OFT inputs")
        output = original(**kwargs)
        raw = np.asarray(output[0]).copy()
        return output

    with patch.object(model, "predict_action", record):
        canonical = validate_actions(backend.predict(obs, task), 8)
    if raw is None or raw.shape != (8, 7) or not np.isfinite(raw).all():
        raise ValueError("missing or invalid raw OFT output")
    return inputs, signature, raw, canonical


def serve_recorded(backend, metadata, root, host, port):
    from threading import Lock
    from websockets.sync.server import serve

    lock = Lock()

    def handle(connection):
        session = uuid.uuid4().hex
        folder = root / session
        folder.mkdir(parents=True)
        handshake = dict(metadata, trace_session=session, trace_schema=1)
        handshake.pop("contract_sha256", None)
        handshake["contract_sha256"] = hashlib.sha256(
            json.dumps(handshake, sort_keys=True).encode()
        ).hexdigest()
        connection.send(json.dumps(handshake))
        for packet in connection:
            try:
                obs, rec = decode_request(packet)
                rid = rec["request_id"]
                if rec["suite"] != metadata["suite"] or type(rid) is not int or rid < 1:
                    raise ValueError("invalid trace request")
                with lock:
                    backend.synchronize()
                    start = perf_counter()
                    inputs, signature, raw, canonical = recorded_prediction(
                        backend, obs, rec["task"]
                    )
                    backend.synchronize()
                    taken = (perf_counter() - start) * 1000
                # First response completes inference. A separate receipt makes the
                # trace durable/visible before the next sequential request.
                connection.send(
                    pack(
                        actions=canonical,
                        server_inference_ms=np.asarray(taken),
                        request_id=np.asarray(rid),
                    )
                )
                io_start = perf_counter()
                target = folder / f"{rid:05d}.npz"
                sha = save_arrays(target, {**inputs, "raw": raw, "canonical": canonical})
                json_file(
                    target.with_suffix(".json"),
                    dict(
                        request_id=rid,
                        session=session,
                        signature=signature,
                        trace_npz_write_hash_sec=perf_counter() - io_start,
                        server_inference_ms=taken,
                        task=rec["task"],
                        sha256=sha,
                        obs_hash={k: array_hash(v) for k, v in obs.items()},
                    ),
                )
                connection.send(json.dumps({"trace_complete": rid, "sha256": sha}))
            except Exception as exc:
                connection.send(json.dumps({"error": str(exc)}))
                connection.close(code=1011, reason="trace or inference failed")
                return

    with serve(handle, host, port, max_size=MAX_BYTES, compression=None) as server:
        server.serve_forever()


def array_hash(a):
    return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()


def run_server():
    import sys

    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "tools/h100"))
    import serve_oft
    from beyond_eval.serving import server

    root = Path(sys.argv[sys.argv.index("--output-dir") + 1]).resolve() / "requests"

    def serve(backend, metadata, host, port):
        serve_recorded(backend, metadata, root, host, port)

    with patch.object(server, "serve", serve):
        serve_oft.main()


if __name__ == "__main__":
    run_server()
