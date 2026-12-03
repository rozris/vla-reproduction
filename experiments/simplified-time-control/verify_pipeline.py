"""CPU integration: real LIBERO, video, WebSocket and torch tensors, fixture policy only."""

import argparse
import os
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

from websockets.sync.server import serve

from beyond_eval.serving.protocol import ACTION_SPACE, VERSION
from evaluate import json_file
from model_trace import serve_recorded
from run_episode import MANIFEST, MODEL, REV, main
from test_model_trace import BackendFixture


def run(root):
    # Keep this diagnostic off physical GPUs and the actual H100 startup path.
    if os.environ.get("MUJOCO_GL") != "osmesa" and not (
        os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1"
        and os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1")
    ):
        raise ValueError("requires a software-rendering environment")
    root.mkdir(exist_ok=False, parents=True)
    output = root / "fixture-episode"
    output.mkdir()
    md = dict(
        protocol_version=VERSION,
        action_space=ACTION_SPACE,
        model="openvla_oft",
        suite="libero_spatial",
        chunk_size=8,
        trace_schema=1,
        model_id=MODEL,
        checkpoint_revision=REV,
        precision="bf16",
        seed=7,
        load_in_4bit=False,
        compilation="disabled",
        checkpoint_manifest_sha256=MANIFEST,
        synthetic_fixture=True,
        note="Handshake compatibility test. No model weights loaded.",
    )
    sockets = []
    ready = Event()

    def bind(handler, host, port, **options):
        sock = serve(handler, host, 0, **options)
        sockets.append(sock)
        ready.set()
        return sock

    with patch("websockets.sync.server.serve", bind):
        thread = Thread(
            target=serve_recorded,
            args=(BackendFixture(), md, root / "model/requests", "127.0.0.1", 0),
            daemon=True,
        )
        thread.start()
        if not ready.wait(10):
            raise RuntimeError("fixture server startup failed")
        try:
            port = sockets[0].socket.getsockname()[1]
            main(
                SimpleNamespace(
                    output=output,
                    server=root / "model",
                    url=f"ws://127.0.0.1:{port}",
                    task=0,
                    trial=0,
                    p=50,
                    mode="fixed",
                    fixed_ms=237.0,
                    video=True,
                ),
                fixture=True,
            )
        finally:
            sockets[0].shutdown()
            thread.join(10)
    json_file(
        root / "result.json",
        dict(
            real_libero=True,
            policy="CPU test double",
            passed=True,
            task=0,
            overlap_pct=50,
            fixed_rtt_ms=237,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
