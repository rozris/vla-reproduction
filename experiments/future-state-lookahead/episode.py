"""One supervised BF16 episode, or CPU observation-dependent verification fixture."""

import argparse
import json
from pathlib import Path
import sys
import subprocess
import random
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from shadow import new_world, isolated_rng, rng, digest
from physics import digest as baseline_hash
from transport import SimulationConnection
from engine import evaluate, write_json, rng_components
from evidence import audit
from libero.libero import benchmark

SHORT = Path(__file__).resolve().parents[1] / "short-p50-alignment"
sys.path.insert(0, str(SHORT))
from run_episode import ModelClient


def fixture_policy(obs):
    xyz = obs["robot0_eef_pos"]
    raw = np.tile([0.18, -0.12, -0.24, 0.02, -0.04, 0.03, 1.0], (8, 1))
    raw[:, :3] += np.asarray(xyz) * 0.035
    raw[:, 0] += np.arange(8) * 0.008
    raw[:, 6] = np.where(np.arange(8) < 4, -1.0, 1.0)
    return raw, raw.copy(), 0.0, "scripted"


class ReplayBoundary(Exception):
    """Stop a diagnostic replay after recording the requested video frame."""


def run(root, c, server=None, *, replay=None):
    root.mkdir()
    (root / "trace").mkdir()
    s = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = s.get_task(c["task"])
    initial = s.get_task_init_states(c["task"])[c["trial"]]
    random.seed(7)
    np.random.seed(7)
    main = new_world(task, initial)
    branch = client = video = None
    def model_setup_call(operation, fn):
        before = rng_components()
        try:
            return fn()
        finally:
            with (root / "model_setup_rng.jsonl").open("a") as out:
                print(json.dumps(dict(operation=operation, before=before, after=rng_components())), file=out)

    try:
        init_start = perf_counter()
        if c["predictor"] != "fifo" and c["p"]:
            with isolated_rng(rng()):
                branch = new_world(task, initial)
        c = dict(c, shadow_init_s=perf_counter() - init_start if branch else 0.0)
        if replay is not None:
            if server is not None:
                raise ValueError("replay requires saved chunks only")
            replay.check_start(initial, main)
            predict = replay.predict
        elif server is None:
            if not c.get("fixture"):
                raise ValueError("missing BF16 server")
            predict = fixture_policy
        else:
            if c.get("fixture"):
                raise ValueError("fixture cannot use BF16 server")
            client = model_setup_call("model_connect", lambda: ModelClient(
                SimpleNamespace(config=c, server=server, output=root, url="ws://127.0.0.1:8765"),
                connection_type=SimulationConnection,
            ))
            md = client.md
            if (
                md.get("synthetic_fixture")
                or md["server_instance"]
                != json.loads((server / "policy_metadata.json").read_text())["server_instance"]
            ):
                raise ValueError("wrong model process")
            c = dict(c, policy_metadata=md)

            def predict(obs):
                return client.predict(obs, task.language)

        c = dict(
            c,
            start_state=main.telemetry(),
            initial_hash=baseline_hash(initial),
            start_hash=baseline_hash(main.integration()),
            language=task.language,
            warmups=[] if replay else [model_setup_call("warmup", lambda: predict(main.warmup_obs))[3] for _ in range(2)],
        )
        write_json(root / "configuration.json", c)

        def frame(w):
            video.stdin.write(w.capture()["agentview_image"][::-1, ::-1].tobytes())

        if c.get("video"):
            video = subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-n",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "256x256",
                    "-r",
                    "20",
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(root / "physics.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
        result = evaluate(
            main,
            branch,
            predict,
            root,
            predictor=c["predictor"],
            p=c["p"],
            delta=c["delta"],
            budget=c["budget"],
            frame=frame if video else None,
            after_frame=replay.boundary if replay else None,
        )
        if video:
            video.stdin.close()
            if video.wait():
                raise RuntimeError("video encoding failed")
            from audit import verify_frames

            verify_frames(root / "physics.mp4", result["applied"])
        write_json(root / "audit.json", audit(root))
    except ReplayBoundary:
        if replay is None:
            raise
        if video:
            video.stdin.close()
            if video.wait():
                raise RuntimeError("replay encoding failed")
            from audit import verify_frames
            verify_frames(root / "physics.mp4", replay.stop)
    except BaseException as e:
        write_json(root / "invalid.json", dict(reason=type(e).__name__, message=str(e)))
        raise
    finally:
        if video and video.poll() is None:
            video.stdin.close()
            video.wait()
        if client:
            client.worker.close()
        if branch:
            branch.env.close()
        main.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    run(args.output, dict(plan, **plan["cells"][args.index]), args.server)
