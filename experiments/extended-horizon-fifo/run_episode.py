"""One native50 short-task trial. Launched under the GPU supervisor, in the sim venv."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter

import numpy as np
from beyond_eval.environment import create_libero_env
from worker import RemoteInferenceWorker
import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "future-state-lookahead"))
from transport import SimulationConnection
from beyond_eval.serving.protocol import RAW_KEYS

from contract import SCHEMA, BUDGET, check_metadata, read
from audit import record_audit
from evaluate import evaluate, json_file
from model_trace import array_hash


class ModelClient:
    def __init__(self, args, *, connection_type=SimulationConnection):
        self.worker = RemoteInferenceWorker(
            args.url, "openvla_oft", args.config["suite"], timeout=180, connection_type=connection_type
        )
        self.md = self.worker.metadata
        try:
            check_metadata(self.md, args.config)
            if self.md.get("trace_schema") != 1 or not re.fullmatch(
                r"[a-f0-9]{32}", self.md.get("trace_session", "")
            ):
                raise ValueError("unexpected model trace")
        except Exception:
            self.worker.close()
            raise
        self.output = args.output
        self.session = args.server / "requests" / self.md["trace_session"]

    def predict(self, obs, task):
        start = perf_counter()
        prediction = self.worker.submit(obs, task, start).result(timeout=180)
        measured = perf_counter() - start
        receipt = json.loads(self.worker.connection.recv(timeout=180))
        if receipt.get("trace_complete") != prediction.request_id:
            raise RuntimeError(f"model trace failed: {receipt}")
        file = self.session / f"{prediction.request_id:05d}.json"
        record = json.loads(file.read_text())
        if (
            record["request_id"] != prediction.request_id
            or record["task"] != task
            or record["sha256"] != receipt["sha256"]
            or record["session"] != self.md["trace_session"]
            or record["obs_hash"] != {k: array_hash(obs[k]) for k in RAW_KEYS}
        ):
            raise RuntimeError("server observed different snapshot or request")
        with np.load(file.with_suffix(".npz"), allow_pickle=False) as z:
            raw = z["raw"]
            if not np.array_equal(prediction.actions, z["canonical"]):
                raise RuntimeError("transport changed converted actions")
        return raw, prediction.actions, measured, os.path.relpath(file, self.output / "trace")


def main(args, *, fixture=False):
    from libero.libero import benchmark
    from physics import Physics, digest, stabilize

    cfg = args.config
    suite_name = cfg["suite"]
    limit = BUDGET[suite_name]
    if (
        cfg["policy_action_budget"] != limit
        or args.p not in cfg["overlaps"]
        or args.task not in cfg["tasks"]
        or not 0 <= args.trial < cfg["trials"]
    ):
        raise ValueError("episode arguments differ from plan")
    import random
    random.seed(7)
    np.random.seed(7)
    suite = benchmark.get_benchmark_dict()[suite_name]()
    state = suite.get_task_init_states(args.task)[args.trial]
    env, task = create_libero_env(suite.get_task(args.task), resolution=256)
    try:
        obs = stabilize(env, state)
        physics = Physics(env)
        if physics.core.horizon - physics.core.timestep < limit:
            raise ValueError("environment horizon cannot accommodate suite budget")
        client = ModelClient(args)
        try:
            if bool(client.md.get("synthetic_fixture")) != fixture:
                raise ValueError("unexpected policy type")
            if not fixture:
                startup = json.loads((args.server / "policy_metadata.json").read_text())
                if client.md["server_instance"] != startup["server_instance"]:
                    raise ValueError("connected to another model process")
            origin = physics.integration()
            warmup = [client.predict(obs, task)[-1] for _ in range(2)]
            if not np.array_equal(physics.integration(), origin):
                raise RuntimeError("warmup changed live state")
            json_file(
                args.output / "configuration.json",
                dict(
                    schema=SCHEMA,
                    policy=args.policy,
                    task_id=args.task,
                    trial=args.trial,
                    suite=suite_name,
                    overlap_pct=args.p,
                    virtual_rtt_mode=args.mode,
                    fixed_rtt_ms=args.fixed_ms,
                    policy_action_budget=limit,
                    chunk_size=8,
                    env_seed=0,
                    seed=7,
                    control_ms=50,
                    model_ms=2,
                    stabilization_ms=500,
                    warmup_trace_paths_relative_to_trace=warmup,
                    initial_state_sha=digest(state),
                    start_state=physics.telemetry(),
                    start_integration_sha=digest(origin),
                    policy_metadata=client.md,
                    task_language=task,
                    config_source="../../plan.json",
                ),
            )
            video = None

            def frame(world, _, pt, vt):
                camera = world.capture()["agentview_image"]
                video.stdin.write(camera[::-1, ::-1].tobytes())

            if args.video:
                video = subprocess.Popen(
                    [
                        "ffmpeg",
                        "-loglevel",
                        "error",
                        "-n",
                        "-f",
                        "rawvideo",
                        "-pixel_format",
                        "rgb24",
                        "-video_size",
                        "256x256",
                        "-framerate",
                        "20",
                        "-i",
                        "-",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(args.output / "physics.mp4"),
                    ],
                    stdin=subprocess.PIPE,
                )
            try:
                evaluate(
                    physics,
                    lambda sample, rid: client.predict(sample, task),
                    args.output / "trace",
                    p=args.p,
                    mode=args.mode,
                    fixed_ms=args.fixed_ms,
                    frame=frame if video else None,
                    suite=suite_name,
                    limit=limit,
                    policy=args.policy,
                )
            finally:
                if video:
                    video.stdin.close()
                    if video.wait() != 0:
                        raise RuntimeError("video encoder failed")
            record_audit(args.output / "trace", args.p, limit)
        finally:
            client.worker.close()
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--p", type=int, required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--fixed-ms", type=float)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--policy", choices=["fifo_full", "align12"], required=True)
    args = parser.parse_args()
    args.config = read(args.plan)
    if args.policy not in args.config["policies"]:
        parser.error("policy differs from plan")
    if args.mode != "zero" or args.fixed_ms is not None or args.video != args.config["video"]:
        parser.error("short trials require zero RTT and planned video mode")
    args.output.mkdir(exist_ok=False)
    try:
        main(args)
    except Exception as error:
        json_file(
            args.output / "invalid.json",
            dict(valid=False, reason=type(error).__name__, message=str(error)),
        )
        raise
