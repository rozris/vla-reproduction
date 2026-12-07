"""Re-infer all reached D targets in a separate, supervised model session."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
from run_future import HERE, REPO, SHORT, child, job, monitor, idle, port_open
from contract import verify_manifest
from evidence import check, read_arrays, same
from gate_future import validated
from run_episode import ModelClient


def differences(a, b):
    diff = a.astype(np.float64) - b.astype(np.float64)

    def metrics(x):
        return dict(
            mae=np.abs(x).mean(axis=1).tolist(), rmse=np.sqrt((x * x).mean(axis=1)).tolist()
        )

    return dict(
        translation=metrics(diff[:, :3]),
        rotation=metrics(diff[:, 3:6]),
        rotation_abs=np.abs(diff[:, 3:6]).tolist(),
        rotation_axis_rmse=np.sqrt(np.mean(diff[:, 3:6] ** 2, axis=0)).tolist(),
        gripper_abs=np.abs(diff[:, 6]).tolist(),
    )


def replay(root, output, server):
    pl = json.loads((root / "plan.json").read_text())
    coverage = []
    for cell in pl["cells"]:
        name = "task{task}-trial{trial}".format(**cell)
        episode = validated(root / (name + ".json"))
        dest = output / name
        (dest / "trace").mkdir(parents=True)
        policy = ModelClient(
            SimpleNamespace(server=server, config=pl, output=dest, url="ws://127.0.0.1:8765")
        )
        cfg = json.loads((episode / "configuration.json").read_text())
        try:
            check(
                policy.md["server_instance"] != cfg["policy_metadata"]["server_instance"],
                "reuse of online server",
            )
            (dest / "session.json").write_text(
                json.dumps(
                    dict(online=cfg["policy_metadata"]["server_instance"], offline=policy.md),
                    indent=2,
                )
            )
            check(
                policy.md["server_instance"]
                == json.loads((server / "policy_metadata.json").read_text())["server_instance"],
                "unexpected offline server",
            )
            events = [json.loads(x) for x in (episode / "events.jsonl").read_text().splitlines()]
            installed = {e["rid"] for e in events if e["kind"] == "install"}
            receipts = {e["rid"]: e["wire"] for e in events if e["kind"] == "receipt"}
            completed = []
            for e in events:
                if e["kind"] != "model_request" or e["rid"] == 1 or e["rid"] not in installed:
                    continue

                def infer(key):
                    raw, cmd, _, path = policy.predict(read_arrays(episode, key), cfg["language"])
                    return dict(raw=raw, canonical=cmd), path

                pred, rp = infer(e["origin"])
                check(
                    same(pred, read_arrays(episode, f"chunk-{e['rid']}")),
                    "offline prediction differs from online",
                )
                true, rt = infer(f"true-{e['target']}")

                def model_inputs(trace, wire):
                    with np.load((trace / wire).with_suffix(".npz"), allow_pickle=False) as z:
                        return {k: z[k] for k in z.files if k not in ("raw", "canonical")}

                px = model_inputs(dest / "trace", rp)
                tx = model_inputs(dest / "trace", rt)
                check(
                    same(px, model_inputs(episode / "trace", receipts[e["rid"]])),
                    "offline input differs from online",
                )
                input_change = {k: float(np.mean(v != tx[k])) for k, v in px.items()}
                metrics = {k: differences(pred[k], true[k]) for k in pred}
                closed = [np.flatnonzero(x["canonical"][:, 6] > 0) for x in (pred, true)]
                completed.append(e["rid"])
                row = dict(
                    input_changed_fraction=input_change,
                    rid=e["rid"],
                    target=e["target"],
                    predicted_wire=rp,
                    true_wire=rt,
                    metrics=metrics,
                    gripper_disagreement=(
                        pred["canonical"][:, 6] != true["canonical"][:, 6]
                    ).tolist(),
                    first_close_index=[int(v[0]) + 1 if len(v) else None for v in closed],
                )
                (dest / f"{e['rid']:04}.json").write_text(json.dumps(row, allow_nan=False))
            check(set(completed) == installed - {1}, "incomplete offline coverage")
            coverage.append(dict(cell=cell, requests=completed))
        finally:
            policy.worker.close()
    (output / "complete.json").write_text(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--base", type=Path, default=Path.home() / "vla-reproduction")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--gpu-authorized", action="store_true")
    p.add_argument("--worker-server", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    pl = json.loads((a.run / "plan.json").read_text())
    check(pl["predictor"] == "gain_mismatch", "expected D run")
    print(
        json.dumps(
            dict(
                mode="offline",
                condition=pl["delta"],
                cells=pl["cells"],
                coverage="all installed forecasts",
            )
        )
    )
    if a.execute:
        check(
            a.gpu_authorized and os.environ.get("CUDA_VISIBLE_DEVICES") == "0",
            "GPU0 authorization required",
        )
        if a.worker_server:
            replay(a.run, a.output, a.worker_server)
        else:
            import subprocess

            check(
                subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
                == pl["git_sha"],
                "revision differs",
            )
            verify_manifest(pl)
            sys.path.insert(0, str(REPO / "experiments/h100-4patterns"))
            import run_sweep as core

            idle(core)
            check(not port_open(), "busy port")
            a.output.mkdir(parents=True)
            (a.output / "source.json").write_text(json.dumps(pl, indent=2))
            server = a.output.resolve() / "model"
            env = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join(map(str, (REPO / "openvla-oft", REPO / "LIBERO"))),
                HF_HOME=str(a.base / "h100-state/huggingface"),
                PYTHONHASHSEED="7",
            )
            with child(
                [
                    a.base / ".venv-oft-h100/bin/python",
                    SHORT / "serve.py",
                    "--manifest",
                    pl["manifest"],
                    "--plan",
                    a.run.resolve() / "plan.json",
                    "--gpu-authorized",
                    "--precision",
                    "bf16",
                    "--port",
                    "8765",
                    "--output-dir",
                    server,
                ],
                dict(env, MUJOCO_GL="glfw"),
                a.output / "server.log",
                core,
            ) as srv:
                deadline = time.monotonic() + 900
                while not ((server / "policy_metadata.json").exists() and port_open()):
                    monitor(core, [srv])
                    check(
                        srv.poll() is None and time.monotonic() < deadline, "offline startup failed"
                    )
                    time.sleep(1)
                job(
                    [
                        a.base / ".venv-libero-h100/bin/python",
                        HERE / "offline.py",
                        a.run.resolve(),
                        "--output",
                        a.output.resolve(),
                        "--execute",
                        "--gpu-authorized",
                        "--worker-server",
                        server,
                    ],
                    env,
                    a.output / "offline.log",
                    core,
                    srv,
                )
