"""Read-only OFT asset and launch contract checks. No model imports or device queries."""
import errno
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import paths
from batch import check, output
from inventory import PIN, read, sha
from legacy_audit import BASE, FUTURE, H12

UUID = "GPU-42b71344-e33b-7098-6a17-316832e40bd3"
REV = "6d0231af0e48c5985f1ff86908f4674b84bc049b"
MODEL = "moojink/openvla-7b-oft-finetuned-libero-spatial"


def groups():
    yield "h12", "fifo", 0, 0
    yield "h8", "fifo", 0, 0
    for p in (10, 25, 50):
        for mode, deltas in (("oracle", (0,)), ("gain_mismatch", (-.25, -.1, .1, .25))):
            for d in deltas:
                yield "future", mode, p, d


def port_check(port=8765):
    with socket.socket() as sock:
        # Match the POSIX WebSocket server. Reuse TIME_WAIT, never share a listener.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        sock.listen(1)


def stop_server(proc, *, timeout, port=8765):
    """Reap only our Popen child, then confirm the next listener can start."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=timeout)
    for attempt in range(11):
        try:
            port_check(port)
            return
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE or attempt == 10:
                raise
            time.sleep(0.1)


def corpus_files(corpus):
    files = {str(corpus): sha(corpus)}
    rows = read(corpus)
    for task in (0, 6):
        selected = [r for r in rows if r["task"] == task]
        check(len({r["obs_sha"] for r in selected}) >= 10 and
              {r["stage"] for r in selected} == {"initial","before","grasp","move"}, "A1 coverage")
    for row in rows:
        check(row["task"] in (0,6) and row["language"], "A1 task")
        for key, pin in (("observation","obs_sha"), ("reference","reference_sha")):
            path = Path(row[key])
            check(path.is_absolute() and sha(path) == row[pin], "A1 dependency: " + str(path))
            files[str(path)] = row[pin]
    return files


def validate_plan(plan, family, mode, p, delta, *, study=False):
    future = family == "future"
    expected = dict(suite="libero_spatial", manifest_sha256=PIN, precision="bf16", compile="off",
                    chunk=8, seed=7, env_seed=0, video=False, phase="smoke", stall="freeze", sensor_latency_ms=0)
    if future:
        expected.update(mode="zero", predictor=mode, delta=delta, p=p, L=(8*p+99)//100,
                        control_ms=50, internal_ms=2, budget=220, warmup=2, stabilize_steps=10,
                        cells=[dict(task=t,trial=0) for t in (0,1,6)])
    else:
        expected.update(tasks=[0,1,6], trials=1, rtt_mode="zero", fixed_ms=None, physics_ms=50,
                        integrator_ms=2, policy_action_budget=220, warmups=2, stabilize_native_steps=10,
                        extra_transport_ms=0, sensor_phase_ms=0, episodes=9 if family=="h12" else 12)
    if family == "h12":
        expected.update(generated_horizon=12, overlaps=[0,50])
    if family == "h8":
        check(plan.get("generated_horizon",8)==8,"H8 generation")
        expected.update(overlaps=[0,10,25,50])
    else:
        expected.update(model_id=MODEL, checkpoint_revision=REV)
    if study:
        expected["phase"]="study"
        if future:
            expected["cells"]=[dict(task=t,trial=i) for t in range(10) for i in range(10)]
        else:
            expected.update(tasks=list(range(10)),trials=10,episodes=300 if family=="h12" else 400)
    for key, value in expected.items():
        check(plan.get(key)==value, f"{family} plan mismatch: {key}")


def cpu_env():
    return dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


def asset_pins(spec):
    old = Path(spec["old_a1"])
    corpus = old/"corpus.json"
    pins = corpus_files(corpus)
    for name, revision in (("old_h8_tree",BASE),("old_h12_tree",H12),("old_future_tree",FUTURE)):
        tree = spec[name]
        check(subprocess.check_output(["git","-C",tree,"rev-parse","HEAD"],text=True).strip()==revision
              and not subprocess.check_output(["git","-C",tree,"status","--porcelain"]), name)
    prior = Path(spec["old_a1_plan"])
    check(read(prior)["git_commit"]==H12, "old A1 plan")
    pins[str(prior)] = sha(prior)
    directory=Path(spec["old_h12_tree"])/"experiments/extended-horizon-fifo"
    for name,pin in read(prior)["scripts"].items():
        path=directory/name
        check(path.resolve().is_relative_to(directory.resolve()) and sha(path)==pin,"old H12 source "+name)
        pins[str(path)]=pin
    for h in (8,12):
        root = old/f"h{h}"
        for path in [root/"policy_metadata.json",root/"compatibility.json",
                     *(root/f"case-{i}.npz" for i in range(len(read(corpus))))]:
            pins[str(path)] = sha(path)
    return pins


def preflight(spec, full, *, check_port=True):
    check(spec["approved_scope"] in ("oft","all") and spec["gpu0_uuid"]==UUID, "OFT scope/GPU")
    check(0 < spec["oft_trace_budget_bytes"] <= spec["approved_available_bytes"] and
          spec["timeout_s"]>0 and spec["reserve_bytes"]>=0, "OFT allocation")
    if not full:
        return
    if check_port:
        port_check()
    check(asset_pins(spec)==spec["oft_asset_sha256"], "archived A1 inputs changed")
    old = Path(spec["old_h12_tree"])/"experiments/extended-horizon-fifo"
    prior = Path(spec["old_a1_plan"])
    env = cpu_env()
    subprocess.run([spec["sim_python"],"-B","-c",
                    "from pathlib import Path;from gate import compatibility_gate as gate;import sys,json;gate(Path(sys.argv[1]),json.load(open(sys.argv[2])))",
                    spec["old_a1"],prior], cwd=old,env=env,check=True)
    manifest = Path(spec["base"])/"h100-state/spatial-checkpoint-01.json"
    subprocess.run([spec["sim_python"],"-B","-c",
                    "from contract import verify_manifest,SPATIAL_SHA;import sys;verify_manifest(dict(manifest=sys.argv[1],manifest_sha256=SPATIAL_SHA,suite='libero_spatial'),contents=True)",
                    manifest],cwd=paths.HERE.parent/"extended-horizon-fifo",env=env,check=True)
    for role in ("sim","oft"):
        python=spec[role+"_python"]
        freeze=subprocess.check_output([python,"-m","pip","freeze","--all"],env=env)
        check(hashlib.sha256(freeze).hexdigest()==spec["freeze_sha256"][role], role+" freeze changed")
        versions=({"mujoco":"3.3.2","robosuite":"1.4.1","numpy":"1.26.4"} if role=="sim" else
                  read(Path(spec["old_a1"])/"h8/policy_metadata.json")["runtime_inventory"]["packages"])
        if role=="oft":
            check(versions["torch"]=="2.2.0+cu121","archived OFT torch version")
        code="import importlib.metadata as m,json,sys; installed={d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions() if d.metadata['Name']}; sys.exit(0 if sys.prefix!=sys.base_prefix and all(installed.get(k)==v for k,v in json.loads(sys.argv[1]).items()) else 1)"
        subprocess.run([python,"-B","-c",code,json.dumps(versions)],env=env,check=True)
    with tempfile.TemporaryDirectory() as temp:
        for family, mode, p, d in groups():
            root=Path(temp)/f"{family}-{mode}-{p}-{d}"
            root.mkdir()
            subprocess.run([spec["sim_python"],paths.HERE/"oft_child.py","plan",family,root,
                            "--base",spec["base"],"--a1",temp,"--predictor",mode,"--p",str(p),"--delta",str(d)],
                           env=env,check=True)
            plan=read(root/"plan.json")
            validate_plan(plan,family,mode,p,d)
            check(plan.get("git_sha",plan.get("git_commit"))==spec["code_commit"] and
                  Path(plan.get("manifest",manifest))==manifest, "plan checkout or manifest")
