"""One independent supervisor per model, one rendezvous per condition."""
import os
import signal
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

from tail_spec import HERE, check, digest, publish, read, sha


def capacity(root, cap, reserve):
    from smoke import disk_bytes
    used = disk_bytes(root)
    check(cap > used and reserve >= 0 and shutil.disk_usage(root).free >= reserve + cap-used,
          "combined output capacity")
    return used


def ready_barrier(a, root, plan):
    # run.launch holds the existing per-device flock until its supervisor returns.
    stage = Path(a.stage)
    check(not (stage.parents[1]/"STOP").exists(), "STOP before launch")
    publish(stage/(a.model+".ready"), dict(plan=sha(root/"plan.json"), model=a.model,
                                         profile=digest(plan["profile"])))
    wait_for(stage, "start")


def wait_for(stage, name):
    while not (stage/name).exists():
        check(not (stage.parents[1]/"STOP").exists(), "STOP at barrier")
        time.sleep(.1)


def model_ready(profile):
    stage = Path(os.environ["OBJECT_ROUND"])
    publish(stage/(profile["model"]+".loaded"), dict(profile=digest(profile)))
    wait_for(stage,"evaluate")
    check(not (stage.parents[1]/"STOP").exists(), "STOP after load")


def child(stage, model):
    import run
    from object_diag import header, job
    spec = read(stage/"round.json")
    out = stage.parents[1]
    check(spec["approval"] is True and spec["parent_pid"]==os.getppid() and spec["sweep"]==sha(out/"sweep.json") and model in spec["models"],
          "unapproved round")
    h = header(out)
    pr = h["profiles"][model]
    args = job(out, pr, spec["mode"])
    dev = pr["device"]
    check(spec["profile"][model]==digest(pr) and os.environ["CUDA_VISIBLE_DEVICES"]==dev["uuid"],
          "child device/profile")
    args.update(stage=str(stage),assets=Path(spec["assets"]),gpu_authorized=True,gpu_index=dev["index"],
                load_tag=pr["load"],deadline=spec["deadline"],bytes=spec["cap"],reserve=spec["reserve"])
    def abort(*_):
        raise SystemExit("parent stopped this supervisor")
    signal.signal(signal.SIGTERM, abort)
    import threading
    def watch_parent():
        while os.getppid()==spec["parent_pid"]:
            time.sleep(1)
        os.kill(os.getpid(), signal.SIGTERM)
    threading.Thread(target=watch_parent,daemon=True).start()
    run.launch(SimpleNamespace(**args))


def rendezvous(stage, spec, commands, guard, *, loaded=True):
    """Own only the children started here. Workers have run.launch's separate supervised PGIDs."""
    children = {}
    out = stage.parents[1]
    start = time.perf_counter_ns()
    status = "interrupted"
    try:
        guard()
        for model,(cmd,env) in commands.items():
            with (stage/(model+".log")).open("x") as log:
                children[model] = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log,
                                                   stderr=log, env=env, start_new_session=True)
        gates = [("ready","start")] + ([("loaded","evaluate")] if loaded else [])
        while True:
            codes = {m:p.poll() for m,p in children.items()}
            if "total_bytes" in spec and not gates and (out/"STOP").exists() and None in codes.values():
                guard()
                time.sleep(.15)
                continue
            check(all(c in (0,None) for c in codes.values()), f"supervisor error {codes}, logs {stage}")
            guard()
            if gates:
                check(all(c is None for c in codes.values()), "child exited before barrier")
                phase,release = gates[0]
                if all((stage/(m+"."+phase)).exists() for m in children):
                    for m in children:
                        receipt = read(stage/(m+"."+phase))
                        check(receipt["profile"]==spec["profile"][m],"barrier profile")
                        if phase=="ready":
                            path = out/m/spec["mode"]/"plan.json"
                            check(receipt["model"]==m and receipt["plan"]==sha(path)
                                  and read(path)["profile"]==read(out/"sweep.json")["profiles"][m],
                                  "crossed child logs")
                    publish(stage/release, dict(at_ns=time.perf_counter_ns()))
                    gates.pop(0)
            elif all(c==0 for c in codes.values()):
                status = "ok"
                break
            time.sleep(.15)
    except BaseException:
        (out/"STOP").touch(exist_ok=True)
        # Normal STOP is observed between trials. Exceptions here are hard safety limits.
        for proc in children.values():
            if proc.poll() is None:
                proc.terminate()
        raise
    finally:
        for proc in children.values():
            proc.wait()
        publish(stage/"end.json",dict(status=status,start_ns=start,end_ns=time.perf_counter_ns(),
                                      codes={m:p.returncode for m,p in children.items()}))


def run_group(a, h, mode, models, sweep_pin):
    import pi_device
    from datetime import datetime
    out = a.out
    end = datetime.fromisoformat(a.deadline).timestamp()
    last = 0

    def guard():
        nonlocal last
        check(time.time()<end-25,"allocation expired")
        check(sha(out/"sweep.json")==sweep_pin, "sweep changed")
        if time.monotonic()-last >= 2:
            if getattr(a,"total_bytes",None):
                capacity(out.parents[1],a.total_bytes,a.reserve)
            capacity(out,a.bytes,a.reserve)
            last=time.monotonic()

    check(not (out/"STOP").exists(), "STOP")
    guard()
    stage=out/"rounds"/uuid.uuid4().hex
    stage.mkdir(parents=True)
    spec=dict(parent_pid=os.getpid(),mode=mode, models=models, approval=a.gpu_authorized, assets=str(a.assets.resolve()),
              deadline=a.deadline,cap=a.bytes,reserve=a.reserve,sweep=sweep_pin,
              profile={m:digest(h["profiles"][m]) for m in models})
    if getattr(a,"total_bytes",None):
        spec.update(total_bytes=a.total_bytes)
    publish(stage/"round.json",spec)
    commands={}
    for model in models:
        private=stage/model
        private.mkdir()
        env=dict(os.environ, **pi_device.environment(h["profiles"][model]["device"],private),
                 OBJECT_ROUND=str(stage))
        commands[model]=([sys.executable,HERE/"object_process.py",stage,model],env)
    print(mode,models,stage,flush=True)
    rendezvous(stage,spec,commands,guard)
    capacity(out,a.bytes,a.reserve)


if __name__=="__main__":
    child(Path(sys.argv[1]),sys.argv[2])
