"""One condition per directory, with a separate consented GPU supervisor and read-only replay."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time
import uuid
from tail_spec import (STEP2_SCHEMAS, MULTI_SUITE_QUEUE_SCHEMAS, QUEUE_SCHEMAS, ENERGY, DESIGNS, budget_for, task_identity, K, CALIBRATED, FIXED, HERE, ROOT, STAGE, SUITE, check, condition, digest,
                       encode, load_plan, make_plan, publish, read, sha, trials)

BASE = Path.home()/"vla-reproduction"
RUNS = BASE/"h100-runs"


def profile_for(a):
    import pi_device as hw
    from unified_design import GPU,profile,verify_profile
    from priority_plan import initial_states
    from inventory import PIN
    from importlib.metadata import version
    check(not subprocess.check_output(["git","-C",ROOT,"status","--porcelain"]),"dirty checkout")
    rev = subprocess.check_output(["git","-C",ROOT,"rev-parse","HEAD"],text=True).strip()
    uid,pci = GPU[a.gpu_index]
    device = hw.discover(a.gpu_index,uid)
    check(device["pci"]==pci,"PCI mismatch")
    m = a.model
    ref = profile(m) if m=="openvla_oft" else None
    if m=="pi05":
        f = RUNS/"priority-YJaBCiNJ/pi-smoke/approved-profile.json"
        ref = dict(profile=str(f),profile_sha=sha(f),pins=read(f)["models"][m]["contract_sha256"])
    if m=="openvla_oft":
        from unified_design import FUTURE, SOURCE
        review = read((FUTURE if (FUTURE/"approval.json").exists() else SOURCE[m])/"review.json")
        check(ref["pins"]=={k:sha(path) for k,path in review["models"][m].items()},"OFT contract drift")
    spec = verify_profile(m,ref)
    manifest = BASE/"h100-state/spatial-checkpoint-01.json"
    if m=="pi05":
        cfg = spec["models"][m]
        python = cfg["python"]
        check(cfg["priority_pi"] and cfg.get("generation_horizon",10)==10 and not cfg.get("alignment_k8"),"require v4 fixed autotuning profile")
        compile_mode = "JAX strict fixed autotuning / 10 steps"
    else:
        python = spec["oft_python"]
        check(sha(manifest)==PIN==ref["pins"]["checkpoint"],"OFT manifest")
        compile_mode = "disabled"
    ws = subprocess.check_output([python,"-c","import websockets,websockets.sync.server;print(websockets.__version__)"],
                                 text=True).strip()
    return dict(model=m,K=K[m],suite=SUITE,revision=rev,server_sha=sha(HERE/"policy_server.py"),
                server_python=python,profile_file=ref["profile"],profile_sha=ref["profile_sha"],pins=ref["pins"],
                manifest=str(manifest) if m!="pi05" else None,device=device,precision="bf16",
                compilation=compile_mode,transport="loopback websocket NPZ v2 no compression",
                websockets=[version("websockets"),ws],load=a.load_tag,policy="exclusive selected GPU",
                seed=7,env_seed=0,warmups=2,reset_after_warmup=True,stabilize=10,budget=220,
                tick_ns=2_000_000,initial=initial_states())


def start_model(session,profile):
    env = dict(os.environ,MUJOCO_GL="glfw")
    env.pop("PYOPENGL_PLATFORM",None)
    env.pop("MUJOCO_EGL_DEVICE_ID",None)
    search = [ROOT/"openvla-oft"]
    if profile["model"]=="pi05":
        from local_runtime import model_environment
        cfg = read(profile["profile_file"])["models"]["pi05"]
        search.extend([Path(cfg["upstream"])/"src",Path(cfg["upstream"])])
        env = model_environment(cfg,env)
        cwd = cfg["upstream"]
    else:
        cwd = ROOT
        env.update(OFT_NVIDIA_SMI=shutil.which("nvidia-smi"),UNIFIED_OFT_INDEX=str(profile["device"]["index"]),
                   PATH=str(STAGE/"oft-gpu0-bin")+os.pathsep+env["PATH"])
    env["PYTHONPATH"] = os.pathsep.join(map(str,search))
    with (session/"server.log").open("x") as log:
        return subprocess.Popen([profile["server_python"],HERE/"policy_server.py",session],
                                env=env,cwd=cwd,stdout=log,stderr=log,stdin=subprocess.DEVNULL)


def open_trial(folder,plan,uid,ready,world,language,renderer,load):
    from websockets.sync.client import connect
    from tail_wire import Client, TIMEOUT, MAX_BYTES
    from tail_audit import trial_seed
    if plan["schema"] in QUEUE_SCHEMAS:
        from object_queue import evaluate
    else:
        from timeline import evaluate
    from importlib.metadata import version
    profile = plan["profile"]
    seed = trial_seed(profile,uid)
    cfg = dict(id=uid,measurement=plan["measurement_id"],initial=profile["initial"][uid],
               language=language,server=ready,renderer=renderer,load=load,seed=seed)
    if plan["schema"] in DESIGNS:
        task = profile["tasks"][uid.split("/")[0]]
        check(task["language"]==language,"instruction drift")
        cfg.update(suite=profile["suite"],task=task)
    if plan["schema"] in QUEUE_SCHEMAS:
        stage = Path(os.environ["OBJECT_ROUND"])
        cfg.update(round_id=stage.name,round_sha=sha(stage/"round.json"))
    publish(folder/"configuration.json",cfg)
    init = dict(identity=ready["identity"],seed=seed,session=folder.name,language=language)
    if plan["schema"] in DESIGNS:
        init.update(suite=profile["suite"],uid=uid)
    options = {"proxy":None} if int(version("websockets").split(".")[0])>=15 else {}
    with connect("ws://127.0.0.1:"+str(ready["port"]),open_timeout=15,close_timeout=5,
                 max_size=MAX_BYTES,compression=None,**options) as ws:
        client = Client(ws,folder,profile["model"],init)
        from board_energy import record, save_trial
        with record(profile) as trace:
            warm = []
            observation = world.capture()
            for i in (-1,0):
                r = client(i,observation)
                r.pop("actions")
                warm.append(r)
            publish(folder/"warmup.json",warm)
            with (folder/"events.jsonl").open("xb") as stream:
                def emit(event):
                    stream.write(encode(event)+b"\n")
                    stream.flush()
                evaluate(plan["condition"],world.capture,client,world.apply,emit,timeout=2*TIMEOUT+10)
        if plan["schema"]==ENERGY:
            save_trial(folder,profile,trace)


def execute(root,plan,uid,ready):
    import pi_device as hw
    import numpy as np
    from libero.libero import benchmark
    from beyond_eval.environment import create_libero_env
    from tail_physics import PeriodWorld
    from physics import stabilize,digest as state_hash
    from tail_audit import audit
    from smoke import query
    folder = root/"attempts"/uuid.uuid4().hex
    folder.mkdir()
    env = None
    index = plan["profile"]["device"]["index"]
    def monitor():
        try:
            watts = None if plan["schema"]==ENERGY else float(query("--query-gpu=power.draw",index=index))
        except (ValueError,subprocess.CalledProcessError):
            watts = None
        return dict(utc_ns=time.time_ns(),wall_ns=time.perf_counter_ns(),power_w=watts,util_pct_mem_mib=query("--query-gpu=utilization.gpu,memory.used",index=index),
                    compute_pids=query("--query-compute-apps=pid",index=index).splitlines(),
                    host_load=os.getloadavg())
    try:
        t,i = map(int,uid.split("/"))
        name = plan["profile"]["suite"]
        suite = benchmark.get_benchmark_dict()[name]()
        if plan["schema"] in DESIGNS:
            check(task_identity(suite.get_task(t),name)==plan["profile"]["tasks"][str(t)],"task definition drift")
        initial = suite.get_task_init_states(t)[i]
        check(state_hash(initial)==plan["profile"]["initial"][uid],"initial state drift")
        random.seed(7)
        np.random.seed(7)
        env,language = create_libero_env(suite.get_task(t),resolution=256)
        stabilize(env,initial)
        if plan["schema"] in QUEUE_SCHEMAS:
            from object_physics import ObjectWorld
            world = ObjectWorld(env,plan["condition"]["physics_ticks"])
        else:
            world = PeriodWorld(env,plan["condition"]["physics_ticks"])
        if plan["schema"] in DESIGNS:
            check(world.core.horizon>world.core.timestep+plan["profile"]["budget"],"insufficient env horizon")
        open_trial(folder,plan,uid,ready,world,language,hw.active_display.current(world),monitor())
        publish(folder/"end-load.json",monitor())
        env.close()
        env = None
        result = audit(folder,plan,uid,create=True)
        if plan["schema"] in STEP2_SCHEMAS:
            from step2_protocol import timing
            timing(plan["condition"]["mode"], result["summary"])
        publish(root/"ledger"/(uid.replace("/","-")+".json"),
                dict(id=uid,attempt=folder.name,audit_sha=sha(folder/"audit.json"),
                     **({"seed":plan["profile"]["trial_seeds"][uid]} if plan["schema"] in MULTI_SUITE_QUEUE_SCHEMAS else {})))
        print(uid,result["summary"],flush=True)
    except BaseException as exc:
        publish(folder/"invalid.json",dict(id=uid,reason=repr(exc)))
        raise
    finally:
        if env is not None:env.close()


def stopped(root):
    base = root.parent.parent
    return (root/"STOP").exists() or ((base/"sweep.json").is_file() and (base/"STOP").exists())


def worker(session):
    if (ROOT/"repro/assets.lock.json").is_file():
        # Parent preflight hashed the complete immutable tree before launching.
        # Verify config, link and simulator origin again in the worker itself.
        sys.path.insert(1, str(ROOT/"tools/h100"))
        from slim_assets import binding
        binding(full=False, source=True)
    from priority_runner import lease_watch
    import pi_device as hw
    check(os.environ.get("SPATIAL10_SUPERVISED")==str(os.getpgrp())==str(os.getpid()),"missing supervisor")
    root = session.parent.parent
    lease = read(session/"lease.json")
    end = lease["end"]
    lease_watch(end-10)
    plan = read(root/"plan.json")
    profile = plan["profile"]
    check(lease["plan"]==sha(root/"plan.json") and read(session/"profile.json")==profile and
          sha(profile["profile_file"])==profile["profile_sha"] and time.time()+120<end,"lease mismatch")
    hw.activate(profile["device"])
    from board_energy import record, save_load
    proc = None
    try:
        with record(profile) as trace:
            load_start = time.perf_counter_ns()
            proc = start_model(session,profile)
            deadline = min(end-60,time.time()+1200)
            while not (session/"ready.json").exists():
                check(proc.poll() is None and time.time()<deadline,"model startup failed: "+str(session/"server.log"))
                time.sleep(.5)
            ready = read(session/"ready.json")
            check(ready["proof"]["profile"]==digest(profile),"model profile")
            if plan["schema"] in DESIGNS:
                from go_assets import ready_binding
                ready_binding(profile,ready["proof"])
            load_end = time.perf_counter_ns()
        if plan["schema"] in MULTI_SUITE_QUEUE_SCHEMAS:
            ready.update(load_begin_ns=load_start,load_end_ns=load_end)
        if plan["schema"]==ENERGY:
            save_load(session,profile,trace,load_start,load_end,ready)
        if plan["schema"] in QUEUE_SCHEMAS:
            from object_process import model_ready
            model_ready(profile)
        elapsed = []
        for uid in lease["pending"]:
            if stopped(root) or time.time()+90+max(elapsed[-5:],default=120)>=end:break
            check(proc.poll() is None and sha(root/"plan.json")==lease["plan"],"server or plan changed")
            start = time.time()
            execute(root,plan,uid,ready)
            elapsed.append(time.time()-start)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def report(root):
    from tail_audit import done
    p = load_plan(root)
    results = done(root,p)
    return summarize(root,p,results)


def summarize(root,plan,results):
    from collections import Counter
    rows = [v["summary"] for v in results.values()]
    counts = Counter()
    unfinished = invalid = 0
    for folder in (root/"attempts").iterdir():
        if not folder.is_dir():continue
        failed = (folder/"invalid.json").is_file()
        invalid += failed
        if folder.joinpath("configuration.json").exists():
            counts[read(folder/"configuration.json")["id"]] += 1
        elif failed:
            counts[read(folder/"invalid.json")["id"]] += 1
        unfinished += not failed and not (folder/"audit.json").is_file()
    missing = sorted(set(plan["trials"])-results.keys())
    summary = dict(measurement=plan["measurement_id"],condition=plan["condition"],scope=plan["scope"],
                   valid=len(rows),planned=len(plan["trials"]),provisional=bool(missing),missing=missing,
                   invalid_attempts=invalid,incomplete_attempts=unfinished,retries=sum(n-1 for n in counts.values()),
                   calibration_sha=plan["calibration_sha"],budget_ns=budget_for(plan["condition"])*plan["condition"]["physics_period_ns"])
    if rows:
        summary["success_rate"] = statistics.mean(int(r["success"]) for r in rows)
        summary["budget_rate"] = statistics.mean(int(r["budget_hit"]) for r in rows)
        summary["timeout_rate"] = statistics.mean(int(not r["success"]) for r in rows)
        summary["peak_rtt_ns"] = max(r["max_rtt_ns"] for r in rows)
        for k in rows[0]:
            if k not in ("success","budget_hit"):
                summary["mean_"+k] = statistics.mean(r[k] for r in rows)
        for k in ("P_ns","V_ns","W_ns","N"):
            values = [r[k] for r in rows if r["success"]]
            summary["success_"+k] = statistics.mean(values) if values else None
            task_values = {}
            for uid,result in results.items():
                if result["summary"]["success"]:
                    task_values.setdefault(uid.split("/")[0],[]).append(result["summary"][k])
            summary["equal_task_success_"+k] = (statistics.mean(statistics.mean(v) for v in task_values.values())
                                                if task_values else None)
        summary["successful_tasks"] = len(task_values)
    return summary


def launch(a):
    import pi_device as hw
    from smoke import supervise,disk_bytes
    from tail_audit import done
    check(a.gpu_authorized and a.gpu_index is not None and a.deadline and a.bytes and a.bytes>0
          and a.reserve is not None and a.reserve>=0 and a.load_tag,"explicit laboratory allocation required")
    dt = datetime.fromisoformat(a.deadline)
    check(dt.utcoffset() is not None and dt.timestamp()>time.time()+240,"future absolute deadline required")
    end = dt.timestamp()
    root = a.out.resolve()
    with (RUNS/f".pi-k8-{a.gpu_index}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if hasattr(a,"go_profile"):
            from go_assets import inspect_group
            p = a.go_profile
            check(p["experiment"] in DESIGNS and hw.discover(a.gpu_index,p["device"]["uuid"])==p["device"]
                  and sha(a.assets)==p["assets_sha"] and p["load"]==a.load_tag,"GO allocation or ledger drift")
        else:
            p = profile_for(a)
        hw.oft_active(RUNS,p["device"])
        plan = make_plan(p,a.scope,a.mode,a.period_mode,a.overlap_pct,a.calibration)
        if plan["schema"] not in QUEUE_SCHEMAS and (root.parent.parent/"sweep.json").exists() and a.mode!="sync":
            check(read(root.parent/"sync/plan.json")["profile"]==p,"different sync profile")
        if a.resume:
            check(read(root/"plan.json")==plan,"resume profile mismatch")
        else:
            root.mkdir(parents=True)
            for key in ("ledger","attempts","sessions"):(root/key).mkdir()
            publish(root/"plan.json",plan)
        with (root/"runner.lock").open("a") as local:
            fcntl.flock(local,fcntl.LOCK_EX|fcntl.LOCK_NB)
            committed = done(root,plan)
            pending = [x for x in plan["trials"] if x not in committed]
            if pending:
                check(not stopped(root),"STOP set")
                if plan["schema"] in DESIGNS:
                    entry = read(a.assets)["groups"][p["suite"]+"__"+p["model"]]
                    check(inspect_group(p["suite"],p["model"],entry,DESIGNS[plan["schema"]])==entry,"GO assets changed")
                session = root/"sessions"/uuid.uuid4().hex
                session.mkdir()
                publish(session/"profile.json",p)
                publish(session/"lease.json",dict(plan=sha(root/"plan.json"),end=end,pending=pending,
                        bytes=a.bytes,reserve=a.reserve,device=p["device"],explicit_gpu_authorization=True))
                env = dict(os.environ,**hw.environment(p["device"],session),PYTHONHASHSEED="7",
                           PYOPENGL_PLATFORM="egl",MUJOCO_GL="egl",PYTHONDONTWRITEBYTECODE="1")
                env.pop("MUJOCO_EGL_DEVICE_ID",None)
                env["PYTHONPATH"] = os.pathsep.join(map(str,[ROOT/"openvla-oft",ROOT/"LIBERO"]))
                env["MEASUREMENT_PHASE"] = plan["scope"]+" "+root.name
                used = disk_bytes(root)
                if plan["schema"] in QUEUE_SCHEMAS:
                    used = disk_bytes(root.parent.parent)
                check(used<a.bytes and shutil.disk_usage(root).free>=a.reserve+a.bytes-used and
                      time.time()+240<end,"insufficient capacity or time")
                if plan["schema"] in QUEUE_SCHEMAS:
                    from object_process import ready_barrier
                    ready_barrier(a,root,plan)
                supervise([sys.executable,HERE/"run.py","--worker",session],env,p["device"]["uuid"],root,
                          a.reserve,end-time.time()-30,a.bytes,device=p["device"])
            result = report(root)
            print(json.dumps(result))
            check(not result["provisional"],"stopped before completion; resume this directory")
            if not (root/"summary.json").exists():publish(root/"summary.json",result)
            check(read(root/"summary.json")==result,"changed summary")


def main():
    if len(sys.argv)==3 and sys.argv[1]=="--worker":return worker(Path(sys.argv[2]))
    if len(sys.argv)==3 and sys.argv[1]=="--audit":
        print(json.dumps(report(Path(sys.argv[2]).resolve())))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",choices=K,required=True)
    parser.add_argument("--mode",choices=["sync","aligned_tail"],required=True)
    parser.add_argument("--period-mode",choices=[FIXED,*CALIBRATED],required=True)
    parser.add_argument("--overlap-pct",type=int,required=True)
    parser.add_argument("--calibration",type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--scope",choices=["smoke","study"],default="smoke")
    parser.add_argument("--gpu-index",type=int,choices=[0,1])
    parser.add_argument("--gpu-authorized",action="store_true")
    parser.add_argument("--load-tag")
    parser.add_argument("--deadline")
    parser.add_argument("--bytes",type=int)
    parser.add_argument("--reserve",type=int)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--dry-run",action="store_true")
    a = parser.parse_args()
    cal = None
    if a.calibration:
        from calibrate import verified
        source = read(Path(read(a.calibration)["source"])/"plan.json")["profile"]
        check(source["model"]==a.model and (a.gpu_index is None or a.gpu_index==source["device"]["index"])
              and (not a.load_tag or source["load"]==a.load_tag),"calibration source")
        if a.dry_run:cal = verified(a.calibration,source,a.scope)
    c = condition(a.model,a.mode,a.period_mode,a.overlap_pct,cal,preview=True)
    check(not a.calibration or a.period_mode in CALIBRATED,"unexpected calibration")
    if a.dry_run:
        print(json.dumps(dict(**c,scope=a.scope,trials=len(trials(a.scope)),
                              calibration=str(a.calibration) if a.calibration else None,
                              period_status="known" if c["control_period_ns"] is not None else "uncalibrated")))
        return
    check(a.period_mode not in CALIBRATED or a.calibration,"missing calibration")
    launch(a)


if __name__=="__main__":main()
