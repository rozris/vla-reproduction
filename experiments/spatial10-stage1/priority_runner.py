"""Plan-bound serial GPU0 worker, with immutable per-cell completion records."""
import argparse
from contextlib import contextmanager,ExitStack
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid

import paths
from batch import check,output,artifacts
from inventory import read,sha
from design import digest
from priority_plan import load,validate_pi
from priority_evidence import audit_new,family
from oft_preflight import port_check,stop_server,UUID,preflight
from smoke import gpu,query,inspect


def signature(path):
    s=Path(path).stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def verify_pins(pins,sigs):
    # Only immutable files whose identity/size/timestamps changed need their bytes reread.
    for path,pin in pins.items():
        if signature(path)!=sigs[path]:check(sha(path)==pin,"changed evidence: "+path)


def restore(root,p,r,pin):
    done={}
    for row in p["cells"]:
        cid=row["cell_id"];adopted=r["adopted"].get(cid)
        if adopted:
            check(all(d in done for d in row["requires"]) and sha(adopted["receipt"])==adopted["sha256"],"legacy dependency or receipt")
            old=read(adopted["receipt"])
            verify_pins(old["artifacts"],old["signatures"])
            done[cid]=adopted
    for row in p["cells"]:
        cid=row["cell_id"];path=root/"ledger"/(cid+".json")
        if not path.exists():continue
        entry=read(path)
        check(cid not in done and entry["cell_id"]==cid and entry["plan_sha256"]==pin and
              entry["dependencies"]=={d:done[d]["sha256"] for d in row["requires"]} and entry["audit"]=="PASS","ledger mismatch")
        check(sha(entry["receipt"])==entry["sha256"],"receipt digest")
        proof=read(entry["receipt"])
        check(proof["cell_id"]==cid and proof["plan_sha256"]==pin and proof["episode"]==entry["episode"] and
              proof["metrics"]==entry["metrics"],"receipt identity")
        verify_pins(proof["pins"],proof["signatures"])
        done[cid]=entry
    check(len(list((root/"ledger").glob("*.json")))==len(done)-len(r["adopted"]),"unknown ledger cell")
    return done


def launchable(now,end,margin,durations):
    return now+margin+(max(durations[-5:]) if durations else 0)<end


def journal(root,kind,**values):
    with (root/"progress.jsonl").open("a") as f:
        print(json.dumps(dict(event=kind,time=time.time(),**values)),file=f,flush=True)


def child_command(op,f,group,*args):
    return [sys.executable,paths.HERE/"oft_child.py",op,f,group,*args]


@contextmanager
def oft_server(c,session,spec,smoke):
    import contextlib
    f=family(c);plan=session/"plan.json";attempt=session/"attempt";attempt.mkdir()
    subprocess.run(child_command("plan",f,session,"--base",spec["base"],"--a1",smoke/"a1","--study",
                   "--p",str(c["p"]),"--predictor",c["policy"],"--delta",str(c["delta_pct"]/100)),check=True)
    ext=paths.HERE.parent
    script={"h8":ext/"simplified-time-control/model_trace.py","h12":ext/"extended-horizon-fifo/serve.py",
            "future":ext/"short-p50-alignment/serve.py"}[f]
    env=dict(os.environ,MUJOCO_GL="glfw",OFT_NVIDIA_SMI=shutil.which("nvidia-smi"),
             PATH=str(paths.HERE/"oft-gpu0-bin")+os.pathsep+os.environ["PATH"])
    env.pop("PYOPENGL_PLATFORM",None)
    port_check()
    with (session/"server.log").open("x") as log:
        proc=subprocess.Popen([spec["oft_python"],script,*([] if f=="h8" else ["--plan",plan]),
            "--manifest",Path(spec["base"])/"h100-state/spatial-checkpoint-01.json","--gpu-authorized",
            "--precision","bf16","--port","8765","--output-dir",attempt/"model"],cwd=paths.ROOT,env=env,stdout=log,stderr=log)
        try:
            until=time.monotonic()+900
            while True:
                check(proc.poll() is None and time.monotonic()<until,"OFT startup failed: "+str(log.name))
                with socket.socket() as sock:
                    if (attempt/"model/policy_metadata.json").exists() and sock.connect_ex(("127.0.0.1",8765))==0:break
                time.sleep(1)
            yield attempt
        finally:
            stop_server(proc, timeout=20)


def recover(root,p,r,pin,done):
    history=root/"progress.jsonl"
    if not history.exists():return
    last={}
    for line in history.read_text().splitlines():
        e=json.loads(line)
        if "cell" in e:last[e["cell"]]=e
    for row in p["cells"]:
        cid=row["cell_id"];e=last.get(cid)
        if cid in done or not e or e["event"]!="begin":continue
        ep=Path(e["episode"]);session=ep.parent if row["conditions"]["model"]=="pi05" else ep.parent.parent
        proof=session/(cid+".audit.json")
        if not proof.exists():
            journal(root,"invalid",cell=cid,reason="interrupted before durable audit")
            continue
        saved=read(proof)
        check(saved["cell_id"]==cid and saved["episode"]==str(ep) and saved["plan_sha256"]==pin,"orphan receipt")
        pins,measured=audit_new(ep,row,r,done)
        if measured["episode_wall_s"] is None:measured["episode_wall_s"]=saved["metrics"]["episode_wall_s"]
        check(pins==saved["pins"] and measured==saved["metrics"],"orphan re-audit mismatch")
        entry=dict(cell_id=cid,plan_sha256=pin,episode=str(ep),receipt=str(proof),sha256=sha(proof),audit="PASS",
                   dependencies={d:done[d]["sha256"] for d in row["requires"]},metrics=measured)
        output(root/"ledger"/(cid+".json"),entry);done[cid]=entry
        journal(root,"recovered",cell=cid)


def lease_watch(end):
    import threading
    check(os.getpgrp()==os.getpid(),"isolated worker process group required")
    parent=os.getppid()
    def monitor():
        while time.time()<end and parent!=1 and os.getppid()==parent:
            time.sleep(1)
        os.killpg(os.getpgrp(),signal.SIGKILL)
    threading.Thread(target=monitor,daemon=True).start()


def worker(root,limit,end):
    check(os.environ.get("SPATIAL10_SUPERVISED")==str(os.getpgrp()) and os.environ.get("CUDA_VISIBLE_DEVICES")=="0","GPU0 supervisor required")
    from runtime import server
    from episode import episode
    p,r,pin=load(root)
    check(1<=limit<=p["priority"] and end<=p["deadline"],"worker limits")
    done=restore(root,p,r,pin)
    recover(root,p,r,pin,done)
    if not r.get("alignment_stage"):pi=read(Path(r["pi"])/"approved-profile.json")["models"]["pi05"]
    oft=Path(r["oft"]);spec=read(oft/"approved-profile.json")
    durations=[];current=None
    with ExitStack() as stack:
        for row in p["cells"]:
            cid=row["cell_id"];c=row["conditions"]
            if cid in done or row["priority"]>limit:continue
            if (root/"STOP").exists() or not launchable(time.time(),end,p["margin"],durations):break
            check(all(d in done for d in row["requires"]),"dependency missing")
            f=family(c)
            key=(c["model"],f,c["policy"],c["p"],c["delta_pct"]) if f=="future" else (c["model"],f)
            if key!=current:
                stack.close()
                session=root/"runs"/uuid.uuid4().hex;session.mkdir()
                if c["model"]=="pi05":
                    config=session/"pi.json";output(config,pi)
                    ch,instance=stack.enter_context(server(config,session));attempt=session
                else:attempt=stack.enter_context(oft_server(c,session,spec,oft))
                current=key
            if (root/"STOP").exists() or not launchable(time.time(),end,p["margin"],durations):break
            ep=attempt/cid;started=time.time()
            journal(root,"begin",cell=cid,priority=row["priority"],coordinate=row["coordinate"],episode=str(ep))
            try:
                if c["model"]=="pi05":
                    episode(ep,ch,instance,pi,c["task"],c["p"],"study",trial=c["trial"])
                else:
                    subprocess.run(child_command("episode",f,session,"--task",str(c["task"]),"--trial",str(c["trial"]),
                        "--p",str(c["p"]),"--policy","fifo_full" if c["policy"]=="fifo" else c["policy"],"--folder",ep),check=True)
                measured_wall=time.time()-started
                pins,m=audit_new(ep,row,r,done)
                if m["episode_wall_s"] is None:m["episode_wall_s"]=measured_wall
                proof=session/(cid+".audit.json")
                output(proof,dict(cell_id=cid,plan_sha256=pin,episode=str(ep),pins=pins,
                             signatures={path:signature(path) for path in pins},metrics=m))
                entry=dict(cell_id=cid,plan_sha256=pin,episode=str(ep),receipt=str(proof),sha256=sha(proof),audit="PASS",
                           dependencies={d:done[d]["sha256"] for d in row["requires"]},metrics=m)
                output(root/"ledger"/(cid+".json"),entry);done[cid]=entry
                durations.append(time.time()-started)
                journal(root,"complete",cell=cid,wall_s=durations[-1])
            except BaseException as exc:
                journal(root,"invalid",cell=cid,reason=repr(exc));raise


def run(root,limit):
    p,r,pin=load(root)
    check(1<=limit<=p["priority"],"unapproved priority")
    check(not subprocess.check_output(["git","-C",paths.ROOT,"status","--porcelain"]),"dirty worktree")
    with (root/"runner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        artifacts(r["artifacts"])
        if not r.get("alignment_stage"):pi=read(Path(r["pi"])/"approved-profile.json")
        if not r.get("alignment_stage"):inspect(pi,True,{"pi05"});validate_pi(pi["models"]["pi05"])
        oft=read(Path(r["oft"])/"approved-profile.json")
        preflight(oft,True)
        check(Path(sys.executable).absolute()==Path(oft["sim_python"]).absolute(),"use approved sim interpreter")
        for name in ("ledger","runs"):(root/name).mkdir(exist_ok=True)
        from smoke import disk_bytes
        used=disk_bytes(root)
        check(used<p["budget_bytes"] and shutil.disk_usage(root).free>=p["reserve"]+p["budget_bytes"]-used,
              "remaining approved budget/reserve exceeds free space")
        start=root/"started.json"
        if not start.exists():output(start,dict(time=time.time(),plan_sha256=pin))
        check(read(start)["plan_sha256"]==pin,"start bound to different plan")
        end=min(p["deadline"],read(start)["time"]+p["seconds"])
        if not launchable(time.time(),end,p["margin"],[]):return
        env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="0",PYTHONHASHSEED="7",MUJOCO_GL="egl",
            PYOPENGL_PLATFORM="egl",MUJOCO_EGL_DEVICE_ID="0",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
            LIBERO_CONFIG_PATH=str(Path(oft["base"])/"h100-state/libero-config"),PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=os.pathsep.join(map(str,[paths.ROOT/"openvla-oft",paths.ROOT/"LIBERO"])))
        from smoke import supervise
        # Budget applies to the entire persistent run, including previous sessions.
        timeout=int(end-time.time())-15
        if timeout<=10:return
        supervise([sys.executable,Path(__file__).resolve(),"worker",root,str(limit),str(end-15)],env,UUID,root,
                  p["reserve"],timeout-10,p["budget_bytes"])


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="worker":
        lease_watch(float(sys.argv[4])+8)
        worker(Path(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]))
    else:
        q=argparse.ArgumentParser();q.add_argument("work",type=Path);q.add_argument("--priority",type=int,choices=range(1,5),default=1)
        def interrupted(signum,frame):raise SystemExit(128+signum)
        signal.signal(signal.SIGTERM,interrupted)
        signal.signal(signal.SIGHUP,interrupted)
        a=q.parse_args();run(a.work.resolve(),a.priority)
