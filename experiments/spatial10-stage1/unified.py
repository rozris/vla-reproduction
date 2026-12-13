"""Single approval, model-disjoint GPU lanes and immutable receipts for Spatial10."""
import argparse
from contextlib import ExitStack,contextmanager
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid

import paths
from batch import check,code,output,artifacts
from design import digest,CLOCK
from inventory import read,sha
from priority_plan import initial_states
from smoke import gpu,query,disk_bytes
import pi_device as hw
from unified_design import (OFT,PI,C,G,OLD,BASE,RUNS,SOURCE,GPU,NATIVE,COUNT,design,subset,
                            combine,profile,verify_profile,snapshot,replay)
from unified_engine import restore,verify_smoke,worker,authority
from unattended import consent,publish


def clean():
    check(not subprocess.check_output(["git","-C",paths.ROOT,"status","--porcelain"]),"dirty checkout")
    return code()["commit"]


@contextmanager
def locks(base,indices):
    with ExitStack() as stack:
        for path in [base/"runner.lock",*(RUNS/f".pi-k8-{i}.lock" for i in sorted(indices))]:
            stream=stack.enter_context(path.open("a"))
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if indices:hw.oft_active(RUNS)
        yield


def inventory():
    for m in NATIVE:
        snaps=snapshot(m)
        print(m,COUNT[m],"unverified ledger rows",[(k,len(v["ledger"])) for k,v in snaps.items()])
        try:print(profile(m)["profile"])
        except (OSError,ValueError,KeyError) as exc:print("BLOCKED",str(exc))
    review=SOURCE[C]/(C+"-review.json")
    if review.exists():
        r=read(review)
        print("Cosmos Smoke only",r["fifo_smokes"],r["status"],"not adopted")


def import_data(base,models,deep=False):
    states=initial_states()
    check(states==read(base/"states.json"),"initial states changed")
    for m in models:
        if m not in OLD:continue
        ref=profile(m)
        verify_profile(m,ref)
        current=snapshot(m)
        check(current,"source plan missing")
        entries=replay(base,m)
        check(current==snapshot(m),"source run changed")
        done={}
        combine(done,design(m,states,ref["pins"]),entries)
        obj=dict(revision=clean(),snapshot=current,rows=done,ref=ref)
        dest=base/(m+".import.json")
        if deep:
            check(read(dest)==obj,"independent replay changed")
        else:
            publish(dest,obj)
        print(m,"verified adopted",len(done))


def imported(base,m,ref):
    if m not in OLD:return {}
    doc=read(base/(m+".import.json"))
    check(doc["revision"]==clean() and doc["snapshot"]==snapshot(m) and doc["ref"]==ref,"stale import")
    return doc["rows"]


def lanes(models,indices):
    check(models and len(set(models))==len(models) and set(models)<=NATIVE.keys(),"models")
    check(indices and len(set(indices))==len(indices)<=len(models) and set(indices)<=GPU.keys(),"GPU lanes")
    return {i:models[j::len(indices)] for j,i in enumerate(indices)}


def coverage(full,rows,parts,smoke_only):
    selected=subset(full,parts,set()) if smoke_only else rows
    wanted={r["part"] for r in selected}
    by_id={r["cell_id"]:r["part"] for r in full}
    for r in reversed(full):
        if r["part"] in wanted:
            wanted.update(by_id[d] for d in r["requires"])
    return sorted(wanted)


def plan(base,a,models,indices):
    states=read(base/"states.json")
    check(states==initial_states(),"initial states drift")
    deadline=datetime.fromisoformat(a.deadline)
    check(deadline.utcoffset() is not None and deadline.timestamp()>time.time()+180 and
          a.bytes>0 and a.reserve>=0,"absolute deadline and storage")
    jobs={}
    for i,queue in lanes(models,indices).items():
        uid,pci=GPU[i]
        dev=hw.discover(i,uid)
        check(dev["pci"]==pci,"unexpected PCI")
        for m in queue:
            ref=profile(m,a.groot_profile if m==G else None)
            verify_profile(m,ref)
            full=design(m,states,ref["pins"])
            done={}
            combine(done,full,imported(base,m,ref))
            rows=subset(full,a.parts.split(","),set(done))
            wanted=coverage(full,rows,a.parts.split(","),a.smoke_only)
            blocked=None
            if m==PI and any("-h12-" in name for name in wanted):
                root=SOURCE[PI]/"h12"
                h12=root/"profile.json"
                probe=SOURCE[PI]/"probe-proof.json"
                if a.quarantine and not (root/"approval.json").exists():
                    check(not (root/"study.json").exists(),"unapproved H12 Study")
                    blocked="H12 technical approval absent"
                    rows=[r for r in rows if r["conditions"]["H"]!=12]
                    wanted=[name for name in wanted if "-h12-" not in name]
                else:
                    ref.update(technical=sha(probe),h12_profile=sha(h12))
                    from unified_design import h12_technical
                    h12_technical(ref)
            if m==OFT and any(v.startswith(("oracle","gain")) for v in wanted):
                check(not read(ref["profile"]).get("alignment_stage"),"OFT Future requires full audited Smoke")
            job=dict(model=m,blocked=blocked,device=dev,ref=ref,revision=clean(),all=full,rows=[] if a.smoke_only else rows,
                     adoption=sha(base/(m+".import.json")) if m in OLD else None,
                     smoke_conditions=sorted(wanted),reused=len(done))
            job["id"]=digest(job)
            jobs[m]=job
            (base/m/"ledger").mkdir(parents=True,exist_ok=True)
    value=dict(schema="four-v1",base=str(base),revision=clean(),states=sha(base/"states.json"),
               models=models,indices=indices,parts=a.parts,deadline=deadline.timestamp(),bytes=a.bytes,
               reserve=a.reserve,smoke_only=a.smoke_only,quarantine=a.quarantine,jobs=jobs,
               max_cells=sum(len(j["rows"]) for j in jobs.values()),clock=CLOCK,
               switching="worker exit + PID exclusion + VRAM baseline",technical="pinned sources, official, restart, K8 and selected controls")
    output(base/"plan.json",value)
    print(summary(value),sha(base/"plan.json"))


def summary(p):
    return {**{k:v for k,v in p.items() if k!="jobs"},
            "jobs":{m:{k:j[k] for k in ("id","device","ref","adoption","reused","smoke_conditions","blocked")}
                    for m,j in p["jobs"].items()}}


def load(base):
    file=base/"plan.json"
    p=read(file)
    check(p["base"]==str(base) and p["revision"]==clean() and p["states"]==sha(base/"states.json")
          and p["clock"]==CLOCK and p["schema"]=="four-v1","plan drift")
    return p,sha(file)


def validate(base,p):
    states=initial_states()
    check(states==read(base/"states.json"),"initial state drift")
    total=0
    for i,queue in lanes(p["models"],p["indices"]).items():
        for m in queue:
            j=p["jobs"][m]
            check(j["device"]==hw.discover(i,GPU[i][0]) and j["device"]["pci"]==GPU[i][1] and
                  j["model"]==m and j["revision"]==p["revision"],"allocation")
            ref=j["ref"]
            verify_profile(m,ref)
            full=design(m,states,ref["pins"])
            adopted={}
            if m in OLD:
                check(j["adoption"]==sha(base/(m+".import.json")),"import digest")
                combine(adopted,full,imported(base,m,profile(m)))
            rows=subset(full,p["parts"].split(","),set(adopted))
            wanted=coverage(full,rows,p["parts"].split(","),p["smoke_only"])
            if j["blocked"]:
                check(m==PI and p["quarantine"] and j["blocked"]=="H12 technical approval absent"
                      and not (SOURCE[PI]/"h12/approval.json").exists(),"invalid H12 exclusion")
                rows=[r for r in rows if r["conditions"]["H"]!=12]
                wanted=[name for name in wanted if "-h12-" not in name]
            check(j["all"]==full and j["rows"]==([] if p["smoke_only"] else rows)
                  and j["smoke_conditions"]==wanted
                  and j["reused"]==len(adopted) and j["id"]==digest({k:v for k,v in j.items() if k!="id"}),"noncanonical plan")
            total+=len(j["rows"])
    check(total==p["max_cells"] and set(p["jobs"])==set(p["models"]),"cell ceiling")


def adopted(base,j):
    if not j["adoption"]:return {}
    path=base/(j["model"]+".import.json")
    check(sha(path)==j["adoption"],"import tampering")
    return read(path)["rows"]


def approval(pin):
    return dict(plan=pin,decision="yes")


def gate(base,j):
    pin=authority(base,j)
    receipt=read(base/(j["model"]+".pass.json"))
    check(verify_smoke(j,Path(receipt["session"]))==receipt["smoke"],"Smoke evidence changed")
    return pin


def audit(base,p):
    check(read(base/"approval.json")==approval(sha(base/"plan.json")),"approval")
    import_data(base,p["models"],True)
    for m,j in p["jobs"].items():
        verify_profile(m,j["ref"])
    for m,j in p["jobs"].items():
        if (base/(m+".pass.json")).exists():gate(base,j)
        results=restore(base,j,adopted(base,j),True)
        print(m,len(results),"verified")


def free_device(d,own=None):
    gpu(d["uuid"],own,index=d["index"])
    return int(query("--query-gpu=memory.used",index=d["index"]))


def guard(base,p,pin):
    check(sha(base/"plan.json")==pin and read(base/"approval.json")==approval(pin)
          and clean()==p["revision"],"authority changed")
    check(time.time()<p["deadline"]-10,"lease expired")
    check(shutil.disk_usage(base).free>p["reserve"],"free space")


def spawn(base,p,j,phase,pin):
    device=j["device"]
    m=j["model"]
    initial=free_device(device)
    check(hw.discover(device["index"],device["uuid"])==device,"allocation changed")
    guard(base,p,pin)
    check(sha(j["ref"]["profile"])==j["ref"]["profile_sha"],"profile changed")
    check(time.time()+180<p["deadline"] and disk_bytes(base)<p["bytes"],"resource margin")
    session=base/m/(phase+"-"+uuid.uuid4().hex)
    session.mkdir()
    output(session/"authority.json",dict(plan=pin,job=j["id"],phase=phase,approval=sha(base/"approval.json"),
           smoke=gate(base,j) if phase=="study" else None))
    env=dict(os.environ,**hw.environment(device,session),MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",
             PYTHONHASHSEED="7",PYTHONDONTWRITEBYTECODE="1")
    env.pop("MUJOCO_EGL_DEVICE_ID",None)
    bootstrap="import os,sys;os.environ['SPATIAL10_SUPERVISED']=str(os.getpgrp());os.execv(sys.argv[1],sys.argv[1:])"
    with (session/"process.log").open("x") as log:
        proc=subprocess.Popen([sys.executable,"-c",bootstrap,sys.executable,Path(__file__).resolve(),"worker",base,"--session",session],
                 env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    print("started",m,phase,session,flush=True)
    return proc,session,initial


def terminate(proc):
    for sig in (signal.SIGTERM,signal.SIGKILL):
        try:os.killpg(proc.pid,sig)
        except ProcessLookupError:break
        time.sleep(1)
    proc.wait()


def release(device,baseline):
    for _ in range(30):
        if free_device(device)<=baseline+32:return
        time.sleep(1)
    raise ValueError("VRAM not released")


def schedule(base,p,pin):
    queues=lanes(p["models"],p["indices"])
    active={}
    failed=[m for m,j in p["jobs"].items() if j.get("blocked")]
    next_check=0
    latest=0
    try:
        while active or any(queues.values()):
            guard(base,p,pin)
            if time.monotonic()>=next_check:
                used_bytes=disk_bytes(base)
                check(used_bytes<p["bytes"],"capacity limit")
                next_check=time.monotonic()+30
            if time.monotonic()>=latest:
                output(base/("usage-"+str(time.time_ns())+".json"),dict(bytes=used_bytes,time=time.time()))
                latest=time.monotonic()+300
            for i,q in queues.items():
                if not q:continue
                m=q[0]
                j=p["jobs"][m]
                d=j["device"]
                passed=base/(m+".pass.json")
                if i in active:
                    proc,folder,baseline,phase=active[i]
                    used=free_device(d,proc.pid)
                    with (folder/"usage.jsonl").open("a") as log:
                        print(json.dumps(dict(time=time.time(),memory_mib=used)),file=log)
                    status=proc.poll()
                    if status is None:continue
                    del active[i]
                    release(d,baseline)
                    if status:
                        failed.append(m)
                        if status==42 and p["quarantine"]:
                            output(folder/"quarantine.json",dict(reason="model load or repeatability",model=m))
                            q.pop(0)
                            continue
                        raise ValueError(f"{m} exited {status}: {folder}/process.log")
                    if not (folder/"finished.json").exists():
                        check((base/"STOP").exists() or time.time()+600>p["deadline"],"incomplete worker")
                        q.clear()
                        continue
                    check(read(folder/"finished.json")==dict(job=j["id"],phase=phase),"worker completion")
                    if phase=="smoke":
                        smoke=verify_smoke(j,folder)
                        guard(base,p,pin)
                        output(passed,dict(job=digest(j),approval=sha(base/"approval.json"),session=str(folder),smoke=smoke,exit=0))
                    else:
                        check(len(restore(base,j,adopted(base,j)))==j["reused"]+len(j["rows"]),"ledger incomplete")
                        q.pop(0)
                    continue
                if (base/"STOP").exists() or time.time()+180>=p["deadline"]:
                    q.clear()
                    continue
                if not j["smoke_conditions"]:
                    q.pop(0)
                    continue
                if passed.exists():
                    gate(base,j)
                    if p["smoke_only"] or len(restore(base,j,adopted(base,j)))==j["reused"]+len(j["rows"]):
                        q.pop(0)
                        continue
                    phase="study"
                else:phase="smoke"
                active[i]=(*spawn(base,p,j,phase,pin),phase)
            if active:time.sleep(2)
    finally:
        for proc,*_ in active.values():terminate(proc)
    check(not failed,"quarantined models: "+str(failed))


def run(base,p,pin,resume):
    validate(base,p)
    used=disk_bytes(base)
    check(used<p["bytes"] and shutil.disk_usage(base).free>=p["reserve"]+p["bytes"]-used,"capacity")
    for i in p["indices"]:gpu(GPU[i][0],index=i)
    path=base/"approval.json"
    if not resume:
        check(not path.exists(),"use resume")
        consent(dict(plan_sha256=pin,**summary(p)),p["deadline"])
        check(sha(base/"plan.json")==pin,"plan changed during approval")
        output(path,approval(pin))
    check(read(path)==approval(pin),"approval mismatch")
    if resume and (base/"STOP").exists():(base/"STOP").rename(base/("STOP-"+uuid.uuid4().hex))
    guard(base,p,pin)
    def shutdown(sig,frame):raise SystemExit(128+sig)
    for sig in (signal.SIGHUP,signal.SIGTERM):signal.signal(sig,shutdown)
    schedule(base,p,pin)


def child(base,p,pin,session):
    check(os.environ.get("SPATIAL10_SUPERVISED")==str(os.getpgrp())==str(os.getpid()),"unmanaged child")
    j=p["jobs"][session.parent.name]
    meta=read(session/"authority.json")
    phase=meta["phase"]
    check(session.parent.parent==base and phase in ("smoke","study") and
          meta==dict(plan=pin,job=j["id"],phase=phase,approval=sha(base/"approval.json"),
                     smoke=authority(base,j) if phase=="study" else None),"worker grant")
    guard(base,p,pin)
    verify_profile(j["model"],j["ref"])
    guard(base,p,pin)
    try:worker(base,j,phase,session,adopted(base,j),p["deadline"])
    except Exception as exc:
        import traceback
        traceback.print_exc()
        output(session/"invalid.json",dict(reason=repr(exc)))
        if phase=="smoke" and str(exc).startswith(("Model startup EOF","restart conditions differ",
                                                    "restart/capture trajectory differs","restart RNG")):
            raise SystemExit(42)
        raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("op",choices="new inventory preflight import plan auto status stop resume audit report export worker".split())
    parser.add_argument("base",nargs="?",type=Path)
    parser.add_argument("--models",default=",".join(NATIVE))
    parser.add_argument("--gpus",default="0,1")
    parser.add_argument("--parts",default="all")
    parser.add_argument("--deadline")
    parser.add_argument("--bytes",type=int)
    parser.add_argument("--reserve",type=int)
    parser.add_argument("--groot-profile")
    parser.add_argument("--session",type=Path)
    parser.add_argument("--smoke-only",action="store_true")
    parser.add_argument("--quarantine",action="store_true")
    a=parser.parse_args()
    op=a.op
    if op=="inventory":return inventory()
    if op=="new":
        base=Path(tempfile.mkdtemp(prefix="four-",dir=RUNS))
        output(base/"states.json",initial_states())
        print(base)
        return
    base=a.base.resolve(strict=True)
    check(base.parent==RUNS and base.name.startswith("four-"),"use unified new")
    if op=="stop":
        (base/"STOP").touch()
        return
    models=a.models.split(",")
    if op=="preflight":
        check(read(base/"states.json")==initial_states(),"initial states")
        for m in models:
            ref=profile(m,a.groot_profile if m==G else None)
            verify_profile(m,ref)
            print(m,ref)
        return
    if op=="import":
        with locks(base,[0,1]):
            check(not (base/"plan.json").exists(),"import before plan")
            return import_data(base,models)
    if op=="plan":
        check(a.deadline and a.bytes and a.reserve is not None,"--deadline --bytes --reserve required")
        with locks(base,[]):return plan(base,a,models,list(map(int,a.gpus.split(","))))
    p,pin=load(base)
    if op=="worker":return child(base,p,pin,a.session)
    if op in ("auto","resume"):
        with locks(base,p["indices"]):return run(base,p,pin,op=="resume")
    from unified_report import report,status
    if op=="status":return status(base,p)
    with locks(base,[0,1]):
        audit(base,p)
        if op=="audit":return
        folder=report(base,p)
        print(folder)
        if op=="export":
            dest=folder.with_suffix(".tar.gz")
            with tarfile.open(dest,"x:gz") as tar:tar.add(folder,arcname=folder.name)
            print(dest,sha(dest))


if __name__=="__main__":main()
