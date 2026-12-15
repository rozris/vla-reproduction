"""External driver for frozen Spatial v3. Never start its full sweep."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import time

from source_audit import SPATIAL, checkout, audited, check_files
from tail_spec import CAL, CAL50, FIXED, K, SCHEMA, check, condition, publish, read, sha, trials

BASELINE={"sync":(FIXED,0),"fixed_50":(FIXED,50),"cal_phys50_10":(CAL50,10),"cal_phys50_50":(CAL50,50)}
TARGET={**{f"cal_{p}":(CAL,p) for p in (10,25,50)},"cal_phys50_25":(CAL50,25)}


def original(here,script,*args):
    subprocess.run(["bash",here/"h100.sh","-c",script,*args],check=True,stdin=subprocess.DEVNULL)


def merge(old,extra,imported):
    check(set(old)&set(extra)==set(imported),"duplicate UID or changed import")
    for uid,pin in imported.items():
        check(old[uid]["audit_sha"]==extra[uid]["audit_sha"]==pin,"changed imported trial")
    return {**extra,**old}


def inventory(study,extra,wt):
    from unified_design import GPU
    here=checkout(SPATIAL,wt)
    selected=[];all_rows={}
    for m in K:
        base=study/m
        pr=read(base/"sync/plan.json")["profile"]
        dev=pr["device"]
        check(pr["revision"]==SPATIAL and pr["model"]==m and pr["suite"]=="libero_spatial" and
              pr["server_sha"]==sha(here/"policy_server.py") and pr["load"] and
              GPU[dev["index"]]==(dev["uuid"],dev["pci"]) and sha(pr["profile_file"])==pr["profile_sha"],
              "Spatial code/assets/allocation mismatch")
        cal=base/"calibration.json"
        value=read(cal)
        pin=sha(cal)
        check(value["source"]==str(base/"sync"),"misplaced Spatial calibration")
        original(here,"from calibrate import verified;from tail_spec import read;from pathlib import Path;import sys;"
                 "verified(Path(sys.argv[1]),read(sys.argv[2])['profile'],'study')",cal,base/"sync/plan.json")
        for name,(period,p) in {**BASELINE,**TARGET}.items():
            calibrated=period!=FIXED
            expected=condition(m,"aligned_tail" if p else "sync",period,p,value if calibrated else None)
            def inspect(root):
                if not root.exists():return {}
                plan,rows=audited(root,wt)
                check(plan["schema"]==SCHEMA and plan["scope"]=="study" and plan["profile"]==pr
                      and plan["condition"]==expected and plan["trials"]==trials("study")
                      and plan["calibration_sha"]==(pin if calibrated else None)
                      and plan["calibration_path"]==(str(cal) if calibrated else None),"foreign plan "+str(root))
                return rows
            src=base/name
            old=inspect(src)
            if name in BASELINE:
                check(len(old)==100,"incomplete prerequisite "+str(src))
                all_rows[m,name]=old
                continue
            dest=extra/m/name if extra else None
            new=inspect(dest) if dest else {}
            copied=read(dest/"imports.json") if dest and (dest/"imports.json").exists() else {}
            rows=merge(old,new,copied)
            all_rows[m,name]=rows
            state="complete" if len(rows)==100 else "resumable" if rows or src.exists() or (dest and dest.exists()) else "missing"
            item=dict(model=m,condition=name,period_mode=period,p=p,device=dev,load=pr["load"],status=state,
                      old=len(old),completed=len(rows),remaining=100-len(rows),source=str(src),destination=str(dest) if dest else None,
                      profile=pr["profile_sha"],calibration=str(cal),calibration_sha=pin,
                      C_ns=expected["control_period_ns"],F_ns=expected["physics_period_ns"])
            print(json.dumps(item),flush=True)
            selected.append((item,old,pr))
    return selected,all_rows


def copy_registered(src,dest,old,remaining):
    from smoke import disk_bytes
    check(disk_bytes(src)<remaining and not dest.exists(),"insufficient staging capacity")
    dest.mkdir(parents=True)
    for key in ("ledger","attempts","sessions"):(dest/key).mkdir()
    shutil.copyfile(src/"plan.json",dest/"plan.json")
    for uid,row in old.items():
        folder=Path(row["folder"])
        check_files(folder,row)
        check(all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),"unexpected attempt layout")
        shutil.copytree(folder,dest/"attempts"/folder.name)
        name=uid.replace("/","-")+".json"
        shutil.copyfile(src/"ledger"/name,dest/"ledger"/name)
    publish(dest/"imports.json",{uid:r["audit_sha"] for uid,r in old.items()})


def execute(a,selected):
    from object_process import capacity
    from smoke import disk_bytes
    here=checkout(SPATIAL,a.source_wt)
    out=a.extra
    check(a.gpu_authorized and a.deadline and a.bytes and a.reserve is not None and a.gpu_index is not None
          and a.load_tag,"explicit allocation required")
    out.mkdir(parents=True,exist_ok=True)
    with (out/"spatial.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for r,old,pr in selected:
            if not r["remaining"] or r["model"]!=a.model:continue
            check(not (out/"STOP").exists() and pr["device"]["index"]==a.gpu_index and a.load_tag==pr["load"],
                  "STOP or original allocation mismatch")
            src,dest=Path(r["source"]),Path(r["destination"])
            check(dest.resolve().is_relative_to(out) and not dest.resolve().is_relative_to(a.study),"unsafe output")
            cal=Path(r["calibration"])
            check(sha(cal)==r["calibration_sha"],"changed original calibration")
            used=capacity(out,a.bytes,a.reserve)
            if old and not dest.exists():
                copy_registered(src,dest,old,a.bytes-used)
            # Validate actual historical profile (including GPU and environments) before starting a model.
            original(here,"import run,sys;from types import SimpleNamespace;from tail_spec import read,check;"
                     "p=read(sys.argv[1])['profile'];check(run.profile_for(SimpleNamespace(model=p['model'],"
                     "gpu_index=p['device']['index'],load_tag=p['load']))==p,'Spatial runtime drift')",
                     cal.parent/"sync/plan.json")
            cmd=["bash",here/"h100.sh","run.py","--scope","study","--gpu-authorized","--gpu-index",str(a.gpu_index),
                 "--deadline",a.deadline,"--load-tag",a.load_tag,"--reserve",str(a.reserve),
                 "--bytes",str(a.bytes-disk_bytes(out)+disk_bytes(dest)),"--model",a.model,"--mode","aligned_tail",
                 "--overlap-pct",str(r["p"]),"--period-mode",r["period_mode"],"--calibration",cal,"--out",dest]
            if dest.exists():cmd.append("--resume")
            with subprocess.Popen(cmd,stdin=subprocess.DEVNULL) as proc:
                while proc.poll() is None:
                    if (out/"STOP").exists() and dest.is_dir():(dest/"STOP").touch(exist_ok=True)
                    time.sleep(1)
                check(proc.returncode==0,"additional condition stopped")
            check(len(audited(dest,a.source_wt)[1])==100,"incomplete addition")


def rng_difference(left,right):
    import numpy as np
    from beyond_eval.serving.protocol import unpack
    for rid in range(-1,min(left["summary"]["issued"],right["summary"]["issued"])+1):
        def stamps(row):
            with np.load(Path(row["folder"])/f"wire-{rid}.npz",allow_pickle=False) as wire:
                trace=json.loads(unpack(wire["trace_packet"].tobytes())["trace"].item())
                return trace["before"],trace["after"]
        if stamps(left)!=stamps(right):
            return rid
    return None


def comparison(rows,dest):
    from comparison import first_difference,csv_rows
    pairs=[]
    for m in K:
        for p in (10,25,50):
            a,b=rows[m,f"cal_{p}"],rows[m,f"cal_phys50_{p}"]
            for uid in sorted(a.keys()&b.keys()):
                x,y=a[uid],b[uid]
                check((x["seed"],x["initial"])==(y["seed"],y["initial"]),"Spatial pairing")
                diff=rng=None
                if m=="pi05" and p==25:
                    rng=rng_difference(x,y)
                    diff=first_difference(Path(x["folder"]),Path(y["folder"]))
                pairs.append(dict(model=m,p=p,uid=uid,first_difference=diff,first_rng_rid=rng,
                                  **{label+"_"+k:r["summary"][k] for label,r in (("A",x),("B",y))
                                     for k in ("success","N","P_ns","V_ns","W_ns","issued","installed")}))
    dest.mkdir(parents=True)
    with (dest/"spatial_pairs.csv").open("x") as f:csv_rows(f,pairs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--source-wt",type=Path)
    p.add_argument("--extra",type=Path)
    op=p.add_mutually_exclusive_group(required=True)
    op.add_argument("--dry-run",action="store_true")
    op.add_argument("--analysis",type=Path)
    op.add_argument("--run",action="store_true")
    p.add_argument("--model",choices=K)
    p.add_argument("--gpu-index",type=int,choices=(0,1))
    p.add_argument("--gpu-authorized",action="store_true")
    p.add_argument("--bytes",type=int)
    p.add_argument("--reserve",type=int)
    p.add_argument("--deadline")
    p.add_argument("--load-tag")
    a=p.parse_args()
    a.study=a.study.resolve()
    if a.extra:
        a.extra=a.extra.resolve()
        check(not a.extra.is_relative_to(a.study) and not a.study.is_relative_to(a.extra),"separate roots required")
    try:
        selected,rows=inventory(a.study,a.extra,a.source_wt)
    except Exception as exc:
        print(json.dumps(dict(status="conflict",reason=str(exc))))
        raise
    if a.run:
        check(a.extra and a.model,"--extra and --model required")
        execute(a,selected)
    if a.analysis:
        check(not a.analysis.resolve().is_relative_to(a.study) and
              not (a.extra and a.analysis.resolve().is_relative_to(a.extra)),"outside measurement roots")
        comparison(rows,a.analysis)


if __name__=="__main__":main()
