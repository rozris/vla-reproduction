"""Read-only expectation oracle, separate from planner and production queue."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
from tail_spec import HERE, check, digest, read, sha

SPEC=read(HERE/"p50_protocol_v1.json")


def uids(scope):
    if scope=="smoke":
        return SPEC["scopes"]["smoke"]
    check(scope=="pilot","unknown scope")
    n,t=SPEC["scopes"]["pilot"]
    return [f"{i}/{j}" for i in range(n) for j in range(t)]


def seed(pr,uid):
    if pr["model"]=="openvla_oft":
        return 7
    t,i=map(int,uid.split("/"))
    group=dict(rng_contract_version=1,suite=pr["suite"],model="pi05",
               immutable_checkpoint_contract_sha256=pr["pins"]["checkpoint"],task=t,trial=i,
               initial_state_sha256=pr["initial"][uid],base_seed=7,env_seed=0,H=10,K=10,
               sampling_config_sha256=pr["pins"]["sampling"])
    return int(digest(group)[:8],16)


def expected(h,m,mode,rtt):
    k=SPEC["horizons"][m]
    f=SPEC["physical_ns"]
    l=0 if mode=="sync_k" else k//2
    check(mode in SPEC["modes"],"unknown condition")
    target=Fraction(3*rtt[0],2*l*rtt[1]) if l else Fraction(f)
    ctrl=math.ceil(target/SPEC["tick_ns"])*SPEC["tick_ns"]
    return dict(suite=h["suite"],budget=SPEC["budget"][h["suite"]],model=m,mode=mode,
                H=k,K=k,L=l,D=k-l,p=50 if l else 0,first_take=k,
                steady_take=k-l if mode=="tail_b" else k,physics_ticks=25,
                physics_period_ns=f,control_period_ns=ctrl,target_ns=[target.numerator,target.denominator],
                calibration_group=[h["suite"],m,h["scope"],h["profiles"][m]["allocation_sha"]])


def snapshot(root):
    return {str(f.relative_to(root)):(s.st_size,s.st_mtime_ns,s.st_ino)
            for f in root.rglob("*") if f.is_file() for s in [f.stat()]}


def audit(root):
    import fcntl
    lock=root/"sweep.lock"
    if not lock.exists():
        return inspect_evidence(root)
    with lock.open("rb") as stream:
        fcntl.flock(stream,fcntl.LOCK_SH|fcntl.LOCK_NB)
        return inspect_evidence(root)


def inspect_evidence(root):
    from object_diag import header
    from object_report import report
    before=snapshot(root)
    h=header(root)
    suite=h["suite"]
    ids=uids(h["scope"])
    check(h["schema"] in SPEC["schemas"] and suite in SPEC["budget"] and h["conditions"]==SPEC["modes"]
          and h["trials"]==ids and set(h["profiles"])==set(SPEC["horizons"]),"manifest")
    check({p.parent for p in root.rglob("ledger") if p.is_dir()} <=
          {root/m/c for m in h["profiles"] for c in SPEC["modes"]},"extra ledger")
    for m,pr in h["profiles"].items():
        check(pr["seed_rule"]==SPEC["seed_rule"] and pr["trial_seeds"]=={u:seed(pr,u) for u in ids},
              "independent seed")
        for mode in SPEC["modes"]:
            folder=root/m/mode
            if not folder.exists():
                continue
            check({p.name for p in (folder/"ledger").iterdir()}<={u.replace("/","-")+".json" for u in ids},
                  "extra uid")
    rows,cov=report(root,h,None,quiet=True)
    cals={}
    for m in h["profiles"]:
        sync=[r for r in rows if r["model"]==m and r["condition_id"]=="sync_k"]
        cal=root/m/"calibration.json"
        if cal.exists():
            from calibrate import verified
            x=verified(cal,h["profiles"][m],h["scope"])
            rtt=[sum(max(r["rtt_ns"]) for r in sync),len(ids)]
            check(len(sync)==len(ids) and x["R_ns"]==rtt and x["source"]==str(cal.parent/"sync_k"),
                  "sync evidence")
            cals[m]=dict(pin=sha(cal),R_ns=rtt,source=x["source"],single_lane=sum(r["single_lane"] for r in sync))
        for mode in SPEC["modes"]:
            path=root/m/mode/"plan.json"
            if path.exists():
                c=read(path)["condition"]
                exp=expected(h,m,mode,cals.get(m,{}).get("R_ns"))
                check(all(c[k]==v for k,v in exp.items()),"independent condition mismatch")
    for r in rows:
        pr=h["profiles"][r["model"]]
        check((r["initial"],r["seed"])==(pr["initial"][r["uid"]],seed(pr,r["uid"])) and r["W_ns"]>0,
              "invalid pairing/time")
    check(before==snapshot(root),"concurrent update")
    cov.update(suite=suite,scope=h["scope"],sync_valid=sum(r["condition_id"]=="sync_k" for r in rows),
               sync_planned=len(ids)*2,calibrations=cals,sweep_sha=sha(root/"sweep.json"),
               revision=h["profiles"]["pi05"]["revision"],protocol_sha=sha(HERE/"p50_protocol_v1.json"))
    return h,rows,cov


def smoke_gate(base,manifest):
    inputs=[]
    for name,schema in zip(("serial","dual"),SPEC["schemas"]):
        h,rows,cov=audit(base/("smoke-"+name))
        check(cov["complete"] and cov["valid"]==12 and h["schema"]==schema and h["suite"]==base.name
              and cov["revision"]==manifest["revision"],"wrong smoke")
        for m,p in h["profiles"].items():
            check(p["assets_sha"]==manifest["assets"],"smoke ledger")
            if name=="dual":
                check(any(r["peer_fraction"]>0 for r in rows if r["model"]==m),"no peer interval")
        inputs.append({m:{k:v for k,v in p.items() if k not in ("load","experiment","allocation_sha")}
                       for m,p in h["profiles"].items()})
    check(inputs[0]==inputs[1],"smoke assignment")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["audit"])
    p.add_argument("--root",required=True,type=Path)
    root=p.parse_args().root.resolve()
    try:
        if not (root/"sweep.json").exists():
            print(json.dumps(dict(status="unavailable")))
            return 2
        _,_,cov=audit(root)
        print(json.dumps(cov))
        return 0 if cov["complete"] else 2
    except Exception as exc:
        print(json.dumps(dict(status="error",reason=str(exc))))
        return 3


if __name__=="__main__":
    sys.exit(main())
