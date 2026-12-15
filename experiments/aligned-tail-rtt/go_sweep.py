"""Isolated Goal/Object pilot. A sweep always contains all twelve conditions."""
import argparse
import fcntl
import json
from datetime import datetime
from pathlib import Path
import subprocess
from types import SimpleNamespace
import time
from tail_spec import (CAL50, FIXED, GO, K, ROOT, SUITES, check, digest, go_condition,
                       go_tasks, go_trials, load_plan, publish, read, sha, validate_profile)

GROUPS = {s+"__"+m:(s,m) for s in SUITES for m in K}
FOLDER = {0:"sync",10:"cal_phys50_10",50:"cal_phys50_50"}


def row(key,p,cal=None,preview=False):
    mode,period = ("aligned_tail",CAL50) if p else ("sync",FIXED)
    return go_condition(*GROUPS[key],mode,period,p,cal,preview=preview)


def jobs(phase="all"):
    check(phase in ("sync","b","all"),"invalid phase")
    return [(key,p) for p in FOLDER for key in GROUPS
            if phase=="all" or (phase=="sync")==(p==0)]


def header(scope,profiles):
    return dict(schema=GO+".sweep",scope=scope,profiles=profiles,trials=go_trials(scope),
                jobs=[dict(group=k,path=k+"/"+FOLDER[p],condition=row(k,p,preview=True)) for k,p in jobs()])


def check_header(out,scope):
    stored = read(out/"sweep.json")
    profiles = stored["profiles"]
    check(stored==header(scope,profiles) and profiles.keys()==GROUPS.keys(),"foreign GO sweep")
    for key,(suite,model) in GROUPS.items():
        pr = profiles[key]
        validate_profile(pr,scope)
        check((pr["suite"],pr["model"])==(suite,model),"group mismatch")
    for field in ("revision","device","assets_sha","load","transport","precision","server_sha"):
        check(len({digest(pr[field]) for pr in profiles.values()})==1,"mixed "+field)
    for suite in SUITES:
        a,b = [profiles[suite+"__"+m] for m in K]
        check(a["initial"]==b["initial"] and a["tasks"]==b["tasks"],"different initial states")
    return profiles


def condition_plan(group,profile,scope,p):
    root = group/FOLDER[p]
    plan = load_plan(root)
    check(plan["schema"]==GO and plan["scope"]==scope and plan["profile"]==profile and
          plan["condition"]["p"]==p and group.name==profile["suite"]+"__"+profile["model"],"wrong plan")
    if p:
        path = group/"calibration.json"
        check(plan["calibration_path"]==str(path) and plan["calibration_sha"]==sha(path)
              and read(path)["source"]==str(group/"sync"),"foreign calibration path or SHA")
    else:
        check(plan["calibration_path"] is None,"sync calibration forbidden")
    return plan


def calibration(group,profile,scope,*,create=False):
    import calibrate
    condition_plan(group,profile,scope,0)
    path = group/"calibration.json"
    result = calibrate.build(group/"sync")
    if create and not path.exists():publish(path,result)
    check(read(path)==result,"changed or foreign calibration")
    return result,sha(path)


def preview(out,scope,phase):
    existing = (out/"sweep.json").exists()
    profiles = check_header(out,scope) if existing else {}
    cals = {}
    for key,p in jobs(phase):
        path = out/key/"calibration.json"
        if p and path.exists() and key not in cals:
            check(existing,"calibration outside GO sweep")
            cals[key] = calibration(out/key,profiles[key],scope)
        cal,pin = cals.get(key,(None,None)) if p else (None,None)
        c = row(key,p,cal,preview=True)
        n = len(go_trials(scope))
        print(json.dumps(dict(**c,scope=scope,trials=n,out=str(out/key/FOLDER[p]),
                              calibration=str(path) if p else None,calibration_sha=pin,
                              max_wire_files=n*(2+(c["budget"]+c["D"]-1)//c["D"]))))


def inspect_assets(args):
    from go_assets import check_all
    entries,issues = check_all(args.assets,args.scope)
    states = {}
    for suite in SUITES:
        try:states[suite]=go_tasks(suite,args.scope)
        except Exception as exc:issues[suite]=str(exc)
    if args.check_assets:
        print(json.dumps(dict(groups=list(entries),issues=issues,
                initial_states={s:len(d["initial"]) for s,d in states.items()}),indent=2))
        if issues:raise SystemExit(2)
    check(not issues,"missing/invalid assets: "+json.dumps(issues))
    return entries,states


def measure(args,out):
    import pi_device
    from go_assets import profile
    from unified_design import GPU
    check(args.gpu_authorized and args.gpu_index is not None and args.deadline and args.load_tag
          and args.bytes and args.bytes>0 and args.reserve is not None and args.reserve>=0,"allocation required")
    deadline = datetime.fromisoformat(args.deadline)
    check(deadline.utcoffset() is not None and deadline.timestamp()>time.time()+240,"deadline")
    check(not subprocess.check_output(["git","-C",ROOT,"status","--porcelain"]),"dirty checkout")
    revision = subprocess.check_output(["git","-C",ROOT,"rev-parse","HEAD"],text=True).strip()
    pin = sha(args.assets)
    entries,states = inspect_assets(args)
    check(sha(args.assets)==pin,"ledger changed")
    uuid,bus = GPU[args.gpu_index]
    device = pi_device.discover(args.gpu_index,uuid)
    check(device["pci"]==bus,"allocation PCI")
    profiles = {key:profile(entries[key],args.scope,device,revision,args.load_tag,pin,states[s])
                for key,(s,m) in GROUPS.items()}
    if not args.resume:
        check(args.phase!="b","B requires existing synchronized sweep and --resume")
        out.mkdir(parents=True)
        publish(out/"sweep.json",header(args.scope,profiles))
    with (out/"sweep.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(check_header(out,args.scope)==profiles,"resume profile changed")
        dispatch(args,out,profiles)


def dispatch(args,out,profiles):
    from run import launch,stopped
    from smoke import disk_bytes
    pins = {}
    sweep_pin = sha(out/"sweep.json")
    for key,p in jobs(args.phase):
        group = out/key
        root = group/FOLDER[p]
        check(not stopped(root) and sweep_pin==sha(out/"sweep.json"),"STOP or sweep changed")
        if p and not pins:
            # Reopen every sync ledger, even in a different invocation of --phase b.
            pins = {k:calibration(out/k,profiles[k],args.scope)[1] for k in GROUPS}
        path = group/"calibration.json" if p else None
        if p:check(sha(path)==pins[key],"calibration drift")
        c = row(key,p,read(path) if p else None)
        resume = args.resume and (root/"plan.json").exists()
        if resume:condition_plan(group,profiles[key],args.scope,p)
        available = args.bytes-disk_bytes(out)+disk_bytes(root)
        params = dict(vars(args),out=root,model=c["model"],overlap_pct=p,go_profile=profiles[key],
                      mode=c["mode"],period_mode=c["period_mode"],calibration=path,bytes=available,resume=resume)
        launch(SimpleNamespace(**params))
        check(disk_bytes(out)<args.bytes,"storage budget")
        plan = condition_plan(group,profiles[key],args.scope,p)
        if p:
            check(plan["calibration_sha"]==pins[key],"calibration substitution")
        else:
            result,pin = calibration(group,profiles[key],args.scope,create=True)
            print(key,"R_ns",result["R_ns"],pin,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--scope",choices=("pilot","smoke"),required=True)
    parser.add_argument("--phase",choices=("sync","b","all"),default="all")
    parser.add_argument("--assets",type=Path)
    ops = parser.add_mutually_exclusive_group()
    for flag in ("dry-run","check-assets","report"):
        ops.add_argument("--"+flag,action="store_true")
    parser.add_argument("--analysis",type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--gpu-authorized",action="store_true")
    parser.add_argument("--gpu-index",type=int,choices=(0,1))
    parser.add_argument("--deadline")
    parser.add_argument("--load-tag")
    parser.add_argument("--bytes",type=int)
    parser.add_argument("--reserve",type=int)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.dry_run:return preview(out,args.scope,args.phase)
    if args.report or args.analysis:
        from go_report import report
        return report(out,args.scope,args.analysis)
    check(args.assets is not None,"--assets required")
    if args.check_assets:return inspect_assets(args)
    measure(args,out)


if __name__=="__main__":main()
