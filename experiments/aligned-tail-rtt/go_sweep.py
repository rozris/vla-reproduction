"""Suite-specific sweep management. Each entry point binds one plan schema."""
import argparse
import fcntl
import json
from datetime import datetime
from pathlib import Path
import subprocess
from types import SimpleNamespace
import time
from tail_spec import (CAL50, FIXED, GO_PLAN, ENERGY_PLAN, FOUR_SCHEMAS, DESIGNS, K, ROOT, check, digest,
                       go_tasks, load_plan, publish, read, sha, validate_profile)

GROUPS = GO_PLAN.groups
FOLDER = GO_PLAN.folders


def row(key,p,cal=None,preview=False,layout=GO_PLAN):
    mode,period = ("aligned_tail",CAL50) if p else ("sync",FIXED)
    return layout.condition(*layout.groups[key],mode,period,p,cal,preview=preview)


def jobs(phase="all",layout=GO_PLAN):
    check(phase in ("sync","b","all"),"invalid phase")
    return [(key,p) for p in layout.folders for key in layout.groups
            if phase=="all" or (phase=="sync")==(p==0)]


def header(scope,profiles,layout=GO_PLAN):
    return dict(schema=layout.schema+".sweep",scope=scope,profiles=profiles,trials=layout.trials(scope),
                jobs=[dict(group=k,path=k+"/"+layout.folders[p],condition=row(k,p,preview=True,layout=layout))
                      for k,p in jobs(layout=layout)])


def check_header(out,scope,layout=GO_PLAN):
    stored = read(out/"sweep.json")
    check(stored.get("schema")==layout.schema+".sweep" and stored.get("scope")==scope,"foreign schema or scope")
    profiles = stored["profiles"]
    check(stored==header(scope,profiles,layout) and profiles.keys()==layout.groups.keys(),"foreign sweep")
    for key,(suite,model) in layout.groups.items():
        pr = profiles[key]
        validate_profile(pr,scope)
        check(pr["experiment"]==layout.schema and (pr["suite"],pr["model"])==(suite,model),"group mismatch")
    if layout is ENERGY_PLAN:
        check(len({digest(pr["energy"]) for pr in profiles.values()})==1,"mixed energy settings")
    for field in ("revision","device","assets_sha","load","transport","precision","server_sha"):
        check(len({digest(pr[field]) for pr in profiles.values()})==1,"mixed "+field)
    for suite in layout.budgets:
        a,b = [profiles[suite+"__"+m] for m in K]
        check(a["initial"]==b["initial"] and a["tasks"]==b["tasks"],"different initial states")
    if layout.schema in FOUR_SCHEMAS:
        seeds = [v for pr in profiles.values() for v in pr["trial_seeds"].values()]
        check(len(seeds)==len(set(seeds)),"model seed collision")
        for field in ("asset","pins","profile_sha"):
            check(len({digest(pr[field]) for pr in profiles.values() if pr["model"]=="pi05"})==1,
                  "different pi05 "+field)
    return profiles


def condition_plan(group,profile,scope,p):
    layout = DESIGNS[profile["experiment"]]
    root = group/layout.folders[p]
    plan = load_plan(root)
    check(plan["schema"]==layout.schema and plan["scope"]==scope and plan["profile"]==profile and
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


def preview(out,scope,phase,layout=GO_PLAN,energy=None):
    existing = (out/"sweep.json").exists()
    profiles = check_header(out,scope,layout) if existing else {}
    cals = {}
    for key,p in jobs(phase,layout):
        path = out/key/"calibration.json"
        if p and path.exists() and key not in cals:
            check(existing,"calibration outside GO sweep")
            cals[key] = calibration(out/key,profiles[key],scope)
        cal,pin = cals.get(key,(None,None)) if p else (None,None)
        c = row(key,p,cal,preview=True,layout=layout)
        if layout is ENERGY_PLAN:
            c["energy"] = energy
        n = len(layout.trials(scope))
        print(json.dumps(dict(**c,scope=scope,trials=n,out=str(out/key/layout.folders[p]),
                              calibration=str(path) if p else None,calibration_sha=pin,
                              max_wire_files=n*(2+(c["budget"]+c["D"]-1)//c["D"]))))


def inspect_assets(args,layout=GO_PLAN):
    from go_assets import check_all
    entries,issues = check_all(args.assets,args.scope,layout=layout)
    states = {}
    for suite in layout.budgets:
        try:states[suite]=go_tasks(suite,args.scope,layout)
        except Exception as exc:issues[suite]=str(exc)
    if args.check_assets:
        print(json.dumps(dict(groups=list(entries),issues=issues,
                initial_states={s:len(d["initial"]) for s,d in states.items()}),indent=2))
        if issues:raise SystemExit(2)
    check(not issues,"missing/invalid assets: "+json.dumps(issues))
    return entries,states


def measure(args,out,layout=GO_PLAN):
    import pi_device
    from go_assets import profile
    from unified_design import GPU
    check(args.gpu_authorized and args.gpu_index is not None and args.deadline and args.load_tag
          and args.bytes and args.bytes>0 and args.reserve is not None and args.reserve>=0,"allocation required")
    deadline = datetime.fromisoformat(args.deadline)
    check(deadline.utcoffset() is not None and deadline.timestamp()>time.time()+240,"deadline")
    check(not subprocess.check_output(["git","-C",ROOT,"status","--porcelain"]),"dirty checkout")
    revision = subprocess.check_output(["git","-C",ROOT,"rev-parse","HEAD"],text=True).strip()
    if args.resume:
        previous = check_header(out,args.scope,layout)
        check(all(pr["revision"]==revision and pr["load"]==args.load_tag and
                  pr["device"]["index"]==args.gpu_index for pr in previous.values()),"resume allocation drift")
        check(not (out/"STOP").exists(),"STOP set")
    else:
        check(not out.exists() and args.phase!="b","new root required; use --resume for the same plan")
    pin = sha(args.assets)
    entries,states = inspect_assets(args,layout)
    check(sha(args.assets)==pin,"ledger changed")
    uuid,bus = GPU[args.gpu_index]
    device = pi_device.discover(args.gpu_index,uuid)
    check(device["pci"]==bus,"allocation PCI")
    profiles = {key:profile(entries[key],args.scope,device,revision,args.load_tag,pin,states[s],layout)
                for key,(s,m) in layout.groups.items()}
    if layout is ENERGY_PLAN:
        for pr in profiles.values():
            pr["energy"] = args.energy_config
    if not args.resume:
        out.mkdir(parents=True)
        publish(out/"sweep.json",header(args.scope,profiles,layout))
    with (out/"sweep.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(check_header(out,args.scope,layout)==profiles,"resume profile changed")
        dispatch(args,out,profiles,layout)


def dispatch(args,out,profiles,layout=GO_PLAN):
    from run import launch,stopped
    from smoke import disk_bytes
    pins = {}
    sweep_pin = sha(out/"sweep.json")
    check(check_header(out,args.scope,layout)==profiles,"dispatch plan mismatch")
    for key,p in jobs(args.phase,layout):
        group = out/key
        root = group/layout.folders[p]
        check(not stopped(root) and sweep_pin==sha(out/"sweep.json"),"STOP or sweep changed")
        if p and not pins:
            # Reopen every sync ledger, even in a different invocation of --phase b.
            pins = {k:calibration(out/k,profiles[k],args.scope)[1] for k in layout.groups}
        path = group/"calibration.json" if p else None
        if p:check(sha(path)==pins[key],"calibration drift")
        c = row(key,p,read(path) if p else None,layout=layout)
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


def main(layout=GO_PLAN):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--scope",choices=("smoke",*layout.counts),required=True)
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
    if layout is ENERGY_PLAN:
        parser.add_argument("--energy",choices=("on","off"),required=True)
        parser.add_argument("--interval-ms",type=int,default=50)
    args = parser.parse_args()
    out = args.out.resolve()
    args.energy_config = None
    if layout is ENERGY_PLAN:
        from board_energy import settings
        args.energy_config = settings(args.energy,args.interval_ms)
        if (out/"sweep.json").exists():
            profiles = check_header(out,args.scope,layout)
            check(all(p["energy"]==args.energy_config for p in profiles.values()),"energy policy drift")
    if args.dry_run:return preview(out,args.scope,args.phase,layout,args.energy_config)
    if args.report or args.analysis:
        from go_report import report
        return report(out,args.scope,args.analysis,layout)
    check(args.assets is not None,"--assets required")
    if args.check_assets:return inspect_assets(args,layout)
    measure(args,out,layout)


if __name__=="__main__":main()
