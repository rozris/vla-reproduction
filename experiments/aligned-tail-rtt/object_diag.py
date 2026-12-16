"""Object p50 controls. Serial and concurrent plans never share calibration."""
import argparse
import fcntl
import json
from datetime import datetime
from pathlib import Path
import subprocess
import time

from tail_spec import (P50_SCHEMAS, P50_MODES, STEP2_SCHEMAS, STEP2_MODES, MULTI_SUITE_QUEUE_SCHEMAS,
                       QUEUE_SCHEMAS, DESIGNS, GO_PLAN, K, ROOT, check, digest, go_tasks, load_plan,
                       publish, read, sha, validate_profile)
from object_spec import DUAL, SERIAL, SCHEMAS, SUITE, allocation, modes, treatment


def mapping(value):
    pairs = [x.split("=") for x in value.split(",")]
    check(len(pairs)==2 and all(len(p)==2 and p[1] in ("0","1") for p in pairs),"GPU map syntax")
    result = {m:int(i) for m,i in pairs}
    check(set(result)==set(K) and set(result.values())=={0,1},"distinct GPU per model required")
    return result


def plan_header(ps):
    check(set(ps)==set(K),"two models")
    first=ps["openvla_oft"]
    schema=first["experiment"]
    check(schema in QUEUE_SCHEMAS,"Object schema")
    for m,pr in ps.items():
        check(m==pr["model"] and pr["experiment"]==schema,"profile model/schema")
        validate_profile(pr,first["scope"])
        check(all(pr[f]==first[f] for f in ("initial","tasks","with_head","allocation_sha",
              "load","assets_sha","server_sha","revision","host","boot")),"different paired profile")
        check(pr["peer_device"]==ps[pr["peer_model"]]["device"],"peer changed")
    if schema in MULTI_SUITE_QUEUE_SCHEMAS:
        suite=first["suite"]
        check(all(p["suite"]==suite for p in ps.values()),"mixed suites")
        conds=list(STEP2_MODES if schema in STEP2_SCHEMAS else P50_MODES)
        return dict(schema=schema,suite=suite,scope=first["scope"],profiles=ps,
                    conditions=conds,trials=DESIGNS[schema].trials(first["scope"]))
    return dict(schema=schema,scope=first["scope"],profiles=ps,conditions=list(modes(first["with_head"])),
                trials=DESIGNS[schema].trials(first["scope"]))


def header(out):
    h=read(out/"sweep.json")
    check(h==plan_header(h["profiles"]),"sweep identity")
    return h


def job(out,pr,mode):
    period,p=treatment(mode)
    m=pr["model"]
    path=out/m/mode
    return dict(out=path, model=m, scope=pr["scope"],go_profile=pr,mode=mode,period_mode=period,
                overlap_pct=p,calibration=out/m/"calibration.json" if p else None,
                resume=(path/"plan.json").is_file())


def audited(out,pr,mode):
    from tail_audit import done
    j=job(out,pr,mode)
    path=j["out"]
    if not j["resume"]:
        check(not path.exists(),"unrecognized partial directory "+str(path))
        return {}
    plan=load_plan(path)
    cal=j["calibration"]
    check(plan["profile"]==pr and plan["condition"]["condition_id"]==mode and
          plan["calibration_path"]==(str(cal) if cal else None),"wrong model or condition directory")
    if cal:
        check(read(cal)["source"]==str(path.parent/"sync_k"),"foreign sync path")
    return done(path,plan)


def calibrations(out,h,write=False):
    import calibrate
    result={}
    for model,pr in h["profiles"].items():
        path=out/model/"calibration.json"
        if write and not path.exists():
            publish(path,calibrate.build(path.parent/"sync_k"))
        pin=sha(path)
        cal=calibrate.verified(path,pr,h["scope"])
        check(cal["source"]==str(path.parent/"sync_k") and sha(path)==pin,"foreign calibration")
        result[model]=(pin,cal)
    return result


def dispatch(a,h,run_group):
    pin=sha(a.out/"sweep.json")
    check(header(a.out)==h,"sweep drift")
    cals=None
    for mode in h["conditions"]:
        if a.phase!="all" and (a.phase=="sync")!=(mode=="sync_k"):
            continue
        check(not (a.out/"STOP").exists() and sha(a.out/"sweep.json")==pin,"STOP or sweep drift")
        if mode!="sync_k":
            if cals is None:
                cals=calibrations(a.out,h)
            for m in K:
                check(sha(a.out/m/"calibration.json")==cals[m][0],"calibration drift")
        def pending():
            return [m for m in K if len(audited(a.out,h["profiles"][m],mode))!=len(h["trials"])]
        left=pending()
        for group in ([left] if h["schema"] in (DUAL,P50_SCHEMAS[1],STEP2_SCHEMAS[1]) else [[m] for m in left]):
            if group:
                run_group(a,h,mode,group,pin)
        check(not pending(),"incomplete "+mode)
        if mode=="sync_k":
            cals=calibrations(a.out,h,True)
            print("verified calibration", {m:x[0] for m,x in cals.items()},flush=True)


def inventory(a):
    from go_assets import inspect_group
    ledger=read(a.assets)
    check(ledger["schema"]==GO_PLAN.schema+".assets" and str(ledger["approved_by"] or "").strip()
          and set(ledger["groups"])==set(GO_PLAN.groups),"approved GO asset ledger required")
    entries={}
    for m in K:
        entry=ledger["groups"][SUITE+"__"+m]
        check(inspect_group(SUITE,m,entry)==entry,"changed assets "+m)
        entries[m]=entry
    return entries,go_tasks(SUITE,a.scope)


def measure(a,schema,indices):
    import pi_device
    import run
    import socket
    from smoke import gpu,query
    from unified_design import GPU
    from go_assets import profile
    from object_process import capacity,run_group
    check(a.gpu_authorized and a.load_tag and a.deadline and a.bytes and a.reserve is not None
          and None not in indices.values(),"explicit GPU, time, load and storage authorization required")
    end=datetime.fromisoformat(a.deadline)
    check(end.utcoffset() is not None and end.timestamp()>time.time()+240,"deadline")
    check(not subprocess.check_output(["git","-C",ROOT,"status","--porcelain"]),"dirty checkout")
    revision=subprocess.check_output(["git","-C",ROOT,"rev-parse","HEAD"],text=True).strip()
    check(a.resume == a.out.exists() and (a.resume or a.phase!="compare"),"new root or explicit --resume")
    check(not (a.out/"STOP").exists(),"STOP")
    pin=sha(a.assets)
    if schema in MULTI_SUITE_QUEUE_SCHEMAS:
        from p50_diag import verified_assets
        entries,tasks=verified_assets(a,schema,getattr(a,"slim_context",None))
    else:
        entries,tasks=inventory(a)
    check(pin==sha(a.assets),"changed ledger")
    devices={}
    for m,i in indices.items():
        devices[m]=pi_device.discover(i,GPU[i][0])
        pi_device.oft_active(run.RUNS,devices[m])
        gpu(devices[m]["uuid"],index=i)
        check(int(query("--query-gpu=utilization.gpu",index=i))==0,"GPU busy")
    key=allocation(devices,schema)
    ps={}
    for m in K:
        peer,=set(K)-{m}
        pr=profile(entries[m],a.scope,devices[m],revision,a.load_tag,pin,tasks,DESIGNS[schema])
        ps[m]=dict(pr,peer_model=peer,peer_device=devices[peer],allocation_sha=key,with_head=a.with_head,
                   host=socket.gethostname(),boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip())
    h=plan_header(ps)
    if not a.resume:
        a.out.mkdir(parents=True)
        (a.out/"rounds").mkdir()
        publish(a.out/"sweep.json",h)
    check(header(a.out)==h,"resume allocation/code/assets drift")
    with (a.out/"sweep.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        capacity(a.out,a.bytes,a.reserve)
        dispatch(a,h,run_group)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope",choices=("smoke","pilot"),required=True)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--phase",choices=("all","sync","compare"),default="all")
    group=p.add_mutually_exclusive_group()
    group.add_argument("--gpu-index",type=int,choices=(0,1))
    group.add_argument("--gpu-map",type=mapping)
    p.add_argument("--serial",action="store_true",help="use mapped devices sequentially")
    for flag in ("with-head","resume","gpu-authorized"):
        p.add_argument("--"+flag,action="store_true")
    ops=p.add_mutually_exclusive_group()
    for flag in ("dry-run","report","check-assets"):
        ops.add_argument("--"+flag,action="store_true")
    p.add_argument("--analysis",type=Path)
    p.add_argument("--assets",type=Path)
    p.add_argument("--deadline")
    p.add_argument("--load-tag")
    p.add_argument("--bytes",type=int)
    p.add_argument("--reserve",type=int)
    a=p.parse_args()
    a.out=a.out.resolve()
    schema=DUAL if a.gpu_map and not a.serial else SERIAL
    ids=a.gpu_map or {m:a.gpu_index for m in K}
    layout=DESIGNS[schema]
    selected=list(modes(a.with_head))
    check(not a.analysis or a.report,"--analysis requires --report")
    h=None
    if (a.out/"sweep.json").exists():
        h=header(a.out)
        check((h["scope"],h["schema"],h["conditions"])==(a.scope,schema,selected)
              and all(i is None or h["profiles"][m]["device"]["index"]==i for m,i in ids.items()),
              "scope/mode/device drift")
    if a.dry_run:
        cals=calibrations(a.out,h) if h and all((a.out/m/"calibration.json").exists() for m in K) else {}
        for mode in selected:
            if a.phase!="all" and (a.phase=="sync")!=(mode=="sync_k"):
                continue
            period,pct=treatment(mode)
            for m in K:
                pin,cal=cals.get(m,(None,None)) if pct else (None,None)
                c=layout.condition(SUITE,m,mode,period,pct,cal,preview=True)
                print(json.dumps(dict(c,trials=len(layout.trials(a.scope)),scope=a.scope,allocation_checked=False,
                      gpu_index=ids[m],calibration_sha=pin,out=str(a.out/m/mode))))
        return
    if a.report:
        from object_report import report
        return report(a.out,h,a.analysis)
    check(a.assets,"--assets required")
    if a.check_assets:
        entries,tasks=inventory(a)
        print(json.dumps(dict(models=list(entries),states=len(tasks["initial"]),assets_sha=sha(a.assets))))
        return
    measure(a,schema,ids)


if __name__=="__main__":
    main()
