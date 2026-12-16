"""Paired, task-balanced tables. Never read a summary in lieu of original evidence."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import tarfile

from comparison import csv_rows
from object_report import avg,compare_loads,report as collect
from p50_protocol import SPEC,audit,seed,snapshot,uids
from tail_spec import check,read,publish,sha

MODES=SPEC["modes"]
MODELS=SPEC["horizons"]
METRICS=("P_ns","V_ns","W_ns","received_per_s","generated_with_drain_per_s")
TABLES=("trials","tasks","summary","comparisons","calibrations","missing","invalid","rounds")
FILES={t+".csv" for t in TABLES}|{"coverage.json","audit.json","compatibility.json","protocol.json","code.sha",
                                    "load_pairs.csv","loads.json","manifest.json"}


def enrich(root,h,rows):
    for r in rows:
        m,c=r["model"],r["condition_id"]
        path=root/m/c
        plan=read(path/"plan.json")
        condition=plan["condition"]
        k=condition["K"]
        entry=read(path/"ledger"/(r["uid"].replace("/","-")+".json"))
        events=path/"attempts"/entry["attempt"]/"events.jsonl"
        server=read(events.parent/"configuration.json")["server"]
        if "load_begin_ns" in server:
            check(server["load_begin_ns"]<=server["load_end_ns"]<=r["start_ns"],"model load boundary")
        r.update(load_begin_ns=server.get("load_begin_ns"),load_end_ns=server.get("load_end_ns"))
        trace=list(map(json.loads,events.read_text().splitlines()))
        received=sum(e["received"]<=r["end_ns"] for e in trace if e["event"] in ("install","drain"))
        r.update(H=k,K=k,L=condition["L"],D=condition["D"],target_ns=condition["target_ns"],
                 offset_max=max(e["offset"] for e in trace if e["event"]=="action"),
                 received=received,received_rows=k*received,adopted=k*r["installed"]-r["skipped"],
                 received_per_s=1e9*k*received/r["W_ns"],
                 generated_with_drain_per_s=1e9*r["generated"]/(r["W_ns"]+r["drain_ns"]),
                 energy_j=None,revision=h["profiles"][m]["revision"],load_tag=h["profiles"][m]["load"])


def paired(items,ids,group,m,task):
    results=[]
    for a,b in combinations(MODES,2):
        pairs=[(items[a,i],items[b,i]) for i in ids if (a,i) in items and (b,i) in items]
        check(all((x["initial"],x["seed"])==(y["initial"],y["seed"]) for x,y in pairs),"pair identity")
        both=[(x,y) for x,y in pairs if x["success"] and y["success"]]
        left=sum(x["success"] and not y["success"] for x,y in pairs)
        right=sum(y["success"] and not x["success"] for x,y in pairs)
        row=dict(suite=group,model=m,task=task,left=a,right=b,planned=len(ids),paired=len(pairs),
                 complete=len(pairs)==len(ids),both=len(both),only_left=left,only_right=right,
                 neither=len(pairs)-len(both)-left-right,
                 left_minus_right_pp=100*(left-right)/len(pairs) if pairs else None)
        for key in METRICS:
            row["both_success_delta_"+key]=mean(x[key]-y[key] for x,y in both) if both else None
        results.append(row)
    return results


def tables(rows,suites,scope):
    tasks,summary,comparisons,missing=[],[],[],[]
    by={(r["suite"],r["model"],r["condition_id"],r["uid"]):r for r in rows}
    check(len(by)==len(rows),"duplicate trial")
    for suite in suites:
        for m in MODELS:
            items={(c,u):by[suite,m,c,u] for c in MODES for u in uids(scope) if (suite,m,c,u) in by}
            ids=uids(scope)
            comparisons.extend(paired(items,ids,suite,m,"all"))
            for t in sorted({i.split("/")[0] for i in ids}):
                group=[u for u in ids if u.startswith(t+"/")]
                comparisons.extend(paired(items,group,suite,m,t))
                for c in MODES:
                    key=dict(suite=suite,model=m,condition_id=c,task=t)
                    missing.extend(dict(key,uid=u) for u in group if (c,u) not in items)
                    valid=[items[c,u] for u in group if (c,u) in items]
                    wins=[r for r in valid if r["success"]]
                    full=len(group)==len(valid)
                    tasks.append(dict(key,planned=len(group),valid=len(valid),successes=len(wins),complete=full,
                        valid_sr=len(wins)/len(valid) if valid else None,sr=len(wins)/len(group) if full else None,
                        **{k:avg(wins,k) for k in METRICS}))
    check(sum(x["valid"] for x in tasks)==len(rows),"unexpected trial")
    groups={s:[s] for s in suites}
    short=["libero_goal","libero_spatial","libero_object"]
    if set(short)<=set(suites) and scope=="pilot":
        groups["Short"]=short
    if "libero_10" in suites and scope=="pilot":
        groups["Long"]=["libero_10"]
    for name,parts in groups.items():
        for c in MODES:
            duo=[]
            for m in MODELS:
                ts=[x for x in tasks if x["suite"] in parts and x["model"]==m and x["condition_id"]==c]
                valid=sum(x["valid"] for x in ts)
                wins=sum(x["successes"] for x in ts)
                complete=all(x["complete"] for x in ts)
                duo.append(dict(suite=name,model=m,condition_id=c,planned=sum(x["planned"] for x in ts),
                    valid=valid,valid_sr=wins/valid if valid else None,complete=complete,task_count=len(ts),
                    sr=avg(ts,"sr") if complete else None,excluded_tasks=sum(not x["successes"] for x in ts),
                    **{"successful_task_mean_"+k:avg(ts,k) for k in METRICS}))
            for r in duo:
                r["rank"]=1+sum(x["sr"]>r["sr"] for x in duo) if all(x["complete"] for x in duo) else None
            summary.extend(duo)
    return dict(tasks=tasks,summary=summary,comparisons=comparisons,missing=missing,trials=rows)


def legacy(root,profiles,ledger):
    import paper_protocol
    from object_diag import header
    from object_spec import DUAL
    from go_assets import verify_source
    proof=dict(source=str(root),accepted=False,checks={})
    try:
        before=snapshot(root)
        check(before,"original evidence unavailable")
        for path in (root.parent/"serial",root.parent/"dual",root):
            result=paper_protocol.audit(paper_protocol.manifest(),path)
            proof[path.name]=result
            check(result["audit_status"]=="complete","missing legacy evidence")
        h=header(root)
        check(h["schema"]==DUAL and h["scope"]=="pilot" and len(h["conditions"])==6,"legacy allocation")
        for m,old in h["profiles"].items():
            ref=profiles[m]
            entry=ledger["groups"]["libero_object__"+m]
            asset=entry["asset"]
            if m=="openvla_oft":
                verify_source("libero_object",asset)
            tests={k:old[k]==ref[k] for k in ("device","K","load","tick_ns","warmups","env_seed","seed",
                                             "stabilize","resolution","reset_after_warmup","precision","websockets","compilation")}
            tests.update({"asset."+k:old["asset"].get(k)==v for k,v in asset.items() if k!="inventory_sha"})
            tests.update(pins=old["pins"]==entry["pins"],profile=old["profile_sha"]==entry["profile_sha"],
                         revision=old["revision"]=="6c022d58d8601fd15d22fc535df62c7c50248dad")
            proof["checks"][m]=tests
            check(all(tests.values()),"legacy resource difference")
        data,cov=collect(root,h,None,quiet=True)
        rows=[r for r in data if r["condition_id"] in MODES]
        check(cov["complete"] and len(rows)==300 and all(
            r["seed"]==seed(h["profiles"][r["model"]],r["uid"]) for r in rows),"legacy seed/coverage")
        enrich(root,h,rows)
        check(before==snapshot(root),"legacy changed")
        proof["calibrations"]={m:sha(root/m/"calibration.json") for m in MODELS}
        proof["accepted"]=True
        return proof,rows
    except Exception as exc:
        proof["reason"]=str(exc)
        return proof,[]


def report(roots,out,old=None,aggregate=False):
    check(not any(out.is_relative_to(r) for r in roots+([old.parent] if old else [])),"external output only")
    suites=[]
    rows=[]
    audits={}
    cals=[]
    rounds=[]
    invalid=[]
    compatibility=dict(accepted=False,reason="not supplied")
    for root in roots:
        before=snapshot(root)
        h,data,cov=audit(root)
        suite=h["suite"]
        if aggregate:
            check(suite in SPEC["order"] and h["scope"]=="pilot" and h["schema"]==SPEC["schemas"][1],"wrong pilot")
        check(suite not in suites,"duplicate suite")
        if suites:
            for m,p in h["profiles"].items():
                check(all(p[k]==first[m][k] for k in ("assets_sha","revision","device","load","server_sha")),
                      "mixed campaigns")
        else:
            first=h["profiles"]
        suites.append(suite)
        audits[suite]=cov
        enrich(root,h,data)
        rows.extend(data)
        cals.extend(dict(suite=suite,model=m,**x) for m,x in cov["calibrations"].items())
        for f in root.glob("rounds/*/round.json"):
            spec=read(f)
            end=f.parent/"end.json"
            rounds.append(dict(suite=suite,round_id=f.parent.name,**{k:spec.get(k) for k in
                          ("mode","models","deadline","cap","reserve","total_bytes","approval")},
                          end=read(end) if end.exists() else None))
        invalid.extend(dict(suite=suite,path=str(p.relative_to(root)),detail=read(p))
                       for p in root.glob("*/*/attempts/*/invalid.json"))
        check(before==snapshot(root),"source changed")
    if aggregate:
        suites=list(SPEC["order"])
    if old:
        path=Path((roots[0].parents[1]/"assets.path").read_text().strip())
        check(sha(path)==first["pi05"]["assets_sha"],"ledger drift")
        compatibility,extra=legacy(old,first,read(path))
        if extra:
            suites.append("libero_object")
            rows.extend(extra)
    data=tables(rows,suites,h["scope"])
    data.update(calibrations=cals,rounds=rounds,invalid=invalid)
    coverage=dict(planned=len(rows)+len(data["missing"]),valid=len(rows),missing=len(data["missing"]),
                  invalid_attempts=len(invalid),energy="not_measured",
                  complete=not data["missing"] and all(a["complete"] for a in audits.values()),
                  suites=audits,legacy_accepted=compatibility["accepted"])
    out.mkdir(parents=True)
    for key,items in data.items():
        with (out/(key+".csv")).open("x") as f:
            csv_rows(f,items)
    for key,obj in dict(coverage=coverage,audit=audits,compatibility=compatibility,protocol=SPEC).items():
        publish(out/(key+".json"),obj)
    (out/"code.sha").write_text(first["pi05"]["revision"]+"\n")
    print(json.dumps(coverage))


def export(run,out):
    check(not out.is_relative_to(run),"external archive")
    with tarfile.open(out,"x:gz") as tar:
        for d in [run,run/"aggregate",*run.glob("libero_*/*-report"),*run.glob("libero_*/load-comparison")]:
            if not d.is_dir() or d.resolve()!=d:
                continue
            for f in sorted(d.iterdir()):
                if f.name in FILES and f.is_file() and not f.is_symlink() and f.stat().st_nlink==1:
                    tar.add(f,arcname=str(f.relative_to(run)),recursive=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    for cmd,args in [("aggregate",["root","legacy-object"]),("compare-loads",["serial","dual"]),("export",["run"])]:
        parser=sub.add_parser(cmd)
        for k in args+["out"]:
            parser.add_argument("--"+k,type=lambda x:Path(x).resolve(),required=k!="legacy-object",
                                action="append" if k=="root" else "store")
    a=p.parse_args()
    if a.command=="aggregate":
        report(a.root,a.out,a.legacy_object,True)
    elif a.command=="export":
        export(a.run,a.out)
    else:
        for path in (a.serial,a.dual):
            _,data,cov=audit(path)
            if path==a.dual:
                check(all(any(r["peer_fraction"]>0 for r in data if r["model"]==m) for m in MODELS),"no overlap")
        compare_loads(a.serial,a.dual,a.out,tuple(SPEC["schemas"]))
