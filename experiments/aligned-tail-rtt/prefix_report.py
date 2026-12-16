"""Read-only prefix diagnostics for Aligned Tail B, no re-inference."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean,median

import numpy as np
from comparison import csv_rows
from source_audit import audited,check_files
from tail_spec import CAL50,SCHEMA,SUITE,check,publish,read,sha

METRICS=("translation_l2","rotation_l2","gripper_abs","side_mismatch")


def decode(folder,rid):
    from beyond_eval.serving.protocol import decode_request,unpack
    with np.load(folder/f"wire-{rid}.npz",allow_pickle=False) as z:
        _,meta=decode_request(z["request"].tobytes())
        response=unpack(z["response"].tobytes())
        trace=unpack(z["trace_packet"].tobytes())
    x=response["actions"]
    y=trace["canonical"]
    check(meta["request_id"]==rid==response["rid"].item()==json.loads(trace["trace"].item())["rid"]
          and x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),"wire command")
    return x


def difference(x,y):
    delta=np.subtract(x,y)
    return dict(delta=delta.tolist(),translation_l2=float(np.linalg.norm(delta[:3])),
                rotation_l2=float(np.linalg.norm(delta[3:6])),gripper_abs=abs(float(delta[6])),
                side_mismatch=int(np.sign(x[6])!=np.sign(y[6])))


def transitions(xs):
    return sum(np.sign(a[-1])!=np.sign(b[-1]) for a,b in zip(xs,xs[1:]))


def analyze(base,lead,requests,actions,get):
    steps=[];chunks=[]
    omitted=Counter(warmup=2,initial=0,drain=0,not_installed=0)
    for r in requests:
        rid,s,b=r["rid"],r["capture_n"],r["installed_at"]
        x=get(rid)
        if rid==1:
            omitted["initial"]+=1
            continue
        if b is None:
            omitted["drain" if r["event"]=="drain" else "not_installed"]+=1
            continue
        check(b-s==lead and 0<=s<b<len(actions),"prefix timing")
        new=actions[b]
        check((new["rid"],new["index"],new["n"])==(rid,lead,b)
              and np.array_equal(x[lead],new["action"]),"switch index")
        key=dict(base,rid=rid,s=s,b=b)
        old=[]
        for j in range(lead):
            a=actions[s+j]
            check(a["rid"]<rid and a["n"]==s+j,"old command")
            old.append(a["action"])
            steps.append(dict(key,j=j,old_rid=a["rid"],**difference(x[j],a["action"])))
        switch=difference(x[lead],old[-1])
        chunk=dict(key,old_transitions=int(transitions(old)),predicted_transitions=int(transitions(x[:lead])),
                   **{"switch_"+k:v for k,v in switch.items()})
        for k in METRICS:
            vals=[e[k] for e in steps[-lead:]]
            chunk[k+"_mean"]=mean(vals)
            chunk[k+"_max"]=max(vals)
        chunks.append(chunk)
    trial=dict(base,steps=len(steps),chunks=len(chunks),**omitted)
    for k in METRICS:
        vals=[e[k] for e in steps]
        for name,fn in (("mean",mean),("median",median),("p95",lambda v:float(np.percentile(v,95)))):
            trial[k+"_"+name]=fn(vals) if vals else None
    return steps,chunks,trial


def condition_data(root,wt):
    from tail_audit import replay
    if not any(root.glob("attempts/*/wire-*.npz")):
        raise FileNotFoundError("wire unavailable, use the original H100 condition directory")
    plan,rows=audited(root,wt)
    c=plan["condition"]
    check(c["period_mode"]==CAL50 and c["mode"]=="aligned_tail","B only")
    steps=[];chunks=[];trials=[]
    for uid,row in rows.items():
        folder=Path(row["folder"])
        check_files(folder,row)
        events=[json.loads(line) for line in (folder/"events.jsonl").read_text().splitlines()]
        summary,req,actions=replay(c,events)
        t,i=uid.split("/")
        base=dict(model=c["model"],suite=plan["profile"]["suite"],p=c["p"],task=t,trial=i,
                  measurement=plan["measurement_id"],audit_sha=row["audit_sha"])
        s,k,r=analyze(base,c["L"],req,actions,lambda rid:decode(folder,rid))
        steps.extend(s);chunks.extend(k)
        r.update({f:summary[f] for f in ("N","success","issued","installed","mean_age_p_ns","mean_age_v_ns")})
        r["eef_path_after_first_m"]=row["summary"].get("eef_path_after_first_m")
        trials.append(r)
    return steps,chunks,trials,sorted(set(plan["trials"])-set(rows))


def expected_b(root,spatial_baseline=False):
    """Enumerate declared B cells before looking at surviving condition files."""
    from tail_spec import GO_PLAN, FOUR_PLAN, ENERGY_PLAN, K, trials
    from go_sweep import check_header
    path=root/"sweep.json"
    sweep=read(path) if path.is_file() else {}
    if spatial_baseline:
        # v3's full sweep includes p25. Only p10 and p50 were required in the
        # baseline study; the separately approved supplement is not missing.
        check(not sweep or (sweep["schema"]==SCHEMA and sweep["scope"]=="study"),
              "expected a Spatial v3 study")
        return {root/m/f"cal_phys50_{p}"/"plan.json": (SUITE,m,p,"study",trials("study"),None)
                for m in K for p in (10,50)}
    for layout in (GO_PLAN,FOUR_PLAN,ENERGY_PLAN):
        if sweep.get("schema")==layout.schema+".sweep":
            scope=sweep["scope"]
            profiles=check_header(root,scope,layout)
            return {root/key/layout.folders[p]/"plan.json":
                    (suite,model,p,scope,layout.trials(scope),profiles[key])
                    for key,(suite,model) in layout.groups.items() for p in layout.levels}
    return {}


def report(root,out,wt=None,*,spatial_baseline=False):
    root,out=root.resolve(),out.resolve()
    check(not out.is_relative_to(root),"report outside source")
    coverage=dict(source=str(root),planned=0,read=0,conditions=[],gripper="sign: + close, - open, 0 neutral",
                  delta="predicted minus applied, switch=new minus previous")
    expected=expected_b(root,spatial_baseline)
    coverage["planned"]=sum(len(cell[4]) for cell in expected.values())
    tables=[[],[],[]]
    seen=set()
    # Canonical locations take precedence over any copies, whatever the sort order.
    extra=sorted(set(root.rglob("plan.json"))-expected.keys())
    for path in [*expected,*extra]:
        try:
            cell=expected.get(path)
            if cell and not path.is_file():
                coverage["conditions"].append(dict(root=str(path.parent),status="missing",
                    planned=len(cell[4]),missing=cell[4],read=0,reason="missing B plan.json"))
                continue
            pin=sha(path)
            plan=read(path)
            c=plan["condition"]
            if c.get("period_mode")!=CAL50 or c.get("mode")!="aligned_tail":
                check(not cell,"not the declared B condition")
                continue
            identity=(plan["profile"]["suite"],c["model"],c["p"])
            if cell:
                check(identity==cell[:3] and plan["scope"]==cell[3] and plan["trials"]==cell[4]
                      and (plan["profile"]==cell[5] if cell[5] is not None else plan["schema"]==SCHEMA),
                      "B condition does not match sweep")
            check(identity not in seen,"duplicate B condition; use a single measurement root")
            check(cell or not expected or (spatial_baseline and identity[0]==SUITE
                  and identity[2]==25 and plan["scope"]=="study" and plan["schema"]==SCHEMA),
                  "unexpected B condition outside declared sweep")
            seen.add(identity)
            item=dict(root=str(path.parent),source_sha=plan["profile"]["revision"],plan_sha=pin,
                      planned=len(plan["trials"]))
            if not cell:coverage["planned"]+=item["planned"]
            try:
                *data,missing=condition_data(path.parent,wt)
                check(pin==sha(path),"changed B plan while reading")
                check(len(data[-1])+len(missing)==item["planned"],"B trial accounting")
                for dest,table in zip(tables,data):dest.extend(table)
                item.update(status="PASS" if not missing else "incomplete",missing=missing,read=len(data[-1]))
                coverage["read"]+=len(data[-1])
            except (FileNotFoundError,ValueError,KeyError,OSError,RuntimeError) as e:
                item.update(status="unavailable" if isinstance(e,FileNotFoundError) else "error",reason=str(e))
        except Exception as e:
            item=dict(root=str(path.parent),status="error",reason=str(e))
        coverage["conditions"].append(item)
    if not coverage["conditions"]:
        coverage.update(status="unavailable",reason="point --root at original B output including plan, ledger and wire")
    else:
        coverage["status"]="PASS" if all(x["status"]=="PASS" for x in coverage["conditions"]) else "incomplete"
    coverage["excluded"]={k:sum(t[k] for t in tables[-1]) for k in ("warmup","initial","drain","not_installed")}
    out.mkdir(parents=True)
    for name,table in zip(("steps","chunks","trials"),tables):
        with (out/f"prefix_{name}.csv").open("x") as f:csv_rows(f,table)
    publish(out/"prefix_coverage.json",coverage)
    return coverage


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source-wt",type=Path)
    p.add_argument("--spatial-baseline",action="store_true",help="require both Spatial v3 models at p10/p50")
    a=p.parse_args()
    result=report(a.root,a.out,a.source_wt,spatial_baseline=a.spatial_baseline)
    print(json.dumps(result))
    if result["status"]!="PASS":raise SystemExit(2)
