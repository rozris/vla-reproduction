"""Read-only v3 paired analysis. Only an audited ledger entry contributes a trial."""
import csv
import json
import sys
from statistics import mean

import numpy as np
from tail_spec import CAL, CAL50, CALIBRATED, FIXED, check, load_plan, publish, read, sha, trials


def csv_rows(stream, rows):
    if not rows:
        return
    writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    for row in rows:
        writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def arrays_diff(left,right):
    """Compare array type, shape and exact bytes, including the sign of zero."""
    for key in sorted(left.keys() | right.keys()):
        if key not in left or key not in right:
            return dict(array=key,reason="missing",max_abs=None)
        a,b = np.asarray(left[key]),np.asarray(right[key])
        if a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes():
            continue
        error = None
        if a.shape==b.shape and a.dtype.kind in "fiub" and b.dtype.kind in "fiub" and a.size:
            error = float(np.max(np.abs(a.astype(float)-b.astype(float))))
            if not np.isfinite(error):error=None
        return dict(array=key,left_dtype=a.dtype.str,right_dtype=b.dtype.str,
                    left_shape=list(a.shape),right_shape=list(b.shape),max_abs=error)
    return None


def packet(folder,rid):
    from beyond_eval.serving.protocol import unpack, decode_request
    with np.load(folder/f"wire-{rid}.npz",allow_pickle=False) as z:
        obs,_ = decode_request(z["request"].tobytes())
        trace = unpack(z["trace_packet"].tobytes())
        response = unpack(z["response"].tobytes())
    return [("observation",obs),("input",{k:v for k,v in trace.items() if k.startswith("input/")}),
            ("raw",{"raw":trace["raw"]}),("canonical",{"canonical":trace["canonical"]}),
            ("receiver",{"receiver":response["actions"]})]


def trajectory(folder):
    for i in (-1,0):
        for stage,arrays in packet(folder,i):
            yield i,0,stage,arrays
    with (folder/"events.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            if e["event"]=="submit":
                for stage,arrays in packet(folder,e["rid"]):
                    yield e["rid"],e["capture_n"],stage,arrays
            elif e["event"]=="action":
                yield e["rid"],e["n"]+1,"command",{"action":e["action"],"index":e["index"]}
                yield e["rid"],e["n"]+1,"state",e["state"]
                yield e["rid"],e["n"]+1,"success",{"success":e["success"]}
            elif e["event"]=="terminal":
                yield None,e["n"],"terminal",{"N":e["n"],"success":e["success"]}


def first_difference(fixed,b):
    from itertools import zip_longest
    for x,y in zip_longest(trajectory(fixed),trajectory(b)):
        rid,n,stage,_ = x or y
        if not x or not y or x[:3]!=y[:3]:
            return dict(rid=rid,n=n,stage="sequence",array=stage,max_abs=None)
        diff = arrays_diff(x[3],y[3])
        if diff:return dict(rid=rid,n=n,stage=stage,**diff)
    return None


def paired(b,control):
    common = sorted(b.keys() & control.keys())
    both = [uid for uid in common if b[uid]["success"] and control[uid]["success"]]
    b_only = sum(b[i]["success"] and not control[i]["success"] for i in common)
    ref_only = sum(control[i]["success"] and not b[i]["success"] for i in common)
    n = len(common)
    row = dict(paired=n,both_success=len(both),b_only=b_only,control_only=ref_only,
               both_failed=n-len(both)-b_only-ref_only,
               delta_success_pp=100*(b_only-ref_only)/n if n else None)
    for key in ("P_ns","V_ns","W_ns","N"):
        row["both_success_delta_"+key] = mean(b[i][key]-control[i][key] for i in both) if both else None
    return row


def collect(out,scope,jobs,analysis):
    from run import summarize
    from tail_audit import done,trial_seed
    profiles,groups,folders = {},{},{}
    summaries,episodes,tasks,pairs,comparisons = [],[],[],[],[]
    missing,loads = [],[]
    planned = trials(scope)
    for row,rel in jobs:
        m,mode,b,p = row
        root = out/rel
        if not (root/"plan.json").exists():
            missing.append(str(rel))
            continue
        plan = load_plan(root)
        c,profile = plan["condition"],plan["profile"]
        check(row==(c["model"],c["mode"],c["period_mode"],c["p"]) and scope==plan["scope"] and
              profiles.setdefault(m,profile)==profile,"mixed study")
        if b in CALIBRATED:
            cal = root.parent/"calibration.json"
            check(sha(cal)==plan["calibration_sha"] and str(cal.resolve())==plan["calibration_path"]
                  and read(cal)["source"]==str(root.parent/"sync"),"foreign calibration")
        results = done(root,plan)
        summary = summarize(root,plan,results)
        summary.pop("condition")
        summaries.append(dict(**c,**summary))
        key = (m,p,b)
        group = groups[key] = {uid:r["summary"] for uid,r in results.items()}
        for uid in planned:
            record = group.get(uid)
            folder = None
            if record:
                entry = read(root/"ledger"/(uid.replace("/","-")+".json"))
                folder = folders[key,uid] = root/"attempts"/entry["attempt"]
                check(sha(folder/"audit.json")==entry["audit_sha"]==sha_from_result(results[uid]),
                      "changed audit during comparison")
                if analysis:
                    cfg = read(folder/"configuration.json")
                    for name,sample in (("before_warmup",cfg["load"]),("after_drain",read(folder/"end-load.json"))):
                        loads.append(dict(model=m,period_mode=b,p=p,uid=uid,sample=name,
                                          episode_W_ns=record["W_ns"],**sample))
            task,trial = uid.split("/")
            episodes.append(dict(**c,task=task,trial=trial,initial=profile["initial"][uid],
                                 seed=trial_seed(profile,uid),measurement=plan["measurement_id"],
                                 audit="PASS" if record else "missing",attempt=folder.name if folder else None,
                                 **(record or {})))
        for task in sorted({i.split("/")[0] for i in planned}):
            expected = [i for i in planned if i.split("/")[0]==task]
            valid = [group[i] for i in expected if i in group]
            tasks.append(dict(model=m,p=p,period_mode=b,task=task,planned=len(expected),valid=len(valid),
                              provisional=len(valid)!=len(expected),
                              success_rate=mean(int(v["success"]) for v in valid) if valid else None))
    check(summaries,"no measurement plans")
    if len(profiles)==2:
        left,right = profiles.values()
        check(left["initial"]==right["initial"] and left["revision"]==right["revision"],"unpaired studies")
    if analysis:
        for m,profile in profiles.items():
            for p in (10,25,50):
                key = (m,p,CAL50)
                b = groups.get(key,{})
                for baseline in (CAL,FIXED):
                    ref = groups.get((m,p,baseline),{})
                    stats = paired(b,ref)
                    comparisons.append(dict(model=m,p=p,control=baseline,planned=len(planned),
                                            provisional=stats["paired"]!=len(planned),**stats))
                for uid in planned:
                    other = (m,p,FIXED)
                    available = uid in b and uid in groups.get(other,{})
                    diff = first_difference(folders[other,uid],folders[key,uid]) if available else None
                    pairs.append(dict(model=m,p=p,uid=uid,seed=trial_seed(profile,uid),
                                      initial=profile["initial"][uid],paired=available,
                                      equal=(diff is None) if available else None,first_difference=diff))
        analysis.mkdir(parents=True)
        for name,data in (("summary",summaries),("trials",episodes),("tasks",tasks),("comparisons",comparisons),("load",loads)):
            with (analysis/(name+".csv")).open("x") as f:csv_rows(f,data)
        publish(analysis/"fixed_vs_b.json",dict(scope=scope,missing_conditions=missing,pairs=pairs,
                complete=not missing and not any(s["provisional"] for s in summaries),
                mismatches=sum(x["equal"] is False for x in pairs)))
    csv_rows(sys.stdout,summaries)


def sha_from_result(result):
    import hashlib
    from tail_spec import encode
    return hashlib.sha256(encode(result)+b"\n").hexdigest()
