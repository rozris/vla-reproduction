"""Re-audit an explicitly selected suite design. Never read model weights, resume a runner, or mutate the sweep."""
import json
from statistics import mean
from comparison import csv_rows
from go_sweep import calibration, check_header, condition_plan, row
from tail_spec import GO_PLAN, ENERGY_PLAN, FOUR_SCHEMAS, check, publish, read, sha
from tail_audit import done,trial_seed


def avg(values):
    values = list(values)
    return mean(values) if values else None


def pair_stats(groups):
    shared_all = set.intersection(*(set(g) for g in groups.values()))
    name = "quartets" if 25 in groups else "triples"
    ids = sorted(groups[10].keys() & groups[50].keys())
    pairs = [(groups[10][i],groups[50][i]) for i in ids]
    both = [(a,b) for a,b in pairs if a["success"] and b["success"]]
    lo = sum(a["success"] and not b["success"] for a,b in pairs)
    hi = sum(b["success"] and not a["success"] for a,b in pairs)
    result = dict(paired=len(ids),**{name:len(shared_all)},both_success=len(both),p10_only=lo,p50_only=hi,
                  both_failed=len(ids)-len(both)-lo-hi,drop_pp=100*(lo-hi)/len(ids) if ids else None)
    for k in ("N","V_ns","W_ns"):
        result["both_success_p50_minus_p10_"+k] = avg(b[k]-a[k] for a,b in both)
    if 25 in groups:
        for a,b in ((10,25),(25,50)):
            shared = groups[a].keys() & groups[b].keys()
            result[f"pairs_p{a}_p{b}"] = len(shared)
            result[f"p{a}_minus_p{b}_pp"] = (100*sum(int(groups[a][i]["success"])-int(groups[b][i]["success"])
                                                  for i in shared)/len(shared) if shared else None)
    for p in groups:
        if not p:continue
        shared = groups[0].keys() & groups[p].keys()
        result[f"sync_pairs_p{p}"] = len(shared)
        result[f"sync_minus_p{p}_pp"] = (100*sum(int(groups[0][i]["success"])-int(groups[p][i]["success"])
                                                  for i in shared)/len(shared) if shared else None)
    return result


def tables(scope,profiles,results,cals,history,layout=GO_PLAN):
    ids = layout.trials(scope)
    name = "quartets" if layout.schema in FOUR_SCHEMAS else "triples"
    check(set(profiles)==set(layout.groups) and set(cals)<=set(layout.groups) and
          all(key in layout.groups and p in layout.folders for key,p in results),"foreign results")
    data = {k:[] for k in ("summary","tasks","trials","paired","comparisons","calibrations","load")}
    counts = dict.fromkeys(layout.folders,0)
    for key,(suite,model) in layout.groups.items():
        pr = profiles[key]
        base = dict(group=key,suite=suite,model=model)
        cal,pin = cals.get(key,(None,None))
        data["calibrations"].append(dict(**base,scope=scope,sha256=pin,status="PASS" if pin else "missing",
                    source=cal["source"] if cal else None,source_sha=cal["source_sha"] if cal else None,
                    sum_max_ns=cal["R_ns"][0] if cal else None,count=len(cal["episodes"]) if cal else 0,
                    R_ns=cal["R_ns"] if cal else None,
                    **{f"p{p}_C_ns":row(key,p,cal,preview=True,layout=layout)["control_period_ns"] for p in layout.levels}))
        groups = {p:results.get((key,p),{}) for p in layout.folders}
        for p,group in groups.items():
            check(set(group)<=set(ids),"unknown UID")
            c = row(key,p,cal if p else None,preview=True,layout=layout)
            if p and group:check(pin,"uncalibrated B")
            counts[p] += len(group)
            efficiency = []
            for t in sorted({i.split("/")[0] for i in ids}):
                planned = [i for i in ids if i.split("/")[0]==t]
                valid = [group[i]["summary"] for i in planned if i in group]
                success = sum(x["success"] for x in valid)
                ratio = avg(x["generated"]*c["control_period_ns"]/x["V_ns"] for x in valid)
                if ratio is not None:efficiency.append(ratio)
                data["tasks"].append(dict(**base,p=p,task=t,successes=success,valid=len(valid),planned=len(planned),
                        success_rate=success/len(valid) if valid else None,no_success=success==0 if valid else None,
                        mean_N=avg(x["N"] for x in valid),generation_efficiency=ratio))
            values = [r["summary"] for r in group.values()]
            wins = sum(x["success"] for x in values)
            stats = dict(**c,group=key,scope=scope,valid=len(values),planned=len(ids),successes=wins,
                         provisional=len(values)!=len(ids),success_rate=wins/len(values) if values else None,
                         budget_rate=avg(int(x["budget_hit"]) for x in values),budget_ns=c["budget"]*c["physics_period_ns"],
                         calibration_sha=pin if p else None,equal_task_efficiency=avg(efficiency),
                         **history.get((key,p),{}).get("counts",{}))
            if values:
                for k in values[0]:
                    if k not in ("success","budget_hit"):
                        stats["mean_"+k] = avg(x[k] for x in values)
                        stats["success_"+k] = avg(x[k] for x in values if x["success"])
                stats["peak_rtt_ns"] = max(x["max_rtt_ns"] for x in values)
            data["summary"].append(stats)
            for uid in ids:
                task,trial = uid.split("/")
                item = group.get(uid)
                h = history.get((key,p),{})
                info = dict(**c,group=key,scope=scope,task=task,trial=trial,seed=trial_seed(pr,uid),
                            initial=pr["initial"][uid],language_sha=pr["tasks"][task]["language_sha"],
                            revision=pr["revision"],checkpoint_revision=pr["asset"]["revision"],
                            plan_id=h.get("measurement"),calibration_sha=pin if p else None,
                            attempt=item["attempt"] if item else None,audit="PASS" if item else "missing",
                            missing_reason=None if item else h.get("reasons",{}).get(uid,"not registered" if h else "not started"))
                if item:
                    check((item["seed"],item["initial"])==(info["seed"],info["initial"]),"unpaired trial")
                    info.update(item["summary"])
                    for sample,load in item["loads"].items():
                        data["load"].append(dict(**base,p=p,uid=uid,sample=sample,W_ns=info["W_ns"],**load))
                data["trials"].append(info)
        for uid in ids:
            pair = dict(**base,uid=uid,initial=pr["initial"][uid],seed=trial_seed(pr,uid),
                        complete=all(uid in g for g in groups.values()))
            for p,g in groups.items():
                for field in ("success","N","P_ns","V_ns","W_ns","generated","issued","mean_age_p_ns","mean_age_v_ns"):
                    pair[f"p{p}_{field}"] = g[uid]["summary"][field] if uid in g else None
            data["paired"].append(pair)
        pairs = pair_stats({p:{uid:r["summary"] for uid,r in g.items()} for p,g in groups.items()})
        data["comparisons"].append(dict(**base,provisional=pairs[name]!=len(ids),**pairs))
    goal = len(ids)*len(layout.groups)
    planned = goal*len(layout.folders)
    sync = counts[0]==goal and cals.keys()==layout.groups.keys() and all(pin for _,pin in cals.values())
    b = all(counts[p]==goal for p in layout.levels)
    paired = sum(x["complete"] for x in data["paired"])
    coverage = dict(schema=layout.schema+".report",scope=scope,planned=planned,valid=sum(counts.values()),
                    missing=planned-sum(counts.values()),calibrations=len(cals),**{name:paired},
                    sync_complete=sync,b_complete=b,complete=sync and b and paired==goal,
                    **{k:sum(x.get(k,0) for x in data["summary"]) for k in
                       ("invalid_attempts","incomplete_attempts","retries")})
    if layout is ENERGY_PLAN:
        from energy_report import enrich
        enrich(data,coverage,profiles,results)
    return data,coverage


def report(out,scope,analysis,layout=GO_PLAN):
    from run import summarize
    profiles = check_header(out,scope,layout)
    results,cals,history = {},{},{}
    for key,pr in profiles.items():
        group = out/key
        if (group/"calibration.json").exists():
            cals[key] = calibration(group,pr,scope)
        for p,name in layout.folders.items():
            root = group/name
            if not (root/"plan.json").exists():continue
            plan = condition_plan(group,pr,scope,p)
            rows = done(root,plan)
            info = summarize(root,plan,rows)
            reasons = {}
            registered = {read(f)["attempt"] for f in (root/"ledger").glob("*.json")}
            for folder in (root/"attempts").iterdir():
                if (folder/"invalid.json").is_file():
                    err = read(folder/"invalid.json")
                    reasons[err["id"]] = "invalid: "+err["reason"]
                elif (folder/"configuration.json").is_file():
                    if folder.name not in registered:
                        reasons.setdefault(read(folder/"configuration.json")["id"],"unregistered attempt")
                        if (folder/"audit.json").is_file():
                            info["incomplete_attempts"] += 1
            history[key,p] = dict(measurement=plan["measurement_id"],reasons=reasons,
                          counts={k:info[k] for k in ("invalid_attempts","incomplete_attempts","retries")})
            results[key,p] = {}
            for uid,result in rows.items():
                entry = read(root/"ledger"/(uid.replace("/","-")+".json"))
                folder = root/"attempts"/entry["attempt"]
                check(sha(folder/"audit.json")==entry["audit_sha"] and read(folder/"audit.json")==result,"ledger changed")
                cfg = read(folder/"configuration.json")
                results[key,p][uid] = dict(summary=result["summary"],attempt=folder.name,seed=cfg["seed"],
                    initial=cfg["initial"],loads=dict(before=cfg["load"],after=read(folder/"end-load.json")))
                if layout is ENERGY_PLAN:
                    results[key,p][uid]["energy"] = result["energy"]
    data,coverage = tables(scope,profiles,results,cals,history,layout)
    if analysis:
        dest = analysis.resolve()
        check(not dest.is_relative_to(out),"analysis must be outside measurement root")
        dest.mkdir(parents=True)
        for name,rows in data.items():
            with (dest/(name+".csv")).open("x") as stream:csv_rows(stream,rows)
        publish(dest/"coverage.json",coverage)
    print(json.dumps(coverage))
    return data,coverage
