"""Trial rows, per-Task success means and matched ON/OFF comparisons."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from tail_spec import ENERGY_PLAN, check, publish

METRICS = ("P_ns","V_ns","W_ns","generation_efficiency","mean_rtt_ns","evaluation_energy_j","inclusive_energy_j",
           "mean_power_w","virtual_normalized_w","generated_per_j","applied_per_j",
           "received_per_j","generated_inclusive_per_j","applied_inclusive_per_j",
           "generated_per_wall_s","applied_per_wall_s","generated_per_virtual_s","applied_per_virtual_s",
           "received_evaluation_per_wall_s","generated_inclusive_per_wall_s")
BOUNDARY_FIELDS = ("evaluation_wall_ns","inclusive_wall_ns",
                   "received_evaluation_per_wall_s","generated_inclusive_per_wall_s")


def wall_interval(trial, label):
    begin, end = (trial.get(f"{label}_{side}_ns") for side in ("start","end"))
    return (begin,end) if type(begin) is type(end) is int and begin < end else None


def boundary_metrics(row, trial):
    """Report-only: do not change receipts or use V in place of a missing wall span."""
    result = dict.fromkeys(BOUNDARY_FIELDS)
    evaluation = wall_interval(trial,"evaluation")
    if evaluation is None:
        return result
    begin,end = evaluation
    w = end-begin
    if row.get("W_ns", w) != w:
        return result
    result["evaluation_wall_ns"] = w
    received = trial.get("received_by_terminal")
    generated = row.get("generated")   # PASS replay checked a response for every issued request.
    if type(received) is int and received >= 0:
        result["received_evaluation_per_wall_s"] = received*1e9/w
    inclusive = wall_interval(trial,"inclusive")
    if inclusive is None or inclusive[0] != begin or inclusive[1] < end:
        return result
    if row.get("drain_ns", inclusive[1]-end) != inclusive[1]-end:
        return result
    if (trial.get("drain_start_ns", end),trial.get("drain_end_ns", inclusive[1])) != (end,inclusive[1]):
        return result
    wi = inclusive[1]-begin
    result["inclusive_wall_ns"] = wi
    if type(generated) is int and generated >= 0:
        result["generated_inclusive_per_wall_s"] = generated*1e9/wi
    return result


def enrich(data,coverage,profiles,results):
    launches = {}
    groups = {}
    for r in data["trials"]:
        key,p = r["group"],r["p"]
        uid = r["task"]+"/"+r["trial"]
        r.update(mode_energy=profiles[key]["energy"]["mode"])
        if r["audit"]!="PASS":
            continue
        info = results[key,p][uid]["energy"]
        trial = info["trial"]
        # 'mode' in trials.csv is the control mode, not the monitor switch.
        matched = boundary_metrics(r,trial)
        r.update({k:v for k,v in trial.items() if k!="mode"})
        r.update(matched)
        session = key,p,trial["load_session"]
        check(launches.setdefault(session,info["load"])==info["load"],"startup evidence changed")
        groups.setdefault((key,p,r["task"]),[]).append(r)
    data["model_loads"] = [dict(group=k,p=p,session=s,**load) for (k,p,s),load in launches.items()]
    tasks = {}
    for task in data["tasks"]:
        key,p = task["group"],task["p"]
        items = groups.get((key,p,task["task"]),[])
        wins = [r for r in items if r["success"]]
        task["energy_valid"] = sum(r["evaluation_energy_j"] is not None for r in items)
        for k in METRICS:
            vals = [r[k] for r in wins if r.get(k) is not None]
            task["success_"+k] = mean(vals) if vals else None
            task["success_n_"+k] = len(vals)
        tasks.setdefault((key,p),[]).append(task)
    for summary in data["summary"]:
        key,p = summary["group"],summary["p"]
        group = tasks[key,p]
        summary.update(energy_mode=profiles[key]["energy"]["mode"],tasks_planned=len(group),
                       energy_valid=sum(t["energy_valid"] for t in group))
        for k in METRICS:
            vals = [t["success_"+k] for t in group if t["success_"+k] is not None]
            summary["equal_task_success_"+k] = mean(vals) if vals else None
            summary["success_tasks_"+k] = len(vals)
    mode = next(iter(profiles.values()))["energy"]["mode"]
    valid = sum(r.get("evaluation_energy_j") is not None for r in data["trials"])
    inclusive = sum(r.get("inclusive_energy_j") is not None for r in data["trials"])
    coverage.update(loads=len(launches),
                    loads_valid=sum(x.get("load_energy_j") is not None for x in launches.values()),
                    warmup_valid=sum(r.get("warmup_energy_j") is not None for r in data["trials"]),
                    drain_valid=sum(r.get("drain_energy_j") is not None for r in data["trials"]),
                    evaluation_counter_valid=sum(r.get("evaluation_counter_j") is not None for r in data["trials"]),
                    energy_mode=mode,evaluation_valid=valid,inclusive_valid=inclusive,
                    energy_complete=(coverage["complete"] and valid==inclusive==coverage["planned"])
                    if mode=="on" else None)


def compare(off,on,scope,dest):
    from go_sweep import check_header
    from go_report import report
    check(not any(dest.resolve().is_relative_to(p) for p in (off,on)),"write comparison outside runs")
    a,b = [check_header(p,scope,ENERGY_PLAN) for p in (off,on)]
    for k in a:
        for p,mode in ((a[k],"off"),(b[k],"on")):
            check(p["energy"]["mode"]==mode,"expected OFF then ON")
        check({**a[k],"energy":{**a[k]["energy"],"mode":"on"}}==b[k],"unmatched ON/OFF profiles")
    pairs = {}
    for out in (off,on):
        data,cov = report(out,scope,None,ENERGY_PLAN)
        check(cov["complete"],"both measurements must pass the complete trial audit")
        for r in data["trials"]:
            ident = r["group"],r["p"],r["task"],r["trial"]
            pairs.setdefault(ident,[]).append(r)
    rows = []
    for (key,p,t,i),(x,y) in pairs.items():
        check((x["initial"],x["seed"])==(y["initial"],y["seed"]),"unpaired coordinate")
        row = dict(group=key,p=p,task=t,trial=i,seed=x["seed"],initial=x["initial"],
                   same_actions=x["actions_sha"]==y["actions_sha"],
                   same_trajectory=x["trajectory_sha"]==y["trajectory_sha"],
                   same_success=x["success"]==y["success"],off_plan=x["plan_id"],on_plan=y["plan_id"],
                   on_energy_j=y["evaluation_energy_j"])
        for metric in ("mean_rtt_ns","max_rtt_ns","W_ns","P_ns","V_ns","control_period_ns","N"):
            row["off_"+metric],row["on_"+metric] = x[metric],y[metric]
            row["delta_"+metric] = y[metric]-x[metric]
        rows.append(row)
    dest.mkdir(parents=True)
    with (dest/"pairs.csv").open("x") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    publish(dest/"comparison.json",dict(pairs=len(rows),
            trajectory_changes=sum(not r["same_trajectory"] for r in rows),
            action_changes=sum(not r["same_actions"] for r in rows),
            success_changes=sum(not r["same_success"] for r in rows)))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--off",required=True,type=Path)
    parser.add_argument("--on",required=True,type=Path)
    parser.add_argument("--scope",required=True,choices=("smoke",*ENERGY_PLAN.counts))
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    compare(args.off.resolve(),args.on.resolve(),args.scope,args.out)
