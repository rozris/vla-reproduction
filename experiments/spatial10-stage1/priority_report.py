"""Read atomic completion rows while a Study is running; missing cells stay missing."""
import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime,timezone
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import time
import paths
from inventory import read,sha
from batch import check,output


def summarize(root):
    p=read(root/"plan.json");pin=sha(root/"plan.json");r=read(root/"review.json")
    check(p["review_sha256"]==sha(root/"review.json"),"review mismatch")
    groups=defaultdict(list);progress=defaultdict(Counter);complete=[];raw={}
    for row in p["cells"]:
        if row["priority"]>p.get("priority",4):continue
        cid=row["cell_id"];c=row["conditions"];priority=row["priority"];progress[priority]["planned"]+=1
        key=(c["model"],c["policy"],c["H"],c["K"],c["p"],c["delta_pct"])
        groups[key]
        source="legacy";entry=r["adopted"].get(cid)
        if not entry:
            f=root/"ledger"/(cid+".json")
            if not f.exists():continue
            entry=read(f);source="new"
            check(entry["cell_id"]==cid and entry["plan_sha256"]==pin and entry["audit"]=="PASS","ledger row")
        source=entry.get("measurement_source",source)
        m=entry["metrics"];progress[priority][source]+=1
        progress[priority]["valid_failures"]+=int(not m["success"])
        rec=dict(row["coordinate"],cell_id=cid,initial=c["initial"],effective_overlap_pct=100*c["L"]/c["K"],
                 **m,source=source,audit="PASS",model_contract=c["sampling"]["group"]["immutable_checkpoint_contract_sha256"],
                 normalization_contract=c["normalization"],sampling_contract=c["sampling"]["group"]["sampling_config_sha256"],
                 plan_sha=pin,code_sha=p["code"]["commit"] if source=="new" else entry["auditor_revision"])
        groups[key].append(rec);complete.append(rec)
        raw[cid]=entry
    stats=[]
    for (model,policy,h,k,pct,delta),rs in groups.items():
        per_task=defaultdict(list)
        for result in rs:per_task[result["task"]].append(int(result["success"]))
        successful=defaultdict(list)
        for result in rs:
            if result["success"]:successful[result["task"]].append(result["success_physics_s"])
        walls=[x["episode_wall_s"] for x in rs if x["episode_wall_s"] is not None]
        stats.append(dict(model=model,policy=policy,H=h,K=k,p=pct,delta_pct=delta,complete=len(rs),
                     status="final" if len(rs)==100 else "provisional",success_rate=mean([mean(v) for v in per_task.values()]) if rs else None,
                     success_physics_s=mean(mean(v) for v in successful.values()) if successful else None,
                     remaining_episode_s=mean(walls)*(100-len(rs)) if walls else None))
    history=root/"progress.jsonl"
    events=[]
    if history.exists():
        with history.open() as f:
            for line in f:
                if line.endswith("\n"):events.append(json.loads(line))
    done=[e for e in events if e["event"]=="complete"]

    latest={e["cell"]:e for e in events if "cell" in e}
    active=[e for e in latest.values() if e["event"]=="begin"]
    for priority,v in progress.items():v["remaining"]=v["planned"]-v["legacy"]-v["new"]
    paired=defaultdict(dict)
    for x in complete:
        if x["policy"]=="fifo" and x["H"] in (8,10):
            paired[x["p"],x["task"],x["trial"],x["initial"]][x["model"]]=x["success"]
    pairs=[dict(p=k[0],task=k[1],trial=k[2],initial=k[3],**v) for k,v in paired.items() if len(v)==2]
    now=time.time()
    remaining=sum(x["remaining_episode_s"] or 0 for x in stats)
    eta=None if any(x["remaining_episode_s"] is None for x in stats) else datetime.fromtimestamp(now+remaining,timezone.utc).isoformat()
    legacy=sum(v["legacy"] for v in progress.values())
    return dict(priority=progress,legacy=legacy,new=len(complete)-legacy,
                invalid_attempts=sum(e["event"]=="invalid" for e in events),last_started=active[-1] if active else None,
                elapsed_s=now-read(root/"started.json")["time"] if (root/"started.json").exists() else 0,
                recent_mean_wall_s=mean(e["wall_s"] for e in done[-10:]) if done else None,estimated_finish=eta,
                conditions=stats),complete,pairs


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("work",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--resources",action="store_true")
    a=p.parse_args();status,rows,pairs=summarize(a.work)
    if a.resources:
        status["gpu0"]=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=uuid,utilization.gpu,memory.used","--format=csv,noheader"],text=True).strip()
        status["used_bytes"]=int(subprocess.check_output(["du","-sb",a.work]).split()[0])
    print(json.dumps(status,ensure_ascii=False,indent=2))
    if a.out:
        a.out.mkdir()
        output(a.out/"summary.json",status)
        for name,items in (("episodes",rows),("conditions",status["conditions"]),("paired",pairs)):
            with (a.out/(name+".csv")).open("x",newline="") as f:
                if items:
                    w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
