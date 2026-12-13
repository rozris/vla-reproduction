"""CPU-only report. Report inputs must pass deep replay first."""
from collections import defaultdict,Counter
import csv
from html import escape
import json
from math import sqrt
from pathlib import Path
from statistics import mean
import tempfile

from inventory import read,sha
from batch import output,check
from unified_design import OFT,PI,NATIVE,COUNT
from smoke import disk_bytes,query


def records(base,p):
    plan_sha=sha(base/"plan.json")
    for m,j in p["jobs"].items():
        imported=read(base/(m+".import.json"))["rows"] if j["adoption"] else {}
        for r in j["all"]:
            cid=r["cell_id"]
            file=base/m/"ledger"/(cid+".json")
            if cid in imported:e=imported[cid]
            elif file.exists():e=read(file)
            else:continue
            c=r["conditions"]
            metrics=e["metrics"]
            yield dict(**r["coordinate"],condition=r["part"],initial=c["initial"],cell=cid,
                       sampling=c["sampling"]["group_sha256"],native_H=NATIVE[m],effective_p=r["effective_overlap_pct"],
                       episode=e["episode"],receipt_sha=e["receipt_sha"],source_sha=e.get("code_sha",p["revision"]),
                       auditor=e.get("auditor_sha",p["revision"]),plan=e.get("plan_sha",plan_sha),
                       imported=cid in imported,parallel=e.get("parallel",metrics.get("oft_active_at_start")),
                       wall_s=e.get("elapsed",metrics.get("worker_elapsed_s",metrics["episode_wall_s"])),
                       **metrics)


def group(items,key):
    result=defaultdict(list)
    for item in items:result[key(item)].append(item)
    return result


def avg(items):
    values=[x for x in items if x is not None]
    return mean(values) if values else None


def status(base,p):
    rows=list(records(base,p))
    samples=sorted(base.glob("usage-*.json"))
    print("completed",len(rows),"/",sum(COUNT.values()),"approved", (base/"approval.json").exists(),
          "stop",(base/"STOP").exists(),"last storage sample",read(samples[-1]) if samples else None)
    for m,j in p["jobs"].items():
        data=[r for r in rows if r["model"]==m]
        count=Counter(r["condition"] for r in data)
        todo=Counter(r["part"] for r in j["rows"])
        measured=[r for r in data if not r["imported"]]
        todo.subtract(r["condition"] for r in measured)
        by=group(data,lambda r:r["condition"])
        times={k:avg(r["wall_s"] for r in v) for k,v in by.items()}
        eta=sum(times[k]*n for k,n in todo.items() if n and times.get(k)!=None)
        logs=sorted((base/m).glob("*/progress.jsonl"),key=lambda f:f.stat().st_mtime_ns)
        current=None
        if logs:
            with logs[-1].open("rb") as f:
                f.seek(max(0,logs[-1].stat().st_size-4096))
                lines=[x for x in f.readlines() if x.endswith(b"\n")]
                if lines:current=json.loads(lines[-1])
        i=j["device"]["index"]
        try:usage=query("--query-gpu=utilization.gpu,memory.used",index=i)
        except Exception:usage=None
        print("next model on lane",i,next((other for other in p["models"]
              if p["jobs"][other]["device"]["index"]==i and
              len(list((base/other/"ledger").glob("*.json")))<len(p["jobs"][other]["rows"])),None))
        recent=sorted((base/m/"ledger").glob("*.json"),key=lambda f:f.stat().st_mtime_ns)[-10:]
        samples=[]
        for f in (base/m).glob("*/usage.jsonl"):
            with f.open("rb") as stream:
                stream.seek(max(f.stat().st_size-8192,0))
                for line in stream.readlines()[1:]:
                    if line.endswith(b"\n"):samples.append(json.loads(line)["memory_mib"])
        print(json.dumps(dict(model=m,recent_peak_mib=max(samples,default=None),blocked=j["blocked"],planned=COUNT[m],completed=sum(count.values()),reused=j["reused"],
          new=len(measured),remaining_selected=sum(todo.values()),last_started=current,
          gpu=i,util_percent_memory_MiB=usage,mean_seconds=times,recent_s=avg(read(f)["elapsed"] for f in recent),
          known_eta_s=eta,unknown_time_cells=sum(n for k,n in todo.items() if times.get(k)==None),
          smoke_pass=(base/(m+".pass.json")).exists(),invalid_workers=len(list((base/m).glob("*/invalid.json"))),
          quarantined=[read(f) for f in (base/m).glob("*/quarantine.json")])))


def summary(rows):
    result=[]
    for (m,label),data in group(rows,lambda r:(r["model"],r["condition"])).items():
        tasks=group(data,lambda r:r["task"])
        n=len(data)
        check(len({(r["task"],r["trial"]) for r in data})==n<=100,"duplicate trial")
        rate=mean(int(r["success"]) for r in data)
        z=1.95996398454
        center=(rate+z*z/(2*n))/(1+z*z/n)
        half=z*sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
        result.append(dict(model=m,condition=label,n=n,missing=100-n,provisional=n!=100,pooled=rate,
             task_equal=mean(mean(int(r["success"]) for r in v) for v in tasks.values()),
             wilson95_low=center-half,wilson95_high=center+half,
             **{k:avg(r.get(k) for r in data) for k in ("physics_s","success_physics_s","mean_rtt_ms",
                "wall_s","mean_alignment_error_ms","mean_observation_age_ms","eef_mm","shadow_s","render_s")}))
    return result


def pairs(rows):
    lookup={(r["model"],r["task"],r["trial"],r["H"],r["policy"],r["p"],r["delta_pct"]):r for r in rows}
    result=[]
    for r in rows:
        if r["policy"]=="fifo":continue
        control="oracle" if r["policy"]=="gain_mismatch" else "fifo"
        other=lookup.get((r["model"],r["task"],r["trial"],r["H"],control,r["p"],0))
        if other is None:continue
        check((r["initial"],r["sampling"])==(other["initial"],other["sampling"]),"unpaired trial")
        result.append(dict(model=r["model"],condition=r["condition"],task=r["task"],trial=r["trial"],
               control=other["condition"],delta_pp=100*(int(r["success"])-int(other["success"]))))
    return result


def bars(folder,name,points):
    points=[(k,v) for k,v in points if v is not None]
    width=max([abs(x) for _,x in points]+[1e-10])
    with (folder/(name+".svg")).open("x") as f:
        print(f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{85+22*len(points)}">',file=f)
        print(f'<text x="10" y="24">{name}   * provisional</text>',file=f)
        if not points:print('<text x="10" y="50">No audited observations</text>',file=f)
        for i,(k,v) in enumerate(sorted(points)):
            y=50+i*22
            x=300*v/width
            print(f'<text x="10" y="{y}">{escape(k)}</text><rect x="{750+min(0,x)}" y="{y-13}" width="{abs(x)}" height="14" fill="#18777c"/><text x="1060" y="{y}">{v:.5g}</text>',file=f)
        print("</svg>",file=f)


def report(base,p):
    from pi_report import extras
    import pi_alignment
    folder=Path(tempfile.mkdtemp(dir=base,prefix="export-"))
    rows=list(records(base,p))
    for row in rows:
        if row["policy"] in ("oracle","gain_mismatch"):
            temp=dict(row,stage=3,model=OFT if row["model"]==OFT else PI)
            extras(temp)
            row.update({k:temp[k] for k in ("prediction","eef_mm","shadow_s","render_s")})
    totals=summary(rows)
    paired=pairs(rows)
    tasks=[dict(model=m,condition=l,task=t,n=len(v),rate=mean(int(r["success"]) for r in v))
           for (m,l,t),v in group(rows,lambda r:(r["model"],r["condition"],r["task"])).items()]
    for name,data in [("trials",rows),("summary",totals),("paired",paired),("tasks",tasks)]:
        output(folder/(name+".json"),data)
        with (folder/(name+".csv")).open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in data))))
            writer.writeheader()
            for r in data:writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items()})
    for name,key,policies in [
        ("01-overlap-SR","task_equal",("fifo","sync")),("02-overlap-success-physical-s","success_physics_s",("fifo","sync")),
        ("03-alignment-SR","task_equal",("fifo","align")),("04-oracle-SR","task_equal",("fifo","oracle")),
        ("06-gain-SR","task_equal",("gain",)),("07-gain-success-physical-s","success_physics_s",("gain",)),
        ("08-RTT-ms","mean_rtt_ms",("",)),("09-wall-s","wall_s",("",))]:
        bars(folder,name,[(r["model"]+" "+r["condition"]+f' n={r["n"]}'+("*" if r["provisional"] else ""),r[key])
                          for r in totals if r["condition"].startswith(policies)])
    for name,policy in [("05-oracle-change-pp","oracle"),("12-paired-change-pp","")]:
        bars(folder,name,[(m+" "+k+f' n={len(v)}'+("*" if len(v)<100 else ""),mean(x["delta_pp"] for x in v))
            for (m,k),v in group(paired,lambda x:(x["model"],x["condition"])).items() if k.startswith(policy)])
    bars(folder,"10-EEF-error-vs-SR",[(r["model"]+" "+r["condition"]+f' {r["eef_mm"]:.3g}mm'+("*" if r["provisional"] else ""),
        r["task_equal"]) for r in totals if r["eef_mm"] is not None])
    bars(folder,"11-task-SR",[(r["model"]+" "+r["condition"]+" T"+str(r["task"])+("*" if r["n"]<10 else ""),r["rate"]) for r in tasks])
    output(folder/"coverage.json",{m:dict(expected=COUNT[m],completed=sum(x["model"]==m for x in rows)) for m in COUNT})
    for f in [base/"plan.json",base/"approval.json",*base.glob("*.pass.json")]:output(folder/f.name,read(f))
    return folder
