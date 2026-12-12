"""CPU-only audit export. All comparisons retain the common trial and initial-state key."""
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tarfile
import tempfile
import numpy as np

import paths
from batch import check,output,code
from inventory import read,sha
from alignment_design import design_rows,PI
from design import digest
from pi_import_oft import REV
from pi_batch import BASE,RUNS,COUNTS,restore,study_scope


def average(xs):
    items=[x for x in xs if x is not None]
    return mean(items) if items else None


def label(c):
    return f'{c["model"]}-{c["policy"]}-H{c["H"]}-p{c["p"]}-d{c["delta_pct"]}'


def stats(rows):
    groups=defaultdict(list)
    for _,c in design_rows():groups[label(c)]
    trials=set()
    for r in rows:
        key=(label(r),r["task"],r["trial"])
        check(key not in trials and key[0] in groups and r["K"]==8,"duplicate or unknown trial")
        trials.add(key)
        groups[key[0]].append(r)
    result=[]
    for name,rs in groups.items():
        tasks=[[r for r in rs if r["task"]==t] for t in range(10)]
        rates=[average([int(r["success"]) for r in task]) for task in tasks]
        times=[average([r["success_physics_s"] for r in task]) for task in tasks]
        result.append(dict(condition=name,n=len(rs),status="final" if len(rs)==100 else "provisional",
            task_rates=rates,success_rate=average(rates),task_weighted_success_s=average(times),
            **{k:average([r.get(k) for r in rs]) for k in ("success_physics_s","physics_s","requests","mean_rtt_ms",
               "requests_per_physics_s","mean_alignment_error_ms","mean_observation_age_ms","mean_source_age_ms",
               "main_step_s","main_capture_s","receiver_npz_with_hash_s","eef_mm","shadow_s","render_s","step_s","server_api_s","trace_io_s","audit_s","worker_elapsed_s")}))
    return result


def chunks(r):
    ep=Path(r["episode"])
    if r["model"]==PI:
        files=[ep/f"{i+3:05}.npz" for i in range(r["requests"])]
    elif r["stage"]==3:
        files=[ep/f"chunk-{i+1}.npz" for i in range(r["requests"])]
    else:
        with (ep/"trace/inference_requests.csv").open() as f:
            files=[ep/"trace"/row["chunk"] for row in csv.DictReader(f)]
    result=[]
    for file in files:
        with np.load(file,allow_pickle=False) as z:result.append(z["canonical"])
    check(len(result)==r["requests"],"generated chunk count")
    return np.stack(result)


def extras(r):
    ep=Path(r["episode"])
    if r["model"]==PI:
        r.update(read(ep/"host-timing.json"))
        log=[read(p) for p in sorted((ep/"model").glob("*.json"))]
        for k in ("server_api_s","trace_io_s","preprocess_s","postprocess_s"):
            r[k]=sum(e[k] for e in log)
    if r["stage"]>=3:
        from pi_alignment import events
        from error_metrics import metrics
        folder=ep/"future" if r["model"]==PI else ep
        log=events(folder)
        shadow=[e for e in log if e["kind"]=="shadow_step"]
        r["step_s"]=sum(e["step_s"] for e in log if e["kind"]=="action_end")
        r["shadow_s"]=sum(e["step_s"] for e in shadow)
        r["render_s"]=sum(e["render_s"] for e in shadow)
        def arrays(k,n):
            with np.load(folder/f"{k}-{n}.npz",allow_pickle=False) as z:return dict(z)
        boundaries=[]
        for e in shadow:
            n=e["at"]
            if n%8 or n>r["actions"]:continue
            m=metrics(*(arrays(k,n) for k in ("pred","true","pred-state","true-state")))
            boundaries.append(dict(n=n,**m))
        r["prediction"]=boundaries
        r["eef_mm"]=average([b["eef_l2_mm"] for b in boundaries])


def pairs(rows):
    trials=defaultdict(list)
    for r in rows:trials[r["task"],r["trial"],r["initial"]].append(r)
    result=[]
    for group in trials.values():
        data={r["cell_id"]:chunks(r) for r in group}
        for a in group:
            for b in group:
                if a is b:continue
                if a["model"]!=b["model"]:
                    if a["model"]==PI or (a["policy"],a["p"],a["delta_pct"],a["H"]==12)!=(b["policy"],b["p"],b["delta_pct"],b["H"]==12):continue
                elif not ((a["policy"]=="fifo" and a["p"] in (0,b["p"]) and
                          (a["H"]==b["H"] or a["H"]!=12 and b["H"]==12)) or
                          (a["policy"]=="oracle" and b["policy"]=="gain_mismatch" and a["p"]==b["p"])):continue
                x,y=data[a["cell_id"]],data[b["cell_id"]]
                n=min(len(x),len(y));h=min(x.shape[1],y.shape[1])
                diff=x[:n,:h]-y[:n,:h]
                result.append(dict(task=a["task"],trial=a["trial"],initial=a["initial"],reference=label(a),
                  target=label(b),success_diff_pp=100*(int(b["success"])-int(a["success"])),
                  transition=f'{int(a["success"])}->{int(b["success"])}',requests=n,rows=h,
                  **{k:float(np.sqrt(np.mean(v**2))) for k,v in dict(rmse=diff,xyz=diff[:,:,:3],
                      rotation=diff[:,:,3:6],gripper=diff[:,:,6]).items()}))
    return result


def plots(out,summary,paired):
    # SVG is generated without a plotting dependency on the simulator host.
    specs=[("overlap-success","success_rate","fifo"),("overlap-time","success_physics_s","fifo"),
           ("staleness","mean_observation_age_ms","fifo"),("align","success_rate",""),
           ("horizon","success_rate","fifo"),("oracle","success_rate",""),
           ("gain","success_rate","gain_mismatch"),("prediction","eef_mm","gain_mismatch"),
           ("task","task_rates",""),("models","success_diff_pp",""),("wall","seconds","")]
    for name,key,match in specs:
        points=[]
        for r in summary:
            if not r["n"] or match not in r["condition"]:continue
            tag=r["condition"]+" "+r["status"]+" n="+str(r["n"])
            if name=="task":
                points.extend((tag+" task"+str(i),v) for i,v in enumerate(r[key]))
            elif name=="wall":
                points.extend((tag+" "+k,r[k]) for k in ("main_step_s","main_capture_s","receiver_npz_with_hash_s","step_s","render_s","shadow_s","server_api_s","trace_io_s","audit_s"))
            elif name=="prediction":points.append((tag+f' SR={r["success_rate"]:.3f}',r[key]))
            elif name!="models":points.append((tag,r[key]))
        if name=="models":
            d=defaultdict(list)
            for x in paired:
                d[x["reference"]+" to "+x["target"]].append(x["success_diff_pp"])
            points=[(k+" n="+str(len(v))+(" provisional" if len(v)<100 else ""),mean(v)) for k,v in d.items()]
        points=[(k,v) for k,v in points if v is not None]
        scale=max([abs(v) for _,v in points]+[1e-12])
        with (out/(name+".svg")).open("x") as f:
            print(f'<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="{60+20*len(points)}"><rect width="100%" height="100%" fill="white"/><text x="10" y="20">{key}</text>',file=f)
            for i,(k,v) in enumerate(points):
                w=260*v/scale;y=50+i*20
                print(f'<text x="10" y="{y}" font-size="13">{k}</text><rect x="{910+min(w,0)}" y="{y-12}" width="{abs(w)}" height="13" fill="#176e87"/><text x="1180" y="{y}" font-size="12">{v:.5g}</text>',file=f)
            print("</svg>",file=f)


def report(base):
    out=Path(tempfile.mkdtemp(dir=base,prefix="export-"))
    tree=BASE/("time-alignment-"+REV)
    subprocess.run(["git","-C",paths.ROOT,"diff","--exit-code","--quiet",REV,"HEAD","--",
        "experiments/spatial10-multimodel-batch","experiments/simplified-time-control","experiments/extended-horizon-fifo",
        "experiments/future-state-lookahead/engine.py","experiments/future-state-lookahead/shadow.py",
        "experiments/spatial10-stage1/alignment_design.py","openvla-oft","LIBERO"],check=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1",GIT_OPTIONAL_LOCKS="0",
             PYTHONPATH=os.pathsep.join(map(str,[tree/"openvla-oft",tree/"LIBERO"])))
    subprocess.run([sys.executable,paths.HERE/"pi_import_oft.py",tree,RUNS,out/"oft.json"],check=True,env=env)
    imported=read(out/"oft.json")
    entries=imported["rows"]
    print("OFT journal",imported["timing"])
    for part in COUNTS:
        root=base/part
        if not (root/"study.json").exists():continue
        check(read(root/"study.json")==study_scope(root),"study approval")
        done=restore(root,deep=True)
        p=read(root/"plan.json")
        log=root/"progress.jsonl"
        times={e["cell"]:e["audit_s"] for s in log.read_text().splitlines(keepends=True) if s.endswith("\n")
               for e in [json.loads(s)] if e["event"]=="complete" and e["phase"]=="study"}
        pin=sha(root/"plan.json")
        revision=code()["commit"]
        for row in p["cells"]:
            cid=row["cell_id"]
            if cid not in done:continue
            check(cid not in entries,"duplicate source")
            entry=done[cid]
            entries[cid]=dict(conditions=row["conditions"],metrics=entry["metrics"],audit_s=times.get(cid),
                source="new",stage=4 if part=="future" else 2,episode=entry["episode"],receipt=entry["receipt"],
                receipt_sha=entry["sha256"],plan_sha=pin,approval_sha=sha(root/"study.json"),
                code_sha=p["code"]["commit"],auditor_sha=revision)
    rows=[]
    valid={digest(c):s for s,c in design_rows()}
    states={}
    for cid,item in entries.items():
        c=item.pop("conditions")
        coord={k:c[k] for k in ("model","policy","H","K","p","L","delta_pct","task","trial")}
        check(cid==digest(c) and valid[digest(coord)]==item["stage"] and
              states.setdefault((c["task"],c["trial"]),c["initial"])==c["initial"],"unpaired design")
        m=item.pop("metrics")
        r=dict(**coord,**item,**m,cell_id=cid,initial=c["initial"],requests_per_physics_s=m["requests"]/m["physics_s"],
               sampling=c["sampling"],normalization=c["normalization"],effective_pct=c["L"]*12.5)
        extras(r)
        rows.append(r)
    summary=stats(rows)
    paired=pairs(rows)
    for name,data in (("episodes",rows),("conditions",summary),("paired",paired)):
        output(out/(name+".json"),data)
        with (out/(name+".csv")).open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=sorted({k for r in data for k in r}))
            w.writeheader()
            for r in data:w.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items()})
    plots(out,summary,paired)
    archive=out.with_suffix(".tar.gz")
    with tarfile.open(archive,"x:gz") as t:t.add(out,arcname="analysis")
    print(archive,sha(archive))
