"""Only audited, paired cells contribute to phase-A estimates."""
import argparse
import json
from itertools import combinations
from math import comb,sqrt
from pathlib import Path
import numpy as np
from audit import audit,read_csv
from contract import completed_folder,marker,read
from evaluate import csv_file,json_file

CONDITIONS={"SYNC12":(0,"fifo_full"),"FIFO12":(50,"fifo_full"),"ALIGN12":(50,"align12")}

def wilson(k,n):
    z=1.95996398454
    m=(k+z*z/2)/(n+z*z)
    w=z*sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return [m-w,m+w]

def report(root,out,references=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir()
    plan=read(root/"plan.json")
    cells=[]; requests=[]; actions=[]; problems=[]
    for label,(p,policy) in CONDITIONS.items():
        for task in plan["tasks"]:
            for trial in range(plan["trials"]):
                name=marker(task,trial,p,policy)
                try:
                    folder=completed_folder(root,name)/"trace"
                    cfg=read(folder.parent/"configuration.json")
                    if (cfg["task_id"],cfg["trial"],cfg["policy"])!=(task,trial,policy):
                        raise ValueError("mismatched cell")
                    audit(folder,p,220)
                    ep,=read_csv(folder/"episodes.csv")
                    acts=read_csv(folder/"action_trace.csv")
                    recs=read_csv(folder/"inference_requests.csv")
                except (ValueError,KeyError,OSError,IndexError) as exc:
                    problems.append(dict(cell=name,status="invalid" if (root/(name+".json")).exists()
                                         or list(root.glob(f"attempt-*/{name}")) else "missing",reason=str(exc)))
                    continue
                key=dict(condition=label,task=task,trial=trial,initial_sha=cfg["initial_state_sha"])
                close_steps=[i+1 for i,a in enumerate(acts) if json.loads(a["applied"])[6]>0]
                cells.append(dict(**key,success=int(ep["success"]=="True"),physical_s=float(ep["physics_elapsed_sec"]),
                                  requests=len(recs),generated=12*len(recs),applied=len(acts),
                                  first_close_command=close_steps[0] if close_steps else None))
                for r in recs:
                    n=int(r["capture_count"])
                    with np.load(folder/r["chunk"]) as z:
                        prev=np.array([json.loads(a["applied"]) for a in acts[n:n+4]])
                        err=float(np.mean((z["canonical"][:4]-prev)**2)**.5) if p and n and len(prev)==4 else None
                    requests.append(dict(**key,n=n,rtt_s=float(r["measured_rtt_s"]),prefix_rmse=err))
                actions.extend(dict(**key,n=a["start_n"],index=int(a["generated_index0"]),
                                    age_s=float(a["physical_staleness_s"]),error_s=float(a["alignment_error_s"])) for a in acts)
    stats={}; paired={}
    for k in CONDITIONS:
        g=[a for a in cells if a["condition"]==k]
        if g:
            wins=sum(a["success"] for a in g)
            stats[k]=dict(success=wins,n=len(g),rate=wins/len(g),wilson95=wilson(wins,len(g)),
                          success_seconds=[a["physical_s"] for a in g if a["success"]])
    per_task={}
    for k in CONDITIONS:
        for t in (0,6):
            g=[x["success"] for x in cells if x["condition"]==k and x["task"]==t]
            if g: per_task[f"{k}/task{t}"]=dict(success=sum(g),n=len(g),wilson95=wilson(sum(g),len(g)))
    comparisons=list(combinations(CONDITIONS,2))
    comparison_cells=list(cells)
    if references:
        import subprocess,sys
        archive=out/"references.json"
        subprocess.run([sys.executable,Path(__file__).with_name("references.py"),references,archive],check=True)
        comparison_cells.extend(x for x in read(archive) if x["status"]=="valid")
        comparisons.extend([("SYNC12","SYNC8"),("FIFO12","FIFO8"),("ALIGN12","TAIL8"),("ALIGN12","ORACLE8")])
    for a,b in comparisons:
        groups=[{(x["task"],x["trial"]):x for x in comparison_cells if x["condition"]==k} for k in (a,b)]
        pairs=[(groups[0][k],groups[1][k]) for k in groups[0].keys() & groups[1].keys()]
        if any(m["initial_sha"]!=n["initial_sha"] for m,n in pairs):
            raise ValueError("paired initial state differs")
        x,y=[sum((m["success"],n["success"])==v for m,n in pairs) for v in ((1,0),(0,1))]
        paired[a+"-"+b]=dict(n=len(pairs),a_only=x,b_only=y,exact_p=min(1,2*sum(comb(x+y,i) for i in range(min(x,y)+1))/2**(x+y)),
                              common_success_seconds=[[m["physical_s"],n["physical_s"]] for m,n in pairs if m["success"] and n["success"]])
    json_file(out/"summary.json",dict(groups=stats,per_task=per_task,paired=paired,problems=problems))
    for name,rows in [("cells",cells),("requests",requests),("actions",actions)]: csv_file(out/(name+".csv"),rows)
    for column,rows in [("success",cells),("physical_s",[x for x in cells if x["success"]]),("rtt_s",requests),
                        ("index",actions),("prefix_rmse",requests)]:
        fig,ax=plt.subplots()
        for k in CONDITIONS:
            values=[x[column] for x in rows if x["condition"]==k and x[column] is not None]
            if values:
                if column=="success": ax.bar(k,np.mean(values))
                else: ax.plot(values,label=k,alpha=.65)
        ax.set_ylabel(column)
        if ax.lines: ax.legend()
        fig.tight_layout();fig.savefig(out/(column+".png"));plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--references",type=Path,help="historical h100-runs directory")
    args=p.parse_args();report(args.run,args.out,args.references)
