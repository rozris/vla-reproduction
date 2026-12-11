"""Render provisional/final CPU figures from an exported priority_report directory."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def main(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (folder/"episodes.csv").open() as f: data=list(csv.DictReader(f))
    if not data:raise ValueError("no audited episodes to plot")
    series=defaultdict(lambda:defaultdict(list))
    for x in data:
        label=f"{x['model']} H{x['H']} {x['policy']}"
        if x['policy']=="gain_mismatch":label+=f" {x['delta_pct']}%"
        series[label][int(x['p'])].append(x)
    dest=folder/"figures";dest.mkdir()
    for metric,ylabel in (("success","Success rate"),("success_physics_s","Successful physical time (s)"),
                          ("mean_observation_age_ms","Observation age (ms)")):
        fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
        for name,groups in sorted(series.items()):
            xx=[];yy=[]
            for pct,rs in sorted(groups.items()):
                tasks=defaultdict(list)
                for r in rs:
                    if r[metric]:
                        tasks[r["task"]].append(float(r[metric]=="True") if metric=="success" else float(r[metric]))
                if not tasks:continue
                val=mean(mean(v) for v in tasks.values());xx.append(pct);yy.append(val)
                ax.scatter([pct],[val],marker="o" if len(rs)==100 else "x",s=28)
            ax.plot(xx,yy,label=name)
        ax.set(xlabel="Requested overlap (%)",ylabel=ylabel,title="Task-balanced means (× provisional, ● complete)")
        ax.legend(fontsize=7,bbox_to_anchor=(1,1));fig.savefig(dest/(metric+".png"),dpi=150);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("report",type=Path);main(p.parse_args().report)
