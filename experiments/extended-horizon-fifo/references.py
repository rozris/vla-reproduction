"""Read earlier formats through their own auditors in a separate interpreter."""
import json
import sys
from pathlib import Path

future = Path(__file__).resolve().parents[1]/"future-state-lookahead"
sys.path.insert(0,str(future))
from report_future import hist, current

def load(base):
    ref=base/"simple-study-20261204-021214"
    tail=base/"short-20261205-libero_spatial-study"
    old=base/"oracle-rng-08292f86bac5/new-runs"
    oracle=[]
    for p in old.glob("*/plan.json"):
        plan=json.loads(p.read_text())
        if (plan.get("phase"),plan.get("predictor"),plan.get("p"))==("study","oracle",50):
            oracle.append(p.parent)
    if len(oracle)>1: raise ValueError("ambiguous Oracle study")
    records=[]
    for task in (0,6):
        for trial in range(10):
            for group in ("SYNC8","FIFO8","TAIL8","ORACLE8"):
                try:
                    if group=="ORACLE8":
                        r=current(oracle[0],task,trial,ref) if oracle else None
                    else:
                        r=hist(tail if group=="TAIL8" else ref,task,trial,0 if group=="SYNC8" else 50,group=="TAIL8")
                    value=dict(status="missing") if r is None else dict(status="valid",success=r["success"],
                             physical_s=r["physical_s"],initial_sha=r["initial"])
                except (ValueError,OSError,KeyError) as e:
                    value=dict(status="invalid",reason=str(e))
                records.append(dict(condition=group,task=task,trial=trial,**value))
    return records

if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:json.dump(load(Path(sys.argv[1])),f,indent=2)
