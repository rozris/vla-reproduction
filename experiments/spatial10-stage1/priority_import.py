"""Import independently re-audited new partial cells into a separately approved full Study."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import paths
from batch import artifacts,check,code,digest,preflight,resume_rows
from inventory import read,sha
from priority_evidence import audit_new
from priority_plan import conditions


def source(root):
    p=read(root/"plan.json");r=read(root/"review.json");pin=sha(root/"plan.json");a=read(root/"approval.json")
    check(p["schema"]=="priority-plan-v1" and p["scope"]==["openvla_oft","pi05"] and p["code"]==r["code"] and
          a["schema"]=="priority-approval-v1" and a["subject"].strip() and a["plan_sha256"]==pin and
          p["review_sha256"]==sha(root/"review.json") and p["cells"]==conditions(r["states"],r["pins"]),"partial provenance")
    old=p["code"]["commit"];current=code()["commit"]
    # A later commit may change documentation or other subjects. Fail closed on evaluator changes.
    if old!=current:
        relevant=["openvla-oft","LIBERO","tools/h100","experiments/simplified-time-control",
                  "experiments/extended-horizon-fifo","experiments/future-state-lookahead",
                  "experiments/short-p50-alignment","experiments/spatial10-multimodel-batch",
                  "experiments/spatial10-stage1"]
        check(subprocess.run(["git","-C",paths.ROOT,"diff","--quiet",old,current,"--",*relevant,
                             ":(exclude,glob)**/*.md"]).returncode==0,"changed evaluation code: compatibility review required")
    artifacts(r["artifacts"])
    return p,r,pin,{x["cell_id"]:x for x in p["cells"]}


def imported(entry,fullrow,full,src,root):
    p,r,pin,byid=src
    cid=entry["cell_id"];row=byid[cid];model=row["conditions"]["model"]
    check(row["conditions"]==fullrow["conditions"] and row["requires"]==fullrow["requires"] and
          pin==entry["partial_plan_sha256"],"canonical partial/full identity")
    for key,role in (("checkpoint","immutable_checkpoint"),("environment_lock","environment_lock"),
                     ("sampling","sampling"),("normalization","normalization")):
        check(full["models"][model][role].get(r["models"][model][key])==r["pins"][model][key],"full model contract")
    path=root/"ledger"/(cid+".json");old=read(path)
    check(old["cell_id"]==cid and old["plan_sha256"]==pin and old["audit"]=="PASS" and
          old["episode"]==entry["episode"] and sha(path)==entry["partial_entry_sha256"] and
          sha(old["receipt"])==old["sha256"],"source completion binding")
    controls={}
    for d in row["requires"]:
        controls[d]=r["adopted"].get(d) or read(root/"ledger"/(d+".json"))
    check(old["dependencies"]=={d:controls[d]["sha256"] for d in controls},"partial controls")
    pins,_=audit_new(Path(old["episode"]),row,r,controls)
    check(pins==read(old["receipt"])["pins"],"partial evidence changed")
    return dict(status="PASS",cell_id=cid,artifacts=pins)


def transfer(a):
    full=preflight(a.plan,a.review,a.approval);fpin=sha(a.plan)
    root=a.work.resolve();src=source(root)
    with a.ledger.open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        prior=[json.loads(x) for x in f]
        check(all(x["plan_sha256"]==fpin for x in prior),"full ledger plan mismatch")
        remaining=set(resume_rows(full,prior))
        done={c["cell_id"]:digest(c["adopted"]) for c in full["cells"] if c["adopted"]}
        done.update({e["cell_id"]:digest(e) for e in prior})
        for row in full["cells"]:
            cid=row["cell_id"];path=root/"ledger"/(cid+".json")
            if cid not in remaining or not path.exists():continue
            check(all(d in done for d in row["requires"]),"missing full Study controls")
            entry=dict(plan_sha256=fpin,cell_id=cid,valid=True,dependencies={d:done[d] for d in row["requires"]},
                       episode=read(path)["episode"],partial_root=str(root),partial_plan_sha256=src[2],partial_entry_sha256=sha(path))
            entry["audit"]=imported(entry,row,full,src,root);entry["artifacts"]=entry["audit"]["artifacts"]
            print(json.dumps(entry),file=f,flush=True);os.fsync(f.fileno());done[cid]=digest(entry)

if __name__=="__main__":
    q=argparse.ArgumentParser()
    for k in ("work","plan","review","approval","ledger"):q.add_argument(k,type=Path)
    transfer(q.parse_args())
