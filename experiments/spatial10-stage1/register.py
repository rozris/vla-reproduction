"""Verify an already measured Study episode before appending its plan-specific completion."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from batch import preflight,resume_rows,read,sha,check,digest
from verify import verify_episode


def register(plan,review,approval,ledger,episode):
    p=preflight(plan,review,approval)
    ep=episode.resolve()
    c=read(ep/"configuration.json")
    row=next(x for x in p["cells"] if x["cell_id"]==c["cell_id"])
    result=verify_episode(ep,row["conditions"],"study")
    check(read(ep/"audit.json")==result,"independent audit mismatch")
    pin=sha(plan)
    with ledger.open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0)
        prior=[json.loads(line) for line in f]
        check(all(x["plan_sha256"]==pin for x in prior),"ledger plan mismatch")
        done={x["cell_id"]:digest(x["adopted"]) for x in p["cells"] if x["adopted"]}
        done.update({x["cell_id"]:digest(x) for x in prior})
        entry=dict(plan_sha256=pin,episode=str(ep),cell_id=c["cell_id"],valid=True,audit=result,
                   artifacts=result["artifacts"],dependencies={k:done[k] for k in row["requires"]})
        resume_rows(p,[*prior,entry])
        print(json.dumps(entry,allow_nan=False),file=f,flush=True)
        os.fsync(f.fileno())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("plan","review","approval","ledger","episode"):p.add_argument(k,type=Path)
    a=p.parse_args()
    register(a.plan,a.review,a.approval,a.ledger,a.episode)
