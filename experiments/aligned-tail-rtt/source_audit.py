"""Read a condition with the matching clean worktree's own interpreter path and audit."""
import json
import os
from pathlib import Path
import subprocess
import sys

from tail_spec import ROOT, check, read, sha

SPATIAL="9633fd54f9ee30f00988a5754de8c76511d89505"
GO="f5930b1dfdba73c54dd77fd98834ee18cc855420"
FOUR="d5fcd9e45fe21e1534b98284357aff6f09ae6457"
ENERGY="c3db43ed8d9e6eac388ed731fe0968afbfcb7531"


def git(folder,*args):
    return subprocess.check_output(["git","-C",folder,*args],text=True,
                                   env=dict(os.environ,GIT_OPTIONAL_LOCKS="0")).strip()


def checkout(rev,explicit=None):
    check(rev in (SPATIAL,GO,FOUR,ENERGY,git(ROOT,"rev-parse","HEAD")),"unknown source revision")
    candidates=[explicit] if explicit else [Path(line[9:]) for line in git(ROOT,"worktree","list","--porcelain").splitlines()
                                           if line.startswith("worktree ")]
    for wt in candidates:
        if wt.is_dir() and git(wt,"rev-parse","HEAD")==rev and not git(wt,"status","--porcelain"):
            return wt.resolve()/"experiments/aligned-tail-rtt"
    raise ValueError("need clean worktree at "+rev+" (--source-wt)")


# Only the selected version's modules are imported in the subprocess.
AUDIT="""
import json,sys
from pathlib import Path
from tail_spec import load_plan,read,check,sha
from tail_audit import done
root=Path(sys.argv[1])
plan=load_plan(root)
check(plan["profile"]["revision"]==sys.argv[2],"source SHA")
rows=done(root,plan)
result={}
for uid,r in rows.items():
    item=read(root/"ledger"/(uid.replace("/","-")+".json"))
    folder=root/"attempts"/item["attempt"]
    cfg=read(folder/"configuration.json")
    result[uid]=dict(summary=r["summary"],folder=str(folder),seed=cfg["seed"],initial=cfg["initial"],
                     audit_sha=item["audit_sha"])
print(json.dumps(result,allow_nan=False))
"""


def audited(root,wt=None):
    path=root/"plan.json"
    pin=sha(path)
    plan=read(path)
    rev=plan["profile"]["revision"]
    here=checkout(rev,wt)
    proc=subprocess.run(["bash",here/"h100.sh","-c",AUDIT,str(root),rev],
                        stdin=subprocess.DEVNULL,text=True,capture_output=True)
    if proc.returncode:
        error=FileNotFoundError if "FileNotFoundError" in proc.stderr else ValueError
        raise error(proc.stderr[-1500:] or "original audit failed")
    data=proc.stdout
    check(pin==sha(path),"changed source plan")
    return plan,json.loads(data.splitlines()[-1])


def check_files(folder,row):
    check(sha(folder/"audit.json")==row["audit_sha"],"source changed")
    for name,pin in read(folder/"audit.json")["files"].items():
        check(sha(folder/name)==pin,"evidence changed "+name)
