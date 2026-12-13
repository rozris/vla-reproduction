"""Standalone CPU auditor. Import the original revision before any project modules."""
from pathlib import Path
import sys

if __name__=="__main__":
    tree,base,dest=map(Path,sys.argv[1:4])
    sys.path.insert(0,str(tree/"experiments/spatial10-stage1"))
    import pi_batch as b
    rev=sys.argv[4]
    b.check(b.paths.ROOT==tree and b.code()["commit"]==rev,"mixed auditor")
    rows={}
    for part in b.COUNTS:
        root=base/part
        if not (root/"study.json").exists():
            b.check(not list((root/"ledger").glob("*.json")),"unapproved ledger")
            continue
        p,_=b.approved(root)
        smoke=b.read(root/"smoke.json")
        b.check(smoke["plan"]==b.sha(root/"plan.json") and smoke["restart"] is True
                and smoke["cases"]==(6 if part=="h12" else 14),"Smoke proof")
        done=b.restore(root,deep=True)
        for r in p["cells"]:
            cid=r["cell_id"]
            if cid not in done:continue
            e=done[cid]
            b.check(cid not in rows and r["conditions"]["K"]==8,"duplicate or wrong K")
            rows[cid]=dict(conditions=r["conditions"],metrics=e["metrics"],episode=e["episode"],
                  receipt=e["receipt"],receipt_sha=e["sha256"],plan_sha=b.sha(root/"plan.json"),
                  approval_sha=b.sha(root/"study.json"),code_sha=rev,auditor_sha=rev,source="pi-study")
    b.output(dest,dict(rows=rows))
