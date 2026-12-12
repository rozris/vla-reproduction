"""Run as a CPU subprocess. Resolve all evaluator imports in the original clean worktree."""
from pathlib import Path
import subprocess
import sys
import json
import time

REV="987c700c8ccfd905bb67a2ce80154221460560c2"


def import_sources(tree,runs,dest):
    git=lambda *args:subprocess.check_output(["git","-C",tree,*args],text=True).strip()
    if git("rev-parse","HEAD")!=REV or git("status","--porcelain"):
        raise ValueError("unverified original checkout")
    sys.path.insert(0,str(tree/"experiments/spatial10-stage1"))
    import paths
    from batch import artifacts,check,output
    from priority_plan import load
    from priority_runner import restore
    from priority_evidence import inspect_oft,audit_new,metrics
    from inventory import read,sha
    from design import digest
    from legacy_audit import audit
    from oft_audit import audit as smoke_audit
    from bridge import records
    from evidence import compare_trials
    check(paths.ROOT==tree,"mixed checkout")
    sources=[runs/"time-alignment-QGjp5pUM/study"]
    future=[p.parent for p in runs.glob("time-alignment-future-*/study/approval.json")]
    check(len(future)<=1,"ambiguous approved Stage 3 studies")
    accepted={}
    timing=[]
    for stage,root in zip([1,3],sources+future):
        plan,r,pin=load(root)
        check(r["alignment_stage"]==stage and r["reviewer"].strip(),"scope")
        artifacts(r["artifacts"])
        smoke=Path(r["oft"])
        smoke_audit(smoke,sha(smoke/"approved-profile.json"))
        profile=read(smoke/"approved-profile.json")
        catalog={x["provisional_id"]:x for x in read(root/"inventory.json")["rows"]}
        for retry in range(3):
            try:
                done=restore(root,plan,r,pin)
                break
            except ValueError as exc:
                if str(exc)!="unknown ledger cell" or retry==2:raise
        if stage==1:check(len(done)==700,"Stage 1 incomplete")
        log=root/"progress.jsonl"
        events=[json.loads(s) for s in log.read_text().splitlines(keepends=True) if s.endswith("\n")] if log.exists() else []
        complete=[e for e in events if e["event"]=="complete" and e["cell"] in done]
        if complete:
            start=min(e["time"] for e in events if e["event"]=="begin")
            elapsed=max(e["time"] for e in complete)-start
            timing.append(dict(stage=stage,first_begin_to_last_complete_s=elapsed,
                completed=len(complete),cells_per_hour=len(complete)*3600/elapsed,
                cell_wall_s=sum(e["wall_s"] for e in complete)))
        for row in plan["cells"]:
            cid=row["cell_id"]
            if cid not in done:continue
            entry=done[cid]
            ep=Path(entry["episode"])
            receipt=read(entry["receipt"])
            if stage==3 and row["conditions"]["policy"] in ("fifo","align12"):
                old=accepted[cid]
                check(old["episode"]==str(ep) and receipt["source_plan"]==old["plan_sha"] and
                      receipt["source_receipt"]==old["receipt_sha"] and old["conditions"]==row["conditions"] and
                      old["metrics"]==entry["metrics"],"control provenance")
                artifacts(receipt["artifacts"])
                old["stage3_control_receipt"]=entry["sha256"]
                continue
            check(cid not in accepted and all(d in accepted for d in row["requires"]),"duplicate/missing control")
            legacy=cid in r["adopted"]
            if legacy:
                item=catalog[digest(row["coordinate"])]
                check(item["episode"]==str(ep),"legacy path")
                key="old_future_tree" if row["source"]=="future" else "old_h12_tree" if row["source"]=="h12" else "old_h8_tree"
                proof=audit(item,Path(profile[key]),Path(profile["sim_python"]),runs)
                check(proof["artifacts"]==receipt["artifacts"] and proof["auditor_revision"]==entry["auditor_revision"],"legacy replay")
                inspect_oft(ep,row,smoke,legacy=True)
                if row["conditions"]["policy"]=="oracle":
                    compare_trials(records(Path(done[row["requires"][0]]["episode"]),False,"oft-h8"),records(ep,True,"oft-h8"))
                m=metrics(ep,row["conditions"])
            else:
                pins,m=audit_new(ep,row,r,done)
                check(pins==receipt["pins"],"changed source evidence")
            check(m==entry["metrics"],"source metrics")
            accepted[cid]=dict(conditions=row["conditions"],metrics=m,source="legacy" if legacy else "new",
                episode=str(ep),receipt_sha=entry["sha256"],receipt=entry["receipt"],plan_sha=pin,
                review_sha=plan["review_sha256"],approval_sha=sha(root/"approval.json"),stage=stage,
                code_sha=entry["auditor_revision"] if legacy else REV,auditor_sha=REV)
    output(dest,dict(rows=accepted,timing=timing))


if __name__=="__main__":
    import_sources(*map(Path,sys.argv[1:]))
