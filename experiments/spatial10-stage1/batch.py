"""CPU-only preregistration, inventory and preflight. No GPU processes are launched."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import getpass
import json
from pathlib import Path
import re
import subprocess
import os
import tempfile

import paths
from design import CLOCK,MODELS,PS,design,digest,encode,sampling
from inventory import read,scan,sha

HERE=Path(__file__).resolve().parent
GATES=("official-input","native-action","synchronous","resume","checkpoint","smoke")
EXT=("h12-a1","h12-prefix","oracle-sync","future-rng","gain-mismatch","all-task-init",
     "h8-video","h12-video","future-video","historical-mapping","storage")

def check(ok,msg):
    if not ok: raise ValueError(msg)

def output(path,obj):
    # Publish complete immutable files even when two processes target the same path.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp=Path(f.name)
        try:
            f.write(encode(obj)+b"\n")
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp,path)
        finally:
            tmp.unlink()

def code():
    return dict(commit=subprocess.check_output(["git","-C",HERE,"rev-parse","HEAD"],text=True).strip(),
                scripts={p.name:sha(p) for p in sorted(HERE.glob("*.py"))})

def gates(tail):
    return [f"{m}/{g}" for m in MODELS if m!="openvla_oft" for g in GATES]+list(EXT)+(["tail-video"] if tail else [])

def artifacts(pins):
    check(isinstance(pins,dict) and bool(pins),"empty evidence")
    for filename,pin in pins.items():
        p=Path(filename)
        check(p.is_absolute() and p.is_file() and sha(p)==pin,f"missing or changed evidence: {p}")

def validate_review(review,tail):
    check(review["schema"]=="technical-review-v3" and review["code"]==code(),"review version")
    check(set(review["gates"])==set(gates(tail)),"incomplete gate set")
    for key,g in review["gates"].items():
        check(g["status"]=="PASS",f"gate {key}: {g['status']}")
        artifacts(g["artifacts"])

def smoke(tail):
    rows=[]
    def add(group,**case): rows.append(dict(group=group,video_encoding=False,**case))
    for model in list(MODELS)[:3]:
        for t in (0,6):
            add("official-sync",model=model,task=t,trial=0)
            for p in PS: add("fifo-smoke",model=model,task=t,trial=0,p=p)
        add("fixed-observation",model=model)
        add("resume-comparison",model=model)
    for family in (["h8","h12","future"] + (["tail"] if tail else [])):
        for task in (0,6):
            for capture in ("keep","omit"):
                add("video-equivalence",family=family,task=task,trial=0,extra_capture=capture)
    for h in (8,12): add("a1-corpus-replay",model="openvla_oft",H=h)
    # New-task boundary diagnostic uses task 1 in addition to archived pairs.
    for row in design(tail)["cells"]:
        c=row["coordinate"]
        if c["model"]=="openvla_oft" and c["task"] in (0,1,6) and c["trial"]==0:
            add("oft-extension",**c)
    return dict(schema="spatial10-smoke-design-v3",cases=rows,
                counts=dict(Counter(r["group"] for r in rows)),gates=gates(tail),code=code())

def check_adopted_controls(rows,adopted):
    missing = {r["cell_id"]: sorted(set(r["requires"]) - set(adopted))
               for r in rows if r["adopted"] and set(r["requires"]) - set(adopted)}
    check(not missing, f"adopted cells require missing controls: {missing}")

def finalized(d,review):
    validate_review(review,d["total"]==3500)
    receipts=review["smoke_reviews"]
    check(set(receipts)=={"pi05","gr00t_n16","cosmos_policy","oft"},"all Smoke reviews required")
    for model,rec in receipts.items():
        check(rec["decision"]=="PASS" and rec["reviewer"].strip(),"unreviewed Smoke")
        artifacts(rec["receipt"])
        check(len(rec["receipt"])==1,"ambiguous Smoke receipt")
        disk=read(next(iter(rec["receipt"])))
        check(disk["subject"]==model and disk["code"]==code() and disk["status"]=="awaiting_review",
              "wrong Smoke source")
        artifacts(disk["artifacts"])
    contracts=review["models"]
    states=review["initial_states"]
    adopted=review["adopted"]
    check(set(contracts)==set(MODELS),"model contracts")
    for contract in contracts.values():
        for name in ("immutable_checkpoint","sampling","normalization","environment_lock"):
            artifacts(contract[name])
            if name != "environment_lock":
                check(len(contract[name]) == 1, name+" requires one canonical manifest")
    check(set(states)=={f"{t}/{i}" for t in range(10) for i in range(10)},"100 initial states required")
    estimates=review["estimates"]
    for key in ("required_bytes","available_personal_bytes","estimated_seconds"):
        check(type(estimates.get(key)) is int and estimates[key]>0,"missing estimate "+key)
    check(estimates["available_personal_bytes"]>=estimates["required_bytes"],"insufficient space")
    current_code=code()
    rows=[]; ids={}
    for row in d["cells"]:
        c=row["coordinate"]; m=contracts[c["model"]]
        initial=states[f"{c['task']}/{c['trial']}"]
        check(re.fullmatch("[a-f0-9]{64}",initial),"initial state hash")
        sampling_contract=sampling(c,initial,next(iter(m["immutable_checkpoint"].values())),
                                   next(iter(m["sampling"].values())))
        conditions=dict(**CLOCK,**c,initial=initial,sampling=sampling_contract,
                        normalization=next(iter(m["normalization"].values())))
        cid=digest(conditions)
        dep=[ids[x] for x in row["requires"]]
        ids[row["provisional_id"]]=cid
        evidence=adopted.get(cid)
        if evidence is not None:
            check(row["expected_source"] is not None,"unregistered reuse")
            check(evidence["cell_id"]==cid and evidence["valid"] is True,"adopted identity")
            artifacts(evidence["artifacts"])
            audit_path=Path(evidence["audit_record"])
            bridge_path=Path(evidence["equivalence_record"])
            check({str(audit_path),str(bridge_path)}<=evidence["artifacts"].keys(),"unbound legacy audit/bridge")
            old=read(audit_path); bridge=read(bridge_path)
            check(old["status"]=="old-audit-pass" and old["coordinate"]==c and old["initial"]==initial,
                  "old audit identity")
            artifacts(old["artifacts"])
            check(bridge["status"]=="PASS" and cid in bridge["cell_ids"] and
                  bridge["code"]==current_code,"missing cell equivalence")
            artifacts(bridge["artifacts"])
        rows.append(dict(cell_id=cid,conditions=conditions,requires=dep,adopted=evidence))
    check(set(adopted)<=set(ids.values()),"unexpected adoption")
    check_adopted_controls(rows,set(adopted))
    return dict(schema="spatial10-final-v3",code=code(),cells=rows,total=len(rows),
                reuse=len(adopted),to_run=len(rows)-len(adopted),tail=d["total"]==3500,
                estimates=review["estimates"],models=contracts)

def check_plan(path,technical):
    plan=read(path); review=read(technical)
    check(plan["review_sha256"]==sha(technical),"review changed")
    expected=finalized(design(plan["tail"]),review)
    check(plan==dict(expected,review_sha256=sha(technical)),"plan/DAG differs")
    return plan

def preflight(plan,review,approval):
    a=read(approval)
    check(a["schema"]=="spatial10-user-approval-v3" and a["plan_sha256"]==sha(plan)
          and a["review_sha256"]==sha(review),"explicit matching approval required")
    check(isinstance(a.get("subject"),str) and a["subject"].strip(),"approval subject required")
    check(datetime.fromisoformat(a["utc"]).utcoffset() is not None,"approval timezone required")
    p=check_plan(plan,review)
    check(a["scope"]==p["to_run"],"approved scope differs")
    return p

def resume_rows(plan,ledger):
    """Replay durable, plan-bound completion records, including effective dependency IDs."""
    adopted={c["cell_id"]:digest(c["adopted"]) for c in plan["cells"] if c["adopted"]}
    by_id={c["cell_id"]:c for c in plan["cells"]}
    for c in plan["cells"]:
        if c["adopted"] and not set(c["requires"]).issubset(adopted):
            raise ValueError("adopted cell lacks audited controls")
    sources={}
    for r in ledger:
        cid=r["cell_id"]
        check(cid in by_id and cid not in adopted and r["valid"] is True,"unexpected completion")
        check(all(k in adopted for k in by_id[cid]["requires"]),"missing prerequisite evidence")
        check(r["dependencies"]=={k:adopted[k] for k in by_id[cid]["requires"]},"dependency mismatch")
        if "partial_root" in r:
            from priority_import import source,imported
            root=Path(r["partial_root"])
            if root not in sources:sources[root]=source(root)
            result=imported(r,by_id[cid],plan,sources[root],root)
            check(r["audit"]==result and r["artifacts"]==result["artifacts"],"partial import audit")
            adopted[cid]=digest(r)
            continue
        from verify import verify_episode
        ep = Path(r["episode"])
        result = verify_episode(ep, by_id[cid]["conditions"], phase="study")
        check(read(ep/"audit.json")==result,"missing independent episode audit")
        cfg=read(ep/"configuration.json")
        contract=plan["models"][cfg["model"]]
        for role,name in (("checkpoint","immutable_checkpoint"),("environment_lock","environment_lock"),
                          ("sampling","sampling"),("normalization","normalization")):
            path=cfg["contracts"][role]
            check(contract[name].get(path)==sha(Path(path)),"runtime differs from approved model contract")
        check(r["audit"] == result and r["artifacts"] == result["artifacts"], "completion audit differs")
        artifacts(r["artifacts"])
        adopted[cid]=digest(r)
    return [c["cell_id"] for c in plan["cells"] if c["cell_id"] not in adopted]

def main():
    p=argparse.ArgumentParser(description=__doc__); subs=p.add_subparsers(dest="cmd",required=True)
    for name in ("plan","inventory","review","approve","preflight"):
        sub=subs.add_parser(name)
        if name in ("plan","review","inventory"): sub.add_argument("--tail",action="store_true")
        if name!="preflight": sub.add_argument("--output",type=Path,required=True)
        if name=="plan":
            sub.add_argument("--phase",choices=("design","smoke","study"),required=True)
            sub.add_argument("--review",type=Path)
        if name=="inventory": sub.add_argument("--historical",type=Path,required=True)
        if name=="review": sub.add_argument("--records",type=Path,help="operator-reviewed gates and evidence pins")
        if name in ("approve","preflight"):
            sub.add_argument("--review",type=Path,required=True); sub.add_argument("--plan",type=Path,required=True)
        if name=="approve": sub.add_argument("--expected-plan-sha256",required=True)
        if name=="preflight":
            sub.add_argument("--approval",type=Path,required=True)
            sub.add_argument("--ledger",type=Path)
    a=p.parse_args()
    if a.cmd=="inventory":
        obj=scan(a.historical,a.tail)
    elif a.cmd=="review":
        obj=dict(schema="technical-review-v3",code=code(),gates={g:dict(status="BLOCKED",artifacts={}) for g in gates(a.tail)})
        if a.records:
            obj.update(read(a.records))
            validate_review(obj,a.tail)
    elif a.cmd=="plan":
        obj=smoke(a.tail) if a.phase=="smoke" else design(a.tail)
        if a.phase=="study":
            if a.review is None: p.error("final Study requires technical review")
            obj=dict(finalized(obj,read(a.review)),review_sha256=sha(a.review))
    elif a.cmd=="approve":
        check(sha(a.plan)==a.expected_plan_sha256,"plan byte hash differs")
        plan=check_plan(a.plan,a.review)
        obj=dict(schema="spatial10-user-approval-v3",subject=getpass.getuser(),
                 utc=datetime.now(timezone.utc).isoformat(),scope=plan["to_run"],
                 plan_sha256=a.expected_plan_sha256,review_sha256=plan["review_sha256"])
    else:
        plan=preflight(a.plan,a.review,a.approval)
        ledger=[]
        if a.ledger:
            for line in a.ledger.read_text().splitlines():
                r=json.loads(line);check(r["plan_sha256"]==sha(a.plan),"wrong ledger");ledger.append(r)
        print(json.dumps(dict(remaining=len(resume_rows(plan,ledger)),gpu_started=False)))
        return
    output(a.output,obj)
    print(a.output,sha(a.output))

if __name__=="__main__": main()
