"""Replay Stage 1 OFT comparisons and family auditors from the saved Smoke, CPU only."""
import argparse
from pathlib import Path
import subprocess
import sys

import paths
from batch import check,code
from inventory import read,sha
from oft_preflight import preflight,groups,validate_plan,cpu_env
from oft import compare_capture,prefix,video_free,gripper_check
from a1_bridge import compare
from bridge import records
from evidence import compare_trials


def audit(out,approved_sha):
    s=read(out/"approved-profile.json")
    check(sha(out/"approved-profile.json")==approved_sha,"approved profile digest")
    check(s["code_commit"]==code()["commit"] and s["approved_scope"] in ("oft","all"),"audit checkout")
    preflight(s,True,check_port=False)
    review=read(out/"oft-review.json")
    check(review["subject"]==("oft-alignment-1" if s.get("alignment_stage")==1 else "oft") and review["status"]=="awaiting_review","review status")
    if s["approved_scope"]=="oft":
        excluded={"oft-review.json","smoke-summary.json","process.log"}
        files={str(p) for p in out.rglob("*") if p.is_file() and p.relative_to(out).as_posix() not in excluded}
        check(set(review["artifacts"])==files,"OFT review inventory")
    for path,pin in review["artifacts"].items():
        check(Path(path).is_relative_to(out) and sha(path)==pin,"artifact changed: "+path)
    expected=[]
    def verify(ep,family,mode,p,task):
        expected.append(str(ep.relative_to(out)))
        video_free(ep)
        gripper_check(ep,family=="future",12 if family=="h12" else 8)
        cfg=read(ep/"configuration.json")
        if family=="future":
            plan=read(ep.parent.parent/"plan.json")
            check(all(cfg.get(k)==v for k,v in plan.items()),"future plan/episode mismatch")
        md=cfg["policy_metadata"]
        check(not cfg.get("fixture") and not md.get("synthetic_fixture") and cfg["trial"]==0 and
              cfg.get("task_id",cfg.get("task"))==task and cfg.get("overlap_pct",cfg.get("p"))==p and
              cfg.get("predictor",cfg.get("policy","fifo_full"))==mode and md["precision"]=="bf16" and
              md["load_in_4bit"] is False,"episode identity")
        subprocess.run([s["sim_python"],paths.HERE/"oft_child.py","audit",family,ep.parent.parent,
                        "--p",str(p),"--folder",ep],env=cpu_env(),check=True)
    a1=compare(Path(s["old_a1"]),out/"a1",Path(s["old_h12_tree"]),Path(s["old_a1_plan"]),
               out/"h12-fifo-0-0/plan.json")
    check(a1==read(out/"a1-bridge.json"),"A1 bridge replay")
    fifo_only=s.get("fifo_only",False)
    alignment=s.get("alignment_stage")==1
    cells,pairs_count=(12,2) if fifo_only else (21,4) if alignment else (66,6)
    for family,mode,p,d in groups():
        if (fifo_only and family!="h8") or (alignment and family=="future"):continue
        group=out/f"{family}-{mode}-{p}-{d}"
        validate_plan(read(group/"plan.json"),family,mode,p,d)
        root=group/"attempt"
        pairs=([(v,"fifo_full") for v in (0,10,25,50)] if family=="h8" else
               [(0,"fifo_full"),(50,"fifo_full"),(50,"align12")] if family=="h12" else [(p,mode)])
        for task in (0,1,6):
            for overlap,policy in pairs:
                ep=root/f"task{task}-trial0-p{overlap}-{policy}"
                verify(ep,family,policy,overlap,task)
                if task in (0,6) and overlap==50 and policy in ("fifo_full","oracle"):
                    keep=ep.with_name(ep.name+"-keep")
                    verify(keep,family,policy,overlap,task)
                    compare_capture(ep,keep,family=="future")
                    check(read(keep/"capture-comparison.json")==dict(status="PASS",omit=ep.name,keep=keep.name),"capture receipt")
                if policy=="oracle":
                    sync=out/"h8-fifo-0-0/attempt"/f"task{task}-trial0-p0-fifo_full"
                    compare_trials(records(sync,False,"oft-h8"),records(ep,True,"oft-h8"))
                    check(read(ep/"oracle-sync.json")==dict(status="PASS",sync=str(sync.relative_to(out)),oracle=ep.name),"Oracle receipt")
            if family=="h12":
                check(prefix(root,task)==read(root/f"prefix-{task}.json"),"H12 prefix receipt")
    check(read(out/"oft-complete.json")==dict(extension_cells=cells,capture_pairs=pairs_count,a1_horizons=[8,12],episodes=expected),
          "OFT schedule")
    print("PASS: fixed A1 and",len(expected),"episodes. Human review pending.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--approved-spec-sha256",required=True)
    p.add_argument("--capture-pair",type=Path,help="Read-only diagnostic: path of omit episode")
    args=p.parse_args()
    if args.capture_pair:
        out=args.out.resolve()
        check(sha(out/"approved-profile.json")==args.approved_spec_sha256,"profile SHA")
        omit=args.capture_pair.resolve()
        check(omit.is_relative_to(out) and omit.parent.name=="attempt","episode outside Smoke")
        keep=omit.with_name(omit.name+"-keep")
        family=omit.parent.parent.name.split("-")[0]
        check(family in ("h8","h12","future"),"unknown evaluator")
        for ep in (omit,keep):
            video_free(ep)
            gripper_check(ep,family=="future",12 if family=="h12" else 8)
            subprocess.run([sys.executable,paths.HERE/"oft_child.py","audit",family,
                            ep.parent.parent,"--p","50","--folder",ep],env=cpu_env(),check=True)
        compare_capture(omit,keep,family=="future")
        print("Capture pair PASS (diagnostic only)")
    else:
        audit(args.out.resolve(),args.approved_spec_sha256)
