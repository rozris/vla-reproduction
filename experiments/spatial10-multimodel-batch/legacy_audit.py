"""Run the appropriate archived auditor from a verified, read-only checkout."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from batch import output
from inventory import PIN,ROOTS,read,sha
from design import digest

def episode_files(ep):
    md = read(ep / "configuration.json")["policy_metadata"]
    model = ep.parent / "model"
    session = model / "requests" / md["trace_session"]
    if session.resolve().parent != (model / "requests").resolve() or not session.is_dir():
        raise ValueError("unresolved model evidence")
    paths = {model / "policy_metadata.json"}
    for root in (ep, session):
        paths.update(path for path in root.rglob("*") if path.is_file())
    return paths


BASE="ded5a498b6af7ed53a8fa80c3b50b0389564db74"
H12="433270b7cd6d1f69588c878d9d845e0e5d523b1a"
FUTURE="08292f86bac56eac83e951a447c53b8a78f78dca"

def audit(row,tree,python,historical,prior=None):
    ep=Path(row["episode"]);run=ep.parent.parent
    c=row["coordinate"];kind=row["source"]
    plan=read(run/"plan.json")
    revision=plan.get("git_commit",plan.get("git_sha"))
    pinned={"future":FUTURE,"h12":H12,"ref":BASE,"remaining":BASE}.get(kind,revision)
    commit=subprocess.check_output(["git","-C",tree,"rev-parse","HEAD"],text=True).strip()
    if commit!=revision or commit!=pinned: raise ValueError("wrong auditor revision")
    changes=subprocess.check_output(["git","-C",tree,"status","--porcelain","--untracked-files=normal"],text=True)
    if changes: raise ValueError("use a clean dedicated audit worktree")
    directory={"future":"future-state-lookahead","h12":"extended-horizon-fifo","tail":"short-p50-alignment",
               "ref":"simplified-time-control","remaining":"simplified-time-control"}[kind]
    folder=tree/"experiments"/directory
    cfg = read(ep / "configuration.json")
    md=cfg["policy_metadata"]
    if cfg.get("fixture") or md.get("synthetic_fixture") or md["checkpoint_manifest_sha256"]!=PIN:
        raise ValueError("fixture or unpinned historical checkpoint")
    if kind == "future":
        if plan.get("video") is not True:
            raise ValueError("historical Future requires encoded video")
        condition = dict(schema="future-state-v2", mode="zero", seed=7, env_seed=0,
                         suite="libero_spatial", control_ms=50, internal_ms=2, budget=220,
                         chunk=8, predictor=c["policy"], p=c["p"], delta=c["delta_pct"]/100)
    else:
        condition = dict(virtual_rtt_mode="zero", seed=7, env_seed=0, suite="libero_spatial",
                         control_ms=50, model_ms=2, policy_action_budget=220,
                         chunk_size=8, stabilization_ms=500)
        if kind in ("ref","remaining"):
            condition["schema"] = 1
        elif kind == "h12":
            condition["schema"] = "extended-native50-v1"
        if plan["rtt_mode"] != "zero":
            raise ValueError("historical plan used nonzero RTT")
    if any(cfg.get(k) != v for k,v in condition.items()):
        raise ValueError("historical cell conditions differ")
    source_dir = tree if kind == "future" else folder
    sources=set()
    for name,pin in plan["scripts"].items():
        path = (source_dir / name).resolve()
        if not path.is_relative_to(source_dir) or sha(path) != pin:
            raise ValueError("historical source changed: "+name)
        sources.add(path)
    marker=Path(row["marker"])
    for path,key in [(marker,"marker_sha256"),(run/"plan.json","plan_sha256"),(ep/"configuration.json","config_sha256")]:
        if sha(path)!=row[key]: raise ValueError("candidate changed")
    if kind=="future":
        cmd=[folder/"gate_future.py","--marker",marker,"--historical",historical/ROOTS["ref"]]
    else:
        cmd=[folder/"audit.py",ep/"trace",str(c["p"]), "220"]
        if kind in ("h12","tail"):cmd+=["--identity",ep.name]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(str(tree/k) for k in ("openvla-oft","LIBERO")),
             PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="")
    dependencies = {marker, run/"plan.json", folder/("gate_future.py" if kind=="future" else "audit.py")}
    manifest=historical.parent/"h100-state/spatial-checkpoint-01.json"
    if sha(manifest)!=PIN:raise ValueError("historical manifest changed")
    dependencies.update({manifest,*sources})
    dependencies.update(episode_files(ep))
    if kind == "future" and c["policy"] == "oracle":
        sync = historical / ROOTS["ref"]
        marker0 = sync / f"task{c['task']}-trial{c['trial']}-p0.json"
        ref = (sync / read(marker0)["episode"]).resolve()
        if ref.parent.parent != sync or ref.name != marker0.stem:
            raise ValueError("invalid sync reference")
        dependencies.update({marker0, sync / "plan.json", *episode_files(ref)})
    pins = {str(x): sha(x) for x in sorted(dependencies)}
    cache = digest(dict(row=row, pins=pins, commit=commit, wrapper=sha(Path(__file__)), python=sha(python)))
    if prior is not None:
        if prior["cache_key"] != cache or prior["artifacts"] != pins:
            raise ValueError("changed cache inputs; use a fresh audit output directory")
        if prior["status"] != "old-audit-pass" or prior["coordinate"] != c or prior["initial"] != row["initial"]:
            raise ValueError("invalid cache record")
        return prior
    subprocess.run([python,*cmd],check=True,env=env,cwd=tree)
    return dict(status="old-audit-pass",coordinate=c,initial=row["initial"],video_encoding=row["video_encoding"],
                auditor_revision=commit,audit_command=list(map(str,[python,*cmd])),exit_code=0,cache_key=cache,artifacts=pins,evidence_sha256=digest(pins))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("inventory","trees","output"):p.add_argument(name,type=Path)
    p.add_argument("--python",type=Path,default=Path(sys.executable))
    a=p.parse_args()
    catalog=read(a.inventory);trees=read(a.trees);a.output.mkdir(exist_ok=True)
    for row in catalog["rows"]:
        if row["status"]!="candidate":continue
        path=a.output/(row["provisional_id"]+".json")
        prior = read(path) if path.exists() else None
        result=audit(row,Path(trees[row["source"]]).resolve(),a.python,Path(catalog["root"]),prior)
        if prior is None:
            output(path,result)
        print(row["provisional_id"],result["status"],flush=True)
