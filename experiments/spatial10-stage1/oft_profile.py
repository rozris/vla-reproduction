"""Build a fresh OFT-only profile from local assets and explicit lab resource estimates."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import math
import paths
from batch import check,code,output,read
from legacy_audit import episode_files
from oft_preflight import UUID,asset_pins,cpu_env


def build(a):
    base=a.base.resolve()
    run=base/"h100-runs/h12-433270b7cd6d-zdY42vdI"
    s=dict(base=str(base), approved_scope="oft",code_commit=code()["commit"],
           sim_python=str(base/".venv-libero-h100/bin/python"),oft_python=str(base/".venv-oft-h100/bin/python"),
           gpu0_uuid=UUID,old_h8_tree=str(base/"simple-time-ded5a498b6af"),
           old_h12_tree=str(base/"extended-433270b7cd6d"),old_future_tree=str(base/"future-rng-08292f86bac5"),
           old_a1=str((a.old_a1 or run/"a1").resolve()),old_a1_plan=str((a.old_plan or run/"design.json").resolve()),
           approved_available_bytes=a.available_bytes,reserve_bytes=a.reserve_bytes,timeout_s=a.timeout_s)
    s["oft_asset_sha256"]=asset_pins(s)
    estimates={}
    for family,count in (("h8",14),("h12",11),("future",47)):
        ep=getattr(a,family).resolve()
        size=sum(p.stat().st_size for p in episode_files(ep))
        cfg=read(ep/"configuration.json")
        check(not cfg.get("fixture") and not cfg["policy_metadata"].get("synthetic_fixture"),"fixture estimate")
        if family=="future":
            wall=read(ep/"episode.json")["host_wall_s"]
        else:
            with (ep/"trace/episodes.csv").open() as f:
                terminal,=csv.DictReader(f)
            wall=float(terminal["host_wall_sec"])
        check(size>0 and math.isfinite(wall) and wall>0,"invalid representative episode")
        estimates[family]=dict(representative=str(ep),bytes=size,episodes=count,host_wall_s=wall)
    old=Path(s["old_a1"])
    a1_bytes=sum(f.stat().st_size for f in old.rglob("*") if f.is_file() and not f.is_symlink())
    check(a.factor>1 and a.timeout_s>0 and a.reserve_bytes>=0,"resource estimates")
    s["storage_estimate"]=dict(groups=estimates,a1_bytes=a1_bytes,factor=a.factor)
    s["estimated_episode_wall_s"]=math.ceil(a.factor*sum(r["host_wall_s"]*r["episodes"] for r in estimates.values()))
    s["oft_trace_budget_bytes"]=math.ceil(a.factor*(a1_bytes+sum(r["bytes"]*r["episodes"] for r in estimates.values())))
    check(s["oft_trace_budget_bytes"]<=a.available_bytes,"personal available capacity")
    s["freeze_sha256"]={role:hashlib.sha256(subprocess.check_output(
        [s[role+"_python"],"-m","pip","freeze","--all"],env=cpu_env())).hexdigest() for role in ("sim","oft")}
    return s

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","out"):p.add_argument(name,type=Path)
    for name in ("h8","h12","future"):p.add_argument("--"+name,required=True,type=Path)
    for name in ("available-bytes","reserve-bytes","timeout-s"):p.add_argument("--"+name,required=True,type=int)
    for name in ("old-a1","old-plan"):p.add_argument("--"+name,type=Path)
    p.add_argument("--factor",required=True,type=float)
    args=p.parse_args()
    output(args.out,build(args))
