"""Offline, non-destructive preparation of two Smoke profiles from lab assets."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import paths
from batch import check,output
from inventory import read,scan
from oft_profile import build
from priority_plan import pi_profile
from smoke import inspect

if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("out",type=Path)
    q.add_argument("--base",type=Path,default=Path.home()/"vla-reproduction")
    q.add_argument("--state",type=Path);q.add_argument("--env",type=Path)
    q.add_argument("--asset",action="append",default=[],metavar="ROLE=FILE")
    for k in ("available-bytes","reserve-bytes","oft-seconds","pi-seconds","pi-trace-bytes"):
        q.add_argument("--"+k,type=int,required=True)
    q.add_argument("--factor",type=float,required=True)
    a=q.parse_args();base=a.base.resolve();state=a.state or base/"h100-state/stage1.Xz37Hn6R"
    out=a.out.resolve();out.mkdir()
    v4=base/"h100-runs/stage1-pi05-v4-20261209-044337"
    old=state/"profile-pi05-autotune-fixed.json"
    check(read(old)["models"]["pi05"]["contract_sha256"]==read(v4/"approved-profile.json")["models"]["pi05"]["contract_sha256"],
          "v4 profile contract mismatch")
    catalog=scan(base/"h100-runs");output(out/"inventory.json",catalog)
    examples={}
    for family,kind in (("h8","ref"),("h12","h12"),("future","future")):
        matches=[r for r in catalog["rows"] if r["source"]==kind and r["status"]=="candidate" and r["coordinate"]["p"]==50]
        check(matches,"missing representative "+family)
        examples[family]=Path(matches[0]["episode"])
    cfg=build(SimpleNamespace(**examples,base=base,old_a1=None,old_plan=None,available_bytes=a.available_bytes,
                              reserve_bytes=a.reserve_bytes,timeout_s=a.oft_seconds,factor=a.factor))
    output(out/"oft.json",cfg)
    pi_profile(old,out/"pi-migrated.json",dict(x.split("=",1) for x in a.asset),a.env)
    pi=read(out/"pi-migrated.json")
    pi.update(timeout_s=a.pi_seconds,reserve_bytes=a.reserve_bytes,approved_available_bytes=a.available_bytes)
    pi["models"]["pi05"]["trace_budget_bytes"]=a.pi_trace_bytes
    check(0<a.pi_trace_bytes and a.pi_seconds>0 and cfg["oft_trace_budget_bytes"]+a.pi_trace_bytes<=a.available_bytes,
          "combined Smoke capacity")
    output(out/"pi.json",pi)
    inspect(cfg,True,{"oft"});inspect(pi,True,{"pi05"})
    from inventory import sha
    print("OFT",sha(out/"oft.json"),"pi05",sha(out/"pi.json"))
