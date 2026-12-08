"""Estimate trace capacity from measured, comparable episode directories."""
import argparse
import math
from pathlib import Path
import paths
from inventory import read
from smoke import disk_bytes

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells",type=int,required=True)
    p.add_argument("--factor",type=float,required=True)
    p.add_argument("episodes",nargs="+",type=Path)
    a=p.parse_args()
    if a.factor<1 or a.cells<1:p.error("invalid safety factor/cell count")
    ratios=[]
    import csv
    for ep in a.episodes:
        size=disk_bytes(ep)
        if (ep/"terminal.json").exists():
            n=read(ep/"terminal.json")["n"]
        else:
            cfg=read(ep/"configuration.json")
            session=ep.parent/"model/requests"/cfg["policy_metadata"]["trace_session"]
            if not session.is_dir():p.error("model evidence missing")
            size+=disk_bytes(session)
            if (ep/"episode.json").exists():n=read(ep/"episode.json")["applied"]
            else:
                with (ep/"trace/episodes.csv").open() as f:
                    (row,)=csv.DictReader(f);n=int(row["policy_actions"])
        if not 1<=n<=220:p.error("invalid observed episode length")
        print(ep,size,n)
        ratios.append(size/n)
    print("estimated_trace_bytes",math.ceil(max(ratios)*220*a.cells*a.factor))
