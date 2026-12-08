"""Show exact final-plan scope and evidence changes before obtaining fresh approval."""
import argparse
from pathlib import Path
from batch import output
from inventory import read,sha


def compare(old,new):
    a,b=read(old),read(new)
    if a["schema"]!=b["schema"] or b["schema"]!="spatial10-final-v3":
        raise ValueError("expected two final Study plans")
    left={r["cell_id"]:r for r in a["cells"]}
    right={r["cell_id"]:r for r in b["cells"]}
    return dict(old_sha256=sha(old),new_sha256=sha(new),
                requires_new_approval=sha(old)!=sha(new),
                added=sorted(right.keys()-left.keys()),removed=sorted(left.keys()-right.keys()),
                changed=sorted(i for i in right.keys() & left.keys() if left[i]!=right[i]),
                order_changed=list(left)!=list(right),
                metadata_changes={k:[a.get(k),b.get(k)] for k in a.keys()|b.keys()
                                  if k!="cells" and a.get(k)!=b.get(k)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("old","new","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    output(args.output,compare(args.old,args.new))
