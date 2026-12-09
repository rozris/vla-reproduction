"""Compare two fixed-corpus A1 executions after running each revision's own gate."""
import argparse
from pathlib import Path
import subprocess
import sys
import numpy as np

from batch import code,output
from evidence import identical,require
from inventory import sha,read
from legacy_audit import H12

def compare(old,new,old_tree,old_plan,new_plan):
    gate=old_tree/"experiments/extended-horizon-fifo/gate.py"
    require(subprocess.check_output(["git","-C",old_tree,"rev-parse","HEAD"],text=True).strip()==H12,"old gate revision")
    require(not subprocess.check_output(["git","-C",old_tree,"status","--porcelain"]).strip(),"dirty old auditor")
    require(read(old_plan)["git_commit"]==H12 and read(new_plan)["git_commit"]==code()["commit"],"plan revision")
    command="from pathlib import Path; from gate import compatibility_gate; import json,sys; compatibility_gate(Path(sys.argv[1]),json.load(open(sys.argv[2])))"
    for tree,root,plan in [(old_tree,old,old_plan),(Path(__file__).resolve().parents[2],new,new_plan)]:
        subprocess.run([sys.executable,"-B","-c",command,root,plan],cwd=tree/"experiments/extended-horizon-fifo",check=True)
    pin=sha(old/"corpus.json")
    require(pin==sha(new/"corpus.json"),"fixed corpus changed")
    evidence={str(p):sha(p) for p in (gate,old_plan,new_plan)}
    new_gate=Path(__file__).resolve().parents[2]/"experiments/extended-horizon-fifo/gate.py"
    evidence[str(new_gate)]=sha(new_gate)
    for h in (8,12):
        pairs=[]
        for root in (old,new):
            folder=root/f"h{h}"
            md=read(folder/"policy_metadata.json")
            report=read(folder/"compatibility.json")
            for p in [root/"corpus.json",folder/"policy_metadata.json",folder/"compatibility.json"]:
                evidence[str(p)]=sha(p)
            pairs.append((folder,md,report))
        (x,m,a),(y,n,b)=pairs
        for k in ("quantization_config","checkpoint_revision","checkpoint_manifest_sha256","runtime_config_code_sha256","component_dtypes",
                  "unnorm_key","precision","load_in_4bit","numeric_settings","attention_implementation","chunk_size"):
            require(m[k]==n[k],k)
        for k in ("packages","vcs_commits","locks"):
            require(m["runtime_inventory"][k]==n["runtime_inventory"][k],k)
        require(m["horizon_proof"]["weights"]==n["horizon_proof"]["weights"],"head weights")
        for module in ("extern/hf/modeling_prismatic.py","models/action_heads.py"):
            require(m["horizon_proof"][module]["sha256"]==n["horizon_proof"][module]["sha256"],module)
        for i,(u,v) in enumerate(zip(a["cases"],b["cases"],strict=True)):
            require(u["signature"]==v["signature"] and u["hidden"]==v["hidden"],"A1 effective boundary")
            px,py=x/f"case-{i}.npz",y/f"case-{i}.npz"
            with np.load(px,allow_pickle=False) as left,np.load(py,allow_pickle=False) as right:
                require(set(left)==set(right),"A1 array fields")
                for k in left: identical(left[k],right[k],k)
            evidence[str(px)]=sha(px);evidence[str(py)]=sha(py)
    return dict(status="PASS",corpus=pin,old_commit=H12,new_code=code(),artifacts=evidence)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("old","new","old_tree","old_plan","new_plan","output"):p.add_argument(arg,type=Path)
    a=p.parse_args()
    output(a.output,compare(*(p.resolve() for p in (a.old,a.new,a.old_tree,a.old_plan,a.new_plan))))
