#!/usr/bin/env python3
"""Compare completed direct inference conditions, refusing incompatible pairs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

EXPECTED = {"openvla_oft": ("eager","backbone"), "gr00t_n16": ("eager","backbone","head","both"),
            "pi05": ("eager","backbone","head","both"), "cosmos_policy": ("eager","head")}


def compare(root):
    groups = {}
    for path in sorted(root.glob("*/summary.json")):
        d = json.loads(path.read_text())
        if not d.get("completed"):
            continue
        key=(d["model"],d["condition"])
        if key in groups:
            raise ValueError(f"Ambiguous duplicate condition {key}; use one directory per series")
        groups[key]=(d,path.parent)
    records=[]
    for model,conditions in EXPECTED.items():
        baseline=groups.get((model,"eager"))
        for cond in conditions[1:]:
            pair=groups.get((model,cond))
            if not baseline or not pair:
                records.append(dict(model=model,condition=cond,status="missing_eager_or_compiled"))
                continue
            a,ap=baseline; b,bp=pair
            keys=("gpu_uuid","gpu_name","torch","cuda","input_sha256","input_kind",
                  "chunk","denoising","source_revision","checkpoint_identity","repeat","warmup_count")
            if any(a[k]!=b[k] for k in keys) or not a["checkpoint_identity"]:
                raise ValueError(f"Unmatched condition {model}/{cond}")
            for field in ("precision","parameter_dtypes","component_dtypes","numeric_settings",
                          "checkpoint_revision","checkpoint_config_sha256","runtime_config_code_sha256"):
                if a["metadata"].get(field)!=b["metadata"].get(field):
                    raise ValueError(f"Unmatched metadata {model}/{cond}: {field}")
            aa,bb=np.load(ap/"actions.npy",allow_pickle=False),np.load(bp/"actions.npy",allow_pickle=False)
            if aa.shape!=bb.shape or not np.isfinite(aa).all() or not np.isfinite(bb).all():
                raise ValueError("Incompatible action arrays")
            err=np.abs(aa-bb)
            row=dict(model=model,condition=cond,status="measured",
                     eager_e2e_mean_ms=a["e2e"]["mean_ms"],compiled_e2e_mean_ms=b["e2e"]["mean_ms"],
                     eager_e2e_p95_ms=a["e2e"]["p95_ms"],compiled_e2e_p95_ms=b["e2e"]["p95_ms"],
                     e2e_mean_speedup=a["e2e"]["mean_ms"]/b["e2e"]["mean_ms"],
                     e2e_median_speedup=a["e2e"]["median_ms"]/b["e2e"]["median_ms"],
                     action_mean_abs_error=float(err.mean()),action_max_abs_error=float(err.max()),
                     gripper_sign_mismatch=float(np.mean(np.sign(aa[..., -1])!=np.sign(bb[..., -1]))),
                     exact_action_match=bool(np.array_equal(aa,bb)),
                     eager_unique_graphs_delta=a["dynamo_after"].get("stats",{}).get("unique_graphs",0)-a["dynamo_before"].get("stats",{}).get("unique_graphs",0),
                     compiled_unique_graphs_delta=b["dynamo_after"].get("stats",{}).get("unique_graphs",0)-b["dynamo_before"].get("stats",{}).get("unique_graphs",0))
            for stage in set(a["stages"]) & set(b["stages"]):
                row[stage+"_eager_ms"]=a["stages"][stage]["mean_ms"]
                row[stage+"_compiled_ms"]=b["stages"][stage]["mean_ms"]
                row[stage+"_speedup"]=row[stage+"_eager_ms"]/row[stage+"_compiled_ms"]
            records.append(row)
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    records=compare(args.root)
    cols=["model","condition","status"]+sorted(set().union(*(set(r) for r in records))-{"model","condition","status"})
    with (args.root/"comparison.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(records)
    print(json.dumps(records,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
