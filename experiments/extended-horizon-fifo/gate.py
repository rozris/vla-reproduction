import json
import sys
from pathlib import Path
import numpy as np
from contract import read, completed_folder, marker
from compatibility import sha
from audit import audit,read_csv


def compatibility_gate(root, config):
    records = []
    for h in (8,12):
        folder = root/f"h{h}"
        report = read(folder/"compatibility.json")
        md = read(folder/"policy_metadata.json")
        from contract import check_metadata
        check_metadata(md,dict(config,generated_horizon=h))
        import hashlib
        fields = {k:v for k,v in md.items() if k != "contract_sha256"}
        if hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest() != md["contract_sha256"]:
            raise ValueError("fixed-observation model metadata changed")
        if (report["model_contract"] != md["contract_sha256"] or
            md["server_cwd_revision"] != config["git_commit"] or
            len(report["cases"]) != len(read(root/"corpus.json")) or len(report["cases"]) < 20 or report["corpus_sha"] != sha(root/"corpus.json")):
            raise ValueError("incompatible A1 run")
        for i,case in enumerate(report["cases"]):
            if case["case"]!=i or case["hidden"][:2]!=[1,7*h]:
                raise ValueError("fixed-observation shape/identity")
            if sha(folder/f"case-{i}.npz")!=case["npz_sha"]:
                raise ValueError("fixed-observation payload changed")
        records.append(md["horizon_proof"]["weights"])
    if records[0] != records[1]: raise ValueError("head weights changed")


def smoke(root, plan):
    old = read(root/"plan.json")
    if old["phase"]!="smoke" or any(old[k]!=v for k,v in plan.items() if k not in ("phase","trials","episodes")):
        raise ValueError("mismatched Smoke")
    for t in (0,6):
        trajectories,second = [], []
        for p,policy in ((0,"fifo_full"),(50,"fifo_full"),(50,"align12")):
            folder = completed_folder(root,marker(t,0,p,policy))/"trace"
            audit(folder,p,220)
            requests = read_csv(folder/"inference_requests.csv")
            acts = read_csv(folder/"action_trace.csv")
            def inputs(i):
                with np.load((folder/requests[i]["model_trace"]).with_suffix(".npz")) as z:
                    return {k:(z[k].dtype.str,z[k].shape,z[k].tobytes()) for k in z}
            cfg = read(folder.parent/"configuration.json")
            if (cfg["task_id"],cfg["trial"]) != (t,0): raise ValueError("wrong smoke marker identity")
            trajectories.append((cfg["initial_state_sha"],cfg["start_integration_sha"],inputs(0),[(a["applied"],a["state_before"],a["state_after"]) for a in acts[:8]]))
            if p: second.append(inputs(1) if len(requests)>1 else None)
        if trajectories.count(trajectories[0])!=3 or second[0]!=second[1]:
            raise ValueError("paired first chunk / S4 regression")

if __name__=="__main__": smoke(Path(sys.argv[1]),json.load(sys.stdin))
