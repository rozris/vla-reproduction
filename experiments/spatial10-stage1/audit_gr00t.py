"""CPU-only replay of hash pins, per-episode audits and branch comparisons from an immutable run."""
import argparse
import json
from pathlib import Path
import paths
from batch import artifacts
from inventory import read
from runtime import equivalent,schedule
import numpy as np
from evidence import canonical,identical
from sampling import validate_trace
from verify import reference_inputs
from verify import verify_episode
from gr00t_contract import require,audit_request

def audit(out):
    m="gr00t_n16"
    receipt=read(out/(m+"-review.json"))
    require(receipt["subject"]==m and receipt["fifo_smokes"]==8,"review identity")
    root=out/m
    files={str(f.resolve()) for f in root.rglob("*") if f.is_file()}
    require(set(receipt["artifacts"])==files,"receipt inventory")
    artifacts(receipt["artifacts"])
    expected=[f"{phase}-{t}-{p}" for t,p,phase in schedule()]+["extra-capture","restart","alternate-prefix","new-attempt"]
    completed=[json.loads(s)["case"] for s in (root/"progress.jsonl").read_text().splitlines()]
    require(completed==expected,"Smoke schedule")
    for case in expected:
        ep=root/case
        cfg=read(ep/"configuration.json")
        require(cfg["model"]==m,"wrong model")
        require(verify_episode(ep,cfg["conditions"],cfg["phase"])==read(ep/"audit.json"),"episode audit")
    for alt in ("restart","extra-capture","new-attempt"):equivalent(root/"fifo-smoke-6-50",root/alt)
    for t in (0,6):
        for attempt in ("A","B"):
            ep=root/f"fixed-{attempt}-{t}"
            cfg=read(ep/"configuration.json")
            logs=[]
            for seq in (1,2,3):
                audit_request(ep,seq)
                name=f"{seq:05d}"
                with np.load(ep/f"sent-{name}.npz") as z:
                    inputs=reference_inputs(m,dict(z),cfg["language"])
                with np.load(ep/"model"/(name+".npz")) as z,np.load(ep/f"received-{name}.npz") as rx:
                    native={k[7:]:z[k] for k in z if k.startswith("native/")}
                    for key,value in inputs.items():identical(z["input/"+key],value,key)
                    identical(canonical(m,native,16),rx["canonical"],"fixed received")
                    if attempt=="B":
                        require(read(ep/f"gr00t-{name}.json")==read(root/f"fixed-A-{t}"/f"gr00t-{name}.json"),"independent tensor evidence")
                        with np.load(root/f"fixed-A-{t}"/"model"/(name+".npz")) as a:
                            require(set(a)==set(z),"fixed field set")
                            for k in a:identical(a[k],z[k],k)
                meta=read(ep/"model"/(name+".json"))
                require(meta["sequence"]==seq and all(meta[k]==cfg[k] for k in
                        ("server_instance","cell_id","attempt_id","model","language")), "fixed request identity")
                if attempt=="B":
                    prior=read(root/f"fixed-A-{t}"/"model"/(name+".json"))
                    require(prior["server_instance"]!=meta["server_instance"] and
                            all(prior[k]==meta[k] for k in ("cell_id","before","after","group","ordinal","role")),
                            "independent fixed worker/RNG")
                logs.append(meta)
            validate_trace(logs,cfg["conditions"]["sampling"],cfg["initial_rng"])
    require(read(root/"fixed-ab.json")==dict(status="PASS",tasks=[0,6],compared_requests=6),"fixed probe")
    require("InterruptedAttempt" in read(root/"interrupted/invalid.json")["reason"],"interruption")
    print("PASS: 14 audited episodes, intentional interruption, fixed A/B receipt")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path)
    audit(p.parse_args().out.resolve())
