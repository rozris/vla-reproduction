"""Assemble a new profile from local assets and an independent, signed-off review."""
import argparse
import subprocess
from pathlib import Path
import paths
from inventory import read,sha
from batch import output
from gr00t_contract import HORIZONS, provenance
from local_runtime import validate

def asset(path):
    return dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))

def build(template,state,review,remaining,timeout,budget,contracts_dir):
    profile=read(template)
    c=profile["models"]["gr00t_n16"]
    g=state/"gr00t_n16"
    up=g/"upstream"
    c.update(upstream=str(up),python=str(g/"venv/bin/python"),checkpoint_dir=str(g/"weights"),
             gr00t_provenance_review=str(review),gr00t_review_sha256=sha(review),
             trace_budget_bytes=budget,venv_bytes=int(subprocess.check_output(["du","-sb",g/"venv"]).split()[0]))
    contracts_dir.mkdir()
    output(contracts_dir/"sampling.json",dict(model="gr00t_n16",dtype="bfloat16",H=16,K=16,**HORIZONS,steps=4,
           seed_contract="v1 SHA256 first 8 bytes big endian",warmups=2,reset_after_warmup=False))
    output(contracts_dir/"normalization.json",dict(processor=sha(g/"weights/processor_config.json"),
           statistics=sha(g/"weights/statistics.json"),embodiment="libero_panda",gripper="-sign(2*g-1)"))
    for k,name in (("checkpoint","checkpoint.json"),("environment_lock","freeze.txt"),
                   ("sampling","sampling.json"),("normalization","normalization.json")):
        path=(contracts_dir if k in ("sampling","normalization") else g)/name
        c["contracts"][k]=str(path)
        c["contract_sha256"][k]=sha(path)
    provenance(c)
    eagle=up/"gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2"
    entries={str(f.relative_to(eagle)):asset(f) for f in eagle.rglob("*") if f.is_file() and "__pycache__" not in f.parts}
    c["runtime_assets"]=dict(eagle_processor=entries,upstream_lock=asset(up/"uv.lock"))
    c["runtime_env"]={"HF_HOME":str(g/"hf-cache")}
    c["fixed_inputs"]={}
    for task in (0,6):
        folder=state.parent.parent/f"h100-runs/stage1-pi05-v4-20261209-044337/pi05/fifo-smoke-{task}-0"
        c["fixed_inputs"][str(task)]={k:asset(folder/k) for k in ("sent-00001.npz","configuration.json")}
    profile.update(code_commit=subprocess.check_output(["git","-C",paths.ROOT,"rev-parse","HEAD"],text=True).strip(),
                   approved_scope="gr00t_n16",approved_available_bytes=remaining,timeout_s=timeout,
                   gpu0_uuid="GPU-42b71344-e33b-7098-6a17-316832e40bd3")
    validate(c)
    return profile

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("template","state","review","out"):p.add_argument(k,type=Path)
    for k in ("available","timeout","budget"):p.add_argument("--"+k,required=True,type=int)
    a=p.parse_args();output(a.out,build(a.template,a.state.resolve(),a.review.resolve(),a.available,a.timeout,a.budget,a.out.resolve().with_suffix(".contracts")))
