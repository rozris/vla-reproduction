"""Derive an unapproved Cosmos-only profile from an existing Stage 1 profile."""
import argparse
from pathlib import Path
import subprocess
import paths
from batch import output
from inventory import read, sha
from local_runtime import ENV, validate


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","state","out"):p.add_argument(key,type=Path)
    a=p.parse_args()
    profile=read(a.source)
    c=profile["models"]["cosmos_policy"]
    root=a.state.resolve()/"cosmos_policy"
    c.update(python=str(root/"venv/bin/python"),upstream=str(root/"upstream"),checkpoint_dir=str(root/"weights"))
    c["runtime_env"]={**c.get("runtime_env",{}),**ENV}
    assets=c.setdefault("runtime_assets",{})
    for key,file in (("vae",root/"vae-assets/tokenizer.pth"),("vae_manifest",root/"vae.json")):
        assets[key]=dict(path=str(file),bytes=file.stat().st_size,sha256=sha(file))
    contract_dir=a.out.with_suffix(".contracts")
    contract_dir.mkdir()
    sampling=dict(precision="bf16",horizon=16,denoising_steps=5,seed=7,randomize_seed=False,
                  batch_size=1,generate_future_state_and_value_in_parallel=True,ar_future_prediction=False,
                  ar_value_prediction=False,vae_sha256=assets["vae"]["sha256"],runtime_env=c["runtime_env"])
    normalize=dict(official_upstream=c["upstream_sha"],stats=sha(root/"weights/libero_dataset_statistics.json"),
                   t5=sha(root/"weights/libero_t5_embeddings.pkl"),jpeg=True,flip=True,action="official")
    for key,record in (("sampling",sampling),("normalization",normalize)):
        file=(contract_dir/(key+".json")).resolve()
        output(file,record)
        c["contracts"][key]=str(file)
    for key,file in (("checkpoint","checkpoint.json"),("environment_lock","freeze.txt"),
                     ("normalization","normalization.json"),("sampling","sampling.json")):
        # Keep existing reviewed sampling and normalization contracts if stored elsewhere.
        path=Path(c["contracts"][key]) if key in ("normalization","sampling") else root/file
        c["contracts"][key]=str(path)
        c["contract_sha256"][key]=sha(path)
    profile["approved_scope"]="cosmos_policy"
    profile["code_commit"]=subprocess.check_output(["git","-C",paths.ROOT,"rev-parse","HEAD"],text=True).strip()
    validate(c)
    output(a.out,profile)
