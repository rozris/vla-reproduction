"""Write an unapproved template with explicit unknowns; never infer capacity or pins."""
import argparse
from pathlib import Path
from batch import output
import paths
from beyond_eval.serving.registry import MODELS

def template(base,stage):
    models={}
    for m in ("pi05","gr00t_n16","cosmos_policy"):
        contracts={k:str(stage/m/(k+".json" if k!="environment_lock" else "freeze.txt"))
                   for k in ("checkpoint","normalization","sampling","environment_lock")}
        models[m]=dict(model=m,python=str(stage/m/"venv/bin/python"),upstream=str(stage/m/"upstream"),
                       upstream_sha=MODELS[m].revision,checkpoint_dir=str(stage/m/"weights"),contracts=contracts,
                       contract_sha256=dict.fromkeys(contracts,None),venv_bytes=None,trace_budget_bytes=None)
    prior=base/"h100-runs/h12-433270b7cd6d-zdY42vdI"
    return dict(approved_scope=None,code_commit=None,base=str(base),sim_python=str(base/".venv-libero-h100/bin/python"),
                oft_python=str(base/".venv-oft-h100/bin/python"),models=models,
                old_a1=str(prior/"a1"),old_a1_plan=str(prior/"design.json"),old_h12_tree=str(stage/"old-h12"),
                gpu0_uuid=None,reserve_bytes=None,approved_available_bytes=None,
                oft_trace_budget_bytes=None,timeout_s=None)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path);p.add_argument("stage",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    output(a.out,template(a.base.resolve(),a.stage.resolve()))
