"""Bridge official pi05 receiver traces to the shared native50 shadow engine."""
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np
import paths
from batch import check,output
from inventory import read,sha
from evidence import identical,OBS
from sampling import validate_trace

FUTURE=paths.HERE.parent/"future-state-lookahead"
sys.path.append(str(FUTURE))


def worlds(env,item,initial):
    from shadow import BranchPhysics,isolated_rng,rng,new_world
    main=BranchPhysics(env)
    with isolated_rng(rng()):
        branch=new_world(item,initial)
    return main,branch


def forecast(ep,main,shadow,predict,c):
    from pi_future import rollout
    folder=ep/"future"
    folder.mkdir()
    output(folder/"configuration.json",dict(p=c["p"],predictor=c["policy"],budget=220,
        delta=c["delta_pct"]/100,task=c["task"],trial=c["trial"],initial_hash=c["initial"],
        chunk=8,seed=7,env_seed=0,checkpoint_revision=c["sampling"]["group"]["immutable_checkpoint_contract_sha256"]))
    seq=2
    def infer(obs):
        nonlocal seq
        seq+=1
        start=time.perf_counter()
        actions=predict(obs,seq)
        return actions,actions.copy(),time.perf_counter()-start,f"{seq:05d}.npz"
    result=rollout(main,shadow,infer,folder,predictor=c["policy"],p=c["p"],delta=c["delta_pct"]/100,horizon=c["H"])
    output(ep/"terminal.json",result)
    return result


def verify_future(ep,cfg,request):
    spec=importlib.util.spec_from_file_location("shadow_evidence",FUTURE/"evidence.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    folder=ep/"future"
    c=cfg["conditions"]
    params=read(folder/"configuration.json")
    check(not params.get("fixture") and (params["p"],params["predictor"],params["budget"],params["delta"])==
          (c["p"],c["policy"],220,c["delta_pct"]/100),"shadow configuration")
    logs=[request(ep,i,cfg)[0] for i in (1,2)]
    def receiver(i,wire,observation,chunk):
        check(wire==f"{i+2:05d}.npz" and set(observation)==OBS,"future wire")
        meta,full=request(ep,i+2,cfg)
        logs.append(meta)
        with np.load(ep/wire,allow_pickle=False) as rx:
            for k in OBS:identical(observation[k],rx[k],k)
        identical(full,np.load(folder/f"generated-h{c['H']}/{i:05d}.npy",allow_pickle=False),"full generated actions")
        for key in ("raw","canonical"):identical(full[:8],chunk[key],key)
    proof=module.audit(folder,pi_receiver=receiver)
    validate_trace(logs,c["sampling"],cfg["initial_rng"])
    result=read(folder/"episode.json")
    check(result==read(ep/"terminal.json") and len(logs)==len(list((ep/"model").glob("*.json")))==result["issued"]+2,
          "future terminal")
    files={str(p.resolve()):sha(p) for p in ep.rglob("*") if p.is_file() and p.name!="audit.json"}
    return dict(status="PASS",cell_id=cfg["cell_id"],valid_success=result["reason"]=="success",
                artifacts=files,shadow=proof)


def events(ep):
    return [json.loads(line) for line in (ep/"events.jsonl").read_text().splitlines()]


def compare(ep,control,oracle):
    a,b=[read(x/"configuration.json") for x in (ep,control)]
    check(a["conditions"]["sampling"]==b["conditions"]["sampling"] and a["start_state"]==b["start_state"],
          "paired initial state")
    left=events(ep/"future" if oracle else ep)
    right=events(control)
    def trajectory(rows):
        return [(e["n"],e["action"]) if e["kind"]=="action_begin" else
                (e["n"],e["state"],e["ticks"],e["success"]) for e in rows if e["kind"] in ("action_begin","action_end")]
    x,y=trajectory(left),trajectory(right)
    if oracle:
        check(x==y,"Oracle trajectory")
        end=read(ep/"terminal.json")
        sync=read(control/"terminal.json")
        check((end["reason"],end["applied"],end["used_requests"])==(sync["reason"],sync["n"],sync["requests"]),
              "Oracle endpoint")
        count=end["used_requests"]
    else:
        check(x[:16]==y[:16],"H12 first eight")
        count=min(2,read(ep/"terminal.json")["requests"])
        check(count==min(2,read(control/"terminal.json")["requests"]),"second capture")
    for i in range(1,count+3):
        file=f"{i:05d}.npz"
        with np.load(ep/"model"/file) as u,np.load(control/"model"/file) as v:
            check(set(u)==set(v),"paired fields")
            for key in u:identical(u[key],v[key],key)
        u,v=[read(folder/"model"/f"{i:05d}.json") for folder in (ep,control)]
        check(all(u[k]==v[k] for k in ("before","after","ordinal","role")),"paired RNG")
