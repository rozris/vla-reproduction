"""Compare audited synchronous H8 and Oracle disk records at effective target boundaries."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from evidence import compare_trials, identical, require
from inventory import read,sha

def arrays(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)

def request(ep, cfg, rid, target, record, obs, chunk):
    md=cfg["policy_metadata"]
    path=(ep/"trace"/record).resolve()
    require(path==(ep.parent/"model"/"requests"/md["trace_session"]/f"{rid+2:05d}.json").resolve(),
            "incorrect receipt/session")
    rec=read(path)
    require(rec["request_id"]==rid+2 and rec["session"]==md["trace_session"] and
            rec["task"]==cfg.get("language",cfg.get("task_language")),"wire record identity")
    npz=path.with_suffix(".npz")
    require(sha(npz)==rec["sha256"],"wire payload digest")
    data=arrays(npz)
    import hashlib
    require(rec["obs_hash"]=={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in obs.items()},"wire observation")
    for k in ("raw","canonical"):identical(chunk[k],data[k],"chunk "+k)
    return dict(rid=rid,target=target,payload=data,signature=rec["signature"],obs=obs)

def effective_unnorm(ep, md):
    session = ep.parent / "model" / "requests" / md["trace_session"]
    require(session.resolve().parent == (ep.parent / "model/requests").resolve(), "wire session path")
    keys = {read(path)["signature"]["unnorm_key"] for path in session.glob("*.json")}
    require(len(keys) == 1, "missing or inconsistent effective normalization")
    key, = keys
    require(isinstance(key, str) and key and md.get("unnorm_key", key) == key, "normalization metadata")
    return key


def records(ep,oracle,wire_schema):
    cfg=read(ep/"configuration.json");md=cfg["policy_metadata"]
    require(not cfg.get("fixture") and not md.get("synthetic_fixture"),"fixture in study")
    contract={k:md[k] for k in ("model_id","checkpoint_revision","checkpoint_manifest_sha256",
                                 "precision","load_in_4bit","compilation","component_dtypes")}
    contract["unnorm_key"] = effective_unnorm(ep, md)
    from inventory import PIN
    require(md["model_id"]=="moojink/openvla-7b-oft-finetuned-libero-spatial" and
            md["checkpoint_revision"]=="6d0231af0e48c5985f1ff86908f4674b84bc049b" and
            md["checkpoint_manifest_sha256"]==PIN and md["precision"]=="bf16" and
            md["load_in_4bit"] is False and md["chunk_size"]==8,"OFT model contract")
    req=[];actions=[]
    if oracle:
        require(cfg["schema"]=="future-state-v2" and cfg["predictor"]=="oracle","Oracle schema")
        task,language,initial,start=(cfg[k] for k in ("task","language","initial_hash","start_hash"))
        rows=[json.loads(s) for s in (ep/"events.jsonl").read_text().splitlines()]
        def events(kind):return [r for r in rows if r["kind"]==kind]
        for r,t in zip(events("model_request"),events("receipt"),strict=True):
            rid=r["rid"];require(t["rid"]==rid,"receipt ordinal")
            req.append(request(ep,cfg,rid,r["target"],t["wire"],arrays(ep/(r["input"]+".npz")),
                               arrays(ep/f"chunk-{rid}.npz")))
        before=cfg["start_state"]
        for r,e in zip(events("action_begin"),events("action_end"),strict=True):
            actions.append(dict(start_n=r["n"],rid=r["rid"],index=r["index"]-1,
                               canonical=np.array(r["action"]),before=before,after=e["state"],
                               ticks=e["ticks"],success=e["success"]))
            before=e["state"]
        result=read(ep/"episode.json"); outcome=[result["reason"],result["applied"]]
        used=[r["rid"] for r in events("install")]
        require(used==list(range(1,len(used)+1)) and len(used)==result["used_requests"] and
                len(req)==result["issued"] and len(req)-len(used) in (0,1),"issued/installed counts")
        if len(req)>len(used):
            require(req[-1]["rid"]==len(req) and req[-1]["target"]==8*len(used)
                    and req[-1]["target"]>=len(actions),"unapplied request target")
        req=req[:len(used)]
        physical=result["physical_s"]
        clock=[cfg[k] for k in ("suite","seed","env_seed","control_ms","internal_ms","budget")]
    else:
        require(cfg["schema"] in (1,"spatial10-h8-v3") and cfg["overlap_pct"]==0,"sync schema")
        task,language,initial,start=(cfg[k] for k in ("task_id","task_language","initial_state_sha","start_integration_sha"))
        def rows(name):
            with (ep/"trace"/name).open() as f:return list(csv.DictReader(f))
        for r in rows("inference_requests.csv"):
            for field in ("snapshot","chunk"):
                require(sha(ep/"trace"/r[field])==r[field+"_sha256"],"sync "+field+" digest")
            req.append(request(ep,cfg,int(r["request_id"]),int(r["capture_count"]),r["model_trace"],
                               arrays(ep/"trace"/r["snapshot"]),arrays(ep/"trace"/r["chunk"])))
        for r in rows("action_trace.csv"):
            actions.append(dict(start_n=int(r["completed"])-1,rid=int(r["request_id"]),index=int(r["action_index"])-1,
                               canonical=np.asarray(json.loads(r["applied"])),before=json.loads(r["state_before"]),
                               after=json.loads(r["state_after"]),ticks=int(r["internal_ticks"]),success=r["success"]=="True"))
        r,=rows("episodes.csv"); outcome=[r["termination_reason"],int(r["policy_actions"])]
        physical=float(r["physics_elapsed_sec"])
        clock=[cfg[k] for k in ("suite","seed","env_seed","control_ms","model_ms","policy_action_budget")]
    require(clock==["libero_spatial",7,0,50,2,220] and outcome[1]==len(actions) and
            abs(physical-len(actions)*.05)<2e-7,"clock")
    require(len(req)==(len(actions)+7)//8,"effective request count")
    for a in actions:
        cmd=req[a["rid"]-1]["payload"]["canonical"][a["index"]]
        identical(a["canonical"],cmd,"applied row")
    return dict(task=task,trial=cfg["trial"],language=language,initial=initial,start=start,
                clock=clock,outcome=outcome,model_contract=contract,actions=actions,requests=req,wire_schema=wire_schema)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sync",type=Path);p.add_argument("oracle",type=Path)
    p.add_argument("--sync-wire",choices=["oft-h8","oft-h8-normalized"],required=True)
    args=p.parse_args()
    compare_trials(records(args.sync,False,args.sync_wire),records(args.oracle,True,"oft-h8"))
    print("PASS")
