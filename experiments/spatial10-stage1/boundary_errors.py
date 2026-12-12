"""Compute per-boundary geometric errors from a completed Future trace on CPU."""
import argparse
import json
from pathlib import Path
import numpy as np
from batch import check,output
from inventory import read


def rmse(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    check(a.shape==b.shape and a.size and np.isfinite(a).all() and np.isfinite(b).all(),"array comparison")
    return float(np.sqrt(np.mean((a-b)**2)))


def angle(a,b):
    return float(2*np.arccos(np.clip(abs(np.dot(a,b))/(np.linalg.norm(a)*np.linalg.norm(b)),0,1)))


def boundaries(ep,oracle):
    cfg=read(ep/"configuration.json")
    ref=read(oracle/"configuration.json")
    check(ref["predictor"]=="oracle" and all(cfg[k]==ref[k] for k in
          ("task","trial","initial_hash","seed","env_seed","p","chunk","checkpoint_revision")),"unpaired control")
    events=[json.loads(x) for x in (ep/"events.jsonl").read_text().splitlines()]
    requests={e["target"]:e["rid"] for e in events if e["kind"]=="model_request"}
    controls={e["target"]:e["rid"] for line in (oracle/"events.jsonl").read_text().splitlines()
              if (e:=json.loads(line))["kind"]=="model_request"}
    shadow={e['at']:e for e in events if e['kind']=='shadow_step'}
    result=[]
    for event in events:
        if event["kind"]!="live_forecast_match":continue
        n=event["n"]
        with np.load(ep/f"pred-state-{n}.npz") as a,np.load(ep/f"true-state-{n}.npz") as b:
            objects={}
            for key in a.files:
                if key.startswith("telemetry/objects/"):
                    objects[key.split("/")[-1]]=dict(position_m=float(np.linalg.norm(a[key][:3]-b[key][:3])),
                                                      orientation_rad=angle(a[key][3:],b[key][3:]))
            state=dict(qpos_rmse=rmse(a["telemetry/qpos"],b["telemetry/qpos"]),
                       qvel_rmse=rmse(a["telemetry/qvel"],b["telemetry/qvel"]),objects=objects)
        with np.load(ep/f"pred-{n}.npz") as a,np.load(ep/f"true-{n}.npz") as b:
            state.update(eef_position_m=float(np.linalg.norm(a["robot0_eef_pos"]-b["robot0_eef_pos"])),
                         eef_orientation_rad=angle(a["robot0_eef_quat"],b["robot0_eef_quat"]),
                         observation_rmse={k:rmse(a[k],b[k]) for k in a.files})
        error=None
        if n in requests and n in controls:
            with np.load(ep/f"chunk-{requests[n]}.npz") as a,np.load(oracle/f"chunk-{controls[n]}.npz") as b:
                error=rmse(a["canonical"],b["canonical"])
        result.append(dict(n=n,gain_delta=cfg["delta"],paired_oracle_action_rmse=error,shadow_step_s=shadow[n]["step_s"],
                           shadow_render_s=shadow[n]["render_s"],**state))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("episode","oracle","out"):p.add_argument(k,type=Path)
    a=p.parse_args()
    output(a.out,boundaries(a.episode,a.oracle))
