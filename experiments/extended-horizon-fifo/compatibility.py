"""Pre-register archived observations and compare both horizons to their H8 wire records."""
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(selection, output):
    rows = []
    for cell in json.loads(selection.read_text()):
        folder = Path(cell["episode"]).resolve()
        config = json.loads((folder/"configuration.json").read_text())
        cfg_md=config["policy_metadata"]
        from contract import check_metadata, SPATIAL_SHA
        check_metadata(cfg_md, dict(suite="libero_spatial",manifest_sha256=SPATIAL_SHA,generated_horizon=8))
        if cfg_md.get("synthetic_fixture") or config["task_id"] not in (0,6):
            raise ValueError("expected archived BF16 Spatial task 0 or 6")
        with (folder/"trace/inference_requests.csv").open() as f:
            request = next(r for r in csv.DictReader(f) if int(r["request_id"]) == cell["request"])
        obs = folder/"trace"/request["snapshot"]
        rec = (folder/"trace"/request["model_trace"]).resolve()
        metadata = json.loads(rec.read_text())
        if metadata["session"] != cfg_md["trace_session"] or metadata["task"] != config["task_language"]:
            raise ValueError("archived episode/model session differs")
        with np.load(obs) as z:
            if metadata["obs_hash"] != {k:hashlib.sha256(z[k].tobytes()).hexdigest() for k in z}:
                raise ValueError("archived observation/wire mismatch")
        if sha(obs) != request["snapshot_sha256"] or sha(rec.with_suffix(".npz")) != metadata["sha256"]:
            raise ValueError("archived payload changed")
        if cell["stage"] == "initial" and int(request["capture_count"]) != 0:
            raise ValueError("initial observation must be at S0")
        rows.append(dict(task=config["task_id"], stage=cell["stage"], language=config["task_language"],
                         observation=str(obs), reference=str(rec.with_suffix(".npz")),
                         obs_sha=sha(obs), reference_sha=metadata["sha256"]))
    for task in (0,6):
        group = [r for r in rows if r["task"] == task]
        if len({r["obs_sha"] for r in group}) < 10 or {r["stage"] for r in group} != {"initial","before","grasp","move"}:
            raise ValueError("need 10 distinct observations and all stages per task")
    with output.open("x") as f: json.dump(rows,f,indent=2)


def probe(backend, corpus, output, metadata):
    from model_trace import recorded_prediction, save_arrays
    rows = []
    for i,r in enumerate(json.loads(corpus.read_text())):
        if sha(r["observation"]) != r["obs_sha"] or sha(r["reference"]) != r["reference_sha"]:
            raise ValueError("corpus changed")
        with np.load(r["observation"]) as f: obs = dict(f)
        backend.synchronize()
        start = perf_counter()
        inputs,signature,raw,act = recorded_prediction(backend,obs,r["language"])
        backend.synchronize()
        elapsed = perf_counter()-start
        arrays = dict(inputs,raw=raw,canonical=act)
        payload_sha = save_arrays(output/f"case-{i}.npz",dict(arrays,normalized=backend.normalized))
        with np.load(r["reference"]) as ref:
            if set(arrays) != set(ref): raise ValueError("reference fields")
            for k,v in arrays.items():
                if k in ("raw","canonical") and backend.generated_horizon==12: continue
                if v.dtype != ref[k].dtype or v.shape != ref[k].shape or v.tobytes()!=ref[k].tobytes():
                    raise ValueError(f"H{backend.generated_horizon} regression case {i} {k}, max abs {np.max(abs(v.astype(float)-ref[k].astype(float)))}")
            rows.append(dict(case=i,npz_sha=payload_sha,hidden=backend.hidden_shape,signature=signature,elapsed_s=elapsed,
                             prefix_raw_rmse=float(np.mean((raw[:8]-ref["raw"])**2)**.5),
                             prefix_canonical_rmse=float(np.mean((act[:8]-ref["canonical"])**2)**.5),
                             extra_normalized=backend.normalized[8:].tolist(),
                             extra_abs_ge_1_fraction=float(np.mean(np.abs(backend.normalized[8:])>=1)) if len(raw)>8 else None,extra_gripper=act[8:,-1].tolist()))
    with (output/"compatibility.json").open("x") as f:
        json.dump(dict(corpus_sha=sha(corpus),cases=rows,model_contract=metadata["contract_sha256"]),f)


if __name__ == "__main__":
    import sys
    freeze(*map(Path,sys.argv[1:]))
