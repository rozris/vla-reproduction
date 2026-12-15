"""Offline inspection. Drafts never authorize measurements or acquire files."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from tail_spec import K, GO, HERE, ROOT, STAGE, SUITES, check, digest, read, sha, publish

OFT, PI = "openvla_oft","pi05"
PI_NORM = "assets/physical-intelligence/libero/norm_stats.json"
PROMPT = ROOT/"openvla-oft/experiments/robot/openvla_utils.py"


def oft_id(suite):
    check(suite in SUITES,"unapproved OFT suite")
    return "moojink/openvla-7b-oft-finetuned-"+suite.replace("_","-")


def select_stats(suite,stats):
    key = suite if suite in stats else suite+"_no_noops"
    check(suite in SUITES and key in stats and stats[key].get("action") and stats[key].get("proprio"),
          "missing target normalization: "+key)
    return key,digest(stats[key])


def inspect_oft(suite,path):
    data = read(path)
    rev = data["resolved_revision"]
    check(data["model_id"]==oft_id(suite) and re.fullmatch("[0-9a-f]{40}",rev),"wrong model/revision")
    root = Path(data["snapshot"])
    check(root.is_absolute() and root.name==rev,"expected immutable HF snapshots/<revision>")
    hashes = {}
    for item in data["files"]:
        name = item["path"]
        check(name and Path(name).name==name and name not in hashes,"bad manifest filename")
        file = root/name
        check(file.is_file() and file.stat().st_size==item["size"],"missing/changed "+str(file))
        hashes[name] = sha(file)
        if item.get("lfs"):
            check(hashes[name]==item["lfs"]["sha256"],"LFS digest "+name)
        else:
            check(item["size"]<100_000_000,"missing LFS digest "+name)
            blob = hashlib.sha1(f"blob {item['size']}\0".encode()+file.read_bytes()).hexdigest()
            check(item["blob_id"]==blob,"blob digest "+name)
    check({"dataset_statistics.json","config.json"}<=hashes.keys()
          and any(f.endswith(".safetensors") for f in hashes)
          and all(sum(part in f and "checkpoint" in f and f.endswith(".pt") for f in hashes)==1
                  for part in ("action_head","proprio_projector")),"incomplete OFT manifest")
    key,stats = select_stats(suite,read(root/"dataset_statistics.json"))
    return dict(model_id=data["model_id"],revision=rev,checkpoint=sha(path),files_sha=digest(hashes),
                unnorm_key=key,statistics_sha=stats,statistics_file_sha=hashes["dataset_statistics.json"],
                prompt_code_sha=sha(PROMPT))


def inspect_pi(cfg):
    from priority_plan import validate_pi
    validate_pi(cfg)
    check(cfg["priority_pi"] and not cfg.get("alignment_k8") and cfg.get("generation_horizon",10)==10,
          "require original pi05 H10/K10 profile")
    contract = read(cfg["contracts"]["checkpoint"])
    source = read(STAGE/"sources-reviewed.json")[PI]
    generations = {x["name"].removeprefix("checkpoints/pi05_libero/"):x["generation"] for x in source["objects"]}
    check(contract["source"]==source["source"] and contract["revision"]==generations and
          set(contract["files"])==set(generations),"wrong pi05_libero checkpoint source/generations")
    stats = Path(cfg["checkpoint_dir"])/PI_NORM
    check(sha(stats)==contract["files"][PI_NORM]["sha256"] and read(stats),"pi05 statistics")
    return dict(model_id="pi05_libero",revision=digest(generations),checkpoint=cfg["contract_sha256"]["checkpoint"],
                statistics_sha=sha(stats),upstream=cfg["upstream_sha"],tuning=cfg["runtime_assets"]["autotuning"]["sha256"])


def freeze(python):
    return hashlib.sha256(subprocess.check_output([python,"-m","pip","freeze","--all"])).hexdigest()


def inspect_group(suite,model,entry):
    """Recompute every pin from local files, without importing an accelerator runtime."""
    path = Path(entry["profile"])
    check(path.is_absolute(),"absolute profile required")
    spec = read(path)
    check(Path(spec["sim_python"]).absolute()==Path(sys.executable).absolute(),"wrong simulator interpreter")
    sim = freeze(sys.executable)
    if model==OFT:
        manifest = Path(entry["manifest"])
        check(manifest.is_absolute(),"absolute OFT manifest required")
        asset = inspect_oft(suite,manifest)
        python = spec["oft_python"]
        check(sim==spec["freeze_sha256"]["sim"] and freeze(python)==spec["freeze_sha256"]["oft"],
              "OFT/simulator environment drift")
        pins = dict(checkpoint=asset["checkpoint"],sampling=digest(dict(seed=7,precision="bf16",compile=False,
                    prompt=asset["prompt_code_sha"])),normalization=asset["statistics_sha"],
                    environment_lock=digest(spec["freeze_sha256"]))
    else:
        from smoke import inspect
        inspect(spec,True,{PI})
        cfg = spec["models"][PI]
        asset = inspect_pi(cfg)
        python,pins = cfg["python"],cfg["contract_sha256"]
    check(Path(python).is_absolute() and Path(python).parent!=Path(sys.executable).parent,"isolated venv")
    ws = subprocess.check_output([python,"-B","-c",
        "import websockets,websockets.sync.server;print(websockets.__version__)"],text=True).strip()
    return dict(suite=suite,model=model,profile=str(path),profile_sha=sha(path),server_python=python,
                manifest=entry.get("manifest") if model==OFT else None,asset=asset,pins=pins,
                simulator_freeze=sim,server_ws=ws)


def validate_binding(profile):
    a = profile["asset"]
    suite,model = profile["suite"],profile["model"]
    check(a["checkpoint"]==profile["pins"]["checkpoint"] and a["statistics_sha"],"asset pins")
    if model==OFT:
        check(a["model_id"]==oft_id(suite) and a["unnorm_key"] in (suite,suite+"_no_noops")
              and profile["pins"]["normalization"]==a["statistics_sha"]
              and re.fullmatch("[0-9a-f]{40}",a["revision"]),"OFT asset binding")
    else:
        check(a["model_id"]=="pi05_libero" and a["upstream"]=="215abfb217dbac7d5f1273282331b9b1866c0479"
              and a["tuning"]=="4dd3416e000c12adbe460e039ade55030d309c19e52c82a83fbe5b95cf713ca1",
              "pi05 asset binding")


def ready_binding(profile,proof):
    validate_binding(profile)
    a = profile["asset"]
    check(proof["suite"]==profile["suite"] and proof["model"]==profile["model"] and
          proof["asset"]==a and proof["profile"]==digest(profile) and proof["cuda"]["device"]==profile["device"],
          "wrong ready profile")
    if profile["model"]==OFT:
        md = proof["metadata"]
        check(md["suite"]==profile["suite"] and md["model"]==OFT and md["model_id"]==a["model_id"]
              and md["checkpoint_revision"]==a["revision"] and md["checkpoint_manifest_sha256"]==a["checkpoint"]
              and md["unnorm_key"]==a["unnorm_key"] and md["statistics_sha"]==a["statistics_sha"]
              and md["precision"]=="bf16" and not md["load_in_4bit"] and md["compilation"]=="disabled"
              and md["chunk_size"]==8 and md["component_dtypes"]["vla"]=="torch.bfloat16"
              and set(proof["prompt_ids"])=={t["language_sha"] for t in profile["tasks"].values()},
              "OFT loaded model mismatch")
    else:
        check(proof["dtype"]=="bfloat16" and proof["steps"]==10 and proof["chunk_size"]==10
              and proof["runtime"]["jax_enable_compilation_cache"] is False and
              proof["statistics_sha"]==a["statistics_sha"],"pi05 loaded model mismatch")


def check_all(path,scope,*,draft=False):
    ledger = read(path)
    check(ledger["schema"]=="go_b_v1.assets","asset schema")
    verified,errors = {},{}
    for suite in SUITES:
        for model in K:
            key = suite+"__"+model
            try:
                entry = ledger["groups"][key]
                required = ("profile","manifest") if model==OFT else ("profile",)
                missing = [entry[field] for field in required if not Path(entry[field]).is_file()]
                check(not missing,"missing: "+", ".join(missing))
                actual = inspect_group(suite,model,entry)
                if not draft:
                    check(entry==actual,"asset paths or pins changed")
                verified[key] = actual
            except Exception as exc:
                errors[key] = str(exc)
    if not draft and not str(ledger.get("approved_by") or "").strip():
        errors["approval"] = "missing approved_by"
    if not draft and set(ledger["groups"])!={s+"__"+m for s in SUITES for m in K}:
        errors["groups"] = "exactly four approved groups required"
    return verified,errors


def profile(entry,scope,device,revision,load,ledger_sha,tasks):
    from importlib.metadata import version
    model,suite = entry["model"],entry["suite"]
    return dict(experiment=GO,scope=scope,model=model,K=K[model],suite=suite,budget=SUITES[suite],
                revision=revision,server_sha=sha(HERE/"policy_server.py"),server_python=entry["server_python"],
                profile_file=entry["profile"],profile_sha=entry["profile_sha"],pins=entry["pins"],
                manifest=entry["manifest"],asset=entry["asset"],assets_sha=ledger_sha,device=device,
                precision="bf16",compilation="disabled" if model==OFT else "JAX strict fixed autotuning / 10 steps",
                transport="loopback websocket NPZ GO v1 no compression",
                websockets=[version("websockets"),entry["server_ws"]],load=load,policy="exclusive selected GPU",
                seed=7,env_seed=0,warmups=2,reset_after_warmup=True,stabilize=10,resolution=256,
                tick_ns=2_000_000,**tasks)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft",type=Path,required=True)
    parser.add_argument("--paths",type=Path,default=HERE/"go_assets.example.json")
    args = parser.parse_args()
    config = read(args.paths)
    for values in config["groups"].values():
        for field in ("profile","manifest"):
            if values.get(field):values[field]=str(Path(values[field]).expanduser().absolute())
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"paths.json"
        publish(path,config)
        entries,errors = check_all(path,None,draft=True)
    config["approved_by"] = ""
    config["groups"].update(entries)
    publish(args.draft,config)
    print(json.dumps(dict(draft=str(args.draft),verified=list(entries),missing_or_invalid=errors),indent=2))
    if errors:sys.exit(2)
