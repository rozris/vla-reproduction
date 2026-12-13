"""Independent receiver-side verification of actual requests, commands and terminal evidence."""
import math
import numpy as np
from pathlib import Path
import paths
from inventory import read, sha
from evidence import identical, require, canonical, OBS
from design import digest
from sampling import validate_trace


def reference_inputs(model, obs, language):
    pos, quat, grip = (obs[k] for k in ("robot0_eef_pos","robot0_eef_quat","robot0_gripper_qpos"))
    front, wrist = obs["agentview_image"], obs["robot0_eye_in_hand_image"]
    if model == "cosmos_policy":
        return dict(primary_image=front[::-1], wrist_image=wrist[::-1],
                    proprio=np.concatenate([grip,pos,quat]), language=language)
    q = quat.astype(float)
    w = np.clip(q[3], -1., 1.)
    den = np.sqrt(1-w*w)
    rot = np.zeros(3) if den == 0 else q[:3]*(2*np.arccos(w)/den)
    state = np.concatenate([pos,rot,grip]).astype(np.float32)
    if model == "gr00t_n16":
        data = {"annotation.human.action.task_description":[language],"video.image":front[::-1,::-1][None,None],
                "video.wrist_image":wrist[::-1,::-1][None,None],"state.gripper":state[None,None,6:]}
        for i,k in enumerate(("x","y","z","roll","pitch","yaw")):
            data["state."+k] = state[None,None,i:i+1]
        return data
    require(model=="pi05","unsupported model")
    from PIL import Image
    def image(raw):
        src=Image.fromarray(raw[::-1,::-1])
        scale=max(src.width/224,src.height/224)
        shape=(int(src.width/scale),int(src.height/scale))
        resized=src.resize(shape,Image.Resampling.BILINEAR if hasattr(Image,"Resampling") else Image.BILINEAR)
        padded=Image.new(src.mode,(224,224))
        padded.paste(resized,((224-shape[0])//2,(224-shape[1])//2))
        return np.asarray(padded)
    return {"observation/state":state,"prompt":language,"observation/image":image(front),
            "observation/wrist_image":image(wrist)}


def request(ep, seq, cfg):
    name=f"{seq:05d}"
    receipt=read(ep/(name+".json"))
    meta=read(ep/"model"/(name+".json"))
    for k in ("cell_id","attempt_id","server_instance","language","model"):
        require(meta[k]==receipt[k]==cfg[k], "receiver identity "+k)
    role, ordinal=("warmup",seq) if seq<=2 else ("policy",seq-2)
    for r in (meta,receipt):
        require((r["sequence"],r["role"],r["ordinal"])==(seq,role,ordinal),"request order")
    sent=ep/(name+".npz")
    source=ep/"model"/(name+".npz")
    require(sha(sent)==receipt["receiver_sha256"] and sha(source)==meta["payload_sha256"],"request digest")
    with np.load(sent,allow_pickle=False) as rx,np.load(source,allow_pickle=False) as tx:
        require(set(rx)==OBS|{"canonical"},"receiver fields")
        obs={k:rx[k] for k in OBS}
        with np.load(ep/f"sent-{name}.npz",allow_pickle=False) as original:
            require(set(original)==OBS,"outbound wire fields")
            for k in OBS:identical(original[k],obs[k],"outbound observation "+k)
        expected=reference_inputs(cfg["model"],obs,cfg["language"])
        for prefix,items in [("wire/",obs),("input/",expected)]:
            require({k[len(prefix):] for k in tx if k.startswith(prefix)}==set(items),"input fields")
            for k,v in items.items(): identical(tx[prefix+k],v,k)
        cmd=canonical(cfg["model"],{k[7:]:tx[k] for k in tx if k.startswith("native/")},cfg["H"])
        identical(tx["canonical"],cmd,"converted actions")
        identical(rx["canonical"],cmd,"received actions")
        g=rx["canonical"][:,-1]
        require(receipt.get("gripper")==dict(minimum=float(g.min()),maximum=float(g.max()),
                outside_unit_range=int(((g < -1)|(g > 1)).sum())),"receiver gripper diagnostics")
    return meta,cmd


def verify_episode(ep,conditions,phase):
    from design import CLOCK,sampling
    cfg=read(ep/"configuration.json")
    require(not (ep/"invalid.json").exists() and cfg["phase"]==phase,"episode phase")
    require(cfg["conditions"]==conditions and cfg["cell_id"]==digest(conditions),"cell configuration")
    require(all(conditions[k]==v for k,v in CLOCK.items()),"clock")
    require(cfg["model"]==conditions["model"] and cfg["H"]==conditions["H"],"model identity")
    policy=conditions["policy"]
    h,k,p=conditions["H"],conditions["K"],conditions["p"]
    alignment=cfg["model"]=="pi05" and k==8
    native=cfg["model"] in ("cosmos_policy","gr00t_n16") and k==8
    if native:
        require(h==16 and p in (0,10,25,50) and conditions["L"]==(8*p+99)//100 and
                (policy=="fifo" or (policy=="align12" and p==50) or (policy in ("oracle","gain_mismatch") and p>0))
                and conditions["delta_pct"] in ((-25,-10,10,25) if policy=="gain_mismatch" else (0,)),"native K8")
    elif alignment:
        require(h in (10,12) and p in (0,10,25,50) and conditions["L"]==(8*p+99)//100,"alignment contract")
        require((policy=="fifo" and (h==10 or p in (0,50))) or
                (policy=="align12" and h==12 and p==50) or
                (policy in ("oracle","gain_mismatch") and h==10 and p>0),"alignment policy")
        require(conditions["delta_pct"] in ((-25,-10,10,25) if policy=="gain_mismatch" else (0,)),"gain")
    else:
        require(policy=="fifo","unsupported completion auditor")
    group=conditions["sampling"]["group"]
    require(conditions["sampling"]==sampling(conditions,conditions["initial"],group["immutable_checkpoint_contract_sha256"],
                                               group["sampling_config_sha256"]),"sampling group")
    from beyond_eval.serving.registry import MODELS
    spec=MODELS[cfg["model"]]
    hello=read(ep/"handshake.json")
    require(all(hello[k]==cfg[k] for k in ("phase","cell_id","attempt_id","model","initial_rng")) and
            hello["instance"]==cfg["server_instance"] and hello["group"]==conditions["sampling"]["group_sha256"]
            and hello["seed"]==conditions["sampling"]["seed"] and hello["upstream"]==spec.revision
            and hello["denoising_steps"]==spec.denoising_steps and hello["horizon"]==h and (alignment or h==spec.chunk_size),
            "runtime handshake")
    if cfg.get("allocation"):
        from pi_device import audit
        def verify_gpu(renderer):
            proof=hello["gpu_proof"]
            if cfg["model"]=="pi05":
                return audit(cfg["allocation"],renderer,proof)
            from pi_device import select
            require(proof["device"]==renderer["cuda"]["device"]==cfg["allocation"] and
                    proof["torch_device"]==proof["logical"]==renderer["cuda"]["logical"]==0 and
                    proof["driver_api"]==renderer["cuda"]["driver_api"] and renderer["current"] is True and
                    renderer["egl_index"]>=0 and proof["torch_version"],"torch GPU evidence")
            select(cfg["allocation"],[(renderer["uuid"],renderer["pci"])])
        verify_gpu(cfg["renderer"])
        if policy in ("oracle","gain_mismatch"):
            verify_gpu(cfg["shadow_renderer"])
    require(hello["contracts"]=={k:sha(Path(path)) for k,path in cfg["contracts"].items()},"runtime contracts")
    for key, filename in [("immutable_checkpoint_contract_sha256","checkpoint"),("sampling_config_sha256","sampling")]:
        require(sha(Path(cfg["contracts"][filename]))==group[key],"model contract "+key)
    require(sha(Path(cfg["contracts"]["normalization"]))==conditions["normalization"],"normalization")
    if cfg["model"]=="gr00t_n16":
        from gr00t_contract import sampling_contract
        contract=read(cfg["contracts"]["sampling"])
        sampling_contract(contract)
        require((conditions["H"],conditions["K"])==
                (contract["policy_output_horizon"],8 if native else contract["execution_chunk_size"]), "GR00T H/K")
    import local_runtime as local
    require(hello["runtime_assets_digest"]==digest(cfg.get("runtime_assets",{})),"runtime assets")
    if cfg.get("runtime_assets") or phase=="study":
        require(hello["runtime_env"]==local.environment(cfg),"runtime environment")
        if cfg["model"]=="pi05" and "JAX_ENABLE_COMPILATION_CACHE" in cfg["runtime_env"]:
            require(hello.get("pi_v4")==dict(jax_enable_compilation_cache=False,ptxas=str(local.pi_v4_paths(cfg)))
                    and hello["pi_v4"]["jax_enable_compilation_cache"] is False,"effective pi05 v4 runtime")
        if cfg["model"] in ("pi05","cosmos_policy","gr00t_n16"):local.validate(cfg)
    def checked_request(ep,seq,cfg):
        meta,chunk=request(ep,seq,cfg)
        if cfg["model"]=="cosmos_policy" and (cfg.get("runtime_assets") or phase=="study"):
            record=read(ep/f"cosmos-{seq:05d}.json")
            require(record["sequence"]==seq and record["seed"]==7 and record["dtype"]=="torch.bfloat16"
                    and record["settings"]==dict(env=local.ENV,deterministic=True,benchmark=False)
                    and record["fixed_seed_digest"]==meta["after"],"Cosmos inference settings")
            for side in ("actual_before","actual_after"):
                hashes=record[side]
                require(set(hashes)=={"python","numpy","torch_cpu","torch_cuda0"} and
                        all(len(h)==64 and all(c in "0123456789abcdef" for c in h) for h in hashes.values()),
                        "Cosmos actual RNG evidence")
        if cfg["model"]=="gr00t_n16":
            from gr00t_contract import audit_request
            audit_request(ep,seq)
        return meta,chunk
    if cfg["model"]=="cosmos_policy":
        require(cfg["initial_rng"]==digest(dict(seed=7,randomize_seed=False)),"Cosmos initial RNG")
    if policy in ("oracle","gain_mismatch"):
        from pi_alignment import verify_future
        return verify_future(ep,cfg,checked_request)
    result=read(ep/"terminal.json")
    import json
    events=[json.loads(line) for line in (ep/"events.jsonl").read_text().splitlines()]
    n=result["n"]; k=conditions["K"]; lead=(k*conditions["p"]+99)//100
    require(1<=n<=220 and result["reason"]==("success" if result["success"] else "policy_budget")
            and (result["success"] or n==220),"terminal")
    captures=[0]+list(range(k-lead,n,k))
    logs=[]; chunks=[]
    for seq in range(1,3+len(captures)):
        meta,chunk=checked_request(ep,seq,cfg)
        logs.append(meta)
        if seq>2: chunks.append(chunk)
    validate_trace(logs,conditions["sampling"],cfg["initial_rng"])
    require(result["requests"]==len(captures),"request count")
    require(len(list((ep/"model").glob("*.json")))==len(logs),"unaccounted model record")
    expected=[]
    for i in range(n):
        rid,idx=divmod(i,k)
        if i in captures: expected.extend(["request","ready"])
        if idx==0: expected.append("install")
        # At p>0 the intra-chunk request precedes action_begin.
        expected.extend(["action_begin","action_end"])
    expected.append("terminal")
    require([x["kind"] for x in events]==expected,"event order")
    for kind in ("request","ready","install"):
        actual=[(r["n"],r["rid"]) for r in events if r["kind"]==kind]
        boundaries=list(range(0,n,k)) if kind=="install" else captures
        require(actual==[(boundary,rid) for rid,boundary in enumerate(boundaries,1)],kind+" boundaries")
    require(result["remaining"]==k-1-(n-1)%k and result["pending"]==
            (len(captures) if len(captures)>(n+k-1)//k else None),"terminal chunk state")
    prev=cfg["start_state"]
    begins=[r for r in events if r["kind"]=="action_begin"]
    ends=[r for r in events if r["kind"]=="action_end"]
    for i,(a,b) in enumerate(zip(begins,ends,strict=True)):
        rid,idx=divmod(i,k)
        require((a["n"],a["rid"],a["index"],b["n"],b["ticks"])==(i,rid+1,idx,i+1,25),"action boundary")
        generated=idx+(4 if policy=="align12" and rid else 0)
        if native or policy=="align12":require(a["generated_index"]==generated,"ALIGN12 generated row")
        require(a["source_age_ms"]==(i-captures[rid])*50 and a["error_ms"]==(i-captures[rid]-generated)*50,"observation age")
        identical(a["action"],chunks[rid][generated],"applied action")
        require(a["state"]==prev and b["success"]==(i+1==n and result["success"]),"state/terminal")
        prev=b["state"]
    require(events[-1]==dict(kind="terminal",**result),"terminal evidence")
    files={str(p.resolve()):sha(p) for p in sorted(ep.rglob("*")) if p.is_file() and p.name!="audit.json"}
    return dict(status="PASS",cell_id=cfg["cell_id"],valid_success=result["success"],artifacts=files)
