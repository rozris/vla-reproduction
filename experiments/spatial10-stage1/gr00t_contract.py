"""Spatial N1.6 eligibility and actual BF16 inference evidence."""
import hashlib
from pathlib import Path
from collections.abc import Mapping
import re
import numpy as np
import paths
from inventory import read,sha

KEYS=["x","y","z","roll","pitch","yaw","gripper"]

HORIZONS = dict(internal_generation_horizon=50, policy_output_horizon=16, execution_chunk_size=16)
CANDIDATE = "TJ-chen/GR00T-N1.6-LIBERO-Spatial"


def candidate(info):
    pinned = read(Path(__file__).with_name("gr00t-candidates.json"))[CANDIDATE]
    for key in ("source", "revision", "files", "bytes", "license"):
        require(info[key] == pinned[key], "candidate inventory " + key)


def sampling_contract(contract):
    require(all(contract.get(k) == v for k,v in HORIZONS.items()) and
            (contract["H"], contract["K"], contract["steps"]) == (16,16,4),
            "sampling horizons or steps")


def descriptor(value):
    return dict(shape=list(value.shape), dtype=value.dtype.name,
                sha256=hashlib.sha256(value.tobytes(order="C")).hexdigest())


def require(ok,message):
    if not ok:raise ValueError("GR00T: "+message)


def configuration(config,processor):
    require(isinstance(config,dict) and isinstance(processor,dict),"checkpoint config")
    require(config["model_type"]=="Gr00tN1d6" and config["action_horizon"]==50,
            "internal generation must be 50")
    mods=processor["processor_kwargs"]["modality_configs"].get("libero_panda",{})
    for key,fields in (("video",["image","wrist_image"]),("state",KEYS),("action",KEYS),
                       ("language",["annotation.human.action.task_description"])):
        require(mods.get(key,{}).get("delta_indices")== (list(range(16)) if key=="action" else [0])
                and mods[key]["modality_keys"]==fields,"LIBERO_PANDA "+key)


def provenance(config):
    manifest=Path(config["contracts"]["checkpoint"])
    m=read(manifest)
    review=Path(config["gr00t_provenance_review"])
    r=read(review)
    require(sha(review)==config["gr00t_review_sha256"] and m["reviewed_finetune"] is True and
            m["release"]=="N1.6" and m["embodiment"]=="LIBERO_PANDA" and m["finetune_provenance"] and
            re.fullmatch("[0-9a-f]{40}",m["revision"]) and r["source"]==m["source"] and
            r["revision"]==m["revision"] and r["reviewer"].strip() and
            r["decision"]=="approved LIBERO_PANDA N1.6 fine-tune" and r["checkpoint_manifest_sha256"]==sha(manifest),
            "missing or inconsistent provenance")
    pinned=read(Path(__file__).with_name("gr00t-candidates.json"))[CANDIDATE]
    require(all(m[k]==pinned[k] for k in ("source","revision","license")), "reviewed candidate")
    sampling_contract(read(config["contracts"]["sampling"]))
    root=Path(config["checkpoint_dir"])
    require(read(root/"embodiment_id.json").get("libero_panda")==2,"missing embodiment ID")
    require("libero_panda" in read(root/"statistics.json"),"missing normalization statistics")
    configuration(read(root/"config.json"),read(root/"processor_config.json"))


def instrument(backend):
    """Inspect the tensors crossing the official collator/model boundary without editing them."""
    import torch
    core=backend.policy.policy
    net=core.model
    require(core.embodiment_tag.value=="libero_panda" and net.config.model_type=="Gr00tN1d6" and
            net.action_head.num_inference_timesteps==4 and net.config.action_horizon==50,"loaded policy settings")
    dtypes={str(p.dtype) for p in net.parameters() if p.is_floating_point()}
    require(dtypes=={"torch.bfloat16"} and not getattr(net,"is_loaded_in_4bit",False),"parameter precision")
    original=net.get_action
    record={}
    arrays={}
    iterations=[]
    net.action_head.model.register_forward_hook(lambda *_: iterations.append(1))
    def describe(value):
        if torch.is_tensor(value):
            a=value.detach().contiguous().cpu()
            return dict(dtype=str(a.dtype),shape=list(a.shape),
                        sha256=hashlib.sha256(a.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
        if isinstance(value,Mapping):return {k:describe(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)):return [describe(v) for v in value]
        if value is None or isinstance(value,(str,int,bool,float)):return value
        raise ValueError(f"unrecorded GR00T input type {type(value)}")
    def observed(**kwargs):
        record.clear()
        arrays.clear()
        iterations.clear()
        record["inputs"]=describe(kwargs)
        def floating_types(x):
            if torch.is_tensor(x):return {str(x.dtype)} if x.is_floating_point() else set()
            children=x.values() if isinstance(x,Mapping) else x if isinstance(x,(tuple,list)) else ()
            return set().union(*(floating_types(child) for child in children))
        record["input_float_dtypes"]=sorted(floating_types(kwargs))
        require(record["input_float_dtypes"]==["torch.bfloat16"],"model input dtype")
        result=original(**kwargs)
        action=result["action_pred"]
        require(action.ndim==3 and tuple(action.shape[:2])==(1,50),"internal generation length")
        require(len(iterations)==4,"observed denoising iterations")
        cpu=action.detach().contiguous().cpu()
        arrays["generated"]=(cpu.view(torch.int16).numpy().view(np.uint16) if cpu.dtype==torch.bfloat16 else cpu.numpy()).copy()
        record.update(generated=describe(action),parameter_dtypes=sorted(dtypes),steps=len(iterations))
        return result
    net.get_action=observed
    processor=core.processor
    decode=processor.decode_action
    unapply=processor.state_action_processor.unapply_action

    def capture(prefix, values):
        require(set(values)==set(KEYS),prefix+" channels")
        for k in KEYS:
            arrays[prefix+"/"+k]=np.asarray(values[k]).copy()

    def observed_decode(action, embodiment_tag, state):
        require(embodiment_tag.value=="libero_panda","decode embodiment")
        arrays["processor_input"]=action.copy()
        result=decode(action,embodiment_tag,state)
        capture("decoded",result)
        return result

    def observed_unapply(action, embodiment, state=None):
        require(embodiment=="libero_panda","unapply embodiment")
        capture("normalized",action)
        capture("state",state)
        return unapply(action,embodiment,state=state)

    processor.decode_action=observed_decode
    processor.state_action_processor.unapply_action=observed_unapply
    return record, arrays

def audit_boundary(record, arrays, native_trace, sequence):
    from evidence import identical,canonical
    require(record["sequence"]==sequence and record["inputs"] and record["steps"]==4 and
            record["input_float_dtypes"]==record["parameter_dtypes"]==["torch.bfloat16"],
            "model boundary or denoising steps")
    expected={"generated","processor_input"} | {prefix+"/"+k for prefix in ("normalized","decoded","state") for k in KEYS}
    require(set(arrays)==expected and record["arrays"]=={k:descriptor(arrays[k]) for k in expected},
            "processor trace inventory or digest")
    raw=arrays["generated"]
    require(raw.ndim==3 and raw.shape[:2]==(1,50) and raw.shape[2]>=7,"generated shape")
    dtype=record["generated"]["dtype"]
    require((raw.dtype.name,dtype) in (("uint16","torch.bfloat16"),("float32","torch.float32")),
            "internal storage dtype")
    require(record["generated"]==dict(descriptor(raw),dtype=dtype),"internal tensor digest")
    expanded=(raw.astype(np.uint32)<<16).view(np.float32) if raw.dtype==np.uint16 else raw
    identical(expanded,arrays["processor_input"],"full official decode input")
    native={}
    for col,k in enumerate(KEYS):
        identical(expanded[:,:16,col:col+1],arrays["normalized/"+k],"pre-unnormalization prefix "+k)
        identical(native_trace["input/state."+k],arrays["state/"+k],"decode state "+k)
        decoded=arrays["decoded/"+k]
        require(decoded.shape==(1,16,1),"processor output length")
        native["action."+k]=native_trace["native/action."+k]
        identical(decoded.astype(np.float32),native["action."+k],"official policy output "+k)
    identical(canonical("gr00t_n16",native,16),native_trace["canonical"],"canonical action")


def audit_request(ep, sequence):
    name=f"{sequence:05d}"
    with np.load(ep/f"gr00t-{name}.npz",allow_pickle=False) as arrays, np.load(
            ep/"model"/(name+".npz"),allow_pickle=False) as native:
        audit_boundary(read(ep/f"gr00t-{name}.json"),arrays,native,sequence)
