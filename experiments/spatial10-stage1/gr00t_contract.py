"""Spatial N1.6 eligibility and actual BF16 inference evidence."""
import hashlib
from pathlib import Path
from collections.abc import Mapping
import re
import paths
from inventory import read,sha

KEYS=["x","y","z","roll","pitch","yaw","gripper"]


def require(ok,message):
    if not ok:raise ValueError("GR00T: "+message)


def configuration(config,processor):
    require(isinstance(config,dict) and isinstance(processor,dict),"checkpoint config")
    require(config["model_type"]=="Gr00tN1d6" and config["action_horizon"]==16,
            "native generation must be H16")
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
    root=Path(config["checkpoint_dir"])
    require(isinstance(read(root/"embodiment_id.json").get("libero_panda"),int),"missing embodiment ID")
    require("libero_panda" in read(root/"statistics.json"),"missing normalization statistics")
    configuration(read(root/"config.json"),read(root/"processor_config.json"))


def instrument(backend):
    """Inspect the tensors crossing the official collator/model boundary without editing them."""
    import torch
    core=backend.policy.policy
    net=core.model
    require(core.embodiment_tag.value=="libero_panda" and net.config.model_type=="Gr00tN1d6" and
            net.action_head.num_inference_timesteps==4 and net.config.action_horizon==16,"loaded policy settings")
    dtypes={str(p.dtype) for p in net.parameters() if p.is_floating_point()}
    require(dtypes=={"torch.bfloat16"} and not getattr(net,"is_loaded_in_4bit",False),"parameter precision")
    original=net.get_action
    record={}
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
        record["inputs"]=describe(kwargs)
        def floating_types(x):
            if torch.is_tensor(x):return {str(x.dtype)} if x.is_floating_point() else set()
            children=x.values() if isinstance(x,Mapping) else x if isinstance(x,(tuple,list)) else ()
            return set().union(*(floating_types(child) for child in children))
        record["input_float_dtypes"]=sorted(floating_types(kwargs))
        require(record["input_float_dtypes"]==["torch.bfloat16"],"model input dtype")
        result=original(**kwargs)
        action=result["action_pred"]
        require(action.ndim==3 and tuple(action.shape[:2])==(1,16),"generated H16")
        record.update(generated=describe(action),parameter_dtypes=sorted(dtypes),steps=4)
        return result
    net.get_action=observed
    return record
