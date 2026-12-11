"""Pinned local assets and scoped resolution for a dedicated inference worker."""
from contextlib import contextmanager
import hashlib
import importlib
import ipaddress
import os
from pathlib import Path
import pickle
import random
import shutil
import socket
import sys
import tempfile

import numpy as np
import paths
from inventory import read, sha

CHECKPOINT = "24cba1acb5f33aa6bf06522453eb11926e72142270d7238f67811f272ec91b55"
VAE_MANIFEST = "6b4d28476e92189f250bcdbec5eb371951870e389ff57460870f46101e689fd6"
VAE = "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981"
VAE_REV = "f50c09f5d8ab133a90cac3f4886a6471e9ba3f18"
ENV = dict(DETERMINISTIC="True", COSMOS_SMOKE="0", COSMOS_INTERNAL="0")
REGISTRATION = "cosmos_policy.config.experiment.cosmos_policy_experiment_configs"
BASE = "hf://nvidia/Cosmos-Predict2-2B-Video2World/"
TRAINING = {BASE+"model-480p-16fps.pt",
            "hf://nvidia/Cosmos-Policy-ALOHA-Predict2-2B/Cosmos-Policy-ALOHA-Predict2-2B.pt"}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def assets(tree):
    if not isinstance(tree, dict) or not tree:
        raise ValueError("expected nonempty runtime asset records")
    if "path" in tree:
        p=Path(tree["path"])
        check(p.is_absolute() and p.is_file() and p.stat().st_size==tree["bytes"] and sha(p)==tree["sha256"],
              f"runtime asset differs: {p}")
    else:
        for record in tree.values(): assets(record)


def nested_assets(value):
    """Check embedded file records as well as the top-level role inventory."""
    if isinstance(value,dict):
        if {"path","sha256"}<=value.keys():
            p=Path(value["path"])
            size=value.get("bytes",value.get("size"))
            check(p.is_absolute() and p.is_file() and (size is None or p.stat().st_size==size)
                  and sha(p)==value["sha256"],f"nested contract file differs: {p}")
        for item in value.values():nested_assets(item)
    elif isinstance(value,list):
        for item in value:nested_assets(item)


def validate(c):
    model=c["model"]
    if model=="gr00t_n16":
        from gr00t_contract import provenance
        provenance(c)
        items=c["runtime_assets"]
        check({"eagle_processor","upstream_lock"}<=items.keys(),"missing GR00T processor/lock assets")
        assets(items)
        checkout=Path(c["upstream"])
        eagle=checkout/"gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2"
        expected={str(f.resolve()) for f in eagle.rglob("*") if f.is_file() and "__pycache__" not in f.parts}
        actual={str(Path(r["path"]).resolve()) for r in items["eagle_processor"].values()}
        check(expected and expected==actual and Path(items["upstream_lock"]["path"])==checkout/"uv.lock",
              "GR00T loaded assets differ from approved files")
        return
    if model not in ("cosmos_policy","pi05"):return
    items=c["runtime_assets"]
    assets(items)
    if model=="pi05":
        for role in ("sampling","normalization"):
            nested_assets(read(c["contracts"][role]))
        check({"autotuning","ptxas","libdevice","tokenizer"}<=items.keys(),"incomplete pi05 assets")
        return
    cfg=Path(c["contracts"]["checkpoint"])
    check(sha(cfg)==CHECKPOINT and read(cfg)["revision"]=="cb689ec0e3347c13667d70a78a3447388f5c3bb8","Cosmos checkpoint")
    check(items["vae"]["sha256"]==VAE and items["vae_manifest"]["sha256"]==VAE_MANIFEST,
          "unexpected VAE or manifest")
    check(VAE_REV in Path(items["vae_manifest"]["path"]).read_text(),"VAE revision")


def environment(c):
    settings=c.get("runtime_env",{})
    allowed={"XLA_FLAGS","JAX_COMPILATION_CACHE_DIR","OPENPI_DATA_HOME","XDG_CACHE_HOME",
             "HF_HOME","TOKENIZERS_PARALLELISM",*ENV}
    if c.get("model")=="pi05":
        allowed.update(("CUDA_ROOT","JAX_ENABLE_COMPILATION_CACHE"))
    check(not (settings.keys()-allowed),"unsupported runtime environment key")
    if c.get("model")=="cosmos_policy":
        check(all(settings.get(k,v)==v for k,v in ENV.items()),"Cosmos environment mismatch")
        return {**settings,**ENV}
    return settings


def pi_v4_paths(c):
    env=environment(c)
    check(env.get("JAX_ENABLE_COMPILATION_CACHE")=="false","v4 persistent JAX cache must be disabled")
    items=c["runtime_assets"]
    root=Path(env.get("CUDA_ROOT",""))
    home=Path(env.get("OPENPI_DATA_HOME",""))
    check(root.is_absolute() and home.is_absolute(),"missing absolute v4 CUDA_ROOT or OPENPI_DATA_HOME")
    binary=root/"bin/ptxas"
    check(os.pathsep not in str(binary.parent) and os.access(binary,os.X_OK)
          and binary.samefile(items["ptxas"]["path"]),"CUDA_ROOT/bin/ptxas differs from approved executable")
    check((root/"nvvm/libdevice/libdevice.10.bc").samefile(items["libdevice"]["path"]),"CUDA_ROOT/libdevice mismatch")
    check((home/"big_vision/paligemma_tokenizer.model").samefile(items["tokenizer"]["path"]),"openpi tokenizer mismatch")
    return binary


def model_environment(c, inherited):
    env=dict(inherited)
    env.update(environment(c))
    if c.get("model")=="pi05" and c.get("priority_pi"):
        directory=str(pi_v4_paths(c).parent)
        env["PATH"]=os.pathsep.join([directory,*[d for d in env.get("PATH","").split(os.pathsep) if d and d!=directory]])
    return env


def pi_v4_audit(c, cache_enabled):
    binary=pi_v4_paths(c)
    check(cache_enabled is False and all(os.environ.get(k)==v for k,v in environment(c).items()),
          "effective JAX cache or v4 environment mismatch")
    check(os.environ["PATH"].split(os.pathsep)[0]==str(binary.parent) and shutil.which("ptxas")==str(binary),
          "effective ptxas lookup mismatch")
    return dict(jax_enable_compilation_cache=cache_enabled,ptxas=str(binary))


def offline_worker():
    # Scoped to the single-purpose worker process; allow local IPC / distributed loopback.
    def audit(event,args):
        if event=="socket.connect" and args[0].family in (socket.AF_INET,socket.AF_INET6):
            host=args[1][0]
            if host!="localhost" and not ipaddress.ip_address(host).is_loopback:
                raise PermissionError("Stage 1 worker requires local assets")
    sys.addaudithook(audit)


@contextmanager
def resolver(db,vae):
    original=db.get_checkpoint_path
    resolved=[]
    def resolve(uri):
        if uri in TRAINING:
            caller=sys._getframe(1)
            if caller.f_globals.get("__name__")==REGISTRATION and caller.f_code.co_name=="<module>":
                return uri
            raise ValueError(f"training checkpoint requested during inference: {uri}")
        if uri==BASE+"tokenizer/tokenizer.pth":
            resolved.append(uri)
            return str(vae)
        check("://" not in str(uri),"unapproved remote checkpoint")
        return original(uri)

    def replace(old,new):
        for name,module in list(sys.modules.items()):
            if module and (name=="cosmos_policy" or name.startswith("cosmos_policy.")):
                for key,value in list(vars(module).items()):
                    if value is old:setattr(module,key,new)
    replace(original,resolve)
    try:yield resolved
    finally:replace(resolve,original)  # Includes aliases imported while the scope was active.


@contextmanager
def cosmos_assets(c,work):
    validate(c)
    check(all(os.environ.get(k)==v for k,v in ENV.items()),"incorrect worker environment")
    root=Path(c["checkpoint_dir"])
    src=root/"libero_t5_embeddings.pkl"
    pin=read(c["contracts"]["checkpoint"])["files"][src.name]["sha256"]
    dst=Path(tempfile.mkdtemp(prefix="t5-",dir=work))/src.name
    shutil.copyfile(src,dst)
    check(sha(dst)==pin and sha(src)==pin,"T5 copy differs")
    db=importlib.import_module("cosmos_policy._src.imaginaire.utils.checkpoint_db")
    resolved=[]
    try:
        with resolver(db,c["runtime_assets"]["vae"]["path"]) as resolved:
            yield dst
            check(bool(resolved),"official VAE resolution not observed")
    finally:
        from batch import output
        after=dict(source=sha(src),copy=sha(dst))
        output(dst.parent/"asset-check.json",dict(before=pin,after=after,vae_sha256=VAE,
               resolved_vae=bool(resolved)))
        check(after==dict(source=pin,copy=pin),"T5 embeddings changed")


def rng_state():
    import torch
    check(torch.cuda.device_count()==1,"single allocated GPU required")
    h=lambda b:hashlib.sha256(b).hexdigest()
    return dict(python=h(pickle.dumps(random.getstate(),protocol=4)),
                numpy=h(pickle.dumps(np.random.get_state(),protocol=4)),
                torch_cpu=h(torch.get_rng_state().numpy().tobytes()),
                torch_cuda0=h(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()))


def inference_settings():
    import torch
    result=dict(env={k:os.environ.get(k) for k in ENV},deterministic=torch.backends.cudnn.deterministic,
                benchmark=torch.backends.cudnn.benchmark)
    check(result==dict(env=ENV,deterministic=True,benchmark=False),"post-inference determinism")
    return result
