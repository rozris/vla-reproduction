"""Single-device worker. Control messages travel on a private inherited socket."""
import argparse
import json
import os
import local_runtime as local
import socket
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import paths
from design import digest
from batch import output
from inventory import read,sha
from sampling import setup
from native_trace import Recorder
from policy_boundary import boundaries
from verify import reference_inputs
from evidence import canonical, identical, require
from beyond_eval.serving.backends import create_backend
from beyond_eval.serving.registry import MODELS


def send(channel, obj):
    channel.write(json.dumps(obj).encode()+b"\n")
    channel.flush()


def run(config, fd, *, local_t5=None):
    model=config["model"]
    spec=MODELS[model]
    if config.get("allocation"):
        from pi_device import cuda
        cuda(config["allocation"])
    args=SimpleNamespace(model=model, checkpoint=config["checkpoint_dir"],suite="libero_spatial",
                         seed=7,denoising_steps=spec.denoising_steps,load_in_4bit=False,
                         dataset_stats=config.get("dataset_stats"),text_embeddings=config.get("text_embeddings"))
    if model=="cosmos_policy":
        root=Path(config["checkpoint_dir"])
        args.checkpoint=str(root/"Cosmos-Policy-LIBERO-Predict2-2B.pt")
        args.dataset_stats=str(root/"libero_dataset_statistics.json")
        args.text_embeddings=str(local_t5 or root/"libero_t5_embeddings.pkl")
    if model=="gr00t_n16":
        import torch
        require(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"GPU0 BF16 required")
        a=torch.ones((2,2),device="cuda:0",dtype=torch.bfloat16)
        require((a@a).tolist()==[[2.,2.],[2.,2.]],"BF16 kernel")
    horizon=spec.chunk_size
    if model=="pi05" and config.get("generation_horizon")==12:
        from dataclasses import replace
        from openpi.training import config as training
        from openpi.policies import policy_config
        official=training.get_config("pi05_libero")
        require(official.model.action_horizon==10,"unexpected training horizon")
        extended=replace(official,model=replace(official.model,action_horizon=12))
        backend=SimpleNamespace(policy=policy_config.create_trained_policy(
            extended,args.checkpoint,sample_kwargs={"num_steps":10}))
        horizon=12
    else:
        backend=create_backend(args)
    pi_runtime={}
    if model in ("cosmos_policy","gr00t_n16") and config.get("allocation"):
        import torch
        require(torch.cuda.device_count()==1 and torch.cuda.current_device()==0,"torch allocation")
        pi_runtime["gpu_proof"]=dict(cuda(config["allocation"]),torch_device=0,torch_version=str(torch.__version__))
    if model=="pi05" and config.get("priority_pi"):
        import jax
        from flax import nnx
        from collections import Counter
        leaves=jax.tree_util.tree_leaves(nnx.state(backend.policy._model,nnx.Param))
        dtypes=Counter(str(x.dtype) for x in leaves if hasattr(x,"dtype"))
        require(dtypes and set(dtypes)=={"bfloat16"} and backend.policy._sample_kwargs=={"num_steps":10}
                and not backend.policy._is_pytorch_model and len(jax.devices("gpu"))==1,"pi05 runtime")
        pi_runtime=dict(pi_v4=local.pi_v4_audit(config,jax.config.jax_enable_compilation_cache),pi_parameter_dtypes=dict(dtypes),pi_denoising_steps=10)
        if config.get("allocation"):
            from pi_device import jax_proof
            pi_runtime["gpu_proof"]=jax_proof(config["allocation"],jax)
    if model=="gr00t_n16":
        from gr00t_contract import descriptor,instrument
        from native_trace import save
        groot_trace,groot_arrays=instrument(backend)
    if local_t5:
        import torch
        parameters=backend.model.parameters()
        first=next(parameters)
        dtypes={str(first.dtype)} | {str(param.dtype) for param in parameters}
        require(first.dtype==torch.bfloat16 and first.device.type=="cuda","Cosmos CUDA BF16 model")
        require(backend.cfg.chunk_size==16 and backend.cfg.num_denoising_steps_action==5 and
                backend.cfg.ar_future_prediction is False and backend.cfg.ar_value_prediction is False,
                "Cosmos inference config")
        require(backend.utils.t5_text_embeddings_cache and
                Path(backend.utils.t5_text_embeddings_path_global)==local_t5,"T5 cache initialization")
    import importlib
    module=importlib.import_module({"pi05":"openpi.policies.policy_config",
                  "gr00t_n16":"gr00t.policy.gr00t_policy","cosmos_policy":"cosmos_policy.experiments.robot.cosmos_utils"}[model])
    require(Path(module.__file__).resolve().is_relative_to(Path(config["upstream"]).resolve()),"official module outside pinned checkout")
    prepare,invoke,convert=boundaries(model,backend)
    instance=uuid.uuid4().hex
    with socket.socket(fileno=fd) as sock, sock.makefile("rwb") as ch:
        send(ch,dict(instance=instance))
        for line in ch:
            msg=json.loads(line)
            if msg["command"]=="begin":
                ep=Path(msg["episode"])
                cfg=msg["config"];contract=cfg["conditions"]["sampling"]
                state=setup(model,contract["seed"],getattr(backend,"policy",None))
                ctx={k:cfg[k] for k in ("cell_id","attempt_id")}
                recorder=Recorder(ep/"model",model,horizon,
                                  dict(ctx,server_instance=instance,group=contract["group_sha256"]),state)
                output(ep/"handshake.json",dict(**ctx,phase=cfg["phase"],model=model,instance=instance,
                       runtime_assets_digest=digest(config.get("runtime_assets",{})),
                       runtime_env={k:os.environ.get(k) for k in local.environment(config)},
                       initial_rng=state(),contracts=config["contract_sha256"],group=contract["group_sha256"],
                       seed=contract["seed"],horizon=horizon,denoising_steps=spec.denoising_steps,
                       upstream=config["upstream_sha"],**pi_runtime))
                send(ch,dict(initial_rng=state()))
            elif msg["command"]=="verify":
                from verify import verify_episode
                result=verify_episode(ep,cfg["conditions"],cfg["phase"])
                output(ep/"audit.json",result)
                send(ch,dict(status="PASS"))
            elif msg["command"]=="predict":
                seq=recorder.count+1
                with np.load(ep/f"sent-{seq:05}.npz",allow_pickle=False) as z:
                    obs=dict(z)
                language=cfg["language"]
                if local_t5:
                    require(language in backend.utils.t5_text_embeddings_cache,"absent T5 instruction")
                    rng_before=local.rng_state()
                if seq==1 and cfg["phase"]=="official-sync":
                    # Matched initial sampler state and identical wire observation.
                    direct=invoke(reference_inputs(model,obs,language))
                    direct={k:np.asarray(v).copy() for k,v in direct.items()}
                    if model=="gr00t_n16":direct_inputs=digest(groot_trace["inputs"])
                    setup(model,contract["seed"],getattr(backend,"policy",None))
                official=cfg["phase"]=="official-sync"
                pred=recorder.call(obs,language,(lambda o,t:reference_inputs(model,o,t)) if official and seq>1 else prepare,invoke,convert)
                if seq==1 and official:
                    with np.load(ep/"model/00001.npz",allow_pickle=False) as payload:
                        for key,value in direct.items(): identical(value,payload["native/"+key],key)
                    identical(canonical(model,direct,horizon),pred,"official fixed observation")
                    output(ep/"fixed-comparison.json",dict(status="PASS",keys=sorted(direct)))
                if model=="gr00t_n16":
                    if seq==1 and official:require(direct_inputs==digest(groot_trace["inputs"]),"effective inputs")
                    save(ep/f"gr00t-{seq:05d}.npz",groot_arrays)
                    groot_trace["arrays"]={k:descriptor(v) for k,v in groot_arrays.items()}
                    output(ep/f"gr00t-{seq:05d}.json",dict(sequence=seq,**groot_trace))
                if local_t5:
                    output(ep/f"cosmos-{seq:05d}.json",dict(sequence=seq,seed=7,
                           fixed_seed_digest=state(),actual_before=rng_before,actual_after=local.rng_state(),
                           settings=local.inference_settings(),dtype=str(first.dtype),parameter_dtypes=sorted(dtypes)))
                send(ch,dict(sequence=seq,canonical=pred.tolist(),instance=instance))
            else:
                raise ValueError("unknown command")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("config",type=Path);p.add_argument("fd",type=int)
    a=p.parse_args()
    cfg=read(a.config)
    local.offline_worker()
    if cfg["model"]=="cosmos_policy":
        with local.cosmos_assets(cfg,a.config.parent/"cosmos_policy") as t5:
            run(cfg,a.fd,local_t5=t5)
    else:
        local.validate(cfg)
        run(cfg,a.fd)
