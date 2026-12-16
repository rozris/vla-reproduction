"""Load the pinned model in its own venv; never install or fetch assets."""
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from tail_spec import QUEUE_SCHEMAS, DESIGNS, STRICT_ASSETS, FOUR_SCHEMAS, sha, ROOT, check, read, digest
import local_runtime
import pi_device
from tail_wire import listen


def oft(folder, spec):
    sys.path.insert(0,str(ROOT/"tools/h100"))
    import serve_oft
    from beyond_eval.serving import server
    from model_trace import recorded_prediction

    def start(backend,metadata,host,port):
        import torch
        from experiments.robot.robot_utils import set_seed_everywhere
        check(metadata["checkpoint_manifest_sha256"]==spec["pins"]["checkpoint"] and
              metadata["precision"]=="bf16" and not metadata["load_in_4bit"] and
              metadata["compilation"]=="disabled","OFT contract")

        def reset(seed):
            check(seed in spec["trial_seeds"].values() if spec.get("experiment") in FOUR_SCHEMAS else seed==7,"OFT seed")
            set_seed_everywhere(seed)
            def stamp():
                return hashlib.sha256(torch.get_rng_state().numpy().tobytes()+
                                      torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()
            return stamp

        def predict(obs,task):
            result = recorded_prediction(backend,obs,task)
            backend.synchronize()
            return result

        proof = dict(profile=digest(spec),metadata=metadata,cuda=pi_device.cuda(spec["device"]))
        if spec.get("experiment") in QUEUE_SCHEMAS:
            check(torch.cuda.device_count()==1 and torch.cuda.current_device()==0 and
                  torch.cuda.get_device_name(0)==spec["device"]["name"],"PyTorch allocation")
            proof["cuda"].update(torch_id=0,torch_count=1)
        if spec.get("experiment") in DESIGNS:
            from go_assets import ready_binding
            tokenizer = backend.parts[-1].tokenizer
            ids = {}
            for task in spec["tasks"].values():
                prompt = f"In: What action should the robot take to {task['language'].lower()}?\nOut:"
                ids[task["language_sha"]] = tokenizer(prompt,return_tensors="pt").input_ids.tolist()
            proof.update(model=spec["model"],suite=metadata["suite"],asset=spec["asset"],prompt_ids=ids)
            ready_binding(spec,proof)
        listen(folder/"ready.json",spec["model"],proof,reset,predict,spec if spec.get("experiment") in DESIGNS else None)

    sys.argv = ["serve_oft.py","--manifest",spec["manifest"],"--output-dir",str(folder/"oft"),
                "--gpu-authorized","--precision","bf16","--seed","7"]
    if spec.get("experiment") in DESIGNS:
        sys.argv.extend(["--suite",spec["suite"]])
        if spec["experiment"] in STRICT_ASSETS:
            sys.argv.append("--verify-suite-stats")
    with patch.object(server,"serve",start):
        serve_oft.main()


def pi(folder,spec):
    from sampling import setup
    from policy_boundary import boundaries
    from beyond_eval.serving.backends import Pi05
    from openpi.policies import policy_config
    from flax import nnx
    import jax
    cfg = read(spec["profile_file"])["models"]["pi05"]
    local_runtime.validate(cfg)
    check(Path(policy_config.__file__).resolve().is_relative_to(Path(cfg["upstream"]).resolve()),
          "unexpected openpi checkout")
    args = SimpleNamespace(checkpoint=cfg["checkpoint_dir"],denoising_steps=10)
    if spec.get("experiment") in DESIGNS:
        from go_assets import PI_NORM,ready_binding
        from openpi.training import checkpoints
        original = checkpoints.load_norm_stats
        stats = []
        def record(directory,asset_id):
            path = Path(str(directory))/asset_id/"norm_stats.json"
            check(path.resolve()==(Path(args.checkpoint)/PI_NORM).resolve(),"unexpected pi05 normalization")
            stats.append(sha(path))
            return original(directory,asset_id)
        with patch.object(checkpoints,"load_norm_stats",record):
            backend = Pi05(args)
        check(stats==[spec["asset"]["statistics_sha"]],"pi05 loaded statistics")
    else:
        backend = Pi05(args)
    policy = backend.policy
    params = jax.tree_util.tree_leaves(nnx.state(policy._model,nnx.Param))
    dtypes = {str(x.dtype) for x in params if hasattr(x,"dtype")}
    check(dtypes=={"bfloat16"} and policy._sample_kwargs=={"num_steps":10},"pi05 BF16 sampler")
    prepare,invoke,convert = boundaries("pi05",backend)

    def predict(obs,task):
        data = prepare(obs,task)
        inputs = {k:np.array(v,copy=True) for k,v in data.items()}
        native = invoke(data)
        return inputs,{},np.asarray(native["actions"]),convert(native)

    proof = dict(profile=digest(spec),cuda=pi_device.jax_proof(spec["device"],jax),
                 runtime=local_runtime.pi_v4_audit(cfg,jax.config.jax_enable_compilation_cache),
                 dtype="bfloat16",steps=10)
    if spec.get("experiment") in DESIGNS:
        check(not policy._is_pytorch_model and policy._model.action_horizon==10,"pi05 H10")
        proof.update(suite=spec["suite"],model="pi05",asset=spec["asset"],statistics_sha=stats[0],chunk_size=10)
        ready_binding(spec,proof)
    listen(folder/"ready.json","pi05",proof,lambda seed:setup("pi05",seed,policy),predict,
           spec if spec.get("experiment") in DESIGNS else None)


if __name__=="__main__":
    check(os.environ.get("SPATIAL10_SUPERVISED")==str(os.getpgrp()),"supervised server only")
    local_runtime.offline_worker()
    session = Path(sys.argv[1])
    spec = read(session/"profile.json")
    if spec.get("experiment") in DESIGNS:
        check(sha(spec["profile_file"])==spec["profile_sha"],"changed profile")
    pi_device.cuda(spec["device"])
    {"pi05":pi,"openvla_oft":oft}[spec["model"]](session,spec)
