"""Compare two official openpi horizons in fresh, supervised GPU0 processes."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import numpy as np
import paths
from batch import check, output
from inventory import read,sha
from local_runtime import model_environment,offline_worker,pi_v4_audit
from oft_preflight import UUID
from priority_plan import validate_pi


def worker(spec,root,h,attempt):
    check(os.environ.get("SPATIAL10_SUPERVISED")==str(os.getpgrp()) and
          os.environ.get("CUDA_VISIBLE_DEVICES")=="0","supervisor required")
    from priority_runner import lease_watch
    import time
    lease_watch(spec.get("deadline",time.time()+spec["seconds"]))
    offline_worker()
    import jax
    from flax import nnx
    from openpi.training import config
    from openpi.policies import policy_config
    from beyond_eval.serving.backends import Pi05
    c=read(spec["profile"])["models"]["pi05"]
    official=config.get_config("pi05_libero")
    check(official.model.action_horizon==10,"unexpected official horizon")
    modified=replace(official,model=replace(official.model,action_horizon=h))
    backend=Pi05.__new__(Pi05)
    policy=policy_config.create_trained_policy(modified,c["checkpoint_dir"],sample_kwargs={"num_steps":10})
    backend.policy=policy
    check(len(jax.devices("gpu"))==1 and not policy._is_pytorch_model,"JAX GPU contract")
    weights=hashlib.sha256()
    for array in jax.tree_util.tree_leaves(nnx.state(policy._model,nnx.Param)):
        check(str(array.dtype)=="bfloat16","BF16 weights required")
        weights.update(str(array.shape).encode())
        weights.update(np.asarray(array).tobytes())
    policy._rng=jax.random.key(7)
    with np.load(spec["wire"],allow_pickle=False) as z:
        obs=dict(z)
    _,key=jax.random.split(policy._rng)
    noise=jax.random.normal(key,(1,h,policy._model.action_dim))
    language=read(spec["configuration"])["language"]
    actions=backend.predict(obs,language)
    if h==12:
        from policy_boundary import boundaries
        from evidence import identical
        prepare,_,_=boundaries("pi05",backend)
        policy._rng=jax.random.key(7)
        explicit=policy.infer(prepare(obs,language),noise=np.asarray(noise))["actions"]
        identical(actions,explicit,"explicit initial noise equivalence")
        np.save(root/f"explicit-noise-{attempt}.npy",np.asarray(noise))
    check(actions.shape==(h,7) and np.isfinite(actions).all(),"official action shape")
    check(np.array_equal(jax.random.key_data(policy._rng),jax.random.key_data(jax.random.split(jax.random.key(7))[0])),"RNG consumption")
    base=root/f"h{h}-{attempt}"
    np.save(base.with_suffix(".npy"),actions)
    effective=dict(c,runtime_env=dict(c["runtime_env"],XLA_FLAGS=os.environ["XLA_FLAGS"]))
    output(base.with_suffix(".json"),dict(weights=weights.hexdigest(),h=h,
           noise_shape=list(noise.shape),noise_sha=hashlib.sha256(np.asarray(noise).tobytes()).hexdigest(),
           runtime=pi_v4_audit(effective,jax.config.jax_enable_compilation_cache)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("spec",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--approved-sha");p.add_argument("--worker",type=int,choices=(10,12))
    p.add_argument("--attempt",type=int)
    p.add_argument("--tune",action="store_true")
    a=p.parse_args()
    s=read(a.spec);out=a.out.resolve()
    if a.worker:
        worker(s,out,a.worker,a.attempt)
        return
    from smoke import inspect,supervise
    from time import monotonic,time
    check(a.approved_sha==sha(a.spec) and s["gpu_uuid"]==UUID,"probe approval")
    for key in (["profile","wire","configuration"] if a.tune else ["profile","wire","configuration","h12_autotune"]):
        check(sha(s[key])==s[key+"_sha256"],key+" changed")
    profile=read(s["profile"]);inspect(profile,True,{"pi05"})
    c=profile["models"]["pi05"];validate_pi(c)
    out.mkdir()
    deadline=monotonic()+min(s["seconds"],s.get("deadline",time()+s["seconds"])-time())
    check(deadline-monotonic()>35,"expired probe")
    started=monotonic()
    for h in ([12] if a.tune else [10,12]):
        env=model_environment(c,dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="0",
            HF_HUB_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1",PYTHONHASHSEED="7",
            PYTHONPATH=os.pathsep.join(map(str,[paths.ROOT/"openvla-oft",Path(c["upstream"])/"src"]))))
        if a.tune:
            flags=[flag for flag in shlex.split(env["XLA_FLAGS"]) if "autotune" not in flag]
            target=out/"h12.pbtxt"
            env["XLA_FLAGS"]=shlex.join(flags+["--xla_gpu_dump_autotune_results_to="+str(target)])
            supervise([c["python"],Path(__file__).resolve(),a.spec.resolve(),out,"--worker","12","--attempt","0"],
                      env,UUID,out,s["reserve_bytes"],deadline-monotonic()-15,s["budget_bytes"])
            check(target.is_file() and target.stat().st_size>0,"XLA did not produce H12 tuning data")
            output(out/"manifest.json",dict(path=str(target),sha256=sha(target),bytes=target.stat().st_size,spec=sha(a.spec),supervised_s=monotonic()-started))
            return
        if h==12:
            old=c["runtime_assets"]["autotuning"]["path"]
            check(not Path(old).samefile(s["h12_autotune"]),"separate H12 tuning file required")
            flags=shlex.split(env["XLA_FLAGS"])
            flags[flags.index("--xla_gpu_load_autotune_results_from="+old)]="--xla_gpu_load_autotune_results_from="+s["h12_autotune"]
            env["XLA_FLAGS"]=shlex.join(flags)
        for i in (1,2):
            check(deadline-monotonic()>35,"expired probe")
            supervise([c["python"],Path(__file__).resolve(),a.spec.resolve(),out,"--worker",str(h),"--attempt",str(i)],
                      env,UUID,out,s["reserve_bytes"],deadline-monotonic()-15,s["budget_bytes"])
        check(read(out/f"h{h}-1.json")==read(out/f"h{h}-2.json") and
              sha(out/f"h{h}-1.npy")==sha(out/f"h{h}-2.npy"),"process repeatability")
    check(read(out/"h10-1.json")["weights"]==read(out/"h12-1.json")["weights"],"weights differ")
    diff=np.load(out/"h10-1.npy")[:8]-np.load(out/"h12-1.npy")[:8]
    output(out/"result.json",dict(spec=sha(a.spec),supervised_s=monotonic()-started,prefix_rmse=float(np.sqrt(np.mean(diff**2)))))

if __name__=="__main__":main()
