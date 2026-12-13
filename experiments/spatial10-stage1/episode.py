"""Native50 LIBERO episode with an independently persistent receiver log."""
import json
import random
import uuid
from time import perf_counter
from pathlib import Path
import numpy as np
import paths
from batch import output
from design import CLOCK,MODELS,digest,sampling
from fifo import evaluate
from inventory import sha
from native_trace import save
from beyond_eval.serving.protocol import RAW_KEYS,validate_actions


def received_actions(model, payload, horizon):
    if model == "gr00t_n16":
        return validate_actions(payload, horizon)
    if model not in ("pi05", "cosmos_policy"):
        raise ValueError(f"Unsupported Stage 1 action contract: {model}")
    # Both official LIBERO clients apply the policy-returned rows directly.
    chunk = np.asarray(payload, dtype=np.float64)
    if chunk.shape != (horizon, 7) or not np.isfinite(chunk).all():
        raise ValueError(f"Expected finite ({horizon}, 7) {model} actions; got {chunk.shape}")
    return chunk


def gripper_diagnostics(chunk):
    values = chunk[:, -1]
    return dict(outside_unit_range=int(np.count_nonzero((values < -1) | (values > 1))),
                minimum=float(values.min()), maximum=float(values.max()))


def rpc(ch, **msg):
    ch.write(json.dumps(msg).encode()+b"\n")
    ch.flush()
    line=ch.readline()
    if not line: raise RuntimeError("model process disconnected")
    return json.loads(line)


class InterruptedAttempt(RuntimeError):
    pass


def episode(root,ch,instance,config,task,p,phase,extra=False,interrupt=False,*,trial=0,policy="fifo",delta_pct=0):
    from physics import Physics,stabilize,digest as state_hash
    from beyond_eval.environment import create_libero_env
    from libero.libero import benchmark
    model=config["model"]; h=MODELS[model]
    k=5 if phase=="official-sync" and model=="pi05" else h
    if model=="pi05" and config.get("alignment_k8") and phase!="official-sync":
        k=8
        h=config.get("generation_horizon",10)
        if h not in (10,12):raise ValueError("pi05 horizon")
    if model in ("cosmos_policy","gr00t_n16") and config.get("alignment_k8") and phase!="official-sync":
        if h!=16:raise ValueError("native H16 required")
        k=8
    suite=benchmark.get_benchmark_dict()["libero_spatial"]()
    item=suite.get_task(task);initial=suite.get_task_init_states(task)[trial]
    cond=dict(**CLOCK,model=model,policy=policy,H=h,K=k,p=p,L=(k*p+99)//100,delta_pct=delta_pct,task=task,trial=trial)
    pins=config["contracts"]
    cond.update(initial=state_hash(initial),normalization=sha(Path(pins["normalization"])))
    cond["sampling"]=sampling(cond,cond["initial"],sha(Path(pins["checkpoint"])),sha(Path(pins["sampling"])))
    root.mkdir()
    env=None
    shadow=None
    try:
        random.seed(7);np.random.seed(7)
        env,language=create_libero_env(item,resolution=256)
        obs=stabilize(env,initial)
        future=policy in ("oracle","gain_mismatch")
        if future:
            from pi_alignment import worlds
            world,shadow=worlds(env,item,initial)
        else:
            world=Physics(env)
        timed=k==8
        times={}
        def measure(key,fn):
            def wrapped(*args,**kw):
                start=perf_counter()
                try:return fn(*args,**kw)
                finally:times[key]=times.get(key,0.)+perf_counter()-start
            return wrapped
        if timed:
            world.capture=measure("main_capture_s",world.capture)
            world.step=measure("main_step_s",world.step)
        store=measure("receiver_npz_with_hash_s",save) if timed else save
        cfg=dict(conditions=cond,cell_id=digest(cond),attempt_id=uuid.uuid4().hex,server_instance=instance,
                 runtime_assets=config.get("runtime_assets",{}), runtime_env=config.get("runtime_env",{}),
                 phase=phase,model=model,H=h,language=language,start_state=world.telemetry(),contracts=pins)
        if model=="gr00t_n16":
            cfg.update({k:config[k] for k in ("checkpoint_dir","upstream","gr00t_provenance_review","gr00t_review_sha256")})
        if config.get("allocation"):
            from pi_device import active_display
            cfg["allocation"]=config["allocation"]
            cfg["renderer"]=active_display.current(world)
            if shadow is not None:
                cfg["shadow_renderer"]=active_display.current(shadow)
                active_display.current(world)
        cfg.update(rpc(ch,command="begin",episode=str(root),config=cfg))
        output(root/"configuration.json",cfg)
        seq=0
        def predict(obs,rid):
            nonlocal seq
            seq+=1
            wire={key:np.array(obs[key],copy=True) for key in RAW_KEYS}
            store(root/f"sent-{seq:05}.npz",wire)
            reply=rpc(ch,command="predict")
            if reply["instance"]!=instance or reply["sequence"]!=seq: raise ValueError("unexpected response")
            chunk=received_actions(model,reply["canonical"],h)
            name=f"{seq:05d}"
            pin=store(root/(name+".npz"),dict(**wire,canonical=chunk))
            output(root/(name+".json"),dict(**{k:cfg[k] for k in ("cell_id","attempt_id","server_instance","model","language")},
                   sequence=seq,ordinal=seq if seq<=2 else seq-2,role="warmup" if seq<=2 else "policy",receiver_sha256=pin,
                   gripper=gripper_diagnostics(chunk)))
            if interrupt and seq==3:raise InterruptedAttempt("diagnostic interruption after first policy response")
            if future:return chunk
            start=4 if policy=="align12" and seq>3 else 0
            return chunk[start:start+k]
        for i in range(2):predict(obs,i)
        if future:
            from pi_alignment import forecast
            result=forecast(root,world,shadow,predict,cond)
            output(root/"host-timing.json",times)
            rpc(ch,command="verify")
            return result
        with (root/"events.jsonl").open("x") as log:
            def record(kind,row):
                row={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in row.items()
                     if k not in ("observation","canonical")}
                if kind=="action_begin" and (policy=="align12" or (h==16 and k==8)):
                    offset=4 if policy=="align12" and row["rid"]>1 else 0
                    row["generated_index"]=row["index"]+offset
                    row["error_ms"]-=offset*50
                print(json.dumps(dict(kind=kind,**row),allow_nan=False),file=log,flush=True)
            if k==5:
                # Dedicated official-client diagnostic executes the first five of ten.
                from official_fifo import evaluate as runner
            else: runner=evaluate
            result=runner(world,predict,record,k=k,p=p,extra_capture=extra)
        output(root/"terminal.json",result)
        if timed:output(root/"host-timing.json",times)
        rpc(ch,command="verify")
        return result
    except Exception as e:
        output(root/"invalid.json",dict(reason=repr(e)))
        raise
    finally:
        if shadow is not None:shadow.env.close()
        if env is not None:env.close()
