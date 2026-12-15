"""Two independent CPU simulator replays of the exact same audited command stream."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from source_audit import audited, check_files
from tail_spec import ROOT,check,publish,sha,read


def hashes(obs):
    from physics import digest
    return {k:digest(x) for k,x in obs.items()}


def fingerprint(obs,model):
    from beyond_eval.serving.protocol import RAW_KEYS
    raw={k:np.asarray(obs[k]).copy() for k in RAW_KEYS}
    result=dict(raw=hashes(raw),rotated=hashes({k:v[::-1,::-1] for k,v in raw.items() if v.ndim==3}),
                proprio={k:v.tolist() for k,v in raw.items() if v.ndim==1})
    if model=="pi05":
        from verify import reference_inputs
        result["processed"]=hashes(reference_inputs(model,raw,""))
    return result


def replay(task,initial,ticks,commands,source_states,kind,model,temp=None):
    from beyond_eval.environment import create_libero_env
    from beyond_eval.serving.protocol import RAW_KEYS
    from tail_physics import PeriodWorld
    import physics
    random.seed(7)
    np.random.seed(7)
    env,_=create_libero_env(task,resolution=256)
    history=[];frames=[]
    record=dict(stabilization=history,frames=frames,error=None)
    try:
        original=physics.step_with_hold
        def log(e,command,hold):
            t=e.sim.data.time
            result=original(e,command,hold)
            history.append(dict(index=len(history),hold=hold,action=list(command),
                                delta_ns=round((e.sim.data.time-t)*1e9),native=hashes({k:result[0][k] for k in RAW_KEYS})))
            return result
        with patch.object(physics,"step_with_hold",log):
            native=physics.stabilize(env,initial.copy())
        check(len(history)==10 and all(r["delta_ns"]==50000000 and r["action"]==[0]*6+[-1]
              and r["hold"]==("hold_target" if r["index"] else None) for r in history),"stabilization")
        w=PeriodWorld(env,ticks)
        step=env.step
        def saved_step(cmd):
            nonlocal native
            result=step(cmd)
            native=result[0]
            return result
        for n in range(len(commands)+1):
            success=False
            if n:
                with patch.object(env,"step",saved_step):
                    success,_=w.apply(np.array(commands[n-1],dtype=np.float64),ticks)
            before=physics.digest(w.integration())
            obs=w.capture() if kind=="scratch" else {k:np.array(native[k],copy=True) for k in RAW_KEYS}
            after=physics.digest(w.integration())
            if temp is not None:
                np.savez(temp/f"{kind}-{n}.npz",**obs)
            endpoint=w.snapshot()
            frame=dict(n=n,time_ns=round(w.elapsed()*1e9),before=before,after=after,
                       snapshot=hashes(endpoint),source_equal=endpoint==source_states[n-1] if n else None,
                       env_done=success if n else None,task_success=bool(env.check_success()),
                       core_done=bool(w.core.done),horizon=w.core.horizon,timestep=w.core.timestep,
                       at_horizon=w.core.timestep>=w.core.horizon,**fingerprint(obs,model))
            frames.append(frame)
            check(before==after,"capture modified integration state")
            if success or frame["core_done"]:break
    except Exception as e:
        record["error"]=repr(e)
    finally:
        env.close()
    return record


OFT_PREPROCESS="""
from pathlib import Path
import hashlib,json,numpy as np,sys
from experiments.robot.libero.run_libero_eval import prepare_observation
from experiments.robot.openvla_utils import OPENVLA_IMAGE_SIZE
out={}
for f in Path(sys.argv[1]).glob("*.npz"):
    with np.load(f,allow_pickle=False) as obs:
        item,_=prepare_observation(dict(obs),OPENVLA_IMAGE_SIZE)
    out[f.stem]={k:hashlib.sha256(np.asarray(v).tobytes()).hexdigest() for k,v in item.items()}
Path(sys.argv[1],"processed.json").write_text(json.dumps(out))
"""


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--uid",required=True)
    p.add_argument("--source-wt",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--oft-python",type=Path)
    a=p.parse_args()
    root=a.root.resolve()
    check(not a.out.resolve().is_relative_to(root) and not a.out.exists(),"new output outside source")
    driver=os.getenv("MUJOCO_GL")
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("PYOPENGL_PLATFORM")==driver
          and (driver=="osmesa" or (driver=="egl" and os.getenv("EGL_PLATFORM")=="surfaceless"
          and os.getenv("LIBGL_ALWAYS_SOFTWARE")=="1" and
          os.getenv("__EGL_VENDOR_LIBRARY_FILENAMES")=="/usr/share/glvnd/egl_vendor.d/50_mesa.json")),
          "software rendering required")
    if driver=="egl":
        # robosuite 1.4.1 tries to parse empty CUDA_VISIBLE_DEVICES as an integer.
        # This branch has already required the sole software Mesa vendor.
        os.environ["MUJOCO_EGL_DEVICE_ID"]="0"
    plan,rows=audited(root,a.source_wt)
    row=rows[a.uid]
    folder=Path(row["folder"])
    check_files(folder,row)
    events=[json.loads(line) for line in (folder/"events.jsonl").read_text().splitlines()]
    actions=[e for e in events if e["event"]=="action"]
    from libero.libero import benchmark
    from physics import digest
    pr=plan["profile"]
    m=pr["model"]
    suite=benchmark.get_benchmark_dict()[pr["suite"]](task_order_index=0)
    t,i=map(int,a.uid.split("/"))
    initial=suite.get_task_init_states(t)[i]
    check(digest(initial)==row["initial"],"initial state")
    result=dict(uid=a.uid,model=m,plan=sha(root/"plan.json"),audit=row["audit_sha"],initial=row["initial"],
                external_limit=pr["budget"],source_success=row["summary"]["success"],source_N=len(actions),
                external_limit_reached=len(actions)==pr["budget"],source_tick_count=plan["condition"]["physics_ticks"])
    with TemporaryDirectory() as temp:
        for kind in ("native","scratch"):
            result[kind]=replay(suite.get_task(t),initial,plan["condition"]["physics_ticks"],
                                [e["action"] for e in actions],[e["state"] for e in actions],kind,m,
                                Path(temp) if m=="openvla_oft" and a.oft_python else None)
        if m=="openvla_oft":
            result["processed"]="unavailable without --oft-python"
            if a.oft_python:
                check(a.oft_python.absolute()==Path(pr["server_python"]).absolute(),"wrong OFT interpreter")
                subprocess.run([a.oft_python,"-B","-c",OFT_PREPROCESS,temp],check=True,cwd=ROOT/"openvla-oft",
                               env=dict(os.environ,MUJOCO_GL="glfw",PYOPENGL_PLATFORM="glx"))
                processed=read(Path(temp)/"processed.json")
                for kind in ("native","scratch"):
                    for r in result[kind]["frames"]:
                        r["processed"]=processed[f"{kind}-{r['n']}"]
                result["processed"]="official prepare_observation"
    left,right=result["native"],result["scratch"]
    result["stabilization_equal"]=left["stabilization"]==right["stabilization"]
    left_frames,right_frames=left["frames"],right["frames"]
    result["first_difference"]={}
    for x,y in zip(left_frames,right_frames):
        for key in x:
            if x[key]!=y[key]:
                result["first_difference"].setdefault(key,x["n"])
    result["complete"]=all(not r["error"] and len(r["frames"])==len(actions)+1 for r in (left,right))
    publish(a.out,result)
    print(json.dumps(result["first_difference"]))
    if not result["complete"]:raise SystemExit(2)


if __name__=="__main__":main()
