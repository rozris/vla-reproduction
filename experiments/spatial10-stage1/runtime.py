"""Smoke-only simulation entry point, invoked under the GPU supervisor."""
from contextlib import contextmanager
import argparse
import json
import os
import socket
import subprocess
import uuid
from pathlib import Path
import paths
from batch import output
from episode import episode, InterruptedAttempt
from inventory import read
from design import digest
from evidence import identical
import numpy as np


@contextmanager
def server(configpath,out):
    c=read(configpath)
    env=dict(os.environ,MUJOCO_GL="glfw",PYTHONPATH=os.pathsep.join(map(str,[paths.ROOT/"openvla-oft",Path(c["upstream"])/"src",c["upstream"]])))
    from local_runtime import model_environment
    env=model_environment(c,env)
    env.pop("PYOPENGL_PLATFORM",None)
    if c.get("allocation"):
        env.pop("MUJOCO_EGL_DEVICE_ID",None)
        if env["CUDA_VISIBLE_DEVICES"]!=c["allocation"]["uuid"]:raise ValueError("model isolation")
    with server_socket() as pair:
        parent,child=pair
        parent.settimeout(c.get("timeout_s",1800))
        with (out/("model-"+uuid.uuid4().hex+".log")).open("x") as log:
            proc=subprocess.Popen([c["python"],paths.HERE/"model.py",configpath,str(child.fileno())],
                                  pass_fds=(child.fileno(),),env=env,cwd=c["upstream"],stdout=log,stderr=log)
            child.close()
            try:
                with parent.makefile("rwb") as ch:
                    ready = ch.readline()
                    if not ready:
                        try:
                            status = proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.terminate()
                            try:
                                status = proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                status = proc.wait()
                        raise RuntimeError(
                            f"Model startup EOF (exit code {status}); model log: {Path(log.name).resolve()}"
                        )
                    instance=json.loads(ready)["instance"]
                    yield ch,instance
                    parent.shutdown(socket.SHUT_WR)
                    if proc.wait(timeout=30)!=0:
                        raise RuntimeError(f"Worker final asset check failed: {log.name}")
            finally:
                parent.close()
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()


@contextmanager
def server_socket():
    a,b=socket.socketpair()
    try:yield a,b
    finally:a.close();b.close()


def equivalent(a,b):
    ca,cb=(read(x/"configuration.json") for x in (a,b))
    if any(ca[k]!=cb[k] for k in ("conditions","initial_rng","language","start_state")):
        raise ValueError("restart conditions differ")
    def events(ep):
        return [{k:v for k,v in json.loads(line).items() if k!="rtt_s"}
                for line in (ep/"events.jsonl").read_text().splitlines()]
    if events(a)!=events(b):raise ValueError("restart/capture trajectory differs")
    files=sorted((a/"model").glob("*.npz"))
    if [x.name for x in files]!=sorted(x.name for x in (b/"model").glob("*.npz")):
        raise ValueError("restart request count")
    for file in files:
        other=b/"model"/file.name
        with np.load(file,allow_pickle=False) as x,np.load(other,allow_pickle=False) as y:
            if set(x)!=set(y):raise ValueError("restart fields")
            for k in x:identical(x[k],y[k],k)
        if ca["model"]=="gr00t_n16":
            trace=f"gr00t-{file.stem}.json"
            if read(a/trace)!=read(b/trace):raise ValueError("effective GR00T tensors differ")
        left,right=(read(f.with_suffix(".json")) for f in (file,other))
        if any(left[k]!=right[k] for k in ("before","after","group","ordinal","role")):
            raise ValueError("restart RNG")


def schedule():
    return [(t,p,"fifo-smoke") for t in (0,6) for p in (0,10,25,50)]+[(t,0,"official-sync") for t in (0,6)]


def run(configpath,out):
    c=read(configpath);m=c["model"]
    home=out/m
    home.mkdir()
    if m=="gr00t_n16":
        from gr00t_probe import fixed_probe
        fixed_probe(configpath,home)
    with (home/"progress.jsonl").open("x") as log:
        def trial(ch,instance,t,p,phase,label,extra=False):
            print(f"{m} {label}",flush=True)
            r=episode(home/label,ch,instance,c,t,p,phase,extra)
            print(json.dumps(dict(case=label,end=r)),file=log,flush=True)
        with server(configpath,home) as (ch,instance):
            for t,p,phase in schedule():
                trial(ch,instance,t,p,phase,f"{phase}-{t}-{p}")
            trial(ch,instance,6,50,"fifo-smoke","extra-capture",True)
            equivalent(home/"fifo-smoke-6-50",home/"extra-capture")
            try:
                episode(home/"interrupted",ch,instance,c,6,50,"fifo-smoke",interrupt=True)
            except InterruptedAttempt:
                pass
            else:
                raise RuntimeError("fault injection did not interrupt")
        with server(configpath,home) as (ch,new):
            if new==instance:raise ValueError("worker did not restart")
            trial(ch,new,6,50,"fifo-smoke","restart")
            equivalent(home/"fifo-smoke-6-50",home/"restart")
            trial(ch,new,0,25,"fifo-smoke","alternate-prefix")
            trial(ch,new,6,50,"fifo-smoke","new-attempt")
            equivalent(home/"fifo-smoke-6-50",home/"new-attempt")
            equivalent(home/"restart",home/"new-attempt")
        output(home/"comparisons.json",dict(restart=True,alternate_prefix=True,extra_capture=True,
               compared_targets=["restart","new-attempt"],prefix_before_restart=[],
               prefix_before_new_attempt=["restart","alternate-prefix"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("config",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    if os.environ.get("SPATIAL10_SUPERVISED")!=str(os.getpgrp()):p.error("use smoke.py")
    run(a.config,a.out)
