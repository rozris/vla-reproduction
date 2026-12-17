"""Capacity inspection and supervised, explicitly authorized single-GPU workers."""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
import paths
from batch import check,output
from inventory import read,sha
from beyond_eval.serving.registry import MODELS


def inspect(spec,verify,selected=None):
    if selected=={"oft"}:
        from oft_preflight import preflight
        preflight(spec,verify)
        return {}
    check(set(spec["models"])=={"pi05","gr00t_n16","cosmos_policy"},"three model profiles required")
    estimates={}
    envs=set()
    for model,c in spec["models"].items():
        envs.add(Path(c["python"]).absolute().parent.parent)
        if selected is not None and model not in selected:continue
        check(model==c["model"],"profile identity")
        check(c["upstream_sha"]==MODELS[model].revision,"upstream revision")
        if model=="gr00t_n16" and not Path(c["contracts"]["checkpoint"]).is_file():
            raise ValueError("BLOCKED: reviewed local GR00T checkpoint manifest missing")
        contract=read(c["contracts"]["checkpoint"])
        check(contract["model"]==model and contract["source"] and contract["files"],"checkpoint contract")
        check(not any(Path(k).is_absolute() or ".." in Path(k).parts for k in contract["files"]),"checkpoint filename")
        size=sum(v["bytes"] for v in contract["files"].values())
        check(size>0 and all(isinstance(c.get(k),int) and c[k]>0 for k in ("venv_bytes","trace_budget_bytes")),"capacity estimate missing")
        estimates[model]=dict(source=contract["source"],upstream=MODELS[model].repository,
                              checkpoint_bytes=size,venv_bytes=c["venv_bytes"],trace_budget_bytes=c["trace_budget_bytes"])
        if not verify:continue
        from local_runtime import validate,environment
        validate(c)
        environment(c)
        check(contract["revision"] and contract["reviewed_finetune"] is True,"unreviewed weights")
        if model=="gr00t_n16":
            check(contract.get("embodiment")=="LIBERO_PANDA" and contract.get("release")=="N1.6"
                  and contract.get("finetune_provenance"),"BLOCKED: unidentified GR00T checkpoint")
            review=read(c["gr00t_provenance_review"])
            check(sha(Path(c["gr00t_provenance_review"]))==c["gr00t_review_sha256"] and
                  review["decision"]=="approved LIBERO_PANDA N1.6 fine-tune" and review["reviewer"].strip() and
                  review["checkpoint_manifest_sha256"]==sha(Path(c["contracts"]["checkpoint"])) and
                  review["source"]==contract["source"] and review["revision"]==contract["revision"],
                  "BLOCKED: GR00T checkpoint lacks explicit provenance review")
        root=Path(c["checkpoint_dir"])
        actual={str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
        check(actual==set(contract["files"]),"checkpoint file set changed")
        for k,v in contract["files"].items():
            path=root/k
            check(path.stat().st_size==v["bytes"] and sha(path)==v["sha256"],f"checkpoint changed: {k}")
        for key in ("checkpoint","sampling","normalization","environment_lock"):
            check(sha(Path(c["contracts"][key]))==c["contract_sha256"][key],"contract changed")
        checkout=c["upstream"]
        check(subprocess.check_output(["git","-C",checkout,"rev-parse","HEAD"],text=True).strip()
              ==c["upstream_sha"],"upstream checkout")
        check(not subprocess.check_output(["git","-C",checkout,"status","--porcelain","--untracked-files=no"]),"dirty upstream")
        freeze=subprocess.check_output([c["python"],"-m","pip","freeze","--all"],text=True)
        check(sorted(freeze.splitlines())==sorted(Path(c["contracts"]["environment_lock"]).read_text().splitlines()),
              "environment lock mismatch")
    check(len(envs)==3 and Path(spec["sim_python"]).parent.parent not in envs,"isolated venvs required")
    return estimates


def query(*args,index=0):
    return subprocess.check_output(["nvidia-smi","-i",str(index),*args,"--format=csv,noheader,nounits"],text=True).strip()


def gpu(uuid,own=None,*,index=0):
    check(query("--query-gpu=uuid",index=index)==uuid,"GPU UUID mismatch")
    for row in query("--query-compute-apps=pid",index=index).splitlines():
        try: pgid=os.getpgid(int(row))
        except ProcessLookupError:continue
        check(own is not None and pgid==own,"foreign GPU process")


def supervise(cmd,env,uuid,root,reserved,timeout,budget,*,device=None):
    index=0
    if device is not None:
        from pi_device import discover
        index=device["index"]
        check(device==discover(index,uuid) and env["CUDA_VISIBLE_DEVICES"]==uuid and
              env["CUDA_DEVICE_ORDER"]=="PCI_BUS_ID","supervisor allocation")
    for _ in range(10):
        gpu(uuid,index=index)
        check(int(query("--query-gpu=utilization.gpu",index=index))==0,"GPU is busy")
        time.sleep(1)
    # Pass the supervisor proof in the child, after setsid. No inherited terminal group.
    bootstrap='import os,sys;os.environ["SPATIAL10_SUPERVISED"]=str(os.getpgrp());os.execv(sys.argv[1],sys.argv[1:])'
    started=time.monotonic()
    with (root/"process.log").open("a") as log:
        proc=subprocess.Popen([sys.executable,"-c",bootstrap,*cmd],env=env,start_new_session=True,stdout=log,stderr=log)
        last_size_check=0.0
        try:
            while proc.poll() is None:
                gpu(uuid,proc.pid,index=index)
                check(shutil.disk_usage(root).free>reserved,"insufficient free space")
                check(time.monotonic()-started<timeout,"Smoke timed out")
                if time.monotonic()-last_size_check>=30:
                    used=disk_bytes(root)
                    if "MEASUREMENT_PHASE" in env:
                        print(f"GPU{index} utilization %, used MiB:",query("--query-gpu=utilization.gpu,memory.used",index=index),flush=True)
                    print(f"{env.get('MEASUREMENT_PHASE','Smoke')} running: {time.monotonic()-started:.0f}s, {used}/{budget} bytes; {log.name}",flush=True)
                    check(used<budget,"approved run storage budget reached")
                    last_size_check=time.monotonic()
                time.sleep(2)
            check(proc.returncode==0,f"Smoke exited {proc.returncode}; inspect {log.name}")
        finally:
            for sig in (signal.SIGTERM,signal.SIGKILL):
                try:os.killpg(proc.pid,sig)
                except ProcessLookupError:break
                time.sleep(1)
            proc.wait()


def disk_bytes(path):
    """Best-effort size during concurrent temporary trace cleanup; never hide I/O errors."""
    total = 0
    stack = [os.fspath(path)]
    vanished = (FileNotFoundError, NotADirectoryError)
    while stack:
        current = stack.pop()
        try:
            # Also skip a linked root or a directory replaced since it was queued.
            if os.path.islink(current):
                continue
            with os.scandir(current) as entries:
                while True:
                    try:
                        entry = next(entries)
                    except StopIteration:
                        break
                    except vanished:
                        continue
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except vanished:
                        continue
        except vanished:
            continue
    return total


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["inspect","run"]);p.add_argument("spec",type=Path)
    p.add_argument("--approved-spec-sha256");p.add_argument("--out",type=Path)
    p.add_argument("--only",choices=["pi05","gr00t_n16","cosmos_policy","oft"])
    p.add_argument("--full",action="store_true",help="verify actual files, pins and runtime locks during CPU inspection")
    a=p.parse_args();s=read(a.spec)
    if a.mode=="run":
        check(s.get("approved_scope")== (a.only or "all"),"authorization scope mismatch")
        check(s.get("code_commit")==subprocess.check_output(["git","-C",paths.ROOT,"rev-parse","HEAD"],text=True).strip(),"code revision")
        check(not subprocess.check_output(["git","-C",paths.ROOT,"status","--porcelain"]),"dirty execution tree")
    selected=None if a.only is None else {a.only}
    if a.mode=="run":check(a.approved_spec_sha256==sha(a.spec),"explicit approved spec SHA required")
    estimates=inspect(s,a.full or a.mode=="run",selected)
    print(estimates,flush=True)
    if selected=={"oft"}:
        print(dict(episodes=25 if s.get("alignment_stage")==1 else 14 if s.get("fifo_only") else 72,a1_horizons=[8,12],storage=s.get("storage_estimate"),
                   estimated_episode_wall_s=s.get("estimated_episode_wall_s"),timeout_s=s["timeout_s"]),flush=True)
    if a.mode=="inspect":return
    out=a.out.resolve()
    required=sum(x["trace_budget_bytes"] for x in estimates.values())+(s["oft_trace_budget_bytes"] if a.only in (None,"oft") else 0)
    check(required>0 and s["approved_available_bytes"]>=required and shutil.disk_usage(out.parent).free>=required,"capacity")
    check(type(s["reserve_bytes"]) is int and s["reserve_bytes"]>=0 and
          type(s["timeout_s"]) is int and s["timeout_s"]>0 and s["gpu0_uuid"].startswith("GPU-"),"GPU allocation limits")
    out.mkdir()
    env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="0",LIBERO_CONFIG_PATH=str(Path(s["base"])/"h100-state/libero-config"),PYTHONHASHSEED="7",MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",
             MUJOCO_EGL_DEVICE_ID="0",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_DATASETS_OFFLINE="1",
             PYTHONPATH=os.pathsep.join(map(str,[paths.ROOT/"openvla-oft",paths.ROOT/"LIBERO"])))
    from batch import code
    frozen=out/"approved-profile.json"
    output(frozen,s)
    def stop(signum,frame):raise SystemExit(f"supervisor signal {signum}")
    signal.signal(signal.SIGTERM,stop)
    try:
        for m in ("pi05","gr00t_n16","cosmos_policy"):
            if m not in estimates:continue
            config=out/(m+".json");output(config,s["models"][m])
            supervise([s["sim_python"],paths.HERE/"runtime.py",config,out],env,s["gpu0_uuid"],out,s["reserve_bytes"],s["timeout_s"],required)
        for m in estimates:
            pins={str(f):sha(f) for f in sorted((out/m).rglob("*")) if f.is_file()}
            output(out/(m+"-review.json"),dict(status="awaiting_review",subject=m,code=code(),
                   fifo_smokes=8,artifacts=pins))
        output(out/"new-model-smokes.json",dict(status="completed",models=list(estimates),fifo_smokes=8*len(estimates)))
        if a.only and a.only!="oft":return
        supervise([s["sim_python"],paths.HERE/"oft.py",frozen,out],env,s["gpu0_uuid"],out,s["reserve_bytes"],s["timeout_s"],required)
        model_dirs=set(estimates)
        pins={str(f):sha(f) for f in sorted(out.rglob("*")) if f.is_file()
              and f.relative_to(out).parts[0] not in model_dirs and f.name!="process.log"}
        output(out/"oft-review.json",dict(status="awaiting_review",subject="oft-alignment-1" if s.get("alignment_stage")==1 else "oft",code=code(),artifacts=pins))
        output(out/"smoke-summary.json",dict(status="awaiting_review",fifo_smokes=8*len(estimates),oft_extension=21 if s.get("alignment_stage")==1 else 12 if s.get("fifo_only") else 66,
                                             used_bytes=disk_bytes(out),study_authorized=False))
    except BaseException as e:
        output(out/"invalid.json",dict(reason=repr(e)))
        raise


if __name__=="__main__":main()
