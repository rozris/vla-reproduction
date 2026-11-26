#!/usr/bin/env python3
"""Original local evaluator, BF16-only, GPU0, with explicit sub-50ms saturation."""
import argparse, csv, hashlib, json, math, os, signal, statistics, subprocess, sys, time
from pathlib import Path

OLD="382928e52d2b89ee8f7f3eba642d71e60b8e8025"
MODEL="moojink/openvla-7b-oft-finetuned-libero-spatial"
REV="6d0231af0e48c5985f1ff86908f4674b84bc049b"
PAPER={10:223.,25:111.5,50:55.8}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    with p.open("x") as f: json.dump(d,f,indent=2,allow_nan=False)
def rows(p):
    with p.open(newline="") as f: return list(csv.DictReader(f))
def git(repo,*a):
    return subprocess.check_output(["git","-C",str(repo),*a],text=True).strip()
def smi(*a):
    return subprocess.check_output(["nvidia-smi",*a,"--format=csv,noheader,nounits"],text=True)
def guard(uuid,pid=None):
    for row in csv.reader(smi("--query-compute-apps=gpu_uuid,pid").splitlines()):
        if len(row)!=2: raise RuntimeError("Unparseable GPU process list")
        if row[0].strip()==uuid and int(row[1])!=pid:
            raise RuntimeError("Foreign GPU0 process: "+row[1])
def run(cmd,env,cwd,log,uuid):
    guard(uuid)
    with log.open("x") as f:
        print("COMMAND:",cmd,file=f,flush=True)
        p=subprocess.Popen(cmd,env=env,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while p.poll() is None:
                guard(uuid,p.pid)
                time.sleep(2)
            if p.returncode: raise RuntimeError(f"Job failed: {log}, rc={p.returncode}")
            guard(uuid)
        except BaseException:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try: p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL);p.wait()
            raise

def worker(argv):
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    import torch
    from beyond_eval import run_benchmark as b
    from experiments.robot import openvla_utils as u
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Need one visible BF16 GPU")
    cfg0,init0,hf0=b.GenerateConfig,b.initialize_model,u.model_is_on_hf_hub
    def cfg(*a,**kw):
        if kw.get("load_in_4bit") is not True or kw.get("load_in_8bit") is not False:
            raise RuntimeError("Legacy precision anchor differs")
        kw["load_in_4bit"]=False
        return cfg0(*a,**kw)
    def initialize(c):
        if c.pretrained_checkpoint!=MODEL or c.load_in_4bit or c.load_in_8bit:
            raise RuntimeError("Wrong model settings")
        parts=init0(c); model=parts[0]
        if getattr(model,"is_loaded_in_4bit",False) or getattr(model,"is_loaded_in_8bit",False):
            raise RuntimeError("Quantized model")
        dtypes={}
        for name,part in zip(("vla","action_head","proprio_projector"),parts[:3]):
            params=list(part.parameters())
            if not params or params[0].dtype!=torch.bfloat16 or any(p.device.type!="cuda" for p in params):
                raise RuntimeError("Unexpected dtype/device "+name)
            dtypes[name]=sorted({str(p.dtype) for p in params})
        out=Path(argv[argv.index("--output-dir")+1])
        save(out/"bf16_identity.json",dict(model=MODEL,revision=REV,quantized=False,
            component_dtypes=dtypes,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
            compilation="off",legacy_commit=OLD))
        return parts
    b.GenerateConfig=cfg; b.initialize_model=initialize
    # Offline HF-ID path preserves original remote-code behavior rather than
    # invoking local-path loader that rewrites checkpoint configuration.
    u.model_is_on_hf_hub=lambda name: True if str(name)==MODEL else hf0(name)
    sys.argv=["legacy_benchmark",*argv]; b.main()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",required=True,type=Path)
    p.add_argument("--base",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args(); repo=a.repo.resolve(); base=a.base.resolve(); root=a.output.resolve()
    if git(repo,"rev-parse","HEAD")!=OLD or git(repo,"status","--porcelain","--untracked-files=no"):
        raise RuntimeError("Require original clean local snapshot")
    manifest=base/"h100-state/spatial-checkpoint-01.json"; m=json.loads(manifest.read_text())
    if m["model_id"]!=MODEL or m["resolved_revision"]!=REV: raise RuntimeError("Wrong checkpoint")
    tasks=1 if a.smoke else 10; trials=1 if a.smoke else 10
    common=["--suite","libero_spatial","--checkpoint",MODEL,"--timeline","virtual_event","--chunk-size","8",
      "--hold-between","zero_delta","--hold-stall","zero_delta","--step-budget","env","--max-steps","3000",
      "--env-horizon-policy","extend","--observation-mode","native_on_request","--warmup-inferences","1",
      "--stabilize-steps","10","--sensor-latency-ms","2","--extra-transport-ms","0","--seed","7","--no-save-video"]
    plan=dict(source_commit=OLD,precision="bf16",compile="off",gpu=0,tasks=tasks,trials=trials,
      expected_episodes=7*tasks*trials,common_args=common,checkpoint_revision=REV,
      checkpoint_manifest_sha256=sha(manifest),runner_sha256=sha(Path(__file__)),paper_periods_ms=PAPER,
      sub50="requested Eq5 period retained in metadata; effective target=max(50ms,requested); never claim <50ms dispatch",
      note="Historical ZIP identity not independently confirmed; original 50ms scheduler grid retained")
    print(json.dumps(plan,indent=2),flush=True)
    if not a.execute: return
    if os.environ.get("H100_GPU_AUTHORIZED")!="YES": raise RuntimeError("GPU0 allocation required")
    uuid=smi("-i","0","--query-gpu=uuid").strip();guard(uuid)
    root.mkdir(parents=True,exist_ok=False);save(root/"plan.json",plan)
    done=0
    try:
        cache=root/"hf-cache"; modelcache=cache/("models--"+MODEL.replace("/","--"))
        snapshot=modelcache/"snapshots"/REV;snapshot.mkdir(parents=True)
        src=Path(m["snapshot"]).resolve()
        for item in m["files"]:
            rel=Path(item["path"])
            if rel.is_absolute() or ".." in rel.parts:raise RuntimeError("Unsafe manifest")
            origin=src/rel
            if not origin.is_file() or origin.stat().st_size!=item["size"]:raise RuntimeError("Missing checkpoint "+str(origin))
            dest=snapshot/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.symlink_to(origin.resolve())
        (modelcache/"refs").mkdir();(modelcache/"refs/main").write_text(REV)
        cfg=root/"libero-config";cfg.mkdir();l=repo/"LIBERO/libero/libero"
        paths={"benchmark_root":l,"bddl_files":l/"bddl_files","init_states":l/"init_files","assets":l/"assets","datasets":l.parent/"datasets"}
        for k,v in paths.items():
            if k!="datasets" and not v.is_dir():raise RuntimeError("Missing old LIBERO "+str(v))
        (cfg/"config.yaml").write_text(json.dumps({k:str(v) for k,v in paths.items()}))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="0",MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",
          MUJOCO_EGL_DEVICE_ID="0",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONHASHSEED="7",
          PYTHONNOUSERSITE="1",PYTHONPATH=str(repo/"openvla-oft")+":"+str(repo/"LIBERO"),
          HF_HOME=str(root/"hf-home"),HF_MODULES_CACHE=str(root/"hf-modules"),
          HF_HUB_CACHE=str(cache),HUGGINGFACE_HUB_CACHE=str(cache),TRANSFORMERS_CACHE=str(cache),
          LIBERO_CONFIG_PATH=str(cfg))
        py=base/".venv-oft-h100/bin/python";cwd=repo/"openvla-oft"
        def job(name,mode,pct,requested,task=None):
            nonlocal done
            effective=max(50.,requested)
            out=root/name;out.parent.mkdir(parents=True,exist_ok=True)
            print("START",name,"requested",requested,"effective",effective,flush=True)
            cmd=[str(py),"-u",str(Path(__file__).resolve()),"_worker",*common,
              "--mode",mode,"--overlap",str(pct/100),"--control-period-ms",str(effective),
              "--num-tasks",str(tasks if task is None else 1),"--trials",str(trials),"--output-dir",str(out)]
            if task is not None:cmd+=["--task-id",str(task)]
            run(cmd,env,cwd,out.with_suffix(".log"),uuid)
            run([str(py),"-m","beyond_eval.verify_virtual_timing",str(out)],env,cwd,out.with_suffix(".audit.log"),uuid)
            ep=rows(out/"episodes.csv");expected=trials*(tasks if task is None else 1)
            if len(ep)!=expected or len({(r["task_id"],r["trial"]) for r in ep})!=expected:raise RuntimeError("Episode count")
            if not json.loads((out/"virtual_timing_audit.json").read_text())["pass"]:raise RuntimeError("Timing audit")
            if any(abs(float(r["physics_step_ms"])-50)>1e-6 for r in ep):raise RuntimeError("Wrong env timestep")
            if not (out/"bf16_identity.json").is_file():raise RuntimeError("Missing BF16 identity")
            save(out/"period_identity.json",dict(requested_ms=requested,effective_target_ms=effective,saturated=requested<50,
                observed_mean_intervals_ms=[r.get("mean_sim_control_interval_ms") for r in ep]))
            done+=expected
            with (root/"progress.jsonl").open("a") as f:
                f.write(json.dumps(dict(job=name,episodes=expected,completed_total=done,successes=sum(r["success"].lower()=="true" for r in ep)))+"\n")
            return out
        cal=job("calibration","sync",10,50.)
        peaks={}
        for r in rows(cal/"inference_requests.csv"):
            k=(r["task_id"],r["trial"]); v=float(r["virtual_observation_to_ready_ms"])
            if not math.isfinite(v) or v<=0:raise RuntimeError("Invalid RTT")
            peaks[k]=max(peaks.get(k,0.),v)
        if set(peaks)!={(r["task_id"],r["trial"]) for r in rows(cal/"episodes.csv")}:raise RuntimeError("Calibration coverage")
        rtt=statistics.fmean(peaks.values()); periods={p:1.5*rtt/math.ceil(8*p/100) for p in PAPER}
        save(root/"calibration.json",dict(rtt_max_ms=rtt,per_episode_maxima_ms=list(peaks.values()),periods_ms=periods))
        for label,ps in [("h100_eq5",periods),("paper4090",PAPER)]:
            for pct,period in ps.items():
                for task in range(tasks):job(f"{label}_p{pct}/task_{task:02d}","async",pct,period,task)
        save(root/"result.json",dict(completed=True,episodes=done))
    except BaseException as e:
        save(root/"result.json",dict(completed=False,episodes=done,error=str(e)));raise

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="_worker":worker(sys.argv[2:])
    else:main()
