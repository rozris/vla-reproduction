#!/usr/bin/env python3
"""H100 BF16 LIBERO-Spatial: 4 conditions x 3 overlaps; wait for idle GPU.

Only run with explicit lab GPU allocation. This is NOT a cluster scheduler.
"""
import argparse, csv, datetime, json, math, os, signal, socket, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from build_overlay import build, PIN

BASE=Path("/home/natsuki/vla-reproduction")
REPO=BASE/"vla-reproduction-h100-port"
RUNS=BASE/"h100-runs"
GPU=0
GPU_UUIDS={0:"GPU-42b71344-e33b-7098-6a17-316832e40bd3",
           1:"GPU-b0d51d59-4a63-409b-02d3-43791d745be3"}
UUID=GPU_UUIDS[GPU]
PAPER={10:223.0,25:111.5,50:55.8}
OVERLAPS=(10,25,50)
RUNNING=[]
def log(s):
    print("["+datetime.datetime.now().astimezone().isoformat(timespec="seconds")+"] "+s,flush=True)
def atomic(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(p)
def event(batch,kind,**kwargs):
    with (batch/"progress.jsonl").open("a") as f:
        f.write(json.dumps({"at":datetime.datetime.now().isoformat(),"phase":kind,**kwargs},ensure_ascii=False)+"\n")
def stop(p):
    if p is None or p.poll() is not None:return
    try:os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL)
        p.wait()
def stop_all():
    for p in RUNNING[::-1]:stop(p)
def sigstop(sig,frame):
    raise KeyboardInterrupt("signal "+str(sig))
for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
    signal.signal(sig,sigstop)
def gpu_state():
    a=subprocess.run(["nvidia-smi","-i",str(GPU),"--query-gpu=index,uuid,utilization.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True,check=True,timeout=15)
    parts=[v.strip() for v in a.stdout.strip().split(",")]
    if len(parts)!=3 or int(parts[0])!=GPU or parts[1]!=UUID:raise RuntimeError("Unexpected GPU identity or nvidia-smi output: "+a.stdout)
    b=subprocess.run(["nvidia-smi","--query-compute-apps=pid,gpu_uuid","--format=csv,noheader,nounits"],capture_output=True,text=True,check=True,timeout=15)
    pids=set()
    for line in b.stdout.splitlines():
        line=line.strip()
        if not line or line.lower().startswith("no running"):continue
        fields=[x.strip() for x in line.split(",")]
        if len(fields)!=2:raise RuntimeError("Unexpected compute process output "+line)
        if fields[1]==UUID:pids.add(int(fields[0]))
    return int(parts[2]),pids
def idle(seconds=10):
    since=None;notice=0
    while True:
        try:
            usage,pids=gpu_state()
            if usage<=10 and not pids:
                if since is None:
                    since=time.monotonic()
                    log("GPU"+str(GPU)+" <=10% with zero compute PID; starting 10s idle timer")
                if time.monotonic()-since>=seconds:
                    log("GPU"+str(GPU)+" idle window satisfied")
                    return
            else:
                since=None
                if time.monotonic()-notice>60:
                    log("Waiting GPU"+str(GPU)+": util="+str(usage)+"%, compute PIDs="+str(sorted(pids)))
                    notice=time.monotonic()
        except Exception as e:
            since=None
            if time.monotonic()-notice>60:
                log("GPU poll failed, fail-closed: "+str(e))
                notice=time.monotonic()
        time.sleep(1)
def port_open():
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1",8000))==0
def rows(p):
    with Path(p).open(newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def is_success(r):
    return str(r["success"]).lower() in ("true","1","yes")
def avg(rs,key):
    vals=[float(r[key]) for r in rs if r.get(key) not in ("",None)]
    return round(mean(vals),5) if vals else None

class Sweep:
    def __init__(self,batch,args):
        self.batch=batch;self.args=args;self.counter=0;self.server=None
        self.overlay=batch/"overlay"
        self.modelpy=BASE/".venv-oft-h100/bin/python"
        self.simpy=BASE/".venv-libero-h100/bin/python"
        self.state=BASE/"h100-state"
        self.env=os.environ.copy()
        self.env.update(CUDA_VISIBLE_DEVICES=str(GPU),PYTHONHASHSEED="7",
            HF_HOME=str(self.state/"huggingface"),
            LIBERO_CONFIG_PATH=str(self.state/"libero-config"))
        self.simenv=self.env.copy()
        self.simenv.update(MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",MUJOCO_EGL_DEVICE_ID=str(GPU),
            PYTHONPATH=str(self.overlay)+":"+str(REPO/"openvla-oft"))
        self.modelenv=self.env.copy()
        self.modelenv.pop("PYOPENGL_PLATFORM",None)
        self.modelenv["MUJOCO_GL"]="glfw"
        self.rtt=None
    def start(self):
        if port_open():raise RuntimeError("Port 8000 occupied by another server")
        self.counter+=1
        target=self.batch/"model_server"/("start_%03d"%self.counter)
        path=self.batch/"logs"/("server_%03d.log"%self.counter)
        path.parent.mkdir(parents=True,exist_ok=True)
        target.parent.mkdir(parents=True,exist_ok=True)
        cmd=[str(self.modelpy),str(REPO/"tools/h100/serve_oft.py"),
             "--manifest",str(self.state/"spatial-checkpoint-01.json"),
             "--precision","bf16","--gpu-authorized","--seed","7","--port","8000",
             "--output-dir",str(target)]
        with path.open("w") as f:
            self.server=subprocess.Popen(cmd,cwd=REPO,env=self.modelenv,stdout=f,
                                         stderr=subprocess.STDOUT,start_new_session=True)
        RUNNING.append(self.server)
        event(self.batch,"server_started",pid=self.server.pid,log=str(path))
        log("Started BF16 server pid="+str(self.server.pid))
        end=time.monotonic()+900
        while time.monotonic()<end:
            if self.server.poll() is not None:raise RuntimeError("Server died; see "+str(path))
            if port_open() and (target/"policy_metadata.json").exists():
                md=json.loads((target/"policy_metadata.json").read_text())
                if md.get("precision")!="bf16" or md.get("load_in_4bit") is not False:
                    raise RuntimeError("Server precision not BF16")
                return
            time.sleep(2)
        raise TimeoutError("Server startup timeout: "+str(path))
    def release(self):
        stop(self.server);self.server=None
    def ensure(self):
        while True:
            if self.server is None or self.server.poll() is not None:
                self.release();idle()
                self.start()
            try:
                usage,pids=gpu_state()
                other=pids-{self.server.pid}
                if not other:return
                event(self.batch,"gpu_collision",pids=sorted(other))
                log("Foreign compute PID detected: "+str(other)+"; release/requeue")
            except Exception as e:
                log("GPU monitor error; release/requeue: "+str(e))
            self.release()
            time.sleep(5)
    def job(self,jobname,relative,more):
        out=self.batch/relative
        lg=self.batch/"logs"/(jobname+".log")
        lg.parent.mkdir(parents=True,exist_ok=True)
        cmd=[str(self.simpy),"-m","beyond_eval.run_benchmark",
            "--model","openvla_oft","--policy-url","ws://127.0.0.1:8000",
            "--suite","libero_spatial","--seed","7","--chunk-size","8",
            "--timeline","virtual_event","--env-step-ms","2",
            "--hold-between","hold_target","--hold-stall","hold_target",
            "--prefetch-timing","boundary_before_dispatch",
            "--observation-mode","native_on_request","--warmup-inferences","2",
            "--sensor-latency-ms","2","--extra-transport-ms","0",
            "--env-horizon-policy","extend","--step-budget","control",
            "--max-steps","220","--no-save-video",
            "--trials",str(self.args.trials),"--output-dir",str(out)]+more
        for attempt in range(1,101):
            self.ensure()
            if out.exists():
                if (out/"_job_pass.json").exists():return out
                displaced=out.with_name(out.name+".interrupted_"+str(int(time.time()))+"_"+str(attempt))
                out.rename(displaced)
            event(self.batch,"job_started",job=jobname,attempt=attempt,argv=cmd)
            log("RUN "+jobname+" attempt="+str(attempt))
            foreign=None
            with lg.open("a") as f:
                f.write("\n=== attempt "+str(attempt)+" ===\n");f.flush()
                p=subprocess.Popen(cmd,cwd=self.overlay,env=self.simenv,stdout=f,
                    stderr=subprocess.STDOUT,start_new_session=True)
                RUNNING.append(p)
                try:
                    while p.poll() is None:
                        time.sleep(2)
                        try:
                            _,pids=gpu_state()
                            others=pids-{p.pid,self.server.pid}
                            if others:foreign="other GPU processes "+str(others);break
                        except Exception as e:
                            foreign="GPU monitor failure: "+str(e);break
                    if foreign:
                        log("ABORT own evaluation due to "+foreign)
                        event(self.batch,"job_interrupted",job=jobname,reason=foreign)
                        stop(p);self.release()
                        continue
                    if p.returncode!=0:raise RuntimeError(jobname+" failed code "+str(p.returncode)+"; "+str(lg))
                finally:
                    stop(p)
                    RUNNING.remove(p)
            cfg=json.loads((out/"configuration.json").read_text())
            meta=cfg.get("policy_metadata") or {}
            if meta.get("precision")!="bf16" or meta.get("load_in_4bit") is not False:
                raise RuntimeError("Wrong precision for "+jobname)
            ep=rows(out/"episodes.csv")
            if len(ep)!=self.args.trials:raise RuntimeError("Wrong episode count for "+jobname)
            # Verify the final applied period, not just the command-line request.
            expected_period = None
            if "--rtt-max-ms" in more:
                rtt_arg=float(more[more.index("--rtt-max-ms")+1])
                overlap_arg=float(more[more.index("--overlap")+1])
                expected_period=1.5*rtt_arg/math.ceil(8*overlap_arg)
                if abs(float(cfg["rtt_max_ms"])-rtt_arg)>1e-7:
                    raise RuntimeError("RTT override was not recorded")
            elif "--control-period-ms" in more:
                expected_period=float(more[more.index("--control-period-ms")+1])
            if expected_period is None or abs(float(cfg["control_period_ms"])-expected_period)>1e-6:
                raise RuntimeError("Control-period mismatch: requested "+str(expected_period)+" / recorded "+str(cfg["control_period_ms"]))
            expected_between=(more[more.index("--hold-between")+1] if "--hold-between" in more else "hold_target")
            expected_stall=(more[more.index("--hold-stall")+1] if "--hold-stall" in more else "hold_target")
            if cfg["hold_between"]!=expected_between or cfg["hold_stall"]!=expected_stall:
                raise RuntimeError("Hold policy mismatch in "+jobname)
            check=subprocess.run([str(self.simpy),"-m","beyond_eval.verify_virtual_timing",str(out)],
                 cwd=self.overlay,env=self.simenv,capture_output=True,text=True)
            if check.returncode!=0:raise RuntimeError("Timing audit failed "+jobname+": "+check.stdout[-1200:]+check.stderr[-1200:])
            chunks=subprocess.run([sys.executable,str(Path(__file__).with_name("verify_action_chunks.py")),str(out)],
                capture_output=True,text=True)
            if chunks.returncode!=0:
                raise RuntimeError("Action-chunk audit failed "+jobname+": "+chunks.stdout[-1200:]+chunks.stderr[-1200:])
            record={"job":jobname,"episodes":len(ep),"successes":sum(map(is_success,ep)),
                    "control_period_ms":cfg["control_period_ms"],"rtt_max_ms":cfg.get("rtt_max_ms"),
                    "mode":cfg["mode"],"overlap":cfg["overlap"],"inference_clock":cfg["inference_clock"],
                    "hold_between":cfg["hold_between"],"hold_stall":cfg["hold_stall"],
                    "timing_audit":True,"chunk_audit":True}
            atomic(out/"_job_pass.json",record)
            event(self.batch,"job_completed",**record)
            log("DONE "+jobname+": "+str(record["successes"])+"/"+str(len(ep)))
            return out
        raise RuntimeError("Too many GPU collision retries")
    def calibrate(self):
        maxima=[]
        for task in range(self.args.tasks):
            out=self.job("cal_t%02d"%task,"sync_calibration/task_%02d"%task,
                ["--task-id",str(task),"--mode","sync","--control-period-ms","50",
                 "--inference-clock","replay"])
            peaks=defaultdict(float)
            for r in rows(out/"inference_requests.csv"):
                key=(r["task_id"],r["trial"])
                peaks[key]=max(peaks[key],float(r["virtual_observation_to_ready_ms"]))
            if len(peaks)!=self.args.trials:raise RuntimeError("Calibration records missing")
            maxima.extend(peaks.values())
        self.rtt=mean(maxima)
        if not math.isfinite(self.rtt) or self.rtt<=0:raise RuntimeError("Invalid calibrated RTT")
        atomic(self.batch/"calibration.json",{"rttmax_ms":self.rtt,"episodes":len(maxima),
            "calibration_mode":"sync","calibration_hold_between":"hold_target",
            "calibration_hold_stall":"hold_target","calibration_period_ms":50.0,
            "rtt_definition":"mean(each episode max virtual_observation_to_ready_ms)",
            "period_ms":{str(p):1.5*self.rtt/math.ceil(8*p/100) for p in OVERLAPS},
            "per_episode_max_rtt_ms":maxima})
        log("H100 RTTmax="+str(self.rtt)+"ms")
    def summary(self):
        outrows=[]
        for source in ("paper4090","h100cal"):
            for mode in ("zero_delta","freeze"):
                for p in OVERLAPS:
                    group=source+"_"+mode+"_p"+str(p)
                    eps=[]
                    for task in range(self.args.tasks):
                        f=self.batch/"conditions"/group/("task_%02d"%task)/"episodes.csv"
                        if f.exists():eps+=rows(f)
                    if not eps:continue
                    wins=[r for r in eps if is_success(r)]
                    outrows.append({"condition":group,"period_source":source,
                        "inference_clock":mode,"overlap_pct":p,"episodes":len(eps),
                        "successes":len(wins),"success_rate_pct":round(100*len(wins)/len(eps),3),
                        "control_period_ms":avg(eps,"control_period_requested_ms"),
                        "mean_inference_ms":avg(eps,"mean_inference_ms"),
                        "mean_staleness_ms":avg(eps,"mean_staleness_ms"),
                        "mean_stalls":avg(eps,"stalled_control_opportunities"),
                        "mean_successful_virtual_sec":avg(wins,"virtual_task_sec"),
                        "hold_between":"hold_target",
                        "hold_stall":"zero_delta" if mode=="zero_delta" else "hold_target",
                        "complete":len(eps)==self.args.tasks*self.args.trials})
        if outrows:
            f=self.batch/"comparison_summary.csv"
            with f.open("w",newline="") as h:
                w=csv.DictWriter(h,fieldnames=list(outrows[0]));w.writeheader();w.writerows(outrows)
    def sweep(self):
        for p in OVERLAPS:
            for source in ("paper4090","h100cal"):
                period=PAPER[p] if source=="paper4090" else 1.5*self.rtt/math.ceil(8*p/100)
                for treatment in ("zero_delta","freeze"):
                    name=source+"_"+treatment+"_p"+str(p)
                    for task in range(self.args.tasks):
                        period_arg=(["--control-period-ms",str(period)] if source=="paper4090"
                                    else ["--rtt-max-ms",str(self.rtt)])
                        hold_stall=("zero_delta" if treatment=="zero_delta" else "hold_target")
                        self.job(name+"_t%02d"%task,"conditions/"+name+"/task_%02d"%task,
                            ["--task-id",str(task),"--mode","async","--overlap",str(p/100),
                             *period_arg,"--hold-between","hold_target",
                             "--hold-stall",hold_stall,
                             "--inference-clock","freeze" if treatment=="freeze" else "replay"])
                        self.summary()
        event(self.batch,"all_complete")
        log("ALL COMPLETE")
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tasks",type=int,default=10)
    p.add_argument("--trials",type=int,default=5)
    p.add_argument("--gpu",type=int,default=0,choices=(0,1),
                   help="Authorized physical GPU index (0 or 1)")
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    if not (1<=args.tasks<=10 and 1<=args.trials<=10):p.error("Tasks and trials must be 1..10")
    log("PLAN: "+str(args.tasks)+" tasks x "+str(args.trials)+" trials; total="+str(13*args.tasks*args.trials)+" episodes")
    if args.dry_run:return
    global GPU,UUID
    GPU=args.gpu
    UUID=GPU_UUIDS[GPU]
    if os.environ.get("H100_GPU_AUTHORIZED")!="YES":
        raise SystemExit("GPU allocation approval required (H100_GPU_AUTHORIZED=YES)")
    if port_open():raise RuntimeError("Port 8000 occupied; stop previous OWN server first")
    import subprocess as sp
    commit=sp.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip()
    if commit!=PIN:raise RuntimeError("Source repo changed; expected "+PIN+" found "+commit)
    if not (BASE/".venv-oft-h100/bin/python").exists():raise RuntimeError("Missing model venv")
    if not (BASE/".venv-libero-h100/bin/python").exists():raise RuntimeError("Missing sim venv")
    if not (BASE/"h100-state/spatial-checkpoint-01.json").exists():raise RuntimeError("Missing checkpoint manifest")
    gpu_state()
    RUNS.mkdir(parents=True,exist_ok=True)
    batch=RUNS/("bf16-4patterns-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+str(os.getpid()))
    batch.mkdir()
    s=Sweep(batch,args)
    build(REPO,s.overlay)
    contract=subprocess.run([str(s.simpy),str(Path(__file__).with_name("verify_controller_contract.py"))],
                            capture_output=True,text=True)
    if contract.returncode!=0:
        raise RuntimeError("GPU-free 8-action contract test failed: "+contract.stdout[-1500:]+contract.stderr[-1500:])
    atomic(batch/"controller_contract.json",json.loads(contract.stdout))
    log("PASS: 8-action queue and calibrated control-period preflight")
    atomic(batch/"experiment_plan.json",{
        "source_commit":PIN,"precision":"bf16","quantized":False,
        "suite":"libero_spatial","tasks":args.tasks,"trials":args.trials,
        "periods_paper4090_ms":PAPER,"overlaps_pct":OVERLAPS,
        "gpu_index":GPU,"gpu_uuid":UUID,"chunk_size":8,
        "hold_between":"hold_target",
        "stall_zero_delta":"zero_delta at action-queue stall only; target held between control deadlines",
        "calibration":"sync 50ms target/target; mean per-episode max RTT; Eq.5 scheduler",
        "replay":"Measured inference replayed on virtual clock; zero_delta only at stall boundaries",
        "freeze":"Counterfactual no virtual time advance during model inference; hold_target at stall boundaries",
        "warning":"Not literal paper runtime; GPU must be formally allocated. Complete 8-action chunks are expected unless success/budget interrupts."})
    (RUNS/"latest-h100-4patterns.txt").write_text(str(batch)+"\n")
    log("OUTPUT "+str(batch))
    try:
        s.calibrate()
        s.sweep()
    finally:
        s.release()
        stop_all()
        log("RESULT "+str(batch))
if __name__=="__main__":main()
