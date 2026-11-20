#!/usr/bin/env python3
"""Four paired, 10-trial hold-semantics diagnoses before an overlap sweep.

Requires the pinned H100 runner. Operates only on a new evaluator overlay.
All original source and GitHub main branch are left untouched.
"""
from __future__ import annotations
import argparse, csv, datetime, json, math, os, statistics, subprocess, sys
from pathlib import Path
import run_sweep as core

GPU_UUID={
    0:"GPU-42b71344-e33b-7098-6a17-316832e40bd3",
    1:"GPU-b0d51d59-4a63-409b-02d3-43791d745be3",
}
# Between-control hold, stall hold; both factors are independent.
CONDITIONS=[
    ("target_target","hold_target","hold_target"),
    ("target_zero","hold_target","zero_delta"),
    ("zero_target","zero_delta","hold_target"),
    ("zero_zero","zero_delta","zero_delta"),
]
def patch_diagnostic_trace(overlay):
    """Record EEF and OSC goal at each control dispatch and one env tick later.

    Not a full physical trajectory: sampled at dispatches, no extra cameras.
    """
    file=Path(overlay)/"beyond_eval/virtual_controller.py"
    src=file.read_text()
    edits=[
      ("def _avg(values) -> float:",
       "def _diag_vector(x):\n"
       "    return [] if x is None else np.asarray(x, dtype=float).reshape(-1).tolist()\n\n"
       "def _avg(values) -> float:"),
      ("                    'applied_action': action.tolist(),",
       "                    'applied_action': action.tolist(),\n"
       "                    'diagnostic_eef_before': _diag_vector(latest_obs.get('robot0_eef_pos')),\n"
       "                    'diagnostic_osc_goal_before': _diag_vector(getattr(core.robots[0].controller, 'goal_pos', None)),"),
      ("            env_wall_ms.append((step_end - step_start) * 1000.)",
       "            env_wall_ms.append((step_end - step_start) * 1000.)\n"
       "            if actions and actions[-1]['physics_step'] == physics_steps:\n"
       "                actions[-1]['diagnostic_eef_after_tick'] = _diag_vector(latest_obs.get('robot0_eef_pos'))\n"
       "                actions[-1]['diagnostic_osc_goal_after_tick'] = _diag_vector(getattr(core.robots[0].controller, 'goal_pos', None))"),
    ]
    for before,after in edits:
        count=src.count(before)
        if count!=1:raise RuntimeError("Diagnostic source anchor mismatch: "+str(file)+" count="+str(count))
        src=src.replace(before,after,1)
    file.write_text(src)
    subprocess.run([sys.executable,"-m","py_compile",str(file)],check=True)
def vector(row,key):
    value=row.get(key,"")
    if not value:return None
    try:
        x=json.loads(value)
        if isinstance(x,list) and len(x)==3 and all(isinstance(y,(int,float)) for y in x):return x
    except (ValueError,TypeError):pass
    return None
def distance(a,b):
    return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))
def mean_or_blank(values):
    return round(statistics.mean(values),6) if values else ""
def p95_or_blank(values):
    if not values:return ""
    vals=sorted(values); idx=(len(vals)-1)*.95; lo=math.floor(idx); hi=math.ceil(idx)
    return round(vals[lo]+(vals[hi]-vals[lo])*(idx-lo),6)
def summary(batch,trials):
    out=[]
    for name,between,stall in CONDITIONS:
        folder=batch/"conditions"/name
        epath=folder/"episodes.csv"
        if not epath.exists():continue
        episodes=core.rows(epath)
        traces=core.rows(folder/"action_trace.csv")
        reqs=core.rows(folder/"inference_requests.csv")
        cfg=json.loads((folder/"configuration.json").read_text())
        assert cfg["hold_between"]==between and cfg["hold_stall"]==stall
        per_trial=[]
        for episode in episodes:
            t=int(episode["trial"])
            a=[r for r in traces if int(r["trial"])==t]
            q=[r for r in reqs if int(r["trial"])==t]
            moved=[]; target_jumps=[]
            for prev,curr in zip(a,a[1:]):
                p1=vector(prev,"diagnostic_eef_before");p2=vector(curr,"diagnostic_eef_before")
                if p1 is not None and p2 is not None:moved.append(distance(p1,p2))
            for row in a:
                g1=vector(row,"diagnostic_osc_goal_before")
                g2=vector(row,"diagnostic_osc_goal_after_tick")
                if g1 is not None and g2 is not None:target_jumps.append(distance(g1,g2))
            rtts=[float(x["virtual_observation_to_ready_ms"]) for x in q if x["virtual_observation_to_ready_ms"]]
            record={
                "condition":name,"trial":t,"success":core.is_success(episode),
                "termination_reason":episode["termination_reason"],
                "virtual_episode_sec":episode["virtual_episode_sec"],
                "policy_actions":episode["policy_actions"],
                "stalls":episode["stalled_control_opportunities"],
                "interstitial_zero_ticks":episode["interstitial_zero_delta_ticks"],
                "interstitial_target_ticks":episode["interstitial_hold_target_ticks"],
                "stall_zero_ticks":episode["stall_zero_delta_ticks"],
                "stall_target_ticks":episode["stall_hold_target_ticks"],
                "mean_staleness_ms":episode["mean_staleness_ms"],
                "inference_requests":len(rtts),
                "mean_rtt_ms":mean_or_blank(rtts),"p95_rtt_ms":p95_or_blank(rtts),
                "eef_sampled_control_distance_m":round(sum(moved),5) if moved else "",
                "eef_control_sample_count":len(moved),
                "mean_goal_change_at_dispatch_m":mean_or_blank(target_jumps),
                "goal_change_sample_count":len(target_jumps),
            }
            per_trial.append(record);out.append(record)
        success=sum(core.is_success(e) for e in episodes)
        core.event(batch,"diagnostic_condition_summary",condition=name,successes=success,episodes=len(episodes))
        core.log("SUMMARY "+name+": "+str(success)+"/"+str(len(episodes))+" successes")
    if out:
        f=batch/"paired_trial_diagnostics.csv"
        with f.open("w",newline="",encoding="utf-8") as h:
            w=csv.DictWriter(h,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    successes={}
    for name,_,_ in CONDITIONS:
        r=[e for e in out if e["condition"]==name]
        if r:successes[name]=[e["trial"] for e in r if e["success"]]
    (batch/"paired_successes.json").write_text(json.dumps(successes,indent=2)+"\n")
    return successes
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--trials",type=int,default=10,help="Same Task0 initial states in every hold condition")
    p.add_argument("--gpu",type=int,choices=(0,1),default=0)
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    if not 1<=args.trials<=10:p.error("trials 1..10 only")
    core.log("PLAN: BF16 Task0 "+str(len(CONDITIONS))+" hold conditions x "+str(args.trials)+" trials = "+str(4*args.trials)+" episodes")
    if args.dry_run:return
    if os.environ.get("H100_GPU_AUTHORIZED")!="YES":
        raise SystemExit("Explicit lab GPU allocation approval required.")
    if core.port_open():raise RuntimeError("Port 8000 busy; stop OWN previous BF16 server first")
    # Existing runner's default is GPU1. Override every GPU-local setting for this isolated run.
    core.GPU=args.gpu
    core.UUID=GPU_UUID[args.gpu]
    core.gpu_state() # refuse unexpected identity
    commit=subprocess.check_output(["git","-C",str(core.REPO),"rev-parse","HEAD"],text=True).strip()
    if commit!=core.PIN:raise RuntimeError("Source revision mismatch: "+commit)
    core.RUNS.mkdir(parents=True,exist_ok=True)
    timestamp=datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    batch=core.RUNS/("bf16-hold-diagnostic-"+timestamp+"-gpu"+str(args.gpu))
    batch.mkdir()
    run=core.Sweep(batch,args)
    run.modelenv["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    run.simenv["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    run.simenv["MUJOCO_EGL_DEVICE_ID"]=str(args.gpu)
    core.build(core.REPO,run.overlay)
    patch_diagnostic_trace(run.overlay)
    core.atomic(batch/"diagnostic_plan.json",{
        "source_commit":core.PIN,"gpu":args.gpu,"precision":"bf16",
        "suite":"libero_spatial","task_id":0,"trials":args.trials,
        "conditions":CONDITIONS,"mode":"sync","control_period_ms":50,
        "env_step_ms":2,"step_budget":"control","max_steps":220,
        "note":"Paired initial states, same action budget, detailed EEF/OSC goal at control boundaries",
        "caveat":"Current virtual_event is replayed inference; no wall-clock concurrency"})
    (core.RUNS/"latest-h100-hold-diagnostic.txt").write_text(str(batch)+"\n")
    core.log("OUTPUT "+str(batch))
    try:
        for name,between,stall in CONDITIONS:
            folder=run.job(name,"conditions/"+name,[
                "--task-id","0","--mode","sync","--control-period-ms","50",
                "--inference-clock","replay",
                "--hold-between",between,"--hold-stall",stall])
            summary(batch,args.trials)
        core.event(batch,"all_complete")
        core.log("COMPLETE: "+str(batch))
    finally:
        run.release()
        core.stop_all()
        core.log("Saved to "+str(batch))
if __name__=="__main__":main()
