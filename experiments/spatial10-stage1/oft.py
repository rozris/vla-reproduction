"""A1 replay, Task 0/1/6 extension Smoke and no-encoder capture regressions."""
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import paths
from inventory import read,sha
from batch import output,check
from evidence import identical
from a1_bridge import compare
from oft_preflight import groups,port_check,stop_server,validate_plan,corpus_files


def rows(path):
    with path.open() as f:return list(csv.DictReader(f))


def request_count(ep, horizon):
    trace = ep / "trace"
    terminal, = rows(trace / "episodes.csv")
    requests = rows(trace / "inference_requests.csv")
    count = len(requests)
    check(count > 0 and [int(r["request_id"]) for r in requests] == list(range(1, count + 1)),
          "request CSV order")
    check(horizon in (8, 12), "unknown OFT horizon")
    if horizon == 12 or "issued_requests" in terminal:
        check(terminal.get("issued_requests") == str(count), "issued_requests differs from request CSV")
    capture_counts(requests, int(terminal["policy_actions"]), read(ep/"configuration.json")["overlap_pct"])
    return count


def compare_capture(a,b,future):
    if future:
        for name in ("reason","applied","issued","used_requests","physical_s","virtual_s"):
            check(read(a/"episode.json")[name]==read(b/"episode.json")[name],"future terminal")
        def trajectory(ep):
            events=[json.loads(x) for x in (ep/"events.jsonl").read_text().splitlines()]
            return [{k:v for k,v in x.items() if k in ("kind","n","rid","index","action","state","success","expected","actual","exact")}
                    for x in events if x["kind"] in ("action_begin","action_end","live_forecast_match")]
        check(trajectory(a)==trajectory(b),"capture trajectory")
    else:
        def trajectory(ep):
            return [[r[k] for k in ("request_id","action_index","applied","state_before","state_after","success")]
                    for r in rows(ep/"trace/action_trace.csv")]
        check(trajectory(a)==trajectory(b),"capture trajectory")
    horizon=read(a/"configuration.json")["policy_metadata"]["chunk_size"]
    check(horizon==read(b/"configuration.json")["policy_metadata"]["chunk_size"],"capture horizon")
    if not future:
        check(request_count(a,horizon)==request_count(b,horizon),"capture request count")
        ea,eb=(rows(ep/"trace/episodes.csv")[0] for ep in (a,b))
        for key in ("success","termination_reason","policy_actions","physics_elapsed_sec"):
            check(ea[key]==eb[key],"capture terminal "+key)
    def payloads(ep):
        data={str(x.relative_to(ep)):x for x in ep.rglob("*.npz")}
        cfg=read(ep/"configuration.json")
        session=ep.parent/"model/requests"/cfg["policy_metadata"]["trace_session"]
        count=(read(ep/"episode.json")["issued"] if future else len(rows(ep/"trace/inference_requests.csv")))+2
        check(session.resolve().parent==(ep.parent/"model/requests").resolve() and
              {x.name for x in session.glob("*.npz")}=={f"{i:05d}.npz" for i in range(1,count+1)},
              "capture request session inventory")
        data.update({"model/"+x.name:x for x in session.glob("*.npz")})
        return data
    left,right=payloads(a),payloads(b)
    check(left and left.keys()==right.keys(),"capture payloads")
    for k in left:
        with np.load(left[k],allow_pickle=False) as x,np.load(right[k],allow_pickle=False) as y:
            check(set(x)==set(y),"capture fields")
            for field in x: identical(x[field],y[field],field)
        if k.startswith("model/"):
            ma,mb=(read(path.with_suffix(".json")) for path in (left[k],right[k]))
            fields = ["request_id","task","signature","obs_hash"]
            if horizon == 12:
                fields.append("action_hidden_shape")
            for key in fields:
                check(ma[key]==mb[key],"effective capture metadata "+key)


def capture_counts(requests,n,p):
    expected=[0]+list(range(8-(8*p+99)//100,n,8))
    check([int(r["capture_count"]) for r in requests]==expected,"missing, extra or misplaced request")


def prefix(root,task):
    from evidence import ninth
    episodes=[root/f"task{task}-trial0-p{p}-{policy}" for p,policy in
              ((0,"fifo_full"),(50,"fifo_full"),(50,"align12"))]
    trajectories=[]
    second=[]
    ninth_results=[]
    for i,ep in enumerate(episodes):
        trace=ep/"trace"
        acts=rows(trace/"action_trace.csv")
        requests=rows(trace/"inference_requests.csv")
        capture_counts(requests,len(acts),0 if i==0 else 50)
        cfg=read(ep/"configuration.json")
        identity=(cfg["initial_state_sha"],cfg["start_integration_sha"],requests[0]["snapshot_sha256"])
        trajectories.append((identity,[(r["applied"],r["state_before"],r["state_after"],r["success"]) for r in acts[:8]]))
        if i==0: continue
        archive=None
        if len(requests)>1:
            check(int(requests[1]["capture_count"])==4,"expected S4")
            with np.load((trace/requests[1]["model_trace"]).with_suffix(".npz"),allow_pickle=False) as z: archive=dict(z)
            with np.load(trace/requests[1]["snapshot"],allow_pickle=False) as z:
                archive.update({"obs/"+k:z[k] for k in z})
        second.append(archive)
        last,=rows(trace/"episodes.csv")
        ninth_results.append(ninth([dict(start_n=int(r["start_n"]),end_n=int(r["end_n"]),rid=int(r["request_id"]),
                    index=int(r["generated_index0"]),action=np.asarray(json.loads(r["applied"])),
                    success=r["success"]=="True") for r in acts],
              archive["canonical"] if archive else None,"fifo" if i==1 else "align12",
              dict(reason=last["termination_reason"],applied=int(last["policy_actions"]))))
    check(trajectories.count(trajectories[0])==3,"H12 first8/terminal")
    x,y=second
    check((x is None)==(y is None),"S4 missing")
    if x is not None:
        check(set(x)==set(y),"S4 fields")
        for k in x:identical(x[k],y[k],k)


    return dict(task=task,first_actions=len(trajectories[0][1]),s4_available=x is not None,
                ninth_fifo=ninth_results[0],ninth_align=ninth_results[1])


def video_free(ep):
    check(not (ep/"invalid.json").exists() and not any(ep.rglob("*.mp4")), "invalid or encoded episode")


def gripper_check(ep,future,horizon):
    cfg=read(ep/"configuration.json")
    md=cfg["policy_metadata"]
    check(not cfg.get("fixture") and not md.get("synthetic_fixture") and md["chunk_size"]==horizon,"real OFT horizon")
    folder=ep.parent/"model/requests"
    session=folder/md["trace_session"]
    check(session.resolve().parent==folder.resolve(),"wire session path")
    issued=read(ep/"episode.json")["issued"] if future else request_count(ep,horizon)
    check({p.stem for p in session.glob("*.npz")}=={f"{i:05d}" for i in range(1,issued+3)},"wire session count")
    for i in range(1,issued+3):
        path=session/f"{i:05d}.npz"
        rec=read(path.with_suffix(".json"))
        check(rec["session"]==md["trace_session"] and rec["request_id"]==i and sha(path)==rec["sha256"], "wire identity")
        with np.load(path,allow_pickle=False) as z:
            raw=z["raw"]
            cmd=z["canonical"]
            check(raw.shape==cmd.shape==(horizon,7) and np.isfinite(raw).all(),"raw OFT shape")
            expected=raw.copy()
            expected[:,-1]=-np.sign(2*raw[:,-1]-1)
            identical(expected.astype(cmd.dtype),cmd,"OFT canonical gripper and motion")


def run(spec,out):
    e=paths.ROOT/"experiments";ext=e/"extended-horizon-fifo"
    base=Path(spec["base"]); sim=spec["sim_python"]; oft=spec["oft_python"]
    manifest=base/"h100-state/spatial-checkpoint-01.json"
    a1=out/"a1";a1.mkdir()
    old=Path(spec["old_a1"])
    source_pins=corpus_files(old/"corpus.json")
    shutil.copyfile(old/"corpus.json",a1/"corpus.json")
    modelenv=dict(os.environ,MUJOCO_GL="glfw")
    modelenv.update(OFT_NVIDIA_SMI=shutil.which("nvidia-smi"),PATH=str(paths.HERE/"oft-gpu0-bin")+os.pathsep+os.environ["PATH"])
    modelenv.pop("PYOPENGL_PLATFORM",None)
    child=paths.HERE/"oft_child.py"
    common=["--base",base,"--a1",a1]
    progress=[]
    fifo_only=spec.get("fifo_only",False)
    alignment=spec.get("alignment_stage")==1
    cells,pairs_count=(12,2) if fifo_only else (21,4) if alignment else (66,6)
    for family,mode,p,d in groups():
        if (fifo_only or alignment) and family=="future":continue
        root=out/f"{family}-{mode}-{p}-{d}";root.mkdir()
        subprocess.run([sim,child,"plan",family,root,*common,"--predictor",mode,"--p",str(p),"--delta",str(d)],check=True)
        plan=root/"plan.json"
        validate_plan(read(plan),family,mode,p,d)
        port_check()
        if family=="h12":
            for h in (8,12):
                subprocess.run([oft,ext/"serve.py","--plan",plan,"--manifest",manifest,"--output-dir",a1/f"h{h}",
                                "--gpu-authorized","--load-only","--corpus",a1/"corpus.json","--horizon",str(h)],
                               env=modelenv,cwd=paths.ROOT,check=True)
            output(out/"a1-bridge.json",compare(old,a1,Path(spec["old_h12_tree"]),Path(spec["old_a1_plan"]),plan))
            if fifo_only:continue
        attempt=root/"attempt";attempt.mkdir()
        script={"h8":e/"simplified-time-control/model_trace.py","h12":ext/"serve.py",
                "future":e/"short-p50-alignment/serve.py"}[family]
        args=[] if family=="h8" else ["--plan",plan]
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1",8765))==0:raise RuntimeError("port 8765 busy")
        with (attempt/"server.log").open("x") as f:
            srv=subprocess.Popen([oft,script,*args,"--manifest",manifest,"--precision","bf16","--gpu-authorized",
                                  "--port","8765","--output-dir",attempt/"model"],cwd=paths.ROOT,env=modelenv,stdout=f,stderr=f)
            try:
                deadline=time.monotonic()+900
                while True:
                    if srv.poll() is not None or time.monotonic()>deadline:raise RuntimeError("OFT startup: "+str(f.name))
                    with socket.socket() as sock:
                        if (attempt/"model/policy_metadata.json").exists() and sock.connect_ex(("127.0.0.1",8765))==0:break
                    time.sleep(1)
                startup=read(attempt/"model/policy_metadata.json")
                ref=read(a1/("h12" if family=="h12" else "h8")/"policy_metadata.json")
                for key in ("model_id","checkpoint_revision","checkpoint_manifest_sha256","component_dtypes","unnorm_key",
                            "precision","quantization_config","load_in_4bit","numeric_settings","attention_implementation","chunk_size"):
                    check(startup[key]==ref[key],"server/A1 "+key)
                pairs={"h8":[(i,"fifo_full") for i in (0,10,25,50)],
                       "h12":[(0,"fifo_full"),(50,"fifo_full"),(50,"align12")],"future":[(p,mode)]}[family]
                for task in (0,1,6):
                    for overlap,policy in pairs:
                        ep=attempt/f"task{task}-trial0-p{overlap}-{policy}"
                        cmd=[sim,child,"episode",family,root,"--task",str(task),"--policy",policy,"--p",str(overlap),"--folder"]
                        subprocess.run([*cmd,ep],check=True)
                        video_free(ep)
                        gripper_check(ep,family=="future",12 if family=="h12" else 8)
                        progress.append(str(ep.relative_to(out)))
                        if task in (0,6) and overlap==50 and policy in ("fifo_full","oracle"):
                            keep=attempt/(ep.name+"-keep")
                            subprocess.run([*cmd,keep,"--keep"],check=True)
                            video_free(keep)
                            compare_capture(ep,keep,family=="future")
                            output(keep/"capture-comparison.json",dict(status="PASS",omit=ep.name,keep=keep.name))
                            progress.append(str(keep.relative_to(out)))
                        if family=="future" and policy=="oracle":
                            from bridge import records,compare_trials
                            sync=out/"h8-fifo-0-0"/"attempt"/f"task{task}-trial0-p0-fifo_full"
                            compare_trials(records(sync,False,"oft-h8"),records(ep,True,"oft-h8"))
                            output(ep/"oracle-sync.json",dict(status="PASS",sync=str(sync.relative_to(out)),oracle=ep.name))
                        print("audited",len(progress),"/",cells+pairs_count,ep,flush=True)
                    if family=="h12":output(attempt/f"prefix-{task}.json",prefix(attempt,task))
            finally:
                stop_server(srv, timeout=30)
    check(len(set(progress))==(cells+pairs_count) and corpus_files(old/"corpus.json")==source_pins,"Smoke evidence")
    output(out/"oft-complete.json",dict(extension_cells=cells,capture_pairs=pairs_count,a1_horizons=[8,12],episodes=progress))


if __name__=="__main__":
    if os.environ.get("SPATIAL10_SUPERVISED")!=str(os.getpgrp()):sys.exit("use smoke.py")
    run(read(sys.argv[1]),Path(sys.argv[2]))
