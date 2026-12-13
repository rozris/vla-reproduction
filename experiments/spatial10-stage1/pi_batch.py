"""Approved, sequential K8 measurement. The H10, H12 and Future ledgers are disjoint."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import uuid

import paths
import pi_device as hw
from egl_check import gate as egl_gate
from alignment_design import PI,stage_rows
from batch import check,code,output,artifacts
from inventory import read,sha
from oft_preflight import UUID
from priority_plan import initial_states,validate_pi
from priority_runner import signature,verify_pins,lease_watch,launchable
from priority_evidence import metrics
from smoke import inspect,supervise,disk_bytes
from verify import verify_episode

BASE=Path.home()/"vla-reproduction"
RUNS=BASE/"h100-runs"
HERE=Path(__file__).resolve()
COUNTS={"h10":400,"h12":300,"future":1500}


def selected(part,states,pins):
    rows=stage_rows(4 if part=="future" else 2,states,{PI:pins})
    rows=[r for r in rows if r["conditions"]["H"]==(12 if part=="h12" else 10)]
    for row in rows:
        c=row["conditions"]
        if c["policy"]=="align12":
            from design import digest
            row["requires"]=[digest(dict(c,policy="fifo"))]
    check(len(rows)==COUNTS[part],"stage size")
    return rows


def validate(root):
    p=read(root/"plan.json")
    check(p["code"]==code() and p["gpu"]==p["allocation"]["uuid"] and p["profile_sha"]==sha(root/"profile.json"),"plan provenance")
    profile=read(root/"profile.json")
    check(profile["code_commit"]==p["code"]["commit"] and profile["gpu0_uuid"]==UUID,"profile revision")
    c=profile["models"][PI]
    check(c["allocation"]==p["allocation"]==read(root.parent/"allocation.json")["device"],"allocation drift")
    if p["allocation"]["index"]==1:
        check(p["egl"]==egl_gate(root.parent,p["allocation"]),"EGL evidence drift")
    check(p["compatibility"]==sha(root.parent/"compatibility-proof.json"),"GPU compatibility drift")
    artifacts(read(root.parent/"compatibility-proof.json"))
    check(c["alignment_k8"] and c["generation_horizon"]==(12 if p["part"]=="h12" else 10),"H/K")
    check(p["source_profile"]==sha(RUNS/"priority-YJaBCiNJ/pi-smoke/approved-profile.json"),"profile drift")
    if p["part"]=="h12":
        proof=root.parent/"probe-proof.json"
        check(p["technical"]==sha(proof),"H12 evidence changed")
        artifacts(read(proof))
        manifest=read(root.parent/"tuning/manifest.json")
        tune=c["runtime_assets"]["autotuning"]
        flags=shlex.split(c["runtime_env"]["XLA_FLAGS"])
        check([x for x in flags if x.startswith("--xla_gpu_load_autotune_results_from=")]==
              ["--xla_gpu_load_autotune_results_from="+tune["path"]] and
              any(x in ("--xla_gpu_require_complete_aot_autotune_results","--xla_gpu_require_complete_aot_autotune_results=true",
                        "--xla_gpu_require_complete_aot_autotune_results=1") for x in flags),"H12 strict reuse")
        check(tune=={k:manifest[k] for k in tune} and sha(tune["path"])==tune["sha256"],"H12 autotuning mismatch")
    if p["part"]!="h12" and read(root.parent/"allocation.json")["retune"]:
        tune=c["runtime_assets"]["autotuning"]
        m=read(root.parent/"h10-tuning/manifest.json")
        check(m["allocation"]==p["allocation"] and tune=={k:m[k] for k in ("path","bytes","sha256")}
              and sha(tune["path"])==tune["sha256"],"H10 dedicated autotuning")
    check(p["cells"]==selected(p["part"],p["states"],c["contract_sha256"]),"canonical plan")
    return p,profile


def approved(root):
    p,profile=validate(root)
    check(read(root/"approval.json")==dict(plan=sha(root/"plan.json"),decision="yes"),"plan approval")
    return p,profile


def journal(root,event,**fields):
    with (root/"progress.jsonl").open("a") as stream:
        print(json.dumps(dict(time=time.time(),event=event,**fields)),file=stream,flush=True)


def approval(path,values):
    if path.exists():
        check(read(path)==values,"approval differs")
        return
    print(json.dumps(values,indent=2),flush=True)
    check(input("Approve this exact scope? yes/no ").strip()=="yes","approval declined")
    output(path,values)


def planned_profile(root,part,device,*,verify_assets=True):
    source=RUNS/"priority-YJaBCiNJ/pi-smoke"
    profile=read(source/"approved-profile.json")
    profile["code_commit"]=code()["commit"]
    c=profile["models"][PI]
    if verify_assets:
        inspect(profile,True,{PI})
        validate_pi(c)
    check(profile["gpu0_uuid"]==UUID and c["priority_pi"],"pi profile")
    c.update(alignment_k8=True,generation_horizon=12 if part=="h12" else 10)
    c["allocation"]=device
    source_run=root.parent
    imported=root.parent/"compatibility-import.json"
    if imported.exists():
        source_run=Path(read(imported)["source"])
        check(source_run==RUNS/"pi-k8-hlpe914v" and read(imported)["device"]==device,"import binding")
    c["gpu_proof"]=read(source_run/"compatibility/h10-1.json")["gpu"]
    check(c["gpu_proof"]["device"]==device,"compatibility device")
    if part=="h12" or read(root.parent/"allocation.json")["retune"]:
        manifest=read(root.parent/("tuning" if part=="h12" else "h10-tuning")/"manifest.json")
        check(manifest["allocation"]==device,"tuning device")
        check(sha(manifest["path"])==manifest["sha256"] and
              not Path(manifest["path"]).samefile(c["runtime_assets"]["autotuning"]["path"]),"H12 tune")
        flags=shlex.split(c["runtime_env"]["XLA_FLAGS"])
        old=c["runtime_assets"]["autotuning"]["path"]
        flags[flags.index("--xla_gpu_load_autotune_results_from="+old)]="--xla_gpu_load_autotune_results_from="+manifest["path"]
        c["runtime_env"]["XLA_FLAGS"]=shlex.join(flags)
        c["runtime_assets"]["autotuning"]={k:manifest[k] for k in ("path","bytes","sha256")}
    return profile


def prepare(root,part,device):
    profile=planned_profile(root,part,device)
    c=profile["models"][PI]
    source=RUNS/"priority-YJaBCiNJ/pi-smoke"
    states=initial_states()
    rows=selected(part,states,c["contract_sha256"])
    root.mkdir()
    output(root/"profile.json",profile)
    output(root/"plan.json",dict(code=code(),egl=egl_gate(root.parent,device) if device["index"]==1 else None,gpu=device["uuid"],allocation=device,compatibility=sha(root.parent/"compatibility-proof.json"),part=part,states=states,cells=rows,
           control_plan=sha(root.parent/"h10/plan.json") if part=="future" else None,
           technical=sha(root.parent/"probe-proof.json") if part=="h12" else None,
           profile_sha=sha(root/"profile.json"),source_profile=sha(source/"approved-profile.json")))
    (root/"ledger").mkdir()


def inspect_episode(ep,row,c,done,phase):
    from pi_alignment import compare
    cond=row["conditions"]
    cfg=read(ep/"configuration.json")
    check(all(cfg[k]==c[k] for k in ("contracts","runtime_env","runtime_assets")),"profile binding")
    hello=read(ep/"handshake.json")
    check(cfg["allocation"]==c["allocation"] and hello["gpu_proof"]==c["gpu_proof"],"episode allocation")
    check(hello["pi_parameter_dtypes"].get("bfloat16",0)>0,"empty BF16 parameter set")
    check(hello["pi_denoising_steps"]==10 and set(hello["pi_parameter_dtypes"])=={"bfloat16"},"sampler")
    result=verify_episode(ep,cond,phase)
    check(result==read(ep/"audit.json"),"independent audit")
    if cond["policy"] in ("oracle","align12"):
        compare(ep,Path(done[row["requires"][0]]["episode"]),cond["policy"]=="oracle")
    return {**result["artifacts"],str(ep/"audit.json"):sha(ep/"audit.json")}


def restore(root,deep=False):
    p,profile=approved(root)
    done={}
    pin=sha(root/"plan.json")
    if p["part"]=="future":
        check(p["control_plan"]==sha(root.parent/"h10/plan.json"),"control plan drift")
        done=restore(root.parent/"h10",deep)
        check(len(done)==400,"H10 controls incomplete")
    if (root/"study.json").exists():
        check(read(root/"study.json")==study_scope(root),"Study scope")
        if deep:artifacts(read(root/"smoke.json")["artifacts"])
    else:
        check(not list((root/"ledger").glob("*.json")),"unapproved completion")
    for row in p["cells"]:
        cid=row["cell_id"]
        path=root/"ledger"/(cid+".json")
        if not path.exists():continue
        entry=read(path)
        proof=read(entry["receipt"])
        check(proof.get("pins") and set(proof["signatures"])==set(proof["pins"]),"empty or partial receipt")
        check(entry["sha256"]==sha(entry["receipt"]) and proof["plan"]==pin and
              proof["cell"]==cid and proof["episode"]==entry["episode"] and proof["metrics"]==entry["metrics"] and
              proof["dependencies"]=={d:done[d]["sha256"] for d in row["requires"]},"receipt binding")
        if deep:
            ep=Path(entry["episode"])
            check(inspect_episode(ep,row,profile["models"][PI],done,"study")==proof["pins"],"evidence mismatch")
            measured=metrics(ep,row["conditions"])
            check(all(entry["metrics"][k]==v for k,v in measured.items() if v is not None),"metrics mismatch")
        else:
            verify_pins(proof["pins"],proof["signatures"])
        done[cid]=entry
    check(len(list((root/"ledger").glob("*.json")))==len(done)-(400 if p["part"]=="future" else 0),"unknown ledger row")
    return done


def worker(root,end):
    from runtime import server
    from episode import episode
    from runtime import equivalent
    check(os.environ.get("SPATIAL10_SUPERVISED")==str(os.getpgrp()),"GPU supervisor")
    lease_watch(end+10)
    p,profile=approved(root)
    c=profile["models"][PI]
    grant_pin=os.environ.pop("PI_GRANT_SHA",None)
    if grant_pin or (root.parent/"unattended.json").exists():
        from unattended import worker_gate
        worker_gate(root,p,end,grant_pin,os.environ["MEASUREMENT_PHASE"])
    hw.activate(c["allocation"])
    done=restore(root)
    part=p["part"]
    pin=sha(root/"plan.json")
    session=root/uuid.uuid4().hex
    session.mkdir()
    config=session/"model.json"
    output(config,c)
    gate=root/"smoke.json"
    smoke=not gate.exists()
    if smoke:
        rows=[r for r in p["cells"] if r["coordinate"]["task"] in (0,6) and r["coordinate"]["trial"]==0]
        if part=="future":
            rows=[r for r in rows if r["conditions"]["policy"]=="oracle" or r["conditions"]["p"]==50]
        smoke_done=dict(done)
    else:
        check(read(gate)["plan"]==pin,"Smoke plan")
        check(read(root/"study.json")==study_scope(root),"study approval")
        artifacts(read(gate)["artifacts"])
        rows=[r for r in p["cells"] if r["cell_id"] not in done]
    if not rows:
        if not smoke and not (root/"finished.json").exists():
            output(root/"finished.json",dict(time=time.time(),plan=pin,recovered=True))
        return
    if smoke and part=="h10":
        from runtime import run as diagnostics
        diagnostics(config,session)
        home=session/PI
        check("InterruptedAttempt" in read(home/"interrupted/invalid.json")["reason"],"interruption")
        for row in rows:
            x=row["coordinate"]
            inspect_episode(home/f"fifo-smoke-{x['task']}-{x['p']}",row,c,{},"fifo-smoke")
        for label in ("official-sync-0-0","official-sync-6-0","restart","new-attempt","alternate-prefix","extra-capture"):
            ep=home/label
            cfg=read(ep/"configuration.json")
            check(verify_episode(ep,cfg["conditions"],cfg["phase"])==read(ep/"audit.json"),"diagnostic audit")
        files={str(f):sha(f) for f in home.rglob("*") if f.is_file()}
        output(gate,dict(plan=pin,artifacts=files,cases=14,restart=True))
        return
    phase="alignment-smoke" if smoke else "study"
    prior=smoke_done if smoke else done
    durations=[]
    files={}
    start=time.time()
    with server(config,session) as (ch,instance):
        journal(root,"loaded",phase=phase,seconds=time.time()-start)
        for row in rows:
            if (root.parent/"STOP").exists() or not launchable(time.time(),end,90,durations):return
            cid=row["cell_id"]
            cond=row["conditions"]
            deps={d:prior[d]["sha256"] for d in row["requires"]}
            ep=session/cid
            started=time.time()
            concurrent=hw.oft_active(RUNS,c["allocation"])
            journal(root,"begin",phase=phase,cell=cid,coordinate=row["coordinate"],oft_active=concurrent)
            try:
                episode(ep,ch,instance,c,cond["task"],cond["p"],phase,trial=cond["trial"],
                        policy=cond["policy"],delta_pct=cond["delta_pct"])
                elapsed=time.time()-started
                audit_start=time.time()
                pins=inspect_episode(ep,row,c,prior,phase)
                audit_s=time.time()-audit_start
                m=metrics(ep,cond)
                m["worker_elapsed_s"]=elapsed
                m["oft_active_at_start"]=concurrent
                m["oft_active_at_end"]=hw.oft_active(RUNS,c["allocation"])
                m["gpu_uuid"]=c["allocation"]["uuid"]
                proof=session/(cid+".json")
                output(proof,dict(plan=pin,cell=cid,episode=str(ep),dependencies=deps,pins=pins,
                                  signatures={f:signature(f) for f in pins},metrics=m))
                entry=dict(episode=str(ep),receipt=str(proof),sha256=sha(proof),metrics=m)
                if smoke:files.update(pins)
                else:output(root/"ledger"/(cid+".json"),entry)
                prior[cid]=entry
                durations.append(time.time()-started)
                journal(root,"complete",phase=phase,cell=cid,wall_s=durations[-1],audit_s=audit_s)
            except BaseException as exc:
                journal(root,"invalid",phase=phase,cell=cid,reason=repr(exc))
                raise
    if smoke:
        target=rows[-1] if part=="h12" else rows[0]
        cond=target["conditions"]
        restart=session/"restart"
        with server(config,session) as (ch,other):
            check(instance!=other,"worker reuse")
            episode(restart,ch,other,c,cond["task"],cond["p"],phase,trial=cond["trial"],policy=cond["policy"])
            files.update(inspect_episode(restart,target,c,prior,phase))
            if part!="future":
                equivalent(session/target["cell_id"],restart)
            else:
                # Both trajectories and model payloads were compared to the same SYNC reference.
                check(prior[target["cell_id"]]["episode"]==str(session/target["cell_id"]),"restart reference")
        output(gate,dict(plan=pin,artifacts=files,cases=len(rows),restart=True))
    else:
        output(root/"finished.json",dict(time=time.time(),plan=pin))


def study_scope(root):
    return dict(plan=sha(root/"plan.json"),smoke=sha(root/"smoke.json"),decision="yes")


def media(base):
    tools=BASE/"simple-time-tools/ffmpeg-0.6.0/bin"
    if not shutil.which("ffmpeg") and os.access(tools/"ffmpeg",os.X_OK):
        os.environ["PATH"]=str(tools)+os.pathsep+os.environ["PATH"]
    if not shutil.which("ffmpeg"):
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError("ffmpeg unavailable; no data verdict") from exc
        target=Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve(strict=True)
        folder=base/"bin"
        folder.mkdir(exist_ok=True)
        link=folder/"ffmpeg"
        if not link.exists():link.symlink_to(target)
        check(link.samefile(target),"ffmpeg symlink")
        os.environ["PATH"]=str(folder)+os.pathsep+os.environ["PATH"]
    subprocess.run(["ffmpeg","-version"],stdout=subprocess.DEVNULL,check=True)
    from inventory import ROOTS
    videos=sorted((RUNS/ROOTS["future"]).glob("*/attempt-*/task*-trial*/physics.mp4"))
    for f in videos:
        ep=f.parent
        marker=ep.parent.parent/(ep.name+".json")
        if not marker.exists() or (ep.parent.parent/read(marker)["episode"]).resolve()!=ep.resolve():continue
        frames=subprocess.check_output(["ffmpeg","-v","error","-xerror","-nostdin","-i",f,"-map","0:v:0",
              "-vsync","0","-f","null","-","-progress","pipe:1"],text=True)
        counts=[int(line.split("=")[1]) for line in frames.splitlines() if line.startswith("frame=")]
        check(counts and counts[-1]==read(ep/"episode.json")["applied"],"video frame count: "+str(f))
        print("ffmpeg decode",f,counts[-1])
        break


def probe(base,end,a,*,reference=False):
    source=RUNS/"priority-YJaBCiNJ/pi-smoke"
    ep=source/"pi05/fifo-smoke-0-0"
    device=a.device
    proof=base/("compatibility-proof.json" if reference else "probe-proof.json")
    stages=(("h10-tuning","compatibility") if a.retune_h10 else ("compatibility",)) if reference else ("tuning","probe")
    if proof.exists():
        artifacts(read(proof))
        return
    for stage in stages:
        target=base/stage
        tune=stage.endswith("tuning")
        final=target/("manifest.json" if tune else "result.json")
        if (base/"STOP").exists():raise SystemExit("STOP requested")
        if final.exists():
            check(read(final)["spec"]==sha(base/(stage+".json")),"probe provenance")
            continue
        if target.exists() or (base/(stage+".json")).exists():
            # Unpublished attempts cannot back a plan. Preserve them outside the new attempt.
            check(not (base/"h12").exists(),"missing proof for published H12")
            archive=base/("incomplete-"+uuid.uuid4().hex)
            archive.mkdir()
            for f in (target,base/(stage+".json"),base/(stage+"-approval.json")):
                if f.exists():f.rename(archive/f.name)
        files=dict(profile=source/"approved-profile.json",wire=ep/"sent-00001.npz",configuration=ep/"configuration.json")
        if reference:
            from verify import request
            cfg=read(files["configuration"])
            files["reference"]=ep/"model/00001.npz"
            receipt=read(source/"pi05-review.json")
            check(receipt["subject"]==PI and receipt["code"]["commit"]=="861fc76b0cf822e27d1b7f4d30d24ac35fa0fce9",
                  "unexpected GPU0 reference")
            for f in (files["wire"],files["configuration"],files["reference"],ep/"model/00001.json",ep/"00001.json",ep/"00001.npz"):
                check(receipt["artifacts"][str(f)]==sha(f),"reference SHA drift")
            meta,_=request(ep,1,cfg)
            prior=read(files["profile"])["models"][PI]
            check(meta["before"]==cfg["initial_rng"] and cfg["contracts"]==prior["contracts"] and
                  cfg["runtime_assets"]==prior["runtime_assets"] and cfg["runtime_env"]==prior["runtime_env"],
                  "GPU0 reference runtime")
            check(cfg["H"]==10 and cfg["conditions"]["K"]==10 and read(files["profile"])["gpu0_uuid"]==UUID,"GPU0 reference")
        if a.retune_h10 and not tune:
            tune10=read(base/"h10-tuning/manifest.json")
            files["h10_autotune"]=Path(tune10["path"])
            check(tune10["allocation"]==device and sha(files["h10_autotune"])==tune10["sha256"],"H10 tuning")
        if stage=="probe":
            m=read(base/"tuning/manifest.json")
            files["h12_autotune"]=Path(m["path"])
            check(sha(files["h12_autotune"])==m["sha256"],"tune drift")
        spec=base/(stage+".json")
        options=dict(gpu_uuid=device["uuid"],allocation=device,deadline=end-20,seconds=int(end-time.time())-60,reserve_bytes=a.reserve,
                     budget_bytes=a.bytes-disk_bytes(base),code=code()["commit"])
        if reference:
            options["reference_seed"]=cfg["conditions"]["sampling"]["seed"]
            options["reference_rng"]=cfg["initial_rng"]
        for k,v in files.items():
            options[k]=str(v)
            options[k+"_sha256"]=sha(v)
        if not spec.exists():output(spec,options)
        check(options["seconds"]>90 and options["budget_bytes"]>0,"lease exhausted")
        (approval if reference else getattr(a,"approve_probe",approval))(base/(stage+"-approval.json"),dict(stage=stage,spec=sha(spec),scope=read(spec),decision="yes"))
        check(read(spec)==options and end-time.time()>90 and read(spec)["budget_bytes"]<=a.bytes,"probe lease")
        if (base/"STOP").exists():raise SystemExit("STOP requested")
        subprocess.run([sys.executable,HERE.with_name("pi_horizon_probe.py"),spec,target,
                        "--approved-sha",sha(spec),*(["--tune"] if tune else [])],check=True)
    print(read(base/stages[-1]/"result.json"))
    output(proof,{str(f):sha(f) for d in stages
          for f in [base/(d+".json"),base/(d+"-approval.json"),*(base/d).glob("*")] if f.is_file()})


def status(base):
    for part,total in COUNTS.items():
        root=base/part
        n=len(list((root/"ledger").glob("*.json")))
        file=root/"progress.jsonl"
        log=[json.loads(s) for s in file.read_text().splitlines(keepends=True) if s.endswith("\n")] if file.exists() else []
        recent=[e["wall_s"] for e in log if e["event"]=="complete" and e["phase"]=="study"][-10:]
        avg=sum(recent)/len(recent) if recent else None
        current=next((e for e in reversed(log) if e["event"]=="begin"),{})
        counts=Counter()
        for e in log:
            if e["event"]=="begin":key=tuple(v for k,v in sorted(e["coordinate"].items()) if k not in ("task","trial"))
            if e["event"]=="complete" and e["phase"]=="study":counts[key]+=1
        print(json.dumps(dict(part=part,planned=total,complete=n,remaining=total-n,
              last_start=current,condition_complete=counts[key] if current else 0,
              invalid=sum(e["event"]=="invalid" for e in log),recent_s=avg,
              extrapolated_s=avg*(total-n) if avg else None,finished=(root/"finished.json").exists())))
    if (base/"allocation.json").exists():print("allocation",read(base/"allocation.json"))
    print("storage bytes",disk_bytes(base))
    for src in [RUNS/"time-alignment-QGjp5pUM/study",*RUNS.glob("time-alignment-future-*/study")]:
        if (src/"review.json").exists():
            review=read(src/"review.json")
            n_import=sum("measurement_source" in v for v in review["adopted"].values())
            print("OFT snapshot",src,"imported",n_import,"legacy",len(review["adopted"])-n_import,
                  "new",len(list((src/"ledger").glob("*.json"))))


def run(base,a):
    parts=a.parts.split(",")
    check(parts==[k for k in COUNTS if k in parts] and parts,"unordered/unknown stages")
    auto=getattr(a,"unattended",False)
    check((auto or (a.seconds and a.seconds>180 and not getattr(a,"deadline",None))) and a.bytes>0 and a.reserve>=0,"resource limits")
    check(not subprocess.check_output(["git","-C",paths.ROOT,"status","--porcelain"]),"dirty checkout")
    device=a.device
    concurrent=hw.oft_active(RUNS,device)
    grant=None
    if auto:
        from unattended import Grant
        grant=Grant(sys.modules[__name__],base,a)
        a.approve_probe=grant.probe
        grant.bootstrap()
    else:
        check(not (base/"unattended.json").exists(),"resume with --unattended")
    if device["index"]==1:
        egl_gate(base,device)
        if (RUNS/"pi-k8-hlpe914v").exists() and not (base/"compatibility-proof.json").exists():
            check(getattr(a,"recheck_h10",False),"first run import-h10 or explicitly request --recheck-h10")
        check(not (a.retune_h10 and (base/"compatibility-import.json").exists()),"import uses frozen H10")
    binding=dict(device=device,retune=a.retune_h10)
    if (base/"allocation.json").exists():
        check(read(base/"allocation.json")==binding,"GPU or tuning mode changed; use a fresh D")
    media(base)
    used=disk_bytes(base)
    check(used<a.bytes and shutil.disk_usage(base).free>=a.reserve+a.bytes-used,"capacity")
    leases=sorted(base.glob("lease-*.json"))
    lease=base/f"lease-{len(leases):06}.json"
    authorize=grant.authorize if grant else approval
    if grant:
        grant.guard()
        output(lease,dict(grant=grant.pin,end=grant.end,prior=sha(leases[-1]) if leases else None))
    else:
        approval(lease,dict(parts=parts,counts=COUNTS,commit=code()["commit"],allocation=binding,oft_at_start=concurrent,
             seconds=a.seconds,total_bytes=a.bytes,reserve=a.reserve,prior=sha(leases[-1]) if leases else None))
    import signal
    def shutdown(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGHUP,shutdown)
    signal.signal(signal.SIGTERM,shutdown)
    if not (base/"allocation.json").exists():output(base/"allocation.json",binding)
    end=grant.end if grant else time.time()+a.seconds
    env=dict(os.environ,**hw.environment(device,base),PYTHONHASHSEED="7",MUJOCO_GL="egl",
             PYOPENGL_PLATFORM="egl",PYTHONDONTWRITEBYTECODE="1",
             PYTHONPATH=os.pathsep.join(map(str,[paths.ROOT/"openvla-oft",paths.ROOT/"LIBERO"])))
    env.pop("MUJOCO_EGL_DEVICE_ID",None)
    env.pop("PI_GRANT_SHA",None)
    if grant:env["PI_GRANT_SHA"]=grant.pin
    if (base/"STOP").exists():return
    if not grant:probe(base,end,a,reference=True)
    blocked=[]
    for part in parts:
        if (base/"STOP").exists() or time.time()+180>end:return
        root=base/part
        if grant:grant.guard()
        if part=="h12":
            try:probe(base,end,a)
            except subprocess.CalledProcessError as exc:
                journal(base,"blocked",part=part,reason=str(exc))
                if grant:raise
                blocked.append(part)
                print("H12 blocked. See tuning/probe logs.",flush=True)
                continue
            if grant:grant.technical()
        if part=="future":
            check(len(restore(base/"h10"))==400,"H10 required")
            check((base/"h10/finished.json").exists(),"finish H10 before Future")
        if not root.exists():prepare(root,part,device)
        elif not (root/"plan.json").exists():
            check(not (root/"approval.json").exists() and not (root/"ledger").exists(),"missing plan")
            root.rename(base/("incomplete-"+uuid.uuid4().hex))
            prepare(root,part,device)
        elif not (root/"ledger").exists():
            check(not (root/"approval.json").exists(),"missing approved ledger")
            (root/"ledger").mkdir()
        p,profile=validate(root)
        check(p["part"]==part and Path(profile["sim_python"]).absolute()==Path(sys.executable).absolute(),"part/simulator")
        check(initial_states()==p["states"],"initial state changed")
        inspect(profile,True,{PI})
        check(p["allocation"]==device,"approved plan GPU")
        if part!="h12" and not a.retune_h10:validate_pi(profile["models"][PI])
        print(part,len(p["cells"]),root/"plan.json",flush=True)
        authorize(root/"approval.json",dict(plan=sha(root/"plan.json"),decision="yes"))
        if (root/"finished.json").exists():
            if grant:grant.verify_finished(root)
            check(len(restore(root))==len(p["cells"])+(400 if part=="future" else 0),"incomplete stage")
            continue
        for phase in ("Smoke","Study"):
            gate=root/"smoke.json"
            if phase=="Smoke" and gate.exists():continue
            if phase=="Study":
                check(read(gate)["cases"]=={"h10":14,"h12":6,"future":14}[part] and
                      read(gate)["restart"] is True and read(gate)["plan"]==sha(root/"plan.json"),"Smoke gate")
                artifacts(read(gate)["artifacts"])
                print("Review",gate,"cases",read(gate)["cases"])
                authorize(root/"study.json",study_scope(root))
            if time.time()+180>end or (base/"STOP").exists():return
            if grant:grant.guard()
            env["MEASUREMENT_PHASE"]=part+" "+phase
            journal(root,"lease",phase=phase,lease=sha(lease),end=end)
            supervise([sys.executable,HERE,"worker",root,str(end-25)],env,device["uuid"],base,a.reserve,
                      end-time.time()-30,a.bytes,device=device)
            if not (gate if phase=="Smoke" else root/"finished.json").exists():return
            if grant:
                if phase=="Smoke":grant.seal(root)
                else:
                    grant.verify_finished(root)
                    check(len(restore(root))==COUNTS[part]+(400 if part=="future" else 0),"incomplete ledger")
    status(base)
    if a.report and not (base/"STOP").exists():
        if hw.oft_active(RUNS,device):
            print("Report deferred until OFT finishes")
        else:
            with (RUNS/f".pi-k8-{1-device['index']}.lock").open("a") as other:
                fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)
                from pi_report import report
                report(base)
    check(not blocked,"incomplete H12 technical gate")


def main():
    import tempfile
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="op",required=True)
    sub.add_parser("new")
    for op in ("run","worker","status","report","preflight"):
        q=sub.add_parser(op)
        q.add_argument("base",type=Path)
        if op=="worker":q.add_argument("end",type=float)
        if op=="run":
            q.add_argument("--unattended",action="store_true")
            q.add_argument("--deadline")
            q.add_argument("--seconds",type=int)
            for name in ("bytes","reserve"):q.add_argument("--"+name,type=int,required=True)
            q.add_argument("--gpu-index",type=int,choices=(0,1),required=True)
            q.add_argument("--gpu-uuid",required=True)
            q.add_argument("--recheck-h10",action="store_true")
            q.add_argument("--retune-h10",action="store_true")
            q.add_argument("--parts",default="h10,h12,future")
            q.add_argument("--report",action="store_true")
    a=parser.parse_args()
    if a.op=="new":
        print(tempfile.mkdtemp(prefix="pi-k8-",dir=RUNS))
        return
    base=a.base.resolve(strict=True)
    if a.op=="worker":return worker(base,a.end)
    if a.op=="status":return status(base)
    os.environ.update(LIBERO_CONFIG_PATH=str(BASE/"h100-state/libero-config"),HF_HOME=str(BASE/"h100-state/huggingface"),
                      CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1")
    if a.op=="report":
        from pi_report import report
        from contextlib import ExitStack
        with ExitStack() as stack:
            for index in (0,1):
                f=stack.enter_context((RUNS/f".pi-k8-{index}.lock").open("a"))
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            hw.oft_active(RUNS)
            media(base)
            return report(base)
    if a.op=="preflight":
        media(base)
        profile=read(RUNS/"priority-YJaBCiNJ/pi-smoke/approved-profile.json")
        print(inspect(profile,True,{PI}))
        validate_pi(profile["models"][PI])
        print("states",len(initial_states()),"free",shutil.disk_usage(base).free)
        return
    a.device=hw.discover(a.gpu_index,a.gpu_uuid)
    with (RUNS/f".pi-k8-{a.gpu_index}.lock").open("a") as lock,(base/"runner.lock").open("a") as runlock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(runlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(base,a)


if __name__=="__main__":main()
