"""One supervised model per process. The existing evaluators own all numerical work."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import subprocess
import time
import uuid

import paths
import pi_device as hw
from batch import check, output, artifacts
from inventory import read,sha
from design import digest
from unified_design import PI,OFT,C,G,SOURCE,RUNS
from priority_evidence import family, metrics, audit_new
from priority_runner import signature,verify_pins,lease_watch,launchable,oft_server,child_command
from verify import verify_episode


def setup_model(m,ref,device,h):
    profile=read(ref["profile"])
    if m==OFT:return profile
    if m==PI and h==12:
        path=SOURCE[PI]/"h12/profile.json"
        check(sha(path)==ref["h12_profile"] and sha(SOURCE[PI]/"probe-proof.json")==ref["technical"],"H12 drift")
        profile=read(path)
    cfg=profile["models"][m]
    check(cfg["contract_sha256"]==ref["pins"],"changed model")
    cfg.pop("gpu_proof",None)  # old hardware proof is retained in the archived profile
    return dict(cfg,allocation=device,alignment_k8=True,generation_horizon=h)


def audit_episode(ep,row,job,done,phase):
    c=row["conditions"]
    m=c["model"]
    if m==OFT:
        review=dict(oft=job["ref"]["smoke"],unified_revision=job["revision"])
        pins,data=audit_new(ep,row,review,done)
        cuda=read(ep/"configuration.json")["policy_metadata"]["cuda"]
        dev=job["device"]
        check(cuda["cuda_visible_devices"]==dev["uuid"] and cuda["logical_device"]==0
              and cuda["gpu_name"]==dev["name"] and cuda["compute_capability"]==[9,0]
              and cuda["bf16_supported"] is True,"OFT model allocation")
        if cuda["gpu_uuid"]:
            check(cuda["gpu_uuid"].lower().removeprefix("gpu-")==dev["uuid"][4:],"OFT GPU UUID mismatch")
        proof=ep/"unified-renderers.json"
        devices=read(proof)
        check(len(devices)>=(2 if family(c)=="future" else 1),"missing OFT displays")
        for renderer in devices:
            check(renderer["cuda"]["device"]==job["device"] and renderer["current"],"OFT EGL mismatch")
            hw.select(job["device"],[(renderer["uuid"],renderer["pci"])])
        pins[str(proof)]=sha(proof)
        return pins,data
    cfg=read(ep/"configuration.json")
    spec=setup_model(m,job["ref"],job["device"],c["H"])
    check(all(cfg[k]==spec[k] for k in ("contracts","allocation","runtime_env","runtime_assets")),"episode profile")
    if m==PI:
        hello=read(ep/"handshake.json")
        check(hello["pi_denoising_steps"]==10 and set(hello["pi_parameter_dtypes"])=={"bfloat16"}
              and hello["pi_parameter_dtypes"]["bfloat16"]>0,"pi sampler")
    proof=verify_episode(ep,c,phase)
    check(proof==read(ep/"audit.json") and proof["status"]=="PASS","independent episode audit")
    if c["policy"] in ("oracle","align12"):
        from pi_alignment import compare
        compare(ep,Path(done[row["requires"][0]]["episode"]),c["policy"]=="oracle")
    pins={**proof["artifacts"],str(ep/"audit.json"):sha(ep/"audit.json")}
    return pins,metrics(ep,dict(c,model=PI))


def smoke_rows(job):
    # Exercise task 0 and task 6, including every selected extension and its controls.
    return [r for r in job["all"] if r["coordinate"]["task"] in (0,6)
            and r["coordinate"]["trial"]==0 and r["part"] in job["smoke_conditions"]]


def verify_smoke(job,session):
    gate=read(session/"smoke.json")
    check(gate["job"]==digest(job) and gate["status"]=="PASS" and
          gate["cases"]==[r["cell_id"] for r in smoke_rows(job)] and gate["cases"],"Smoke scope")
    artifacts(gate["pins"])
    for r in smoke_rows(job):
        ep=Path(gate["episodes"][r["cell_id"]]["episode"])
        check(ep.is_relative_to(session) and str(ep/"configuration.json") in gate["pins"],"Smoke path")
        if job["model"]!=OFT:
            check(str(ep/"audit.json") in gate["pins"] and read(ep/"audit.json")["status"]=="PASS","Smoke audit")
    if job["model"]!=OFT:
        home=session/job["model"]
        check(str(home/"comparisons.json") in gate["pins"] and
              all(read(home/"comparisons.json")[k] is True for k in ("restart","alternate_prefix","extra_capture")),
              "restart comparison")
    return sha(session/"smoke.json")


def authority(base,job):
    path=base/(job["model"]+".pass.json")
    value=read(path)
    gate=Path(value["session"])/"smoke.json"
    check(gate.is_relative_to(base) and value["job"]==digest(job) and value["exit"]==0
          and value["smoke"]==sha(gate) and value["approval"]==sha(base/"approval.json"),"Study gate")
    return sha(path)


def restore(base,job,adopted,deep=False):
    done=dict(adopted)
    ledger=base/job["model"]/"ledger"
    existing={p.stem for p in ledger.glob("*.json")}
    if existing:pin=authority(base,job)
    for row in job["rows"]:
        cid=row["cell_id"]
        if cid not in existing:continue
        entry=read(ledger/(cid+".json"))
        ep=Path(entry["episode"])
        check(cid not in done and entry["job"]==job["id"] and entry["cell"]==cid
              and entry["authority"]==pin and entry["audit"]=="PASS" and
              entry["dependencies"]=={k:done[k]["receipt_sha"] for k in row["requires"]},"ledger binding")
        check(sha(entry["receipt"])==entry["receipt_sha"],"receipt SHA")
        proof=read(entry["receipt"])
        check(proof["entry"]=={k:v for k,v in entry.items() if k not in ("receipt","receipt_sha")}
              and proof["pins"] and set(proof["pins"])==set(proof["signatures"]),"receipt content")
        if deep:
            pins,data=audit_episode(ep,row,job,done,"study")
            check(pins==proof["pins"] and data==entry["metrics"],"replay differs")
        else:verify_pins(proof["pins"],proof["signatures"])
        done[cid]=entry
        existing.remove(cid)
    check(not existing,"unexpected ledger row")
    return done


def parallel():
    import fcntl
    states={}
    for i in (0,1):
        path=RUNS/f".pi-k8-{i}.lock"
        states[str(i)]=False
        if path.exists():
            with path.open() as lock:
                try:fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
                except BlockingIOError:states[str(i)]=True
    return states


def diagnostics(session,job):
    from runtime import run
    m=job["model"]
    cfg=setup_model(m,job["ref"],job["device"],10 if m==PI else 16)
    file=session/"diagnostic.json"
    output(file,cfg)
    run(file,session)
    home=session/m
    check("InterruptedAttempt" in read(home/"interrupted/invalid.json")["reason"],"fault injection")
    for path in home.glob("*/audit.json"):
        ep=path.parent
        c=read(ep/"configuration.json")
        check(read(path)==verify_episode(ep,c["conditions"],c["phase"]),"restart audit")
    check(len(list(home.glob("*/audit.json")))==14,"diagnostic roster")
    for task in (0,6):
        check(read(home/f"official-sync-{task}-0/fixed-comparison.json")["status"]=="PASS","official comparison")
    if m==G:
        from audit_gr00t import audit
        output(session/(G+"-review.json"),dict(subject=G,fifo_smokes=8,artifacts={
            str(p):sha(p) for p in home.rglob("*") if p.is_file()}))
        audit(session)


def worker(base,job,phase,session,adopted,end):
    from runtime import server
    from episode import episode
    m=job["model"]
    device=job["device"]
    smoke=phase=="smoke"
    check(os.getpid()==os.getpgrp() and os.environ.get("SPATIAL10_SUPERVISED")==str(os.getpid()),"supervisor")
    lease_watch(end-10)
    check(time.time()<end-30,"worker deadline")
    if not smoke:
        gate=authority(base,job)
    if m==OFT:
        os.environ.update(UNIFIED_OFT_DEVICE=json.dumps(device),UNIFIED_OFT_INDEX=str(device["index"]))
        hw.cuda(device)
    else:
        hw.activate(device)
        if smoke:diagnostics(session,job)
    done={} if smoke else restore(base,job,adopted)
    rows=smoke_rows(job) if smoke else job["rows"]
    current=None
    durations=[]
    with ExitStack() as stack:
        for row in rows:
            cid=row["cell_id"]
            if cid in done:continue
            if (base/"STOP").exists() or not launchable(time.time(),end,100,durations):return
            c=row["conditions"]
            deps={k:done[k]["receipt_sha"] for k in row["requires"]}
            key=(c["H"],row["part"] if m==OFT and family(c)=="future" else "")
            if key!=current:
                stack.close()
                session_dir=session/uuid.uuid4().hex
                session_dir.mkdir()
                cfg=setup_model(m,job["ref"],device,c["H"])
                if m==OFT:
                    attempt=stack.enter_context(oft_server(c,session_dir,cfg,Path(job["ref"]["smoke"])))
                else:
                    file=session_dir/"config.json"
                    output(file,cfg)
                    if m==C:(session_dir/C).mkdir()
                    ch,instance=stack.enter_context(server(file,session_dir))
                    attempt=session_dir
                current=key
            if (base/"STOP").exists() or not launchable(time.time(),end,100,durations):return
            ep=attempt/cid
            start=time.time()
            active=parallel()
            with (session/"progress.jsonl").open("a") as log:
                print(json.dumps(dict(cell=cid,condition=row["part"],task=c["task"],trial=c["trial"],time=start)),file=log)
            if m==OFT:
                subprocess.run(child_command("episode",family(c),session_dir,"--task",str(c["task"]),"--trial",
                    str(c["trial"]),"--p",str(c["p"]),"--policy","fifo_full" if c["policy"]=="fifo" else c["policy"],
                    "--folder",ep),check=True)
            else:
                episode(ep,ch,instance,cfg,c["task"],c["p"],phase,trial=c["trial"],policy=c["policy"],delta_pct=c["delta_pct"])
            elapsed=time.time()-start
            after=parallel()
            pins,data=audit_episode(ep,row,job,done,phase)
            entry=dict(job=job["id"],cell=cid,dependencies=deps,episode=str(ep),metrics=data,
                       elapsed=elapsed,parallel=[active,after],audit="PASS",authority=None if smoke else gate)
            receipt=session_dir/(cid+".receipt.json")
            output(receipt,dict(entry=entry,pins=pins,signatures={k:signature(k) for k in pins}))
            entry.update(receipt=str(receipt),receipt_sha=sha(receipt))
            if not smoke:output(base/m/"ledger"/(cid+".json"),entry)
            done[cid]=entry
            durations.append(time.time()-start)
    if smoke:
        if m==PI and any(r["conditions"]["H"]==12 for r in rows):
            from runtime import equivalent
            target=next(r for r in rows if r["conditions"]["H"]==12)
            c=target["conditions"]
            config=session/"restart-h12.json"
            retry=setup_model(m,job["ref"],device,12)
            output(config,retry)
            repeat=session/"repeat-h12"
            with server(config,session) as (ch,instance):
                episode(repeat,ch,instance,retry,c["task"],c["p"],phase,trial=c["trial"],policy=c["policy"])
                audit_episode(repeat,target,job,done,phase)
            equivalent(Path(done[target["cell_id"]]["episode"]),repeat)
        files={str(p):sha(p) for p in session.rglob("*") if p.is_file() and p.suffix!=".log" and p.name!="usage.jsonl"}
        output(session/"smoke.json",dict(job=digest(job),cases=list(done),episodes=done,pins=files,status="PASS"))
    output(session/"finished.json",dict(job=job["id"],phase=phase))
