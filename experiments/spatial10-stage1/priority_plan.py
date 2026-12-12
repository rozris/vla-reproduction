"""Scoped Study contracts and approval. Full Study gates remain independent."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import paths
from batch import check, code, output, artifacts
from design import CLOCK, design, digest, sampling
from inventory import read, sha, scan, PIN
from local_runtime import validate, environment, pi_v4_paths
from oft_preflight import UUID
from smoke import inspect

OFT="openvla_oft"
PI="pi05"
TUNE="4dd3416e000c12adbe460e039ade55030d309c19e52c82a83fbe5b95cf713ca1"


def file_record(path):
    path=Path(path).absolute()
    return dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))


def migrated_env(profile_env, sampling, recorded):
    # Only literal environment entries are evidence. Never inherit workstation defaults.
    env={}
    def merge(values):
        for k,v in values.items():
            if k=="JAX_ENABLE_COMPILATION_CACHE" and v is False:v="false"
            check(isinstance(v,str) and env.setdefault(k,v)==v,"conflicting v4 runtime setting: "+k)
    def visit(node):
        if isinstance(node,list):
            for child in node:visit(child)
        if isinstance(node,dict):
            merge({k:v for k,v in node.items() if k in
                   ("CUDA_ROOT","OPENPI_DATA_HOME","XLA_FLAGS","JAX_ENABLE_COMPILATION_CACHE","JAX_COMPILATION_CACHE_DIR")})
            for child in node.values():visit(child)
    visit(sampling)
    merge(profile_env)
    merge(recorded)
    check(all(env.get(k) for k in ("CUDA_ROOT","OPENPI_DATA_HOME","XLA_FLAGS","JAX_ENABLE_COMPILATION_CACHE")),
          "incomplete v4 runtime evidence: supply --env JSON transcribed from the successful run")
    return env


def pi_profile(old,out,extras,settings):
    s=read(old)
    c=s["models"][PI]
    assets=c.setdefault("runtime_assets",{})
    def discover(obj,role=""):
        if isinstance(obj,list):
            for item in obj:discover(item,role)
            return
        if not isinstance(obj,dict):return
        if "path" in obj and "sha256" in obj:
            path=Path(obj["path"])
            name=(role+" "+path.name).lower()
            for key in ("autotuning","ptxas","libdevice","tokenizer"):
                if key in name or (key=="autotuning" and "autotune" in name):
                    entry=file_record(path)
                    check(entry["sha256"]==obj["sha256"],"archived asset changed")
                    check(assets.setdefault(key,entry)==entry,"ambiguous archived "+key)
        else:
            for k,v in obj.items():discover(v,role+" "+k)
    for key in ("sampling","normalization"):
        discover(read(c["contracts"][key]))
    for k,v in extras.items():
        record=file_record(v)
        check(k in ("ptxas","libdevice","tokenizer","autotuning") and assets.setdefault(k,record)==record,"override conflicts with archived "+k)
    assets["uv_lock"]=file_record(Path(c["upstream"])/"uv.lock")
    sampling_path=Path(c["contracts"]["sampling"])
    check(sha(sampling_path)==c["contract_sha256"]["sampling"],"original sampling contract changed")
    c["runtime_env"]=migrated_env(c.get("runtime_env",{}),read(sampling_path),read(settings) if settings else {})
    c["priority_pi"]=True
    validate_pi(c)
    check(s["gpu0_uuid"]==UUID,"pi05 GPU0 UUID")
    s.update(code_commit=code()["commit"],approved_scope=PI)
    output(out,s)


def validate_pi(c):
    validate(c)
    env=environment(c)
    a=c["runtime_assets"]["autotuning"]
    flags=shlex.split(env.get("XLA_FLAGS",""))
    pi_v4_paths(c)
    def values(key):
        return [x.partition("=")[2] for x in flags if x.partition("=")[0]==key]
    check(a["sha256"]==TUNE and values("--xla_gpu_load_autotune_results_from")==[a["path"]] and
          values("--xla_gpu_require_complete_aot_autotune_results") in ([""],["true"],["1"]),
          "missing or conflicting pinned XLA autotuning settings")
    cuda_dirs=values("--xla_gpu_cuda_data_dir")
    if cuda_dirs:
        check(len(cuda_dirs)==1 and Path(cuda_dirs[0]).is_absolute() and
              (Path(cuda_dirs[0])/"nvvm/libdevice/libdevice.10.bc").samefile(c["runtime_assets"]["libdevice"]["path"]),
              "XLA CUDA data directory differs from approved libdevice")
    check(c["upstream_sha"]=="215abfb217dbac7d5f1273282331b9b1866c0479" and
          c["runtime_assets"]["uv_lock"]==file_record(Path(c["upstream"])/"uv.lock"),"openpi checkout contract")


def conditions(states,contracts):
    rows=[]; ids={}
    for row in design(False)["cells"]:
        c=row["coordinate"]
        if c["model"] not in (OFT,PI):continue
        pins=contracts[c["model"]]
        initial=states[f"{c['task']}/{c['trial']}"]
        cond=dict(**CLOCK,**c,initial=initial,normalization=pins["normalization"],
                  sampling=sampling(c,initial,pins["checkpoint"],pins["sampling"]))
        cid=digest(cond)
        priority=4 if c["policy"]=="gain_mismatch" else 3 if c["policy"]=="oracle" else 2 if c["H"]==12 else 1
        rows.append(dict(cell_id=cid,conditions=cond,requires=[ids[d] for d in row["requires"]],
                         priority=priority,coordinate=c,source=row["expected_source"]))
        ids[row["provisional_id"]]=cid
    check(len(ids)==2600 and Counter(r["priority"] for r in rows)=={1:800,2:300,3:300,4:1200},"partial design")
    return sorted(rows,key=lambda r:(r["priority"],r["conditions"]["model"]))


def initial_states():
    from libero.libero import benchmark
    from physics import digest as state_hash
    suite=benchmark.get_benchmark_dict()["libero_spatial"]()
    return {f"{t}/{i}":state_hash(x) for t in range(10) for i,x in enumerate(suite.get_task_init_states(t)[:10])}


PI_SMOKE_REV = "861fc76b0cf822e27d1b7f4d30d24ac35fa0fce9"


def pi_source(receipt, profile):
    import hashlib
    source = receipt["code"]
    current = code()
    rev = source["commit"]
    check(profile["code_commit"] == rev and profile["approved_scope"] == PI and
          receipt["status"] == "awaiting_review" and receipt["subject"] == PI and
          receipt["fifo_smokes"] == 8, "pi05 Smoke provenance")
    if rev == current["commit"]:
        check(source == current, "pi05 script identity")
        return
    check(rev == PI_SMOKE_REV, "unreviewed pi05 Smoke revision")
    def git(*args):
        return subprocess.check_output(["git","-C",paths.ROOT,*args])
    folder = "experiments/spatial10-stage1/"
    scripts = git("ls-tree","-r","--name-only",rev,"--",folder).decode().splitlines()
    hashes = {Path(f).name:hashlib.sha256(git("show",rev+":"+f)).hexdigest()
              for f in scripts if Path(f).parent.as_posix()==folder.rstrip("/") and f.endswith(".py")}
    check(source["scripts"] == hashes, "archived pi05 script manifest")
    changed = set(git("diff","--no-renames","--name-only",rev,"--").decode().splitlines())
    allowed = {"oft.py","oft_audit.py","priority_plan.py","test_oft_stage1.py",
               "test_oft_schema.py","test_priority_study.py","smoke.py","PRIORITY_STUDY_JA.md","priority_report.py"}
    check(changed <= {folder+f for f in allowed}, "pi05 evaluation, runtime or audit source changed")
    # Only the two OFT display/count expressions may differ in the shared launcher.
    launcher = git("show",rev+":"+folder+"smoke.py").decode()
    launcher = launcher.replace("dict(episodes=72,", "dict(episodes=14 if s.get('fifo_only') else 72,")
    launcher = launcher.replace("oft_extension=66,", "oft_extension=12 if s.get('fifo_only') else 66,")
    check((paths.HERE/"smoke.py").read_text()==launcher,"shared Smoke launcher changed")
    prior = git("show",rev+":"+folder+"priority_plan.py").decode()
    current_text = Path(__file__).read_text()
    check(prior.split("def smoke_evidence(")[0] == current_text.split("PI_SMOKE_REV =")[0],
          "pi05 profile, runtime validation or conditions changed")
    check(not git("status","--porcelain"),"dirty checkout")


def audit_pi(pi):
    from runtime import equivalent,schedule
    from verify import verify_episode
    profile=read(pi/"approved-profile.json")
    receipt=read(pi/"pi05-review.json")
    pi_source(receipt,profile)
    check(not (pi/"invalid.json").exists() and profile["gpu0_uuid"]==UUID,"invalid pi05 run")
    check(set(receipt["artifacts"])=={str(p) for p in (pi/PI).rglob("*") if p.is_file()},"pi05 inventory")
    artifacts(receipt["artifacts"])
    inspect(profile,True,{PI})
    validate_pi(profile["models"][PI])
    home=pi/PI
    cases={f"{ph}-{t}-{p}":(t,p,ph) for t,p,ph in schedule()}
    cases.update({name:(6,50,"fifo-smoke") for name in ("extra-capture","restart","new-attempt")})
    cases["alternate-prefix"]=(0,25,"fifo-smoke")
    instances={}
    model=profile["models"][PI]
    for label,(task,pct,phase) in cases.items():
        ep=home/label;cfg=read(ep/"configuration.json")
        c=cfg["conditions"]
        instances[label]=cfg["server_instance"]
        check((c["task"],c["trial"],c["p"],c["K"],cfg["phase"])==
              (task,0,pct,5 if phase=="official-sync" else 10,phase),"pi05 Smoke case")
        check(all(cfg[k]==model[k] for k in ("contracts","runtime_env","runtime_assets")),"pi05 reviewed profile")
        check(cfg["model"]==PI and verify_episode(ep,cfg["conditions"],cfg["phase"])==read(ep/"audit.json"),"pi Smoke audit")
    v4=Path(profile["base"])/"h100-runs/stage1-pi05-v4-20261209-044337"
    v4receipt=read(v4/"pi05-review.json")
    check(v4receipt["subject"]==PI and v4receipt["fifo_smokes"]==8,"old pi Smoke v4 receipt")
    artifacts(v4receipt["artifacts"])
    for task in (0,6):
        for pct in (0,10,25,50):
            label=f"fifo-smoke-{task}-{pct}"
            equivalent(v4/PI/label,home/label)
            hello=read(home/label/"handshake.json")
            check(hello["pi_denoising_steps"]==10 and set(hello["pi_parameter_dtypes"])=={"bfloat16"},"pi reviewed sampler")
    for label in ("restart","extra-capture","new-attempt"):equivalent(home/"fifo-smoke-6-50",home/label)
    check("InterruptedAttempt" in read(home/"interrupted/invalid.json")["reason"],"pi interruption")
    check(instances["restart"]==instances["alternate-prefix"]==instances["new-attempt"]
          and instances["restart"]!=instances["fifo-smoke-6-50"],"pi05 restart identity")
    proof=dict(source=receipt["code"]["commit"],target=code()["commit"],audits=len(cases),
               v4_bitwise_pairs=8,v4_review_sha256=sha(v4/"pi05-review.json"),review_sha256=sha(pi/"pi05-review.json"))
    return profile,proof


def smoke_evidence(oft,pi):
    from oft_audit import audit
    s=read(oft/"approved-profile.json")
    audit(oft,sha(oft/"approved-profile.json"))
    profile,proof=audit_pi(pi)
    return s,profile,proof


def review(a):
    from legacy_audit import audit as old_audit
    from priority_evidence import inspect_oft, metrics
    from bridge import records
    from evidence import compare_trials
    root=a.work.resolve();root.mkdir()
    oft=a.oft.resolve()
    stage1=getattr(a,"cmd","")=="alignment-review"
    stage=(3 if getattr(a,"controls",None) else 1) if stage1 else None
    if stage1:
        from oft_audit import audit
        audit(oft,sha(oft/"approved-profile.json"))
        s=read(oft/"approved-profile.json")
        check(not s.get("fifo_only"),"Stage 1 requires H8 and H12 Smoke")
        if stage==3:check(not s.get("alignment_stage"),"Future requires full OFT Smoke")
        pi=None
        proof=None
    else:
        pi=a.pi.resolve()
        s,p,proof=smoke_evidence(oft,pi)
        check(not s.get("alignment_stage"),"alignment Smoke requires alignment review")
    ceiling=1 if s.get("fifo_only") else 4
    if stage1:ceiling=1
    if not stage1:check(Path(s["sim_python"])==Path(p["sim_python"]) and s["base"]==p["base"],"shared simulator")
    base=Path(s["base"])
    checkpoint=base/"h100-state/spatial-checkpoint-01.json"
    md=read(oft/"a1/h8/policy_metadata.json")
    contractfiles=dict(checkpoint=checkpoint,sampling=root/"oft-sampling.json",normalization=root/"oft-normalization.json",
                       environment_lock=root/"oft-lock.json")
    output(contractfiles["sampling"],dict(seed=7,compile="off",precision="bf16",warmup=2,do_sample=False,
                                         model_id=md["model_id"],checkpoint_revision=md["checkpoint_revision"]))
    output(contractfiles["normalization"],dict(unnorm_key=md["unnorm_key"],manifest=PIN,gripper="-sign(2*g-1)"))
    output(contractfiles["environment_lock"],s["freeze_sha256"])
    files={OFT:{k:str(v) for k,v in contractfiles.items()}}
    if not stage1:files[PI]=p["models"][PI]["contracts"]
    pins={m:{k:sha(v) for k,v in rr.items()} for m,rr in files.items()}
    states=initial_states(); rows=review_rows(states,pins,stage)
    catalog=scan(base/"h100-runs")
    by_coord={r["provisional_id"]:r for r in catalog["rows"]}
    output(root/"inventory.json",catalog)
    adopted={};excluded={}
    trees={k:Path(s[name]) for k,name in (("ref","old_h8_tree"),("remaining","old_h8_tree"),("h12","old_h12_tree"),("future","old_future_tree"))}
    if stage==3:
        from alignment_design import import_controls
        adopted.update(import_controls(a.controls,root,rows,oft))
    for row in rows:
        if row["cell_id"] in adopted:continue
        if row["priority"]>ceiling or not row["source"]:continue
        cid=row["cell_id"];item=by_coord[digest(row["coordinate"])]
        try:
            check(item["status"]=="candidate",item["status"])
            check(all(k in adopted for k in row["requires"]),"missing adopted controls")
            ep=Path(item["episode"])
            result=old_audit(item,trees[item["source"]],Path(s["sim_python"]),base/"h100-runs")
            inspect_oft(ep,row,oft,legacy=True)
            if row["conditions"]["policy"]=="oracle":
                sync=Path(adopted[row["requires"][0]]["episode"])
                compare_trials(records(sync,False,"oft-h8"),records(ep,True,"oft-h8"))
            receipt=root/(cid+".legacy.json")
            from priority_runner import signature
            output(receipt,dict(result,signatures={k:signature(k) for k in result["artifacts"]}))
            adopted[cid]=dict(episode=str(ep),receipt=str(receipt),sha256=sha(receipt),auditor_revision=result["auditor_revision"],metrics=metrics(ep,row["conditions"]))
        except (OSError,KeyError,ValueError,subprocess.CalledProcessError) as e:
            excluded[cid]=str(e)
    art=[oft/"oft-review.json",oft/"approved-profile.json",
         root/"inventory.json",*[Path(path) for v in files.values() for path in v.values()]]
    if not stage1:art.extend([pi/"pi05-review.json",pi/"approved-profile.json",base/"h100-runs/stage1-pi05-v4-20261209-044337/pi05-review.json"])
    output(root/"review.json",dict(schema="priority-review-v1",reviewer=a.reviewer,code=code(),models=files,pi_compatibility=proof,max_priority=ceiling,
        pins=pins,states=states,oft=str(oft),pi=str(pi) if pi else None,alignment_stage=stage,artifacts={str(x):sha(x) for x in art},adopted=adopted,excluded=excluded))
    print("review",sha(root/"review.json"),"adopted",len(adopted),"new",sum(x["priority"]<=ceiling for x in rows)-len(adopted))


def review_rows(states,pins,stage):
    if stage:
        from alignment_design import stage_rows
        check(stage in (1,3),"unsupported measurement stage")
        controls=stage_rows(1,states,pins)
        return controls if stage==1 else controls+stage_rows(3,states,pins)
    return conditions(states,pins)


def plan(a):
    root=a.work.resolve();r=read(root/"review.json")
    check(sha(root/"review.json")==a.review_sha and r["code"]==code() and r["reviewer"].strip(),"review SHA/identity")
    artifacts(r["artifacts"])
    check(a.priority<=r["max_priority"],"priority exceeds reviewed Smoke scope")
    deadline=datetime.fromisoformat(a.deadline)
    check(deadline.utcoffset() is not None and deadline.timestamp()>datetime.now().timestamp(),"future deadline with UTC offset required")
    check(a.max_seconds>a.margin>0 and a.bytes>0 and a.reserve>=0,"invalid resource envelope")
    rows=review_rows(r["states"],r["pins"],r.get("alignment_stage"))
    output(root/"plan.json",dict(schema="priority-plan-v1",code=code(),review_sha256=a.review_sha,scope=[OFT] if r.get("alignment_stage") else [OFT,PI],
          cells=rows,gpu=UUID,priority=a.priority,deadline=deadline.timestamp(),seconds=a.max_seconds,
          margin=a.margin,budget_bytes=a.bytes,reserve=a.reserve))
    for i in range(1,a.priority+1):
        rs=[x for x in rows if x["priority"]==i]
        reused=sum(x["cell_id"] in r["adopted"] for x in rs)
        print(f"P{i}: {len(rs)} planned, {reused} adopted, {len(rs)-reused} new")
    print("plan SHA256",sha(root/"plan.json"))


def load(root,approved=True):
    p=read(root/"plan.json");r=read(root/"review.json");pin=sha(root/"plan.json")
    check(p["scope"]==([OFT] if r.get("alignment_stage") else [OFT,PI]) and p["gpu"]==UUID and p["code"]==r["code"]==code() and
          p["review_sha256"]==sha(root/"review.json") and p["cells"]==review_rows(r["states"],r["pins"],r.get("alignment_stage")),"plan/checkout mismatch")
    check(1<=p["priority"]<=r["max_priority"]<=4,"priority exceeds reviewed Smoke scope")
    if approved:
        a=read(root/"approval.json")
        check(a["schema"]=="priority-approval-v1" and a["plan_sha256"]==pin and a["subject"].strip(),"plan approval")
    return p,r,pin


if __name__=="__main__":
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest="cmd",required=True)
    q=sub.add_parser("alignment-review")
    q.add_argument("work",type=Path);q.add_argument("oft",type=Path);q.add_argument("--reviewer",required=True)
    q.add_argument("--controls",type=Path,help="completed OFT stage 1 directory for stage 3")
    q=sub.add_parser("audit-pi")
    q.add_argument("pi",type=Path)
    q=sub.add_parser("refresh-oft")
    q.add_argument("old",type=Path);q.add_argument("out",type=Path)
    scope=q.add_mutually_exclusive_group()
    scope.add_argument("--fifo-only",action="store_true");scope.add_argument("--alignment-stage1",action="store_true")
    q=sub.add_parser("pi-profile")
    for k in ("old","out"):q.add_argument(k,type=Path)
    q.add_argument("--asset",action="append",default=[],metavar="ROLE=FILE");q.add_argument("--env",type=Path)
    q=sub.add_parser("review")
    for k in ("work","oft","pi"):q.add_argument(k,type=Path)
    q.add_argument("--reviewer",required=True)
    q=sub.add_parser("plan");q.add_argument("work",type=Path)
    q.add_argument("--review-sha",required=True);q.add_argument("--deadline",required=True)
    for k in ("max-seconds","margin","bytes","reserve"):q.add_argument("--"+k,type=int,required=True)
    q.add_argument("--priority",choices=range(1,5),type=int,default=4)
    q=sub.add_parser("approve");q.add_argument("work",type=Path);q.add_argument("--plan-sha",required=True);q.add_argument("--subject",required=True)
    a=parser.parse_args()
    if a.cmd=="audit-pi":
        print(json.dumps(audit_pi(a.pi.resolve())[1],indent=2))
    elif a.cmd=="refresh-oft":
        spec=read(a.old)
        check(spec["code_commit"]==PI_SMOKE_REV and spec["approved_scope"]=="oft","unexpected source profile")
        spec.update(code_commit=code()["commit"],fifo_only=a.fifo_only,alignment_stage=1 if a.alignment_stage1 else None)
        inspect(spec,True,{"oft"})
        output(a.out,spec)
        print("OFT profile",sha(a.out),"FIFO only",a.fifo_only)
    elif a.cmd=="pi-profile":pi_profile(a.old,a.out,dict(x.split("=",1) for x in a.asset),a.env)
    elif a.cmd in ("review","alignment-review"):review(a)
    elif a.cmd=="plan":plan(a)
    else:
        p,r,pin=load(a.work,False)
        check(pin==a.plan_sha and a.subject.strip(),"explicit approval for this plan required")
        output(a.work/"approval.json",dict(schema="priority-approval-v1",plan_sha256=pin,subject=a.subject,utc=datetime.now(timezone.utc).isoformat()))
