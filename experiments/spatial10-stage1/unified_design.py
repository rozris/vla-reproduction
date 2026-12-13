"""Four-model registry. Only scientific coordinates and pinned inputs enter identity."""
from pathlib import Path
import os
import subprocess
import sys
import paths
from alignment_design import PI, OFT, stage_rows
from design import CLOCK, digest, sampling, dependencies
from batch import check, artifacts, output
from inventory import read,sha
from pi_batch import RUNS, BASE
from beyond_eval.serving.registry import MODELS

G,C="gr00t_n16","cosmos_policy"
NATIVE={m:MODELS[m].chunk_size for m in (OFT,PI,G,C)}
COUNT={OFT:2200,PI:2200,G:2000,C:2000}
OLD={OFT:"987c700c8ccfd905bb67a2ce80154221460560c2",PI:"de7c3166eb1a69226ccfa2b2321114dd5c37ecac"}
SOURCE={OFT:RUNS/"time-alignment-QGjp5pUM/study",PI:RUNS/"pi-k8-9lgdnj8_",C:RUNS/"cosmos-stage1-fed60201f1b1-20261209-220013"}
FUTURE=RUNS/"time-alignment-future-RAPqPa1u/study"
FUTURE_SHA="ef2e05d3f18cdbf44381298c556e7e7567b2a5b643020042eeaa1e8799f7b03c"
GPU={0:("GPU-42b71344-e33b-7098-6a17-316832e40bd3","0000:98:00.0"),
     1:("GPU-b0d51d59-4a63-409b-02d3-43791d745be3","0000:a8:00.0")}


def part(c):
    if c["policy"]=="fifo":return "sync" if not c["p"] else "fifo"
    return {"align12":"align","oracle":"oracle","gain_mismatch":"gain"}[c["policy"]]


def label(c):
    return f'{part(c)}-h{c["H"]}-p{c["p"]}-d{c["delta_pct"]}'


def design(model,states,pins):
    native=NATIVE[model]
    source=PI if native==16 else model
    rows=[]
    ids={}
    for stage in ((1,3) if model==OFT else (2,4)):
        for row in stage_rows(stage,states,{source:pins}):
            x=row["coordinate"]
            if native==16:
                if x["H"]==12 and x["policy"]=="fifo":continue
                x=dict(x,model=model,H=native)
            c=dict(**CLOCK,**x,initial=states[f"{x['task']}/{x['trial']}"],normalization=pins["normalization"])
            c["sampling"]=sampling(x,c["initial"],pins["checkpoint"],pins["sampling"])
            cid=digest(c)
            if native!=16:check(row["cell_id"]==cid,"legacy ID drift")
            deps=dependencies(x)
            if x["policy"]=="align12":deps=[digest(dict(x,policy="fifo"))]
            check(digest(x) not in ids,"duplicate coordinate")
            ids[digest(x)]=cid
            rows.append(dict(cell_id=cid,coordinate=x,conditions=c,requires=[ids[d] for d in deps],
                             effective_overlap_pct=100*x["L"]/8,part=label(c)))
    check(len(set(ids.values()))==COUNT[model],"model count")
    return rows


def subset(rows,parts,accepted):
    requested=set(parts)
    allowed={k for r in rows for k in (part(r["conditions"]),r["part"])}
    check(requested<=allowed or requested=={"all"},"unknown condition")
    needed={r["cell_id"] for r in rows if requested.intersection(("all",r["part"],part(r["conditions"])))}
    for row in reversed(rows):
        if row["cell_id"] in needed:needed.update(row["requires"])
    return [r for r in rows if r["cell_id"] in needed-accepted]


def sources(model):
    if model==OFT:return [SOURCE[OFT],FUTURE]
    if model==PI:return [SOURCE[PI]/x for x in ("h10","h12","future")]
    return []


def snapshot(model):
    # Atomic receipt inventory only. Never evidence of eligibility.
    result={}
    for root in sources(model):
        if not (root/"plan.json").exists():continue
        ledger={}
        for f in sorted((root/"ledger").glob("*.json")):
            pin=sha(f)
            e=read(f)
            check(pin==sha(f),"unstable ledger")
            ledger[f.stem]=[pin,e["sha256"]]
        result[str(root)]=dict(plan=sha(root/"plan.json"),ledger=ledger)
    return result


def profile(m,override=None):
    if m==OFT:
        r=read((FUTURE if (FUTURE/"approval.json").exists() else SOURCE[m])/"review.json")
        f=Path(r["oft"])/"approved-profile.json"
        return dict(pins=r["pins"][m],smoke=r["oft"],profile=str(f),profile_sha=sha(f))
    if m==PI:f=SOURCE[m]/"h10/profile.json"
    elif override:f=Path(override).resolve()
    elif m==C:f=SOURCE[m]/"approved-profile.json"
    else:
        files=list((BASE/"h100-state/stage1.Xz37Hn6R").glob("gr00t-plan.*/profile.json"))
        check(len(files)==1,"specify --groot-profile; provenance review required")
        f=files[0]
    p=read(f)
    c=p["models"][m]
    check(c["model"]==m and c["upstream_sha"]==MODELS[m].revision,"upstream drift")
    return dict(profile=str(f),profile_sha=sha(f),pins=c["contract_sha256"])


def verify_profile(m,ref):
    from smoke import inspect
    check(sha(ref["profile"])==ref["profile_sha"],"profile drift")
    p=read(ref["profile"])
    check(Path(p["sim_python"]).absolute()==Path(sys.executable).absolute(),"wrong simulator venv")
    if m==OFT:
        from oft_preflight import preflight
        from batch import code
        preflight(dict(p,code_commit=code()["commit"]),True,check_port=False)
    else:
        inspect(p,True,{m})
        if m==PI:
            from priority_plan import validate_pi
            validate_pi(p["models"][PI])
            if "technical" in ref:h12_technical(ref)
    return p


def original_tree(base,model):
    rev=OLD[model]
    tree=base/("audit-"+rev)
    if not tree.exists():
        subprocess.run(["git","clone","--quiet","--shared","--no-checkout",paths.ROOT,tree],check=True)
        subprocess.run(["git","-C",tree,"checkout","--quiet","--detach",rev],check=True)
    check(subprocess.check_output(["git","-C",tree,"rev-parse","HEAD"],text=True).strip()==rev
          and not subprocess.check_output(["git","-C",tree,"status","--porcelain"]),"auditor checkout")
    return tree


def combine(done,rows,entries):
    index={r["cell_id"]:r for r in rows}
    check(entries.keys()<=index.keys(),"unexpected canonical ID")
    for r in rows:
        cid=r["cell_id"]
        if cid not in entries:continue
        e=entries[cid]
        check(e["conditions"]==r["conditions"] and digest(e["conditions"])==cid and
              all(d in done for d in r["requires"]),"identity or dependency mismatch")
        check(e["auditor_sha"]==OLD[r["conditions"]["model"]] and sha(e["receipt"])==e["receipt_sha"],
              "audit provenance")
        if cid in done:
            check(done[cid]["metrics"]==e["metrics"] and done[cid]["receipt_sha"]==e["receipt_sha"],
                  "conflicting duplicate "+cid)
        else:done[cid]=e


def replay(base,m):
    tree=original_tree(base,m)
    import tempfile
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        dest=Path(tmp)/"proof.json"
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="",GIT_OPTIONAL_LOCKS="0",PYTHONDONTWRITEBYTECODE="1",
                 PYTHONPATH=os.pathsep.join(str(tree/k) for k in ("openvla-oft","LIBERO")))
        if m==OFT:
            if (FUTURE/"plan.json").exists():check(sha(FUTURE/"plan.json")==FUTURE_SHA,"Future plan changed")
            cmd=[sys.executable,paths.HERE/"pi_import_oft.py",tree,RUNS,dest]
        else:
            cmd=[sys.executable,paths.HERE/"unified_replay.py",tree,SOURCE[m],dest,OLD[m]]
        subprocess.run(cmd,env=env,check=True)
        return read(dest)["rows"]


def h12_technical(ref):
    """Reuse only the technical evidence bound to the original approved pi05 H12 plan."""
    import numpy as np
    import shlex
    from smoke import inspect
    src=SOURCE[PI]
    root=src/"h12"
    f=root/"profile.json"
    plan=read(root/"plan.json")
    check(sha(f)==ref["h12_profile"]==plan["profile_sha"] and plan["code"]["commit"]==OLD[PI]
          and plan["technical"]==ref["technical"]==sha(src/"probe-proof.json")
          and read(root/"approval.json")==dict(plan=sha(root/"plan.json"),decision="yes"),"H12 approval")
    artifacts(read(src/"probe-proof.json"))
    p=read(f)
    inspect(p,True,{PI})
    cfg=p["models"][PI]
    check(cfg["contract_sha256"]==ref["pins"] and cfg["generation_horizon"]==12,"H12 model drift")
    flags=shlex.split(cfg["runtime_env"]["XLA_FLAGS"])
    file=src/"tuning/h12.pbtxt"
    tune=cfg["runtime_assets"]["autotuning"]
    check(tune["path"]==str(file) and tune["sha256"]==sha(file)==read(src/"tuning/manifest.json")["sha256"]
          and [x for x in flags if x.startswith("--xla_gpu_load_autotune_results_from=")]==
              ["--xla_gpu_load_autotune_results_from="+str(file)] and any(x in
              ("--xla_gpu_require_complete_aot_autotune_results","--xla_gpu_require_complete_aot_autotune_results=true",
               "--xla_gpu_require_complete_aot_autotune_results=1") for x in flags),"H12 strict tuning")
    folder=src/"probe"
    weights=set()
    for h in (10,12):
        x=np.load(folder/f"h{h}-1.npy",allow_pickle=False)
        meta=read(folder/f"h{h}-1.json")
        check(x.shape==(h,7) and np.isfinite(x).all() and meta["h"]==h and meta["seed"]==7 and
              read(folder/f"h{h}-2.json")==meta and sha(folder/f"h{h}-1.npy")==sha(folder/f"h{h}-2.npy"),
              "H12 fixed observation")
        weights.add(meta["weights"])
    check(len(weights)==1 and read(folder/"result.json")["spec"]==sha(src/"probe.json"),"H12 comparison")
