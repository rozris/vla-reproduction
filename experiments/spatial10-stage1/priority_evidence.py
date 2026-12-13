"""Independent per-cell identity, evidence and measured analysis fields."""
from pathlib import Path
import json
from statistics import mean
import subprocess
import sys

import paths
from batch import check
from inventory import read,sha
from legacy_audit import episode_files
from oft import rows,video_free,gripper_check
from oft_preflight import cpu_env


def family(c):
    return "future" if c["policy"] in ("oracle","gain_mismatch") else "h12" if c["H"]==12 else "h8"


def inspect_oft(ep,row,smoke,legacy=False,*,revision=None):
    c=row["conditions"];cfg=read(ep/"configuration.json");f=family(c)
    future=f=="future"
    md=cfg["policy_metadata"];ref=read(smoke/"a1"/f"h{c['H']}"/"policy_metadata.json")
    from bridge import effective_unnorm
    check(effective_unnorm(ep,md)==ref["unnorm_key"],"A1 effective normalization")
    for key in ("chunk_size","model_id","checkpoint_revision","checkpoint_manifest_sha256","component_dtypes",
                "quantization_config","precision","load_in_4bit","numeric_settings","attention_implementation",
                "compilation"):
        check(md[key]==ref[key],"A1 model contract: "+key)
    if f=="h12":check(md["horizon_proof"]["weights"]==ref["horizon_proof"]["weights"],"H12 head")
    check(not cfg.get("fixture") and not md.get("synthetic_fixture") and not (ep/"invalid.json").exists(),"invalid/fixture")
    expected=dict(trial=c["trial"],suite=c["suite"],seed=7,env_seed=0)
    if future:
        expected.update(task=c["task"],initial_hash=c["initial"],p=c["p"],L=c["L"],delta=c["delta_pct"]/100,
                        predictor=c["policy"],control_ms=50,internal_ms=2,budget=220,chunk=8,mode="zero")
    else:
        expected.update(task_id=c["task"],initial_state_sha=c["initial"],overlap_pct=c["p"],control_ms=50,
                        model_ms=2,chunk_size=8,policy_action_budget=220,virtual_rtt_mode="zero",stabilization_ms=500)
        if f=="h12":expected["policy"]="align12" if c["policy"]=="align12" else "fifo_full"
    for key,v in expected.items():check(cfg.get(key)==v,"OFT cell identity "+key)
    if not legacy:
        video_free(ep)
        from oft_preflight import validate_plan
        plan=read(ep.parent.parent/"plan.json")
        validate_plan(plan,f,c["policy"],c["p"],c["delta_pct"]/100,study=True)
        check(plan.get("git_commit",plan.get("git_sha"))==(revision or read(smoke/"approved-profile.json")["code_commit"]),"Study evaluator revision")
        if future:
            check(all(cfg.get(k)==v for k,v in plan.items()),"future episode/plan mismatch")
        startup=read(ep.parent/"model/policy_metadata.json")
        check(md["server_instance"]==startup["server_instance"],"Study server instance")
        subprocess.run([sys.executable,paths.HERE/"oft_child.py","audit",f,ep.parent.parent,"--folder",ep,
                        "--p",str(c["p"])],env=cpu_env(),check=True)
    gripper_check(ep,future,c["H"])


def metrics(ep,c):
    if family(c)=="future" and c["model"]=="pi05":
        return metrics(ep/"future",dict(c,model="openvla_oft"))
    if c["model"]=="pi05" or family(c)=="future":
        events=[json.loads(x) for x in (ep/"events.jsonl").read_text().splitlines()]
        actions=[r for r in events if r["kind"]=="action_begin"]
        if c["model"]=="pi05":
            end=read(ep/"terminal.json");n=end["n"];reason=end["reason"];wall=None
            ages=[a["source_age_ms"] for a in actions];errors=[a["error_ms"] for a in actions]
            rtts=[r["rtt_s"] for r in events if r["kind"]=="request"]
        else:
            end=read(ep/"episode.json");n=end["applied"];reason=end["reason"];wall=end["host_wall_s"]
            ages=[1000*a["target_age_s"] for a in actions];errors=[1000*a["alignment_error_s"] for a in actions]
            rtts=[r["measured_rtt_s"] for r in events if r["kind"]=="receipt"]
    else:
        tr=ep/"trace";end,=rows(tr/"episodes.csv");actions=rows(tr/"action_trace.csv")
        n=int(end["policy_actions"]);reason=end["termination_reason"];wall=float(end["host_wall_sec"])
        ages=[1000*float(a["physical_staleness_s"]) for a in actions]
        errors=[age-50*(int(a["action_index"])-1) for age,a in zip(ages,actions)]
        rtts=[float(r["measured_rtt_s"]) for r in rows(tr/"inference_requests.csv")]
    check(n==len(actions) and 0<n<=220 and rtts and reason in ("success","policy_budget","prediction_unavailable"),"terminal")
    source_ages=([1000*a["source_age_s"] for a in actions] if family(c)=="future" else ages)
    return dict(requests=len(rtts),mean_source_age_ms=mean(source_ages),success=reason=="success",reason=reason,actions=n,physics_s=n*.05,success_physics_s=n*.05 if reason=="success" else None,
                mean_observation_age_ms=mean(ages),mean_alignment_error_ms=mean(errors),mean_rtt_ms=1000*mean(rtts),
                episode_wall_s=wall)


def audit_new(ep,row,review,controls):
    c=row["conditions"]
    if c["model"]=="pi05":
        from verify import verify_episode
        a=verify_episode(ep,c,"study")
        check(a==read(ep/"audit.json"),"pi independent audit")
        m=read(Path(review["pi"])/"approved-profile.json")["models"]["pi05"]
        cfg=read(ep/"configuration.json")
        hello=read(ep/"handshake.json")
        check(set(hello["pi_parameter_dtypes"])=={"bfloat16"} and hello["pi_parameter_dtypes"]["bfloat16"]>0
              and hello["pi_denoising_steps"]==10,"pi BF16 sampler")
        check(cfg["runtime_assets"]==m["runtime_assets"] and cfg["runtime_env"]==m["runtime_env"]
              and cfg["contracts"]==m["contracts"],"pi reviewed runtime")
        pins=dict(a["artifacts"]);pins[str(ep/"audit.json")]=sha(ep/"audit.json")
    else:
        inspect_oft(ep,row,Path(review["oft"]),revision=review.get("unified_revision"))
        if c["policy"]=="oracle":
            from bridge import records
            from evidence import compare_trials
            compare_trials(records(Path(controls[row["requires"][0]]["episode"]),False,"oft-h8"),records(ep,True,"oft-h8"))
        pins={str(p):sha(p) for p in episode_files(ep)|{ep.parent.parent/"plan.json"}}
    return pins,metrics(ep,c)
