#!/usr/bin/env python3
"""Audit all 8 actions are dispatched one calibrated control period apart.

Completed chunks must contain 8 commands. A final chunk may be truncated by
task_success / budget / environment horizon. Queue stalls between chunks are
allowed, never counted as an action from the previous chunk.
"""
import argparse, csv, json, math, sys
from collections import defaultdict
from pathlib import Path

def read(path):
    with open(path,newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def check(folder):
    folder=Path(folder)
    cfg=json.loads((folder/"configuration.json").read_text())
    period=float(cfg["control_period_ms"])
    env_dt=float(cfg["env_step_ms"])
    k=int(cfg["chunk_size"])
    if k!=8 or not math.isfinite(period) or period<env_dt:
        raise ValueError("Expected chunk_size=8 and period>=physics timestep")
    episodes=read(folder/"episodes.csv")
    actions=read(folder/"action_trace.csv")
    by_ep=defaultdict(list)
    for row in actions:
        by_ep[(row["task_id"],row["trial"])].append(row)
    issues=[];chunks=[];full=partial=0
    tol_ms=env_dt+0.02
    for episode in episodes:
        task=episode["task_id"];trial=episode["trial"]
        key=(task,trial)
        ordered=sorted(by_ep[key],key=lambda r:float(r["virtual_action_apply_s"]))
        seen_ids=[]
        grouped={}
        prev_id=None
        for row in ordered:
            if row["source"]!="policy":continue
            rid=row["request_id"]
            if not rid:
                issues.append(f"{key}: empty policy request ID")
                continue
            if rid!=prev_id:
                if rid in grouped:issues.append(f"{key}: request {rid} actions not contiguous")
                else:
                    seen_ids.append(rid)
                    grouped[rid]=[]
            if rid not in grouped:
                issues.append(f"{key}: malformed request {rid}")
                continue
            grouped[rid].append(row)
            prev_id=rid
        if not seen_ids:
            issues.append(f"{key}: no policy chunk was executed")
        for ci,rid in enumerate(seen_ids):
            commands=grouped[rid]
            count=len(commands)
            if count>k:issues.append(f"{key}: request {rid} produced {count}>{k} actions")
            final=(ci==len(seen_ids)-1)
            if count!=k:
                partial+=1
                if not final:issues.append(f"{key}: nonfinal request {rid} has {count}/{k} actions")
            else:full+=1
            durations=[]
            for a,b in zip(commands,commands[1:]):
                elapsed=(float(b["virtual_action_apply_s"])-float(a["virtual_action_apply_s"]))*1000
                durations.append(elapsed)
                if abs(elapsed-period)>tol_ms:
                    issues.append(f"{key}: request {rid} interval {elapsed:.5f}ms != {period:.5f}ms")
            chunks.append({
                "task_id":task,"trial":trial,"request_id":rid,
                "chunk_sequence_index":ci,
                "actions_dispatched":count,"expected_actions":k,
                "terminal_truncation":bool(final and count<k),
                "termination_reason":episode.get("termination_reason","") if final else "",
                "first_action_sim_s":commands[0]["virtual_action_apply_s"],
                "last_action_sim_s":commands[-1]["virtual_action_apply_s"],
                "requested_control_period_ms":period,
                "mean_intra_chunk_interval_ms":round(sum(durations)/len(durations),6) if durations else "",
                "min_intra_chunk_interval_ms":round(min(durations),6) if durations else "",
                "max_intra_chunk_interval_ms":round(max(durations),6) if durations else "",
                "expected_full_chunk_duration_ms":8*period,
            })
        if int(float(episode["policy_actions"]))!=sum(len(grouped[i]) for i in seen_ids):
            issues.append(f"{key}: policy action count mismatch")
        if cfg.get("hold_between")=="hold_target" and float(episode.get("interstitial_zero_delta_ticks","0"))!=0:
            issues.append(f"{key}: zero_delta detected between control boundaries despite hold_target")
    summary={
        "pass":not issues,"episodes":len(episodes),
        "actions_dispatched":sum(int(float(e["policy_actions"])) for e in episodes),
        "chunk_size":k,"control_period_ms":period,
        "physics_tick_ms":env_dt,"expected_chunk_duration_ms":k*period,
        "full_chunks":full,"terminal_partial_chunks":partial,
        "note":"Terminal partial chunk can occur at task success or a finite episode budget; does not indicate dropped actions mid-chunk.",
        "scope":"Virtual action schedule and hold semantics, not real-time GPU and robot concurrency",
        "issues":issues,
    }
    out=folder/"action_chunk_audit.json"
    out.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if chunks:
        with (folder/"action_chunks.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(chunks[0]))
            writer.writeheader();writer.writerows(chunks)
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder")
    a=p.parse_args()
    result=check(a.folder)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if not result["pass"]:sys.exit(1)
