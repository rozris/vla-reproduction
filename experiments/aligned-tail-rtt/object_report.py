"""Paired causal controls. All monotonic intervals belong to one host and boot."""
import json
import math
from statistics import mean, median
from comparison import csv_rows
from tail_spec import K, check, digest, read, publish, sha
from object_spec import DUAL, SUITE, treatment
from object_diag import audited, calibrations


def intersection(start,end,spans):
    cursor=start
    total=0
    for a,b in sorted(spans):
        check(a<b,"bad interval")
        total+=max(0,min(end,b)-max(cursor,a))
        cursor=max(cursor,b)
    return total


def avg(rows,field):
    values=[r[field] for r in rows if r[field] is not None]
    return mean(values) if values else None


def trial(path,uid,result,plan):
    entry=read(path/"ledger"/(uid.replace("/","-")+".json"))
    folder=path/"attempts"/entry["attempt"]
    cfg=read(folder/"configuration.json")
    events=[json.loads(x) for x in (folder/"events.jsonl").read_text().splitlines()]
    actions=[x for x in events if x["event"]=="action"]
    rtts=[x["received"]-x["send"] for x in events if x["event"] in ("drain","install")]
    switches=[math.dist(a["action"][:3],b["action"][:3]) for a,b in zip(actions,actions[1:]) if a["rid"]!=b["rid"]]
    s=result["summary"]
    pr=plan["profile"]
    c=plan["condition"]
    task,i=uid.split("/")
    values=dict(suite=pr["suite"],model=pr["model"],condition_id=c["mode"],task=task,trial=i,uid=uid,
                initial=cfg["initial"],seed=cfg["seed"],gpu=pr["device"],round_id=cfg["round_id"],
                plan=plan["measurement_id"],calibration_sha=plan["calibration_sha"],
                C_ns=c["control_period_ns"],F_ns=c["physics_period_ns"],actions_sha=digest([a["action"] for a in actions]),
                state_sha=digest([a["state"] for a in actions]),timeout=not s["success"] and s["budget_hit"],
                rtt_ns=rtts,median_rtt_ns=median(rtts),p95_rtt_ns=sorted(rtts)[math.ceil(.95*len(rtts))-1],
                switch_translation_l2=mean(switches) if switches else None,
                first_close_command=next((a["n"]+1 for a in actions if a["action"][-1]>0),None),
                first_two_pad_contact=next((a["n"]+1 for a in actions if a["two_pad_contacts"]),None),
                internal_horizon=actions[-1]["horizon"],env_done=actions[-1]["env_done"],
                task_success=actions[-1]["task_success"],before_load=cfg["load"],after_load=read(folder/"end-load.json"),**s)
    return values


def compare(rows,conditions):
    result=[]
    for m in K:
        for a,b in [("tail_a","tail_b"),("tail_b","fifo_k"),("tail_b","head_d"),
                    ("sync_k","sync_d"),("tail_b","sync_d")]:
            if b not in conditions: continue
            x,y=[{r["uid"]:r for r in rows if r["model"]==m and r["condition_id"]==k} for k in (a,b)]
            pairs=[(x[i],y[i]) for i in sorted(x.keys() & y.keys())]
            wins=[p for p in pairs if all(t["success"] for t in p)]
            loss=sum(u["success"] and not v["success"] for u,v in pairs)
            gain=sum(v["success"] and not u["success"] for u,v in pairs)
            row=dict(model=m,left=a,right=b,paired=len(pairs),both_success=len(wins),loss=loss,gain=gain,
                     neither=len(pairs)-len(wins)-loss-gain,drop_pp=100*(loss-gain)/len(pairs) if pairs else None)
            for j,label in enumerate(("left","right")):
                side=[pair[j] for pair in wins]
                for key in ("N","P_ns","V_ns","W_ns","installed","issued","mean_age_p_ns","mean_age_v_ns"):
                    row[label+"_common_"+key]=avg(side,key)
                for key in ("issued","installed"):
                    row[label+"_"+key+"_per100_common"]=100*sum(r[key] for r in side)/sum(r["N"] for r in side) if side else None
            result.append(row)
    return result


def summary(rows,m,mode,planned):
    wins=[r for r in rows if r["success"]]
    out=dict(model=m,condition_id=mode,planned=planned,valid=len(rows),provisional=len(rows)!=planned,
             success_rate=len(wins)/len(rows) if rows else None,successes=len(wins),
             timeouts=sum(r["timeout"] for r in rows))
    for k in ("N","P_ns","V_ns","W_ns","issued","installed","mean_age_p_ns","mean_age_v_ns",
              "max_rtt_ns","later_wait_ns","switch_translation_l2","first_close_command","first_two_pad_contact","peer_fraction"):
        out["mean_"+k]=avg(rows,k)
        out["success_"+k]=avg(wins,k)
    return out


def report(out,h,dest,*,quiet=False):
    check(h,"no sweep")
    cals=calibrations(out,h) if all((out/m/"calibration.json").is_file() for m in K) else {}
    rows=[];missing=[];sums=[];tasks=[];loads=[]
    ids=h["trials"]
    for mode in h["conditions"]:
        for model,pr in h["profiles"].items():
            path=out/model/mode
            if mode!="sync_k" and path.exists():
                check(cals,"comparison without both calibrations")
            results=audited(out,pr,mode)
            if results:
                plan=read(path/"plan.json")
                rows.extend(trial(path,u,r,plan) for u,r in results.items())
            missing.extend(dict(model=model,condition_id=mode,uid=u) for u in ids if u not in results)
            for f in path.glob("attempts/*/invalid.json"):
                loads.append(dict(model=model,condition_id=mode,attempt=f.parent.name,**read(f)))
    for r in rows:
        stage=out/"rounds"/r["round_id"]
        spec=read(stage/"round.json")
        peers=[(q["start_ns"],q["end_ns"]) for q in rows if q["round_id"]==r["round_id"] and q["model"]!=r["model"]]
        start,end=r["start_ns"],r["end_ns"]
        overlap=intersection(start,end,peers)
        last=max((b for a,b in peers),default=None)
        r.update(peer_overlap_ns=overlap,peer_fraction=overlap/r["W_ns"],
                 after_peer_last_eval_ns=max(0,end-max(last,start)) if last else None,
                 single_lane=len(spec["models"])==1,peer_audited_trials=len(peers))
    for m in K:
        for mode in h["conditions"]:
            items=[r for r in rows if (r["model"],r["condition_id"])==(m,mode)]
            sums.append(summary(items,m,mode,len(ids)))
            for t in sorted({u.split("/")[0] for u in ids}):
                subset=[r for r in items if r["task"]==t]
                tasks.append(dict(task=t,**summary(subset,m,mode,sum(u.startswith(t+"/") for u in ids))))
    rounds=[dict(round_id=f.parent.name,**read(f)) for f in out.glob("rounds/*/end.json")]
    coverage=dict(schema=h["schema"],valid=len(rows),planned=len(rows)+len(missing),missing=len(missing),
                  complete=not missing and len(cals)==2,invalid_attempts=len(loads),
                  whole_elapsed_ns=max(x["end_ns"] for x in rounds)-min(x["start_ns"] for x in rounds) if rounds else None,
                  round_elapsed_ns=sum(x["end_ns"]-x["start_ns"] for x in rounds),
                  model_W_ns={m:sum(r["W_ns"] for r in rows if r["model"]==m) for m in K})
    if dest:
        dest=dest.resolve()
        check(not dest.is_relative_to(out),"analysis outside output")
        dest.mkdir(parents=True)
        for name,table in dict(trials=rows,summary=sums,tasks=tasks,missing=missing,invalid=loads,rounds=rounds,
                comparisons=compare(rows,h["conditions"]),
                calibrations=[dict(model=m,pin=pin,R_ns=c["R_ns"],source=c["source"]) for m,(pin,c) in cals.items()]).items():
            with (dest/(name+".csv")).open("x") as f: csv_rows(f,table)
        publish(dest/"coverage.json",coverage)
    if not quiet: print(json.dumps(coverage))
    return rows,coverage


def compare_loads(serial,dual,dest,schemas=None):
    """Use the same two board assignments sequentially, then concurrently."""
    from object_diag import header
    from object_spec import SERIAL
    check(not any(dest.is_relative_to(p) for p in (serial,dual)),"comparison outside measurements")
    left,right=header(serial),header(dual)
    check((left["schema"],right["schema"])==(schemas or (SERIAL,DUAL)) and
          left["scope"]==right["scope"]=="smoke","serial and dual smoke only")
    for m in K:
        def controlled(h):
            return {k:v for k,v in h["profiles"][m].items() if k not in ("experiment","load","allocation_sha")}
        check(controlled(left)==controlled(right),"different Smoke resources")
    def collect(src,h):
        data,cov=report(src,h,None)
        check(cov["complete"],"incomplete Smoke")
        return {(r["model"],r["condition_id"],r["uid"]):r for r in data},cov
    a,sa=collect(serial,left)
    b,sb=collect(dual,right)
    check(a.keys()==b.keys(),"Smoke pairing")
    rows=[]
    for (model,cond,uid),x in a.items():
        y=b[model,cond,uid]
        check((x["seed"],x["initial"])==(y["seed"],y["initial"]),"unpaired")
        row=dict(model=model,condition_id=cond,uid=uid,device=x["gpu"],same_actions=x["actions_sha"]==y["actions_sha"],
                 same_trajectory=x["state_sha"]==y["state_sha"],same_success=x["success"]==y["success"])
        for k in ("mean_rtt_ns","max_rtt_ns","C_ns","F_ns","W_ns","later_wait_ns","peer_fraction"):
            row["serial_"+k]=x[k]
            row["dual_"+k]=y[k]
            row["delta_"+k]=y[k]-x[k]
        rows.append(row)
    dest.mkdir(parents=True)
    with (dest/"load_pairs.csv").open("x") as f:csv_rows(f,rows)
    publish(dest/"loads.json",dict(serial=sa,dual=sb,
            sync_mean_max_rtt_ns={m:{name:mean(v["max_rtt_ns"] for (model,mode,_),v in data.items()
                                       if model==m and mode=="sync_k")
                                for name,data in (("serial",a),("dual",b))} for m in K}))


if __name__=="__main__":
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser()
    for key in ("serial","dual","out"):p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    compare_loads(args.serial.resolve(),args.dual.resolve(),args.out.resolve())
