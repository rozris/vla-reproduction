"""Independent index arithmetic for Object. No dependency on the queue implementation."""
import statistics
from tail_spec import MULTI_SUITE_QUEUE_SCHEMAS, P50_SCHEMAS, STEP2_DYNAMIC_MODES, STEP2_SCHEMAS, TICK, budget_for, check
from object_spec import DUAL, K
from tail_audit import clocks

def replay(c,events):
    if c.get("condition_id") in STEP2_DYNAMIC_MODES:
        from step2_audit import replay_step2
        return replay_step2(c, events)
    it = iter(events)

    def pop(kind):
        event = next(it,None)
        check(event and event["event"]==kind,"event order: expected "+kind)
        return event

    budget = budget_for(c)
    mode = c["condition_id"]
    ctrl,phys = clocks(dict(c,mode="aligned_tail" if c["p"] else "sync"))
    k,lead,q = c["K"], c["L"], phys//TICK
    half = k//2
    first = half if mode=="sync_d" else k
    stride = k if mode in ("fifo_k","fifo_a","sync_k") else half
    check((c["first_take"],c["steady_take"],c["reference_D"])==(first,stride,half),"adoption lengths")
    start = wall = pop("start")["wall"]
    actions,requests = [],[]
    v = installed = 0

    def submit(n):
        r = pop("submit")
        check((r["rid"],r["capture_n"],r["capture_p"],r["capture_v"])==(len(requests)+1,n,n*phys,v)
              and wall<=r["capture_start"]<=r["copied"]<=r["submit_ns"],"capture boundary")
        requests.append(dict(r,installed_at=None,used=0,unused=k,skip=0))
        return r["submit_ns"]

    def receive(n,drain=False):
        nonlocal v,installed
        e = pop("drain" if drain else "install")
        r = requests[-1]
        evidence = e["evidence"]
        check(e["rid"]==r["rid"]==installed+1 and e["n"]==n and
              wall<=e["take_start"]<=e["taken"] and
              r["submit_ns"]<=evidence["entered"]<=e["send"]<e["received"]<=
              evidence["trace_received"]<=evidence["saved"]<=e["taken"],"response identity/time")
        rtt = e["received"]-e["send"]
        if not drain and c["experiment"] in STEP2_SCHEMAS:
            check((e["rtt_ns"],e["replaced_active"],e["m_rtt"],e["late_arrival_steps"]) ==
                  (rtt,0,0,0),"fixed-stride install evidence")
        ready = r["capture_v"]+rtt
        elapsed = n-r["capture_n"]
        skip = half if installed and not drain and mode in ("tail_a","tail_b") else 0
        suffix = 0 if drain else k-(stride if installed else first)-skip
        check((e["elapsed"],e["suffix"])==(elapsed,suffix),"elapsed/suffix")
        wait = 0 if drain else max(0,rtt-elapsed*ctrl)
        v += wait
        check((e["ready_v"],e["wait_ns"],e["v"],e["skip"])==(ready,wait,v,skip),"wait conservation")
        if not drain:
            check(n-r["capture_n"]==(lead if installed else 0),"elapsed lead")
            r.update(installed_at=n,unused=k-skip-suffix)
            installed += 1
        r.update(e,rtt_ns=rtt,queue_ns=evidence["entered"]-r["submit_ns"],
                 encode_ns=e["send"]-evidence["entered"],snapshot_ns=r["copied"]-r["capture_start"],
                 trace_ns=evidence["trace_received"]-e["received"],save_ns=evidence["saved"]-evidence["trace_received"],
                 blocked_ns=e["taken"]-e["take_start"],observation_sha=evidence.get("observation_sha"))
        for key in ("server_begin","server_end","raw_sha","canonical_sha"):
            r[key] = evidence[key]
        check(e["send"]<=r["server_begin"]<=r["server_end"]<=e["received"],"loopback server timing")
        return e["taken"]

    for n in range(budget):
        boundary = n==0 or (n>=first and (n-first)%stride==0)
        if n==0 or (not lead and boundary):
            wall = submit(n)
        if boundary:
            wall = receive(n)
        if lead and n>=first-lead and (n-first+lead)%stride==0:
            wall = submit(n)
        a = pop("action")
        rid = 1 if n<first else 2+(n-first)//stride
        r = requests[rid-1]
        offset = lead if rid>1 and mode in ("fifo_k","fifo_a","head_d") else 0
        idx = n-r["capture_n"]-offset
        check(a["offset"]==offset,"unexpected source offset")
        check((a["rid"],a["index"],a["n"])==(rid,idx,n) and r["installed_at"] is not None
              and idx==r["skip"]+r["used"]<k,"wrong action position")
        check(wall<=a["begin"]<=a["end"] and type(a["success"]) is bool,"action time")
        check(a["commands"]==a["goals"]==1 and a["ticks"]==q and abs(a["delta_ns"]-phys)<=200
              and abs(a["elapsed_ns"]-(n+1)*phys)<=200,"physics")
        age_p = a["p_ns"]-r["capture_p"]
        age_v = a["v_ns"]-r["capture_v"]
        check(age_p==(idx+offset)*phys and age_v-(idx+offset)*ctrl==r["wait_ns"],"request age")
        check((a["p_ns"],a["v_ns"],a["age_p_ns"],a["age_v_ns"],a["error_p_ns"],a["error_v_ns"])==
              (n*phys,v,age_p,age_v,age_p-idx*phys,age_v-idx*ctrl),"P/V alignment")
        r["used"] += 1
        r["unused"] -= 1
        v += ctrl
        wall = a["end"]
        actions.append(a)
        if a["success"]:break
    n = len(actions)
    terminal = pop("terminal")
    pending = len(requests) if installed<len(requests) else None
    waits = sum(r["wait_ns"] for r in requests[:installed])
    check(v==n*ctrl+waits,"virtual conservation")
    check(terminal==dict(event="terminal",success=actions[-1]["success"],n=n,p_ns=n*phys,v_ns=v,wait_ns=waits,
                         wall=wall,remaining=requests[installed-1]["unused"],pending=pending),"terminal")
    if pending:wall = receive(n,True)
    closed = pop("closed")["wall"]
    check(closed>=wall and not list(it),"post-terminal activity")
    prefix = sum(r["skip"] for r in requests)
    suffix = sum(r["suffix"] for r in requests)
    left = terminal["remaining"]
    drained = k if pending else 0
    check(len(requests)==1+(max(0,n-first+lead)+stride-1)//stride
          and installed==1+(max(0,n-first)+stride-1)//stride
          and len(requests)*k==n+prefix+suffix+left+drained
          and all(r["used"]+r["skip"]+r["suffix"]+r["unused"]==k and r["unused"]>=0
                  for r in requests), "generated action balance")
    for r in requests:
        r["concurrent_ns"] = sum(max(0,min(a["end"],r["received"])-max(a["begin"],r["send"]))
                                 for a in actions if a["rid"]<r["rid"])
        r["server_overlap_ns"] = sum(max(0,min(a["end"],r["server_end"])-max(a["begin"],r["server_begin"]))
                                     for a in actions if a["rid"]<r["rid"])
    summary = dict(success=terminal["success"],N=n,P_ns=n*phys,V_ns=v,W_ns=terminal["wall"]-start,
                   drain_ns=closed-terminal["wall"],wait_ns=waits,issued=len(requests),
                   first_wait_ns=requests[0]["wait_ns"],later_wait_ns=waits-requests[0]["wait_ns"],
                   generated=k*len(requests),applied=n,budget_hit=n==budget,
                   max_abs_error_p_ns=max(abs(a["error_p_ns"]) for a in actions),
                   mean_error_v_ns=statistics.mean(a["error_v_ns"] for a in actions),
                   max_abs_clock_error_ns=max(abs(a["elapsed_ns"]-(i+1)*phys) for i,a in enumerate(actions)),installed=installed,
                   start_ns=start,end_ns=terminal["wall"],prefix_drop=prefix,suffix_drop=suffix,
                   active_left=left,drain_unused=drained,skipped=prefix+suffix,unused=sum(r["unused"] for r in requests),
                   mean_rtt_ns=statistics.mean(r["rtt_ns"] for r in requests),
                   max_rtt_ns=max(r["rtt_ns"] for r in requests),
                   server_overlap_ns=sum(r["server_overlap_ns"] for r in requests),
                   wall_overlap_ns=sum(r["concurrent_ns"] for r in requests),
                   mean_age_p_ns=statistics.mean(a["age_p_ns"] for a in actions),
                   mean_age_v_ns=statistics.mean(a["age_v_ns"] for a in actions))
    return summary,requests,actions


def round_binding(folder,plan,cfg,summary,actions):
    if plan["schema"] in MULTI_SUITE_QUEUE_SCHEMAS:
        check(actions[0]["horizon"]>10+plan["profile"]["budget"],"internal horizon")
    for n,a in enumerate(actions,1):
        check(a["task_success"] is a["env_done"] is a["success"] and a["core_done"] is False
              and a["horizon"]==actions[0]["horizon"] and a["horizon"]>a["timestep"]==n+10
              and isinstance(a["two_pad_contacts"],list)
              and all(isinstance(k,str) for k in a["two_pad_contacts"]),"Object termination evidence")
    from tail_spec import digest, read, sha
    import re
    root=folder.parents[1]
    out=root.parent.parent
    check(re.fullmatch("[0-9a-f]{32}",cfg["round_id"]),"round id")
    stage=out/"rounds"/cfg["round_id"]
    spec=read(stage/"round.json")
    model=plan["profile"]["model"]
    from pi_device import select
    renderer=cfg["renderer"]
    check(renderer["egl_index"]>=0 and renderer["current"] is True,"EGL evidence")
    select(plan["profile"]["device"],[(renderer["uuid"],renderer["pci"])])
    if model=="openvla_oft":
        proof=cfg["server"]["proof"]["cuda"]
        check(proof["torch_id"]==0 and proof["torch_count"]==1,"torch device")
    sweep=read(out/"sweep.json")
    check(root.parent.name==model and root.name==spec["mode"]==plan["condition"]["condition_id"]
          and spec["sweep"]==sha(out/"sweep.json") and spec["approval"] is True
          and sweep["profiles"][model]==plan["profile"] and spec["profile"][model]==digest(plan["profile"])
          and sha(stage/"round.json")==cfg["round_sha"] and model in spec["models"]
          and len(set(spec["models"]))==len(spec["models"]) and set(spec["models"])<=set(K)
          and (plan["schema"] in (DUAL,P50_SCHEMAS[1],STEP2_SCHEMAS[1]) or spec["models"]==[model]),"wrong supervisor session")
    for m in spec["models"]:
        token=digest(sweep["profiles"][m])
        check(read(stage/(m+".loaded"))["profile"]==token==spec["profile"][m]
              and read(stage/(m+".ready"))==dict(profile=token,model=m,
                  plan=sha(out/m/spec["mode"]/"plan.json")), "peer receipt")
    check(read(stage/"start")["at_ns"]<=read(stage/"evaluate")["at_ns"]<=summary["start_ns"],
          "evaluation before release")
