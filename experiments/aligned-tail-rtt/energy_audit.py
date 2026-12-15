"""Reconstruct energy from saved samples using clipped segments and raw event times."""
import math
from board_energy import verify_trace
from tail_spec import check, digest, read, sha


def reference(trace,start,end,counter=False):
    """Independent quadrature: integrate each linear segment using its midpoint."""
    if trace is None:
        return None, "off"
    x,y = ("counter_ns","counter_mj") if counter else ("t_ns","power_w")
    rows = trace["samples"]
    if not rows or rows[0][x]>start or rows[-1][x]<end:
        return None,"unbracketed"
    terms = []
    gap = reset = False
    for a,b in zip(rows,rows[1:]):
        l,r = max(start,a[x]),min(end,b[x])
        if r<=l:
            continue
        if a[y] is None or b[y] is None:
            return None,"missing"
        dt = b[x]-a[x]
        gap |= dt>trace["config"]["max_gap_ns"]
        delta = b[y]-a[y]
        if counter:
            reset |= delta<0
            terms.append(delta*(r-l)/dt/1000)
        else:
            midpoint = a[y]+delta*((l-a[x])+(r-a[x]))/(2*dt)
            terms.append(midpoint*(r-l)/1e9)
    if gap:
        return None,"gap"
    if reset:
        return None,"counter reset"
    value = math.fsum(terms)
    if counter and value<=0:
        return None,"no counter increment"
    return value,None


def verify_span(trace,span,bounds):
    a,b = bounds
    check(type(a) is type(b) is int and a<b and (span["start_ns"],span["end_ns"])==bounds,
          "integration boundary")
    for key,err in (("energy_j","error"),("counter_j","counter_error")):
        expected,reason = reference(trace,a,b,key=="counter_j")
        value = span[key]
        check(span[err]==reason and ((expected is None and value is None) or
              (expected is not None and type(value) in (float,int) and value>0 and
               math.isclose(expected,value,rel_tol=1e-9,abs_tol=1e-10))),"independent integration "+key)


def evidence(folder,profile,binding,bounds):
    data = read(folder/"energy.json")
    check(data["binding"]==binding and data["profile"]==digest(profile)
          and data["spans"].keys()==bounds.keys(),"energy evidence identity")
    trace = data["trace"]
    verify_trace(profile,trace)
    for name,limits in bounds.items():
        verify_span(trace,data["spans"][name],limits)
    samples = trace["samples"] if trace else []
    gaps = [b["t_ns"]-a["t_ns"] for a,b in zip(samples,samples[1:])]
    return dict(samples=len(samples),missing_samples=sum(s["power_w"] is None for s in samples),
                max_gap_ns=max(gaps,default=None),mean_gap_ns=sum(gaps)/len(gaps) if gaps else None,
                interval_ms=profile["energy"]["interval_ms"],mode=profile["energy"]["mode"],
                gpu_uuid=profile["device"]["uuid"],counter_probe_error=trace["probe_error"] if trace else "off",
                **{f"{name}_{field}":value for name,span in data["spans"].items()
                   for field,value in span.items()})


def audit_energy(root,profile,cfg,events,warm,summary,requests,actions):
    start = events[0]["wall"]
    end = start+summary["W_ns"]
    closed = end+summary["drain_ns"]
    warm_start = warm[0]["evidence"]["entered"]
    warm_end = warm[1]["evidence"]["saved"]
    check(warm_start <= warm[0]["send"] < warm[0]["received"] <= warm[0]["evidence"]["saved"]
          <= warm[1]["evidence"]["entered"] <= warm[1]["send"] < warm[1]["received"] <= warm_end <= start,
          "warmup ordering")
    trial = evidence(root,profile,root.name,dict(warmup=(warm_start,warm_end),evaluation=(start,end),
                                                drain=(end,closed),inclusive=(start,closed)))
    link = cfg["server"]["energy_load"]
    sessions = root.parent.parent/"sessions"
    session = sessions/link["session"]
    check(session.resolve().parent==sessions.resolve() and session.name==link["session"]
          and sha(session/"energy.json")==link["sha"],"startup receipt")
    check(link["end_ns"]<=warm_start,"load overlaps warmup")
    load = evidence(session,profile,cfg["server"]["identity"],{"load":(link["start_ns"],link["end_ns"])})
    # G includes requests whose actions may arrive during drain. Also report
    # a numerator using only responses already received by terminal.
    received = profile["K"]*sum(r["received"]<=end for r in requests)
    g,n = summary["generated"],summary["N"]
    w,v = summary["W_ns"]/1e9,summary["V_ns"]/1e9
    e,inc = trial["evaluation_energy_j"],trial["inclusive_energy_j"]
    trial.update(load_session=session.name,received_by_terminal=received,
                 mean_power_w=e/w if e else None,virtual_normalized_w=e/v if e else None,
                 generated_per_j=g/e if e else None,applied_per_j=n/e if e else None,
                 received_per_j=received/e if e else None,
                 generated_inclusive_per_j=g/inc if inc else None,applied_inclusive_per_j=n/inc if inc else None,
                 generated_per_wall_s=g/w,applied_per_wall_s=n/w,
                 generated_per_virtual_s=g/v,applied_per_virtual_s=n/v,
                 actions_sha=digest([a["action"] for a in actions]),
                 trajectory_sha=digest([a["state"] for a in actions]))
    return dict(trial=trial,load=load)
