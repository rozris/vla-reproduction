"""Independent closed-form replay of request boundaries, action indices and three clocks."""
import csv
from fractions import Fraction
import math
import json
import statistics
import numpy as np
from tail_spec import K, QUEUE_SCHEMAS, ENERGY, CAL, CAL50, FIXED, SCHEMA, DESIGNS, FOUR_SCHEMAS, independent_seed, budget_for, SUITE, TICK, check, digest, read, sha, publish


def clocks(c):
    # Reconstruct C independently from the exact target, F from the treatment.
    k = K[c["model"]]
    lead = math.ceil(Fraction(k*c["p"],100))
    mode = c["period_mode"]
    check((c["K"],c["L"],c["D"])==(k,lead,k-lead) and
          ((c["mode"]=="sync" and c["p"]==0 and mode==FIXED) or
           (c["mode"]=="aligned_tail" and c["p"] in (10,25,50) and mode in (FIXED,CAL,CAL50))),
          "invalid queue contract")
    target = Fraction(*c["target_ns"])
    check(target>0 and (mode!=FIXED or target==50_000_000),"invalid target")
    ctrl = math.ceil(target/TICK)*TICK
    phys = ctrl if mode==CAL else 50_000_000
    check(all(type(c[key]) is int for key in ("control_period_ns","physics_period_ns","physics_ticks"))
          and ctrl==c["control_period_ns"]==c["period_ns"] and phys==c["physics_period_ns"]
          and phys//TICK==c["physics_ticks"]==c["ticks"]
          and Fraction(*c["rounding_ns"])==ctrl-target,"clock contract")
    return ctrl,phys


def calibration_binding(plan):
    c = plan["condition"]
    check(plan["schema"] in (SCHEMA,*DESIGNS),"unknown audit schema")
    if plan["schema"] in DESIGNS:
        from tail_spec import validate_profile
        profile = plan["profile"]
        validate_profile(profile,plan["scope"])
        check(c["experiment"]==profile["experiment"]==plan["schema"],"plan namespace")
        check(plan["trials"]==DESIGNS[plan["schema"]].trials(plan["scope"]) and c["suite"]==profile["suite"] and
              c["model"]==profile["model"] and budget_for(c)==profile["budget"],"GO plan binding")
    if plan["schema"]==ENERGY:
        check(plan["energy"]==profile["energy"],"energy plan mismatch")
    path = plan["calibration_path"]
    if c["period_mode"]==FIXED:
        check(path is None and plan["calibration_sha"] is None,"unexpected calibration")
        return
    check(path and sha(path)==plan["calibration_sha"],"calibration hash")
    cal = read(path)
    if plan["schema"] in DESIGNS:
        check(cal["schema"]==plan["schema"]+".sync-max" and cal["suite"]==c["suite"] and
              cal["model"]==c["model"] and cal["trials"]==plan["trials"],"calibration group")
    if plan["schema"]==ENERGY:
        check(cal["energy"]==plan["energy"],"wrong energy calibration")
    maxima = [entry["max_ns"] for entry in cal["episodes"].values()]
    check(cal["profile"]==digest(plan["profile"]) and cal["scope"]==plan["scope"] and
          set(cal["episodes"])==set(plan["trials"]) and all(type(x) is int and x>0 for x in maxima)
          and cal["R_ns"]==[sum(maxima),len(maxima)] and cal["factor"]==[3,2]
          and Fraction(*c["target_ns"])==Fraction(3*sum(maxima),2*len(maxima)*c["L"]),
          "episode maxima or calibration target")


def replay(c,events):
    it = iter(events)

    def pop(kind):
        event = next(it,None)
        check(event and event["event"]==kind,"event order: expected "+kind)
        return event

    budget = budget_for(c)
    ctrl,phys = clocks(c)
    k,lead,q = c["K"], c["L"], phys//TICK
    d = k-lead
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
        ready = r["capture_v"]+rtt
        skip = 0 if drain or not installed else lead
        wait = 0 if drain else max(0,rtt-skip*ctrl)
        v += wait
        check((e["ready_v"],e["wait_ns"],e["v"],e["skip"])==(ready,wait,v,skip),"wait conservation")
        if not drain:
            check(n-r["capture_n"]==skip,"incorrect skip")
            r.update(installed_at=n,unused=k-skip)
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
        if not lead and n%k==0:
            wall = submit(n)
        if lead and n==0:
            wall = submit(0)
        if not n or (n>=k and (n-k)%d==0):
            wall = receive(n)
        if lead and n and n%d==0:
            wall = submit(n)
        a = pop("action")
        rid = 1 if n<k else 2+(n-k)//d
        r = requests[rid-1]
        idx = n-(rid-1)*d
        check((a["rid"],a["index"],a["n"])==(rid,idx,n) and r["installed_at"] is not None
              and idx==r["skip"]+r["used"]<k,"wrong action position")
        check(wall<=a["begin"]<=a["end"] and type(a["success"]) is bool,"action time")
        check(a["commands"]==a["goals"]==1 and a["ticks"]==q and abs(a["delta_ns"]-phys)<=200
              and abs(a["elapsed_ns"]-(n+1)*phys)<=200,"physics")
        age_p = a["p_ns"]-r["capture_p"]
        age_v = a["v_ns"]-r["capture_v"]
        check(age_p==idx*phys and age_v-idx*ctrl==r["wait_ns"],"request age")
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
    check(len(requests)==(n+d-1)//d and installed==1+(max(n-k,0)+d-1)//d and
          sum(r["skip"] for r in requests)==lead*(installed-1) and
          all(r["used"]+r["skip"]+r["unused"]==k and r["unused"]>=0 for r in requests),"chunk accounting")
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
                   skipped=lead*(installed-1),unused=sum(r["unused"] for r in requests),
                   mean_rtt_ns=statistics.mean(r["rtt_ns"] for r in requests),
                   max_rtt_ns=max(r["rtt_ns"] for r in requests),
                   server_overlap_ns=sum(r["server_overlap_ns"] for r in requests),
                   wall_overlap_ns=sum(r["concurrent_ns"] for r in requests),
                   mean_age_p_ns=statistics.mean(a["age_p_ns"] for a in actions),
                   mean_age_v_ns=statistics.mean(a["age_v_ns"] for a in actions))
    return summary,requests,actions


def payload(root,model,rid,ev,init,prior,proof=None):
    from beyond_eval.serving.protocol import unpack,decode_request
    from verify import reference_inputs
    from tail_spec import K
    from tail_wire import packet_hash
    f = root/f"wire-{rid}.npz"
    check(sha(f)==ev["sha256"],"changed packet")
    with np.load(f,allow_pickle=False) as z:
        req,resp,trace_packet = (z[name].tobytes() for name in ("request","response","trace_packet"))
    obs,meta = decode_request(req)
    data = unpack(trace_packet)
    trace = json.loads(data["trace"].item())
    result = unpack(resp)
    suite = init.get("suite",SUITE)
    if "suite" in init:
        check(trace["suite"]==result["suite"].item()==proof["suite"]==suite,"returned suite")
        if model=="openvla_oft":
            check(trace["signature"]["unnorm_key"]==proof["metadata"]["unnorm_key"]
                  and trace["signature"]["do_sample"] is False
                  and data["input/input_ids"].tolist()==proof["prompt_ids"][digest(init["language"])],
                  "OFT prompt or normalization")
    check(trace["rid"]==meta["request_id"]==result["rid"].item()==rid and
          meta["suite"]==suite and meta["task"]==trace["language"]==init["language"] and
          trace["session"]==init["session"] and trace["before"]==prior and trace["after"] and
          trace["request_sha"]==packet_hash(req) and trace["response_sha"]==packet_hash(resp)
          and ev["observation_sha"]==trace["request_sha"],"RPC binding")
    raw = data["raw"]
    check(ev["raw_sha"]==packet_hash(raw.tobytes()) and
          ev["canonical_sha"]==packet_hash(result["actions"].tobytes()) and
          all(ev[t]==trace[t] for t in ("server_begin","server_end")),"trace mismatch")
    check(raw.shape==(K[model],7) and np.isfinite(raw).all(),"raw output")
    expected = raw.astype(np.float64)
    if model=="openvla_oft":
        expected[:,-1] = -np.sign(2*raw[:,-1]-1)
        check(all("input/"+x in data for x in ("input_ids","pixel_values","proprio")),"OFT inputs")
    else:
        for name,value in reference_inputs(model,obs,meta["task"]).items():
            check(np.array_equal(data["input/"+name],value),"pi input "+name)
    check(result["actions"].dtype==data["canonical"].dtype==np.float64 and
          np.array_equal(expected,result["actions"]) and np.array_equal(expected,data["canonical"]),
          "action conversion")
    return expected,trace["after"]


def csv_data(rows):
    import io
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v for k,v in row.items()})
    return stream.getvalue().encode()


def audit(root,plan,uid,*,create=False):
    check(not (root/"invalid.json").exists(),"invalid attempt")
    calibration_binding(plan)
    events = [json.loads(line) for line in (root/"events.jsonl").read_text().splitlines()]
    if plan["schema"] in QUEUE_SCHEMAS:
        from object_audit import replay as diagnostic_replay
        summary,req,actions = diagnostic_replay(plan["condition"],events)
    else:
        summary,req,actions = replay(plan["condition"],events)
    states = [a["state"] for a in actions]
    dims = {key:len(x) for key,x in states[0].items()}
    objects = {key[:-4] for key in dims if key.startswith("object/") and key.endswith("/pos")}
    check(dims["eef"]==3 and dims["eef_rotation"]==9 and dims["gripper"]==2 and
          dims["qpos"]>0 and dims["qvel"]>0 and objects and
          all(dims[obj+"/pos"]==3 and dims[obj+"/quat"]==4 for obj in objects),"state schema")
    for state in states:
        check(state.keys()==dims.keys() and all(len(values)==dims[key] and all(math.isfinite(x) for x in values)
               for key,values in state.items()),"state values")
    summary["eef_path_after_first_m"] = sum(math.dist(x["eef"],y["eef"]) for x,y in zip(states,states[1:]))
    summary["joint_path_after_first"] = sum(math.dist(x["qpos"],y["qpos"]) for x,y in zip(states,states[1:]))
    cfg = read(root/"configuration.json")
    profile = plan["profile"]
    check(cfg["id"]==uid and cfg["measurement"]==plan["measurement_id"] and
          profile["initial"][uid]==cfg["initial"] and cfg["seed"]==trial_seed(profile,uid),"trial binding")
    if plan["schema"] in QUEUE_SCHEMAS:
        from object_audit import round_binding
        round_binding(root,plan,cfg,summary,actions)
    if plan["schema"] in FOUR_SCHEMAS:
        import hashlib
        task_id,trial_id = map(int,uid.split("/"))
        coordinate = ["sha256-json32-v1",7,profile["suite"],profile["model"],task_id,trial_id]
        raw_key = json.dumps(coordinate,separators=(",",":")).encode()
        check(cfg["seed"]==int.from_bytes(hashlib.sha256(raw_key).digest()[:4],"big"),"independent seed")
    hello = read(root/"handshake.json")
    init = hello["init"]
    proof = cfg["server"]["proof"]
    if plan["schema"] in DESIGNS:
        from go_assets import ready_binding
        ready_binding(profile,proof)
        task = profile["tasks"][uid.split("/")[0]]
        check(init["suite"]==hello["hello"]["suite"]==cfg["suite"]==profile["suite"]
              and init["uid"]==uid and cfg["language"]==task["language"] and cfg["task"]==task,
              "GO trial suite/task mismatch")
        summary["generation_efficiency"] = summary["generated"]*plan["condition"]["control_period_ns"]/summary["V_ns"]
    else:
        check(init.get("suite",SUITE)==SUITE,"foreign suite")
    check(init["identity"]==hello["hello"]["identity"]==cfg["server"]["identity"]==digest(proof)
          and proof["profile"]==digest(profile) and proof["cuda"]["device"]==profile["device"] and
          cfg["renderer"]["cuda"]["device"]==profile["device"] and cfg["renderer"]["current"] and
          init["session"]==hello["hello"]["session"]==root.name and init["seed"]==cfg["seed"]
          and init["language"]==cfg["language"],"runtime identity")
    check(profile["K"]==plan["condition"]["K"] and proof["cuda"]["logical"]==0
          and cfg["renderer"]["cuda"]["logical"]==0 and
          proof["cuda"]["driver_api"]==cfg["renderer"]["cuda"]["driver_api"],"CUDA/renderer")
    if profile["model"]=="pi05":
        check(proof["dtype"]=="bfloat16" and proof["steps"]==10 and proof["cuda"]["jax_id"]==0
              and proof["runtime"]["jax_enable_compilation_cache"] is False,"pi05 runtime")
    else:
        md = proof["metadata"]
        check(md["model"]=="openvla_oft" and md["chunk_size"]==8 and
              md["checkpoint_manifest_sha256"]==profile["pins"]["checkpoint"] and
              md["precision"]=="bf16" and not md["load_in_4bit"] and md["compilation"]=="disabled","OFT runtime")
    first = prior = hello["hello"]["initial"]
    warm = read(root/"warmup.json")
    check([r["rid"] for r in warm]==[-1,0],"warmup count")
    for r in warm:
        _,prior = payload(root,profile["model"],r["rid"],r["evidence"],init,prior,proof)
    prior = first
    chunks = {}
    for r in req:
        chunks[r["rid"]],prior = payload(root,profile["model"],r["rid"],r["evidence"],init,prior,proof)
    check(len(list(root.glob("wire-*.npz")))==len(req)+2,"unaccounted response")
    for a in actions:
        check(np.array_equal(a["action"],chunks[a["rid"]][a["index"]]),"applied command")
    for name,rows in (("requests",req),("actions",actions)):
        path = root/(name+".csv")
        contents = csv_data(rows)
        if create:
            with path.open("xb") as f:f.write(contents)
        check(path.read_bytes()==contents,"changed "+name)
    result = dict(id=uid,measurement=plan["measurement_id"],summary=summary,
                  files={p.name:sha(p) for p in root.iterdir() if p.name!="audit.json"},
                  status="PASS")
    if plan["schema"]==ENERGY:
        from energy_audit import audit_energy
        result["energy"] = audit_energy(root,profile,cfg,events,warm,summary,req,actions)
    if create:publish(root/"audit.json",result)
    check(read(root/"audit.json")==result,"independent audit mismatch")
    return result


def trial_seed(profile,uid):
    if profile.get("experiment") in FOUR_SCHEMAS:
        seed = independent_seed(profile,uid)
        check(profile["trial_seeds"][uid]==seed,"wrong trial seed")
        return seed
    from design import sampling
    t,i = map(int,uid.split("/"))
    model = profile["model"]
    c = dict(model=model,task=t,trial=i,H=profile["K"],K=profile["K"])
    pins = profile["pins"]
    record = sampling(c,profile["initial"][uid],pins["checkpoint"],pins["sampling"])
    if profile.get("experiment") in DESIGNS and model=="pi05":
        from design import digest as sampling_digest
        group = dict(record["group"],suite=profile["suite"])
        return int(sampling_digest(group)[:8],16)
    return record["seed"]


def done(root,plan):
    result = {}
    for f in sorted((root/"ledger").glob("*.json")):
        entry = read(f)
        uid = entry["id"]
        folder = root/"attempts"/entry["attempt"]
        check(uid in plan["trials"] and f.stem==uid.replace("/","-") and uid not in result and
              folder.resolve().parent==root.resolve()/"attempts" and
              sha(folder/"audit.json")==entry["audit_sha"],"ledger identity")
        if plan["profile"].get("seed_rule")=="object-go-legacy-seed-v1":
            check(entry["seed"]==trial_seed(plan["profile"],uid),"ledger seed")
        result[uid] = audit(folder,plan,uid)
    return result
