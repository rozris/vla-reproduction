"""Only the main thread accesses the simulator. A single persistent worker owns RPC."""
from timeline import freeze
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns as now
import numpy as np
from tail_spec import STEP2_SCHEMAS, STEP2_DYNAMIC_MODES, budget_for, TICK, check


def evaluate(c, capture, rpc, apply, emit, *, timeout=240):
    if c.get("condition_id") in STEP2_DYNAMIC_MODES:
        from step2_queue import evaluate_step2
        return evaluate_step2(c, capture, rpc, apply, emit, timeout=timeout)
    budget = budget_for(c)
    mode = c["condition_id"]
    k, lead = c["K"], c["L"]
    control, physical, ticks = c["control_period_ns"], c["physics_period_ns"], c["physics_ticks"]
    check(control and physical==ticks*TICK, "unknown or inconsistent clocks")
    p = waits = 0
    n = v = issued = 0
    active = deque()
    pending = None
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix="tail-rpc") as pool:
        pool.submit(now).result(timeout=timeout)
        start = now()
        emit(dict(event="start",wall=start))

        def submit():
            nonlocal issued
            issued += 1
            begin = now()
            obs = freeze(capture())
            copied = now()
            info = dict(rid=issued,capture_n=n,capture_p=p,capture_v=v,capture_start=begin,copied=copied)
            submit_ns = now()
            future = pool.submit(rpc,issued,obs)
            emit(dict(event="submit",**info,submit_ns=submit_ns))
            return info,future

        def take(job,drain=False):
            nonlocal v,waits
            info,future = job
            begin = now()
            response = future.result(timeout=timeout)
            taken = now()
            send,recv = response["send"], response["received"]
            check(response["rid"]==info["rid"] and send<recv<=taken, "RPC identity/time")
            actions = np.asarray(response["actions"])
            check(actions.shape==(k,7) and np.issubdtype(actions.dtype,np.floating) and
                  np.isfinite(actions).all(), "invalid action chunk")
            ready = info["capture_v"]+recv-send
            delay = 0 if drain else max(0,ready-v)
            waits += delay
            v += delay
            elapsed = n-info["capture_n"]
            skip = suffix = 0
            if not drain:
                check(elapsed==(lead if n else 0), "capture/install mismatch")
                if mode in ("tail_a","tail_b"):
                    skip = elapsed
                elif mode=="sync_d" or (mode=="head_d" and n):
                    suffix = k//2
                active.extend((info,i,actions[i].copy()) for i in range(skip,k-suffix))
            emit(dict(event="drain" if drain else "install",rid=info["rid"],n=n,
                      send=send,received=recv,ready_v=ready,wait_ns=delay,v=v,skip=skip,suffix=suffix,elapsed=elapsed,
                      take_start=begin,taken=taken,evidence=response["evidence"],
                      **(dict(rtt_ns=recv-send, replaced_active=0, m_rtt=0, late_arrival_steps=0)
                         if not drain and c["experiment"] in STEP2_SCHEMAS else {})))

        while True:
            if not active:
                if pending is None:
                    check(n==0 or not lead, "missed prefetch")
                    pending = submit()
                take(pending)
                pending = None
            if lead and len(active)==lead:
                check(pending is None,"duplicate request")
                pending = submit()
            req,i,action = active.popleft()
            offset = n-req["capture_n"]-i
            begin = now()
            success,actual = apply(action.copy(),ticks)
            end = now()
            check(type(success) is bool and actual["ticks"]==ticks and
                  actual["goals"]==actual["commands"]==1 and abs(actual["delta_ns"]-physical)<=200
                  and abs(actual["elapsed_ns"]-p-physical)<=200,"physical timing violation")
            age_p = p-req["capture_p"]
            age_v = v-req["capture_v"]
            emit(dict(event="action",n=n,offset=offset,rid=req["rid"],index=i,action=action.tolist(),
                      begin=begin,end=end,p_ns=p,v_ns=v,success=success,
                      age_p_ns=age_p,age_v_ns=age_v,error_p_ns=age_p-i*physical,error_v_ns=age_v-i*control,**actual))
            n += 1
            p += physical
            v += control
            if success or n==budget:
                emit(dict(event="terminal",success=success,n=n,p_ns=p,v_ns=v,wait_ns=waits,wall=end,
                          remaining=len(active),pending=pending[0]["rid"] if pending else None))
                if pending is not None:
                    take(pending,True)
                emit(dict(event="closed",wall=now()))
                return
