"""Only the main thread accesses the simulator. A single persistent worker owns RPC."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns as now
import numpy as np
from tail_spec import BUDGET, TICK, check


def freeze(obs):
    data = {k:np.array(v,copy=True,order="C") for k,v in obs.items()}
    for value in data.values():
        value.setflags(write=False)
    return data


def evaluate(c, capture, rpc, apply, emit, *, timeout=240):
    k, lead, dt = c["K"], c["L"], c["period_ns"]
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
            info = dict(rid=issued,capture_n=n,capture_v=v,capture_start=begin,copied=copied)
            submit_ns = now()
            future = pool.submit(rpc,issued,obs)
            emit(dict(event="submit",**info,submit_ns=submit_ns))
            return info,future

        def take(job,drain=False):
            nonlocal v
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
            v += delay
            skip = 0 if drain else n-info["capture_n"]
            if not drain:
                check(skip==(lead if n else 0), "capture/install mismatch")
                active.extend((info,i,actions[i].copy()) for i in range(skip,k))
            emit(dict(event="drain" if drain else "install",rid=info["rid"],n=n,
                      send=send,received=recv,ready_v=ready,wait_ns=delay,v=v,skip=skip,
                      take_start=begin,taken=taken,evidence=response["evidence"]))

        while True:
            if not active:
                if pending is None:
                    check(n==0 or c["mode"]=="sync", "missed prefetch")
                    pending = submit()
                take(pending)
                pending = None
            if c["mode"]=="aligned_tail" and len(active)==lead:
                check(pending is None,"duplicate request")
                pending = submit()
            req,i,action = active.popleft()
            check(n-req["capture_n"]==i, "misaligned action")
            begin = now()
            success,actual = apply(action.copy(),c["ticks"])
            end = now()
            check(type(success) is bool and actual["ticks"]==c["ticks"] and
                  actual["goals"]==actual["commands"]==1 and abs(actual["delta_ns"]-dt)<=200
                  and abs(actual["elapsed_ns"]-(n+1)*dt)<=200,"physical timing violation")
            age_v = v-req["capture_v"]
            emit(dict(event="action",n=n,rid=req["rid"],index=i,action=action.tolist(),
                      begin=begin,end=end,p_ns=n*dt,v_ns=v,success=success,
                      age_p_ns=i*dt,age_v_ns=age_v,error_p_ns=0,error_v_ns=age_v-i*dt,**actual))
            n += 1
            v += dt
            if success or n==BUDGET:
                emit(dict(event="terminal",success=success,n=n,p_ns=n*dt,v_ns=v,wall=end,
                          remaining=len(active),pending=pending[0]["rid"] if pending else None))
                if pending is not None:
                    take(pending,True)
                emit(dict(event="closed",wall=now()))
                return
