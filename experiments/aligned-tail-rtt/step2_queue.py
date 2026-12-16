"""Step 2 dynamic queue modes (rtt_drop_fifo, arr_head, arr_align).

Only the main thread accesses the simulator. A single persistent worker owns RPC.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns as now
import numpy as np

from tail_spec import STEP2_DYNAMIC_MODES, TICK, budget_for, check


def compute_m_rtt(rtt_ns, control_ns, k):
    """Integer half-up rounding of rtt_ns / control_ns, clamped to [0, k - 1]."""
    return min(k - 1, max(0, (rtt_ns + control_ns // 2) // control_ns))


def evaluate_step2(c, capture, rpc, apply, emit, *, timeout=240, resolve_after=1):
    budget = budget_for(c)
    mode = c["condition_id"]
    check(mode in STEP2_DYNAMIC_MODES, "unsupported step2 dynamic mode")
    k, lead = c["K"], c["L"]
    control, physical, ticks = c["control_period_ns"], c["physics_period_ns"], c["physics_ticks"]
    check(control and physical == ticks * TICK and lead > 0, "unknown or inconsistent clocks")
    check(type(resolve_after) is int and resolve_after >= 1, "invalid resolve_after")

    p = waits = 0
    n = v = issued = 0
    last_submit_n = -1
    active = deque()
    pending = None
    arrived = None

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="step2-rpc") as pool:
        pool.submit(now).result(timeout=timeout)
        start = now()
        emit(dict(event="start", wall=start))

        def submit():
            nonlocal issued, last_submit_n
            issued += 1
            last_submit_n = n
            begin = now()
            obs = _freeze(capture())
            copied = now()
            info = dict(rid=issued, capture_n=n, capture_p=p, capture_v=v,
                        capture_start=begin, copied=copied)
            submit_ns = now()
            future = pool.submit(rpc, issued, obs)
            emit(dict(event="submit", **info, submit_ns=submit_ns))
            return info, future

        def fetch(job):
            info, future = job
            begin = now()
            response = future.result(timeout=timeout)
            taken = now()
            send, recv = response["send"], response["received"]
            check(response["rid"] == info["rid"] and send < recv <= taken, "RPC identity/time")
            actions = np.asarray(response["actions"])
            check(actions.shape == (k, 7) and np.issubdtype(actions.dtype, np.floating)
                  and np.isfinite(actions).all(), "invalid action chunk")
            ready = info["capture_v"] + recv - send
            return dict(info=info, send=send, recv=recv, ready=ready, actions=actions,
                        take_start=begin, taken=taken, evidence=response["evidence"])

        def emit_drain(res):
            info = res["info"]
            elapsed = n - info["capture_n"]
            emit(dict(event="drain", rid=info["rid"], n=n, send=res["send"], received=res["recv"],
                      ready_v=res["ready"], wait_ns=0, v=v, skip=0, suffix=0, elapsed=elapsed,
                      replaced_active=0, m_rtt=0, late_arrival_steps=0,
                      take_start=res["take_start"], taken=res["taken"], evidence=res["evidence"]))

        def install(res):
            nonlocal v, waits
            info = res["info"]
            ready = res["ready"]
            delay = max(0, ready - v) if not active else 0
            waits += delay
            v += delay
            elapsed = n - info["capture_n"]
            rtt_ns = res["recv"] - res["send"]
            m_rtt = compute_m_rtt(rtt_ns, control, k) if n else 0
            replaced_active = 0
            late_steps = 0

            if mode == "rtt_drop_fifo":
                check(not active, "rtt_drop_fifo installs only when active is empty")
                skip = m_rtt if n else 0
            else:
                if active:
                    check(v >= ready, "early arrival install")
                    replaced_active = len(active)
                    active.clear()
                late_steps = max(0, (v - ready) // control) if n else 0
                skip = 0 if (mode == "arr_head" or n == 0) else min(k - 1, elapsed)

            active.extend((info, i, res["actions"][i].copy()) for i in range(skip, k))
            emit(dict(event="install", rid=info["rid"], n=n, send=res["send"], received=res["recv"],
                      rtt_ns=rtt_ns, ready_v=ready, wait_ns=delay, v=v, skip=skip, suffix=0, elapsed=elapsed,
                      replaced_active=replaced_active, m_rtt=m_rtt, late_arrival_steps=late_steps,
                      take_start=res["take_start"], taken=res["taken"], evidence=res["evidence"]))

        while True:
            if mode == "rtt_drop_fifo":
                if not active:
                    if pending is None:
                        check(n == 0, "missed prefetch")
                        pending = submit()
                    install(fetch(pending))
                    pending = None
                if len(active) <= lead and pending is None and last_submit_n < n:
                    pending = submit()
            else:
                if pending is not None and arrived is None:
                    info, future = pending
                    e = n - info["capture_n"]
                    if future.done() or not active or e >= resolve_after:
                        arrived = fetch(pending)
                        pending = None
                if arrived is not None and (not active or v >= arrived["ready"]):
                    install(arrived)
                    arrived = None
                if not active:
                    check(n == 0 and pending is None and arrived is None, "missed initial/prefetch")
                    install(fetch(submit()))
                if len(active) <= lead and pending is None and arrived is None and last_submit_n < n:
                    pending = submit()

            req, i, action = active.popleft()
            offset = n - req["capture_n"] - i
            begin = now()
            success, actual = apply(action.copy(), ticks)
            end = now()
            check(type(success) is bool and actual["ticks"] == ticks
                  and actual["goals"] == actual["commands"] == 1
                  and abs(actual["delta_ns"] - physical) <= 200
                  and abs(actual["elapsed_ns"] - p - physical) <= 200, "physical timing violation")
            age_p = p - req["capture_p"]
            age_v = v - req["capture_v"]
            emit(dict(event="action", n=n, offset=offset, rid=req["rid"], index=i, action=action.tolist(),
                      begin=begin, end=end, p_ns=p, v_ns=v, success=success,
                      age_p_ns=age_p, age_v_ns=age_v, error_p_ns=age_p - i * physical,
                      error_v_ns=age_v - i * control, **actual))
            n += 1
            p += physical
            v += control
            if success or n == budget:
                pending_rid = (pending[0]["rid"] if pending is not None
                               else (arrived["info"]["rid"] if arrived is not None else None))
                emit(dict(event="terminal", success=success, n=n, p_ns=p, v_ns=v, wait_ns=waits,
                          wall=end, remaining=len(active), pending=pending_rid))
                if pending is not None:
                    emit_drain(fetch(pending))
                elif arrived is not None:
                    emit_drain(arrived)
                emit(dict(event="closed", wall=now()))
                return


def _freeze(obs):
    from timeline import freeze
    return freeze(obs)
