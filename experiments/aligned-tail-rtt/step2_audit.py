"""Independent event-stream audit for Step 2 dynamic queue modes."""
import statistics

from tail_audit import clocks
from tail_spec import STEP2_DYNAMIC_MODES, TICK, budget_for, check


def rounded_steps(rtt, period, k):
    quotient, remainder = divmod(rtt, period)
    return min(k - 1, quotient + int(2 * remainder >= period))


def replay_step2(c, events):
    it = iter(events)
    budget = budget_for(c)
    mode = c["condition_id"]
    check(mode in STEP2_DYNAMIC_MODES, "unsupported step2 dynamic mode")
    ctrl, phys = clocks(dict(c, mode="aligned_tail" if c["p"] else "sync"))
    k, lead, q = c["K"], c["L"], phys // TICK
    check(c["first_take"] == k and c["steady_take"] is None and c["reference_D"] == k // 2,
          "step2 adoption contract")

    first_ev = next(it, None)
    check(first_ev and first_ev["event"] == "start", "event order: expected start")
    start = wall = first_ev["wall"]

    actions, requests = [], []
    v = installed = 0
    active_rid = None
    active_idx = 0
    active_rem = 0
    in_flight = None
    n = 0
    last_submit_n = -1

    def check_submit(ev):
        nonlocal wall, in_flight, last_submit_n
        check(in_flight is None, "duplicate in-flight submit")
        check(last_submit_n < n, "double submit in same step")
        rid = len(requests) + 1
        check((ev["rid"], ev["capture_n"], ev["capture_p"], ev["capture_v"]) == (rid, n, n * phys, v)
              and wall <= ev["capture_start"] <= ev["copied"] <= ev["submit_ns"], "capture boundary")
        rec = dict(ev, installed_at=None, used=0, unused=k, skip=0, suffix=0,
                   replaced=0, replaced_active=0, m_rtt=0, late_arrival_steps=0)
        requests.append(rec)
        in_flight = rec
        last_submit_n = n
        wall = ev["submit_ns"]

    def check_receive(ev, drain=False):
        nonlocal wall, v, installed, active_rid, active_idx, active_rem, in_flight
        check(in_flight is not None, "unexpected receive without submit")
        r = in_flight
        evidence = ev["evidence"]
        check(ev["rid"] == r["rid"] == installed + 1 and ev["n"] == n
              and r["submit_ns"] <= ev["take_start"] <= ev["taken"]
              and r["submit_ns"] <= evidence["entered"] <= ev["send"] < ev["received"]
              <= evidence["trace_received"] <= evidence["saved"] <= ev["taken"],
              "response identity/time")
        rtt = ev["received"] - ev["send"]
        ready = r["capture_v"] + rtt
        elapsed = n - r["capture_n"]
        check(ev["elapsed"] == elapsed and ev["suffix"] == 0, "elapsed/suffix")

        if drain:
            check((ev["ready_v"], ev["wait_ns"], ev["v"], ev["skip"],
                   ev["replaced_active"], ev["m_rtt"], ev["late_arrival_steps"])
                  == (ready, 0, v, 0, 0, 0, 0), "drain conservation")
        else:
            check(ev["rtt_ns"] == rtt, "RTT evidence")
            m_rtt = rounded_steps(rtt, ctrl, k) if installed else 0
            replaced_active = 0
            late_steps = 0
            if mode == "rtt_drop_fifo":
                check(active_rem == 0, "rtt_drop_fifo install with non-empty active")
                skip = m_rtt if installed else 0
                wait = max(0, ready - v)
                v += wait
            else:
                if active_rem > 0:
                    check(v >= ready, "early arrival install")
                    replaced_active = active_rem
                    requests[active_rid - 1]["replaced"] = active_rem
                    requests[active_rid - 1]["unused"] = 0
                    active_rem = 0
                    wait = 0
                else:
                    wait = max(0, ready - v)
                    v += wait
                late_steps = max(0, (v - ready) // ctrl) if installed else 0
                skip = 0 if (mode == "arr_head" or not installed) else min(k - 1, elapsed)

            check((ev["ready_v"], ev["wait_ns"], ev["v"], ev["skip"],
                   ev["replaced_active"], ev["m_rtt"], ev["late_arrival_steps"])
                  == (ready, wait, v, skip, replaced_active, m_rtt, late_steps),
                  "step2 install conservation")
            r.update(installed_at=n, unused=k - skip, skip=skip,
                     replaced_active=replaced_active, m_rtt=m_rtt, late_arrival_steps=late_steps)
            active_rid = r["rid"]
            active_idx = skip
            active_rem = k - skip
            installed += 1

        r.update(ev, rtt_ns=rtt, queue_ns=evidence["entered"] - r["submit_ns"],
                 encode_ns=ev["send"] - evidence["entered"],
                 snapshot_ns=r["copied"] - r["capture_start"],
                 trace_ns=evidence["trace_received"] - ev["received"],
                 save_ns=evidence["saved"] - evidence["trace_received"],
                 blocked_ns=ev["taken"] - ev["take_start"],
                 observation_sha=evidence.get("observation_sha"))
        for key in ("server_begin", "server_end", "raw_sha", "canonical_sha"):
            r[key] = evidence[key]
        check(ev["send"] <= r["server_begin"] <= r["server_end"] <= ev["received"],
              "loopback server timing")
        in_flight = None
        wall = max(wall, ev["taken"])

    terminal = None
    for ev in it:
        kind = ev["event"]
        check(not (actions and actions[-1]["success"]) or kind == "terminal", "post-success event")
        check(n < budget or kind == "terminal", "post-budget event")
        if kind == "submit":
            if n > 0:
                check(active_rem <= lead, "premature prefetch submit")
            check_submit(ev)
        elif kind == "install":
            check_receive(ev, drain=False)
        elif kind == "action":
            check(n < budget and active_rid is not None and active_rem > 0, "unexpected action")
            check(active_rem > lead or in_flight is not None, "missing prefetch")
            r = requests[active_rid - 1]
            idx = active_idx
            offset = n - r["capture_n"] - idx
            check((ev["rid"], ev["index"], ev["n"], ev["offset"]) == (active_rid, idx, n, offset)
                  and r["installed_at"] is not None and idx == r["skip"] + r["used"] < k,
                  "wrong action position")
            if mode == "arr_align" and r["rid"] > 1:
                check(offset == 0 or r["skip"] == k - 1, "arr_align offset mismatch")
            check(wall <= ev["begin"] <= ev["end"] and type(ev["success"]) is bool, "action time")
            check(ev["commands"] == ev["goals"] == 1 and ev["ticks"] == q
                  and abs(ev["delta_ns"] - phys) <= 200
                  and abs(ev["elapsed_ns"] - (n + 1) * phys) <= 200, "physics")
            age_p = ev["p_ns"] - r["capture_p"]
            age_v = ev["v_ns"] - r["capture_v"]
            check(age_p == (idx + offset) * phys and age_v - (idx + offset) * ctrl == r["wait_ns"],
                  "request age")
            check((ev["p_ns"], ev["v_ns"], ev["age_p_ns"], ev["age_v_ns"],
                   ev["error_p_ns"], ev["error_v_ns"])
                  == (n * phys, v, age_p, age_v, age_p - idx * phys, age_v - idx * ctrl),
                  "P/V alignment")
            r["used"] += 1
            r["unused"] -= 1
            active_idx += 1
            active_rem -= 1
            v += ctrl
            wall = ev["end"]
            actions.append(ev)
            n += 1
        elif kind == "terminal":
            terminal = ev
            break
        else:
            check(False, "unexpected event: " + str(kind))

    check(terminal is not None and n == len(actions) > 0, "missing terminal or actions")
    check(actions[-1]["success"] or n == budget, "early termination")
    check(all(not a["success"] for a in actions[:-1]), "continued after success")
    pending = in_flight["rid"] if in_flight is not None else None
    waits = sum(r["wait_ns"] for r in requests[:installed])
    check(v == n * ctrl + waits, "virtual conservation")
    check(terminal == dict(event="terminal", success=actions[-1]["success"], n=n, p_ns=n * phys,
                           v_ns=v, wait_ns=waits, wall=wall, remaining=active_rem, pending=pending),
          "terminal")
    if pending:
        drain_ev = next(it, None)
        check(drain_ev and drain_ev["event"] == "drain", "expected drain")
        check_receive(drain_ev, drain=True)
    closed_ev = next(it, None)
    check(closed_ev and closed_ev["event"] == "closed" and closed_ev["wall"] >= wall
          and not list(it), "post-terminal activity")
    closed = closed_ev["wall"]

    prefix = sum(r["skip"] for r in requests)
    suffix = sum(r["suffix"] for r in requests)
    replaced = sum(r["replaced"] for r in requests)
    check(replaced == sum(r["replaced_active"] for r in requests), "replaced action balance")
    left = terminal["remaining"]
    drained = k if pending else 0
    check(len(requests) * k == n + prefix + suffix + replaced + left + drained
          and all(r["used"] + r["skip"] + r["suffix"] + r["replaced"] + r["unused"] == k
                  and r["unused"] >= 0 for r in requests),
          "generated action balance")

    for r in requests:
        r["concurrent_ns"] = sum(max(0, min(a["end"], r["received"]) - max(a["begin"], r["send"]))
                                 for a in actions if a["rid"] < r["rid"])
        r["server_overlap_ns"] = sum(max(0, min(a["end"], r["server_end"]) - max(a["begin"], r["server_begin"]))
                                     for a in actions if a["rid"] < r["rid"])

    late_vals = [r["late_arrival_steps"] for r in requests[:installed]]
    generated = k * len(requests)
    summary = dict(
        success=terminal["success"], N=n, P_ns=n * phys, V_ns=v, W_ns=terminal["wall"] - start,
        drain_ns=closed - terminal["wall"], wait_ns=waits, issued=len(requests),
        first_wait_ns=requests[0]["wait_ns"], later_wait_ns=waits - requests[0]["wait_ns"],
        generated=generated, applied=n, budget_hit=n == budget,
        max_abs_error_p_ns=max(abs(a["error_p_ns"]) for a in actions),
        mean_error_v_ns=statistics.mean(a["error_v_ns"] for a in actions),
        max_abs_clock_error_ns=max(abs(a["elapsed_ns"] - (i + 1) * phys) for i, a in enumerate(actions)),
        installed=installed, start_ns=start, end_ns=terminal["wall"],
        prefix_drop=prefix, suffix_drop=suffix, replaced_active=replaced,
        active_left=left, drain_unused=drained, skipped=prefix + suffix,
        unused=sum(r["unused"] for r in requests),
        max_late_arrival_steps=max(late_vals) if late_vals else 0,
        late_arrival_count=sum(x > 0 for x in late_vals),
        gen_over_v_per_s=1e9 * generated / v,
        gen_over_exec_rate=(generated * ctrl) / v,
        mean_rtt_ns=statistics.mean(r["rtt_ns"] for r in requests),
        max_rtt_ns=max(r["rtt_ns"] for r in requests),
        server_overlap_ns=sum(r["server_overlap_ns"] for r in requests),
        wall_overlap_ns=sum(r["concurrent_ns"] for r in requests),
        mean_age_p_ns=statistics.mean(a["age_p_ns"] for a in actions),
        mean_age_v_ns=statistics.mean(a["age_v_ns"] for a in actions),
    )
    return summary, requests, actions
