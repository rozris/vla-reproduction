"""Sequential host execution of the continuous-time virtual FIFO contract."""

import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from beyond_eval.serving.protocol import validate_actions
from contract import BUDGET

DT = 0.05
EPS = 1e-10
THRESHOLD = {0: 8, 10: 7, 25: 6, 50: 4}


def json_file(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def csv_file(path, rows):
    with path.open("x", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def save_arrays(path, values):
    with path.open("xb") as f:
        np.savez(f, **values)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(
    physics,
    predict,
    folder,
    *,
    p,
    mode="zero",
    fixed_ms=None,
    limit=220,
    frame=None,
    suite="libero_spatial",
    policy="fifo_full",
):
    """predict(obs, request_id) returns (raw, canonical, measured_sec, model_trace)."""
    aligned = policy == "align12"
    if policy not in ("fifo_full", "align12") or (
        aligned and (suite != "libero_spatial" or p != 50 or mode != "zero")
    ):
        raise ValueError("align12 requires Spatial p50 zero RTT")
    if (
        suite != "libero_spatial" or mode != "zero" or p not in (0,50)
        or not 1 <= limit <= BUDGET[suite]
        or mode not in ("zero", "fixed", "measured")
    ):
        raise ValueError("unsupported experiment condition")
    if (mode == "fixed") != (fixed_ms is not None):
        raise ValueError("fixed_ms is required exclusively in fixed mode")
    if fixed_ms is not None and not (math.isfinite(fixed_ms) and 0 <= fixed_ms <= 180000):
        raise ValueError("invalid fixed RTT (allowed 0..180000 ms)")
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    for name in ("observations", "actions"):
        (folder / name).mkdir()
    requests, actions = [], []
    s = waited = 0.0
    active = pending = None
    stalls = 0
    success = False
    wall = perf_counter()
    stream = (folder / "events.jsonl").open("x", buffering=1)

    def event(kind, at, **fields):
        stream.write(json.dumps(dict(event=kind, virtual_s=at, **fields), allow_nan=False) + "\n")

    def issue():
        rid = len(requests) + 1
        sample = physics.capture()
        capture_p = physics.elapsed()
        snapshot = f"observations/{rid:04d}.npz"
        sample_hash = save_arrays(folder / snapshot, sample)
        event("snapshot", s, request_id=rid, physics_s=capture_p, snapshot=snapshot)
        event("request", s, request_id=rid)
        raw, canonical, measured, model_trace = predict(sample, rid)
        values = validate_actions(canonical, 12).copy()
        raw = np.asarray(raw)
        if raw.shape != (12, 7) or not np.isfinite(raw).all():
            raise ValueError("invalid raw action chunk")
        if not math.isfinite(measured) or measured < 0:
            raise ValueError("invalid measured RTT")
        latency = {"zero": 0.0, "measured": measured, "fixed": (fixed_ms or 0.0) / 1000}[mode]
        if latency > 180:
            raise TimeoutError("virtual RTT exceeds 180 s")
        chunk_path = f"actions/{rid:04d}.npz"
        chunk_hash = save_arrays(folder / chunk_path, dict(raw=raw, canonical=values))
        rec = dict(
            request_id=rid,
            snapshot=snapshot,
            snapshot_sha256=sample_hash,
            model_trace=model_trace,
            chunk=chunk_path,
            chunk_sha256=chunk_hash,
            source_chunk=active["row"]["request_id"] if active else None,
            completed_in_source=active["row"]["used"] if active else 0,
            remaining_in_source=active["row"]["unused"] if active else 0,
            capture_count=len(actions),
            capture_physics_s=capture_p,
            capture_virtual_s=s,
            sensor_available_s=s,
            request_virtual_s=s,
            ready_virtual_s=s + latency,
            measured_rtt_s=measured,
            virtual_rtt_s=latency,
            install_s=None,
            first_apply_s=None,
            planned_first_index=5 if aligned and rid > 1 else 1,
            planned_last_index=12 if aligned and rid > 1 else 8,
            generated_horizon=12, executed_chunk_length=8, overlap_steps=4 if p else 0,
            alignment_skipped=0,
            skipped_indices="[]",
            skip_reason="",
            policy=policy,
            used=0,
            unused=8,
        )
        requests.append(rec)
        return dict(row=rec, raw=raw, values=values, marked=False)

    def mark_ready(chunk, through):
        if chunk and not chunk["marked"] and chunk["row"]["ready_virtual_s"] <= through + EPS:
            row = chunk["row"]
            event("ready", row["ready_virtual_s"], request_id=row["request_id"])
            if active and active["row"]["unused"] > 0:
                event("pending", row["ready_virtual_s"], request_id=row["request_id"])
            chunk["marked"] = True

    try:
        event("evaluation_start", s, physics_s=physics.elapsed())
        pending = issue()
        while len(actions) < limit:
            if active is None or active["row"]["unused"] == 0:
                row = pending["row"]
                wait = row["ready_virtual_s"] - s
                if wait > EPS:
                    before = physics.integration().copy()
                    event("stall_begin", s, physics_s=physics.elapsed())
                    s = row["ready_virtual_s"]
                    waited += wait
                    stalls += 1
                    mark_ready(pending, s)
                    if not np.array_equal(before, physics.integration()):
                        raise RuntimeError("frozen state changed")
                    event("stall_end", s, physics_s=physics.elapsed())
                mark_ready(pending, s)
                active, pending = pending, None
                row["install_s"] = s
                event("install", s, request_id=row["request_id"])
                if row["planned_first_index"] == 5:
                    row.update(
                        alignment_skipped=4,
                        unused=8,
                        skipped_indices="[1,2,3,4]",
                        skip_reason="four_actions_since_capture",
                    )
                    event(
                        "alignment_skip",
                        s,
                        request_id=row["request_id"],
                        indices=[1, 2, 3, 4],
                        completed=len(actions),
                        physics_s=physics.elapsed(),
                    )
            row = active["row"]
            i = row["alignment_skipped"] + row["used"]
            if row["used"] == 0:
                row["first_apply_s"] = s
            applied = active["values"][i].copy()
            p0 = physics.elapsed()
            begin = physics.telemetry()
            event("action_begin", s, request_id=row["request_id"], action_index=i + 1)
            success = physics.step(applied.tolist())
            end = s + DT
            mark_ready(pending, end)
            p1 = physics.elapsed()
            after = physics.telemetry()
            actions.append(
                dict(
                    request_id=row["request_id"],
                    action_index=i + 1,
                    applied_ordinal=row["used"] + 1,
                    completed=len(actions) + 1,
                    generated_index0=i, start_n=len(actions), end_n=len(actions)+1,
                    alignment_error_s=(len(actions)-row["capture_count"]-i)*DT,
                    start_s=s,
                    end_s=end,
                    physics_start_s=p0,
                    physics_end_s=p1,
                    raw=json.dumps(active["raw"][i].tolist()),
                    applied=json.dumps(applied.tolist()),
                    internal_ticks=physics.last_ticks,
                    env_steps=1,
                    physical_staleness_s=p0 - row["capture_physics_s"],
                    virtual_staleness_s=s - row["capture_virtual_s"],
                    policy_step_staleness=len(actions) - row["capture_count"],
                    state_before=json.dumps(begin),
                    state_after=json.dumps(after),
                    success=success,
                )
            )
            row["used"] += 1
            row["unused"] -= 1
            s = end
            event("action_end", s, physics_s=p1, completed=len(actions))
            if frame:
                frame(physics, len(actions), p1, s)
            if success or len(actions) == limit:
                break
            if row["used"] == THRESHOLD[p]:
                if pending is not None:
                    raise RuntimeError("duplicate request")
                pending = issue()
                mark_ready(pending, s)
        physical = physics.elapsed()
        r_sum = sum(r["virtual_rtt_s"] for r in requests)
        tail = sum(max(0.0, r["ready_virtual_s"] - s) for r in requests)
        hidden = r_sum - waited - tail
        if (
            abs(physical - len(actions) * DT) > 2e-7
            or abs(s - physical - waited) > 2e-7
            or min(waited, hidden, tail) < -EPS
        ):
            raise RuntimeError("episode timing conservation failed")
        reason = "success" if success else "policy_budget"
        for r in requests:
            installed = r["install_s"] is not None
            start = r["planned_first_index"]
            planned = list(range(start, start+8))
            used = planned[:r["used"]]
            prefix = list(range(1,start)) if installed else []
            tail_indices = list(range(start+8,13)) if installed else []
            unused = sorted(set(range(1,13))-set(used+prefix+tail_indices))
            r.update(generated_indices=list(range(1,13)), planned_indices=planned, applied_indices=used,
                     prefix_skipped_indices=prefix, tail_not_selected_indices=tail_indices,
                     terminal_unused_indices=json.dumps(unused), terminal_unused=len(unused),
                     unused_reason=reason if unused else "", capture_n=r["capture_count"],
                     request_n=r["capture_count"], ready_n=r["capture_count"],
                     install_n=round(r["install_s"]/DT) if installed else None)
        event("terminal", s, reason=reason)
        summary = dict(
            success=success,
            valid=True,
            termination_reason=reason,
            policy_actions=len(actions),
            policy=policy,
            issued_requests=len(requests),
            install_count=sum(r["install_s"] is not None for r in requests),
            alignment_skipped=sum(r["alignment_skipped"] for r in requests),
            terminal_unused=sum(r["terminal_unused"] for r in requests),
            physics_elapsed_sec=physical,
            elapsed_virtual_sec=s,
            exposed_wait_sec=waited,
            total_virtual_rtt_sec=r_sum,
            task_time_sum_sec=physical + r_sum,
            hidden_rtt_before_terminal_sec=max(0.0, hidden),
            unrealized_rtt_after_terminal_sec=tail,
            successful_task_time_sum_sec=physical + r_sum if success else None,
            successful_elapsed_virtual_sec=s if success else None,
            successful_physics_sec=physical if success else None,
            stall_count=stalls,
            mean_measured_rtt_sec=float(np.mean([r["measured_rtt_s"] for r in requests])),
            mean_physical_staleness_sec=float(
                np.mean([a["physical_staleness_s"] for a in actions])
            ),
            mean_virtual_staleness_sec=float(np.mean([a["virtual_staleness_s"] for a in actions])),
            host_wall_sec=perf_counter() - wall,
        )
        csv_file(folder / "episodes.csv", [summary])
        return summary
    except Exception as err:
        event("terminal", s, reason=type(err).__name__, message=str(err))
        csv_file(
            folder / "episodes.csv",
            [
                dict(
                    valid=False,
                    success=None,
                    termination_reason=type(err).__name__,
                    message=str(err),
                    completed=len(actions),
                    physics_elapsed_sec=physics.elapsed(),
                )
            ],
        )
        raise
    finally:
        stream.close()
        csv_file(folder / "inference_requests.csv", requests)
        csv_file(folder / "action_trace.csv", actions)
