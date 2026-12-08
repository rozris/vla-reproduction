"""Independent on-disk request, action, clock and artifact checks."""

from contract import BUDGET, SCHEMA, check_metadata, read, marker
import subprocess
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import DT, THRESHOLD, json_file


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def model_record(folder, relative, session, remote_id, task):
    path = (folder / relative).resolve()
    expected = folder.parent.parent / "model" / "requests" / session
    if path.parent != expected.resolve() or path.name != f"{remote_id:05d}.json":
        raise ValueError("wrong model session or wire request ID")
    rec = json.loads(path.read_text())
    payload = path.with_suffix(".npz")
    if (
        rec["session"] != session
        or rec["request_id"] != remote_id
        or rec["task"] != task
        or hashlib.sha256(payload.read_bytes()).hexdigest() != rec["sha256"]
    ):
        raise ValueError("model trace identity or SHA256 mismatch")
    with np.load(payload, allow_pickle=False) as data:
        # Check the effective predict_action boundary, including attention_mask if supplied.
        if not {"input_ids", "pixel_values", "proprio", "raw", "canonical"} <= set(data):
            raise ValueError("incomplete model input trace")
        if (rec["action_hidden_shape"][:2] != [1,84] or rec["placeholder_count"] != 84
                or data["normalized"].shape != (12,7) or not np.isfinite(data["normalized"]).all()):
            raise ValueError("invalid H12 model trace")
        for key in set(data) - {"raw", "canonical","normalized"}:
            sig = rec["signature"][key]
            dtype = sig["dtype"].removeprefix("torch.")
            stored = "uint16" if dtype == "bfloat16" else dtype
            if list(data[key].shape) != sig["shape"] or str(data[key].dtype) != stored:
                raise ValueError(f"model input representation mismatch: {key}")
        return rec, data["raw"], data["canonical"]


def validate_config(cfg, plan, p, limit):
    suite = plan["suite"]
    if (
        plan["schema"] != SCHEMA
        or cfg["schema"] != SCHEMA
        or cfg["suite"] != suite
        or cfg["policy_action_budget"] != limit
        or limit != BUDGET[suite]
        or plan["policy_action_budget"] != limit
        or cfg["overlap_pct"] != p
        or p not in plan["overlaps"]
        or cfg["task_id"] not in plan["tasks"]
        or cfg["policy"] not in plan["policies"]
        or not 0 <= cfg["trial"] < plan["trials"]
        or cfg["virtual_rtt_mode"] != "zero"
        or plan["rtt_mode"] != "zero"
        or cfg["fixed_rtt_ms"] is not None
    ):
        raise ValueError("episode/suite/budget identity mismatch")
    for key, val in (
        ("control_ms", 50),
        ("model_ms", 2),
        ("chunk_size", 8),
        ("env_seed", 0),
        ("seed", 7),
        ("stabilization_ms", 500),
    ):
        if cfg[key] != val:
            raise ValueError("episode configuration changed")
    if (
        plan["checkpoint_revision"] != cfg["policy_metadata"]["checkpoint_revision"]
        or plan["model_id"] != cfg["policy_metadata"]["model_id"]
    ):
        raise ValueError("plan does not identify the served model")
    check_metadata(cfg["policy_metadata"], plan)
    if cfg["policy_metadata"].get("synthetic_fixture"):
        raise ValueError("fixture in study")


def verify_frames(path, n):
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vsync",
            "0",
            "-f",
            "null",
            "-",
            "-progress",
            "pipe:1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    counts = [
        int(line.split("=")[1]) for line in proc.stdout.splitlines() if line.startswith("frame=")
    ]
    if not counts or counts[-1] != n:
        raise ValueError("video frame count differs from applied actions")


def audit(folder, p, limit):
    folder = Path(folder)
    req = read_csv(folder / "inference_requests.csv")
    acts = read_csv(folder / "action_trace.csv")
    (ep,) = read_csv(folder / "episodes.csv")
    events = [json.loads(s) for s in (folder / "events.jsonl").read_text().splitlines()]

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    def close(a, b):
        check(abs(float(a) - float(b)) < 2e-7, f"timing discrepancy {a} vs {b}")

    check(p in (0,50), "unexpected overlap")
    check(ep["valid"] == "True" and 0 < len(acts) <= limit and req, "invalid episode")
    check(
        events[0]["event"] == "evaluation_start" and events[-1]["event"] == "terminal",
        "event endpoints",
    )
    check(
        all(b["virtual_s"] >= a["virtual_s"] - 1e-10 for a, b in zip(events, events[1:])),
        "nonmonotonic events",
    )
    config_file = folder.parent / "configuration.json"
    config = json.loads(config_file.read_text()) if config_file.is_file() else None
    if config:
        plan = read(folder.parent.parent.parent / "plan.json")
        validate_config(config, plan, p, limit)
        md = config["policy_metadata"]
        startup = read(folder.parent.parent / "model/policy_metadata.json")
        check(
            md["server_instance"] == startup["server_instance"] and md["trace_schema"] == 1,
            "invalid server identity",
        )
        check(
            all(md.get(k) == v for k, v in startup.items() if k != "contract_sha256"),
            "startup metadata differs from handshake",
        )
        session = md["trace_session"]
        task = config["task_language"]
        warmups = config["warmup_trace_paths_relative_to_trace"]
        check(len(warmups) == 2, "expected two isolated warmups")
        for j, path in enumerate(warmups, 1):
            model_record(folder, path, session, j, task)
    policy = ep["policy"]
    aligned = policy == "align12"
    check(policy in ("align12", "fifo_full") and (not aligned or p == 50), "invalid policy")
    if config:
        check(policy == config["policy"], "policy/config mismatch")
    n_actions = len(acts)
    expected_captures = [0] + list(range(THRESHOLD[p], n_actions, 8))
    check(len(req) == len(expected_captures), "missing or excess requests")
    begins = [e for e in events if e["event"] == "action_begin"]
    ends = [e for e in events if e["event"] == "action_end"]
    check(len(begins) == len(ends) == len(acts), "action event count")
    for n, (a, b, e) in enumerate(zip(acts, begins, ends), 1):
        check(
            (b["request_id"], b["action_index"]) == (int(a["request_id"]), int(a["action_index"]))
            and e["completed"] == n,
            "action event identity",
        )
        close(b["virtual_s"], a["start_s"])
        close(e["virtual_s"], a["end_s"])
        close(e["physics_s"], a["physics_end_s"])
    close(events[-1]["virtual_s"], acts[-1]["end_s"])
    check(events[-1]["reason"] == ep["termination_reason"], "terminal event reason")
    chunks = []
    for i, r in enumerate(req):

        def event_times(kind):
            return [
                e["virtual_s"]
                for e in events
                if e["event"] == kind and e.get("request_id") == i + 1
            ]

        for kind, column in (
            ("request", "request_virtual_s"),
            ("snapshot", "capture_virtual_s"),
            ("ready", "ready_virtual_s"),
            ("install", "install_s"),
        ):
            due = r[column] != "" and float(r[column]) <= float(acts[-1]["end_s"]) + 1e-10
            times = event_times(kind)
            check(len(times) == int(due), f"unexpected {kind} event count for request {i + 1}")
            if due:
                close(times[0], r[column])
        n = int(r["capture_count"])
        check(
            int(r["request_id"]) == i + 1 and n == expected_captures[i],
            "request boundary",
        )
        close(r["request_virtual_s"], acts[n - 1]["end_s"] if n else 0)
        close(r["capture_physics_s"], n * DT)
        close(r["capture_virtual_s"], r["request_virtual_s"])
        close(r["sensor_available_s"], r["request_virtual_s"])
        close(r["ready_virtual_s"], float(r["request_virtual_s"]) + float(r["virtual_rtt_s"]))
        for pathkey, hashkey in (("chunk", "chunk_sha256"), ("snapshot", "snapshot_sha256")):
            check(
                hashlib.sha256((folder / r[pathkey]).read_bytes()).hexdigest() == r[hashkey],
                "artifact checksum",
            )
        with np.load(folder / r["chunk"], allow_pickle=False) as z:
            chunks.append((z["raw"], z["canonical"]))
        if config:
            rec, raw, canonical = model_record(folder, r["model_trace"], session, i + 3, task)
            check(
                rec["signature"]["unnorm_key"] == config["policy_metadata"]["unnorm_key"],
                "effective normalization key mismatch",
            )
            check(
                np.array_equal(raw, chunks[-1][0]) and np.array_equal(canonical, chunks[-1][1]),
                "server outputs differ from saved chunk",
            )
            with np.load(folder / r["snapshot"], allow_pickle=False) as snap:
                hashes = {k: hashlib.sha256(snap[k].tobytes()).hexdigest() for k in snap}
            check(rec["obs_hash"] == hashes, "model request differs from saved observation")
        elif r["model_trace"] != "scripted":
            raise ValueError("missing model episode configuration")
        offset = 4 if aligned and i else 0
        first = 8 * i
        used = min(8, max(0, n_actions - first))
        skip = offset if used else 0
        discarded = list(range(1, skip + 1))
        remainder = list(range(skip + used + 1, skip + 9)) if used else list(range(1,13))
        check(json.loads(r["generated_indices"]) == list(range(1,13)) and
              json.loads(r["planned_indices"]) == list(range(offset+1,offset+9)) and
              json.loads(r["applied_indices"]) == list(range(offset+1,offset+used+1)), "indices")
        check(all(int(r[k]) == n for k in ("request_n","capture_n","ready_n")) and
              r["install_n"] == (str(first) if used else "") and
              int(r["overlap_steps"]) == (4 if p else 0),"request clocks")
        check(int(r["generated_horizon"]) == 12 and int(r["executed_chunk_length"]) == 8, "H/K")
        check(chunks[-1][0].shape == chunks[-1][1].shape == (12,7), "H12 shape")
        check(json.loads(r["tail_not_selected_indices"]) == (list(range(9,13)) if used and not offset else []), "tail")
        check(json.loads(r["prefix_skipped_indices"]) == discarded, "prefix")
        check(
            int(r["used"]) == used
            and int(r["alignment_skipped"]) == skip
            and int(r["terminal_unused"]) == len(remainder),
            "action accounting",
        )
        check(
            json.loads(r["skipped_indices"]) == discarded
            and json.loads(r["terminal_unused_indices"]) == remainder,
            "chunk disposition",
        )
        check(
            r["unused_reason"] == (ep["termination_reason"] if remainder else "")
            and r["skip_reason"] == ("four_actions_since_capture" if skip else ""),
            "disposition reason",
        )
        check(
            int(r["planned_first_index"]) == 1 + offset
            and int(r["planned_last_index"]) == offset + 8
            and r["policy"] == policy,
            "planned indices",
        )
        if used:
            start = max(float(r["ready_virtual_s"]), float(acts[first - 1]["end_s"]) if i else 0)
            close(r["first_apply_s"], start)
            close(r["install_s"], start)
        else:
            check(not r["first_apply_s"] and not r["install_s"], "terminal pending installed")
        if aligned and i:
            check(int(r["remaining_in_source"]) == 4, "wrong prefetch distance")
    waits = 0.0
    previous = 0.0
    for n, a in enumerate(acts):
        if aligned and n >= 8:
            rid, ordinal = divmod(n - 8, 8)
            rid += 1
            index = ordinal + 4
        else:
            rid, index = divmod(n, 8)
            ordinal = index
        check(
            int(a["completed"]) == n + 1 and int(a["applied_ordinal"]) == ordinal + 1,
            "action ordinal",
        )
        check(int(a["request_id"]) == rid + 1 and int(a["action_index"]) == index + 1, "FIFO")
        r = req[rid]
        check(int(a["generated_index0"]) == index and int(a["start_n"]) == n and int(a["end_n"]) == n+1,"index/boundary")
        close(a["alignment_error_s"], (n-int(r["capture_count"])-index)*DT)
        start, end = float(a["start_s"]), float(a["end_s"])
        close(start, float(r["first_apply_s"]) + ordinal * DT)
        close(end - start, DT)
        close(a["physics_start_s"], n * DT)
        close(a["physics_end_s"], (n + 1) * DT)
        close(a["virtual_staleness_s"], start - float(r["capture_virtual_s"]))
        close(a["physical_staleness_s"], n * DT - float(r["capture_physics_s"]))
        check(int(a["policy_step_staleness"]) == n - int(r["capture_count"]), "action age")
        check(int(a["internal_ticks"]) == 25 and int(a["env_steps"]) == 1, "step count")
        check(np.array_equal(json.loads(a["raw"]), chunks[rid][0][index]), "raw action")
        check(
            np.array_equal(json.loads(a["applied"]), chunks[rid][1][index]),
            "canonical/apply mismatch",
        )
        if n:
            check(acts[n - 1]["state_after"] == a["state_before"], "state changed between actions")
        waits += start - previous
        previous = end
    starts = [e for e in events if e["event"] == "stall_begin"]
    stops = [e for e in events if e["event"] == "stall_end"]
    check(len(starts) == len(stops), "missing stall boundary")
    for begin, end in zip(starts, stops):
        close(begin["physics_s"], end["physics_s"])
        check(end["virtual_s"] > begin["virtual_s"], "empty stall")
    close(waits, sum(b["virtual_s"] - a["virtual_s"] for a, b in zip(starts, stops)))
    total = sum(float(r["virtual_rtt_s"]) for r in req)
    tail = sum(max(0, float(r["ready_virtual_s"]) - previous) for r in req)
    close(ep["elapsed_virtual_sec"], previous)
    close(ep["exposed_wait_sec"], waits)
    close(ep["task_time_sum_sec"], len(acts) * DT + total)
    close(ep["total_virtual_rtt_sec"], total)
    close(ep["unrealized_rtt_after_terminal_sec"], tail)
    close(ep["hidden_rtt_before_terminal_sec"], total - waits - tail)
    check(len(acts) == limit or ep["success"] == "True", "premature end")
    close(ep["physics_elapsed_sec"], len(acts) * DT)
    close(ep["policy_actions"], len(acts))
    check(
        acts[-1]["success"] == ep["success"] and not any(a["success"] == "True" for a in acts[:-1]),
        "terminal success inconsistent",
    )
    check(sum(e["event"] == "stall_begin" for e in events) == int(ep["stall_count"]), "stall count")
    check(
        int(ep["install_count"]) == sum(bool(r["install_s"]) for r in req)
        and int(ep["issued_requests"]) == len(req),
        "install/request counts",
    )
    check(
        int(ep["alignment_skipped"]) == sum(int(r["alignment_skipped"]) for r in req)
        and int(ep["terminal_unused"]) == sum(int(r["terminal_unused"]) for r in req),
        "episode disposition",
    )
    expected = [("evaluation_start",None)]
    for n in range(n_actions):
        rid = n//8+1
        if n == 0 or (p == 50 and n%8 == 4) or (p == 0 and n%8 == 0):
            new = rid + int(p == 50 and n%8 == 4)
            expected.extend((k,new) for k in ("snapshot","request","ready"))
            if p and n: expected.append(("pending",new))
        if n%8 == 0:
            expected.append(("install",rid))
            if aligned and n: expected.append(("alignment_skip",rid))
        expected.extend([("action_begin",rid),("action_end",None)])
    expected.append(("terminal",None))
    check(expected == [(e["event"],e.get("request_id")) for e in events],"event order")
    if config:
        check(
            all(float(r["virtual_rtt_s"]) == 0 for r in req) and waits < 2e-7, "nonzero RTT or wait"
        )
        check(
            ep["termination_reason"] == ("success" if ep["success"] == "True" else "policy_budget"),
            "termination reason",
        )
        if plan["video"]:
            verify_frames(folder.parent / "physics.mp4", len(acts))
    return dict(
        passed=True,
        actions=len(acts),
        requests=len(req),
        max_actions=limit,
        audit_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def record_audit(folder, p, limit):
    try:
        result = audit(folder, p, limit)
    except Exception as exc:
        json_file(folder / "timing_audit.json", dict(passed=False, message=str(exc)))
        raise
    json_file(folder / "timing_audit.json", result)


if __name__ == "__main__":
    import sys

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("p", type=int)
    parser.add_argument("limit", type=int)
    parser.add_argument("--identity", required=True)
    args = parser.parse_args()
    c = read(args.trace.parent / "configuration.json")
    if args.identity != marker(c["task_id"], c["trial"], args.p, c["policy"]):
        raise ValueError("marker identity mismatch")
    print(json.dumps(audit(args.trace, args.p, args.limit)))
