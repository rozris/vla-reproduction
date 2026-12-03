"""Independent on-disk request, action, clock and artifact checks."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import DT, THRESHOLD, json_file


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def audit(folder, p, limit):
    folder = Path(folder)
    req = read_csv(folder / "inference_requests.csv")
    acts = read_csv(folder / "action_trace.csv")
    ep, = read_csv(folder / "episodes.csv")
    events = [json.loads(s) for s in (folder / "events.jsonl").read_text().splitlines()]
    def check(ok, message):
        if not ok:
            raise ValueError(message)
    def close(a, b):
        check(abs(float(a)-float(b)) < 2e-7, f"timing discrepancy {a} vs {b}")
    check(ep["valid"] == "True" and acts and req, "invalid episode")
    check(events[0]["event"] == "evaluation_start" and events[-1]["event"] == "terminal", "event endpoints")
    check(all(b["virtual_s"] >= a["virtual_s"]-1e-10 for a,b in zip(events,events[1:])), "nonmonotonic events")
    chunks = []
    for i,r in enumerate(req):
        n = int(r["capture_count"])
        check(int(r["request_id"]) == i+1 and n == (0 if i==0 else (i-1)*8+THRESHOLD[p]), "request boundary")
        close(r["request_virtual_s"], acts[n-1]["end_s"] if n else 0)
        close(r["capture_physics_s"], n*DT)
        close(r["capture_virtual_s"], r["request_virtual_s"])
        close(r["sensor_available_s"], r["request_virtual_s"])
        close(r["ready_virtual_s"], float(r["request_virtual_s"])+float(r["virtual_rtt_s"]))
        for pathkey, hashkey in (("chunk","chunk_sha256"), ("snapshot","snapshot_sha256")):
            check(hashlib.sha256((folder/r[pathkey]).read_bytes()).hexdigest()==r[hashkey], "artifact checksum")
        with np.load(folder/r["chunk"], allow_pickle=False) as z:
            chunks.append((z["raw"],z["canonical"]))
        used = min(8, max(0, len(acts)-8*i))
        check(int(r["used"]) == used and int(r["unused"]) == 8-used, "terminal remainder")
        if used:
            start = max(float(r["ready_virtual_s"]), float(acts[8*i-1]["end_s"]) if i else 0)
            close(r["first_apply_s"], start)
            close(r["install_s"], start)
    waits = 0.
    previous = 0.
    for n,a in enumerate(acts):
        rid,index = divmod(n,8)
        check(int(a["request_id"]) == rid+1 and int(a["action_index"]) == index+1, "FIFO")
        r = req[rid]
        start,end = float(a["start_s"]),float(a["end_s"])
        close(start, float(r["first_apply_s"])+index*DT)
        close(end-start,DT)
        close(a["physics_start_s"],n*DT)
        close(a["physics_end_s"],(n+1)*DT)
        close(a["virtual_staleness_s"],start-float(r["capture_virtual_s"]))
        close(a["physical_staleness_s"],n*DT-float(r["capture_physics_s"]))
        check(int(a["policy_step_staleness"]) == n-int(r["capture_count"]), "action age")
        check(int(a["internal_ticks"])==25 and int(a["env_steps"])==1, "step count")
        check(np.array_equal(json.loads(a["raw"]),chunks[rid][0][index]), "raw action")
        check(np.array_equal(json.loads(a["applied"]),chunks[rid][1][index]), "canonical/apply mismatch")
        if n:
            check(acts[n-1]["state_after"] == a["state_before"], "state changed between actions")
        waits += start-previous
        previous = end
    total = sum(float(r["virtual_rtt_s"]) for r in req)
    tail = sum(max(0,float(r["ready_virtual_s"])-previous) for r in req)
    close(ep["elapsed_virtual_sec"], previous)
    close(ep["exposed_wait_sec"], waits)
    close(ep["task_time_sum_sec"],len(acts)*DT+total)
    close(ep["total_virtual_rtt_sec"],total)
    close(ep["unrealized_rtt_after_terminal_sec"],tail)
    close(ep["hidden_rtt_before_terminal_sec"],total-waits-tail)
    check(len(acts)==limit or ep["success"]=="True","premature end")
    return dict(passed=True, actions=len(acts), requests=len(req), max_actions=limit,
                audit_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def record_audit(folder,p,limit):
    try:
        result = audit(folder,p,limit)
    except Exception as exc:
        json_file(folder/"timing_audit.json",dict(passed=False,message=str(exc)))
        raise
    json_file(folder/"timing_audit.json",result)


if __name__ == "__main__":
    import sys
    print(json.dumps(audit(Path(sys.argv[1]), int(sys.argv[2]), 220)))
