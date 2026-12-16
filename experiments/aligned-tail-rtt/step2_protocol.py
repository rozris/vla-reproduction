"""Read-only expectation oracle for Step 2 queue candidates."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

from p50_protocol import seed, snapshot
from tail_spec import HERE, check, read, sha

SPEC = read(HERE / "step2_protocol_v1.json")


def uids(scope):
    if scope == "smoke":
        return SPEC["scopes"]["smoke"]
    check(scope == "pilot", "unknown scope")
    n, t = SPEC["scopes"]["pilot"]
    return [f"{i}/{j}" for i in range(n) for j in range(t)]


def expected(h, m, mode, rtt):
    k = SPEC["horizons"][m]
    f = SPEC["physical_ns"]
    l = 0 if mode == "sync_k" else k // 2
    check(mode in SPEC["modes"], "unknown condition")
    target = Fraction(3 * rtt[0], 2 * l * rtt[1]) if l else Fraction(f)
    ctrl = math.ceil(target / SPEC["tick_ns"]) * SPEC["tick_ns"]
    phys = ctrl if mode in SPEC["mode_a_modes"] else f
    steady = None if mode in SPEC["dynamic_modes"] else (k if mode in ("sync_k", "fifo_a") else k - l)
    return dict(
        suite=h["suite"], budget=SPEC["budget"][h["suite"]], model=m, mode=mode,
        H=k, K=k, L=l, D=k - l, p=50 if l else 0, first_take=k,
        steady_take=steady, physics_ticks=phys // SPEC["tick_ns"],
        physics_period_ns=phys, control_period_ns=ctrl,
        target_ns=[target.numerator, target.denominator],
        calibration_group=[h["suite"], m, h["scope"], h["profiles"][m]["allocation_sha"]],
    )


def audit(root):
    import fcntl
    lock = root / "sweep.lock"
    if not lock.exists():
        return inspect_evidence(root)
    with lock.open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return inspect_evidence(root)


def timing(mode, row):
    check(row["max_abs_clock_error_ns"] == 0, "nonzero clock error")
    if mode != "sync_k":
        check(row["later_wait_ns"] == 0, "queue depleted after initial request")
    if mode in ("arr_head", "arr_align"):
        check(row["max_late_arrival_steps"] == row["late_arrival_count"] == 0,
              "missed first virtual arrival boundary")


def inspect_evidence(root):
    from object_diag import header
    from object_report import report
    before = snapshot(root)
    h = header(root)
    suite = h["suite"]
    ids = uids(h["scope"])
    check(h["schema"] in SPEC["schemas"] and suite in SPEC["budget"] and h["conditions"] == SPEC["modes"]
          and h["trials"] == ids and set(h["profiles"]) == set(SPEC["horizons"]), "manifest")
    check({p.parent for p in root.rglob("ledger") if p.is_dir()} <=
          {root / m / c for m in h["profiles"] for c in SPEC["modes"]}, "extra ledger")
    for m, pr in h["profiles"].items():
        check(pr["seed_rule"] == SPEC["seed_rule"] and pr["trial_seeds"] == {u: seed(pr, u) for u in ids},
              "independent seed")
        for mode in SPEC["modes"]:
            folder = root / m / mode
            if not folder.exists():
                continue
            check({p.name for p in (folder / "ledger").iterdir()} <= {u.replace("/", "-") + ".json" for u in ids},
                  "extra uid")
    rows, cov = report(root, h, None, quiet=True)
    cals = {}
    for m in h["profiles"]:
        sync = [r for r in rows if r["model"] == m and r["condition_id"] == "sync_k"]
        cal = root / m / "calibration.json"
        if cal.exists():
            from calibrate import verified
            x = verified(cal, h["profiles"][m], h["scope"])
            rtt = [sum(max(r["rtt_ns"]) for r in sync), len(ids)]
            check(len(sync) == len(ids) and x["R_ns"] == rtt and x["source"] == str(cal.parent / "sync_k"),
                  "sync evidence")
            cals[m] = dict(pin=sha(cal), R_ns=rtt, source=x["source"],
                           single_lane=sum(r["single_lane"] for r in sync))
        for mode in SPEC["modes"]:
            path = root / m / mode / "plan.json"
            if path.exists():
                c = read(path)["condition"]
                exp = expected(h, m, mode, cals.get(m, {}).get("R_ns"))
                check(all(c[k] == v for k, v in exp.items()), "independent condition mismatch")
    for r in rows:
        pr = h["profiles"][r["model"]]
        check((r["initial"], r["seed"]) == (pr["initial"][r["uid"]], seed(pr, r["uid"])) and r["W_ns"] > 0,
              "invalid pairing/time")
        timing(r["condition_id"], r)
    check(before == snapshot(root), "concurrent update")
    cov.update(
        suite=suite, scope=h["scope"],
        sync_valid=sum(r["condition_id"] == "sync_k" for r in rows),
        sync_planned=len(ids) * 2, calibrations=cals,
        max_late_arrival_steps=max((r.get("max_late_arrival_steps", 0) for r in rows), default=0),
        late_arrival_count=sum(r.get("late_arrival_count", 0) for r in rows),
        sweep_sha=sha(root / "sweep.json"),
        revision=h["profiles"]["pi05"]["revision"],
        protocol_sha=sha(HERE / "step2_protocol_v1.json"),
    )
    return h, rows, cov


def phase_review(root, phase):
    from slim_review import closed_rounds
    before = snapshot(root)
    h, rows, cov = audit(root)
    smoke = phase in ("serial", "dual")
    check(cov["invalid_attempts"] == 0 and root.parent.name == h["suite"]
          and h["schema"] == SPEC["schemas"][0 if phase == "serial" else 1]
          and h["scope"] == ("smoke" if smoke else "pilot"), "phase identity/invalid attempts")
    modes = SPEC["modes"]
    if phase == "sync":
        check(cov["valid"] == cov["sync_valid"] == 100 and len(cov["calibrations"]) == 2,
              "incomplete pilot sync")
        modes = ["sync_k"]
    else:
        check(cov["complete"] and cov["valid"] == (24 if smoke else 600), "incomplete phase")
    rounds = closed_rounds(root, h["profiles"], rows, modes, phase == "serial")
    check(before == snapshot(root), "concurrent phase change")
    return h, rows, dict(cov, phase=phase, phase_pass=True, closed_rounds=rounds)


def smoke_gate(base, manifest):
    inputs = []
    loads = read(base/"load-comparison"/"loads.json")
    from statistics import mean
    expected_valid = len(SPEC["scopes"]["smoke"]) * len(SPEC["horizons"]) * len(SPEC["modes"])
    for name, schema in zip(("serial", "dual"), SPEC["schemas"]):
        h, rows, cov = phase_review(base / ("smoke-" + name), name)
        fields = ("schema","valid","planned","missing","complete","invalid_attempts",
                  "whole_elapsed_ns","round_elapsed_ns","model_W_ns")
        check(loads[name] == {k: cov[k] for k in fields}, "loads coverage mismatch")
        for m in h["profiles"]:
            maxima = [r["max_rtt_ns"] for r in rows if r["model"] == m and r["condition_id"] == "sync_k"]
            check(loads["sync_mean_max_rtt_ns"][m][name] == mean(maxima), "loads RTT mismatch")
        check(cov["complete"] and cov["valid"] == expected_valid and h["schema"] == schema
              and h["suite"] == base.name and cov["revision"] == manifest["revision"]
              and cov["max_late_arrival_steps"] == 0, "wrong step2 smoke")
        for m, p in h["profiles"].items():
            check(p["assets_sha"] == manifest["assets"], "smoke ledger")
            if name == "dual":
                check(any(r["peer_fraction"] > 0 for r in rows if r["model"] == m), "no peer interval")
        inputs.append({m: {k: v for k, v in p.items() if k not in ("load", "experiment", "allocation_sha")}
                       for m, p in h["profiles"].items()})
    check(inputs[0] == inputs[1], "smoke assignment")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["audit"])
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--phase", choices=("serial","dual","sync","compare"))
    args = p.parse_args()
    root = args.root.resolve()
    try:
        if not (root / "sweep.json").exists():
            print(json.dumps(dict(status="unavailable")))
            return 3 if args.phase else 2
        _, _, cov = phase_review(root,args.phase) if args.phase else audit(root)
        print(json.dumps(cov))
        return 0 if args.phase or cov["complete"] else 2
    except Exception as exc:
        print(json.dumps(dict(status="error", reason=str(exc))))
        return 3


if __name__ == "__main__":
    sys.exit(main())
