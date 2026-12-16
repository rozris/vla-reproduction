"""Read-only comparison of an Object diagnostic plan/run with a versioned paper contract."""
import argparse
import hashlib
from fractions import Fraction
import json
from pathlib import Path
import sys

from tail_spec import HERE, check, digest, encode, read, sha


MANIFEST = HERE/"paper_protocol_v1.json"


def fraction_pair(x):
    return [x.numerator, x.denominator]


def interval(display, unit):
    # The tabulated decimal is an interval, not an exact RTT or period.
    center, half = display * unit, Fraction(unit, 2)
    return center - half, center + half


def ceiling(numerator, denominator):
    return -(-numerator // denominator)


def table7(paper):
    levels = paper["overlap_pct"]
    unit = paper["table7_unit_ns"]
    factor = Fraction(*paper["calibration"]["headroom"])
    rows = []
    for model, model_def in paper["models"].items():
        check(set(paper["table7"][model]) == set(paper["platforms"]), "Table 7 platforms")
        k = model_def["K"]
        for platform, published in paper["table7"][model].items():
            check(len(published) == len(levels) + 1 and all(type(x) is int and x > 0 for x in published),
                  "Table 7 values")
            lo, hi = interval(published[0], unit)
            leads = [ceiling(k * p, 100) for p in levels]
            for lead, displayed_c in zip(leads, published[1:]):
                a, b = interval(displayed_c, unit)
                lo, hi = max(lo, a * lead / factor), min(hi, b * lead / factor)
            # With positive interval width the result does not depend on how ties round.
            check(lo < hi, f"Table 7 has no common rounded RTT interval: {model}/{platform}")
            rows.append(dict(model=model, platform=platform, K=k, L=leads,
                common_RTT_ns=[fraction_pair(lo), fraction_pair(hi)],
                published_RTT_ns=published[0]*unit, published_C_ns=[v*unit for v in published[1:]]))
    return rows


def manifest():
    m = read(MANIFEST)
    check(m["schema"] == "beyond-llm-paper-protocol-v1", "paper protocol version")
    p = m["paper"]
    s = p["scope"]
    check(s["episodes"] == len(p["models"]) * len(p["platforms"]) * len(p["overlap_pct"])
          * s["tasks_per_suite"] * s["trials_per_task"] * sum(map(len, s["task_groups"].values())),
          "paper protocol episode scale")
    return m


def onoff(local, head):
    return [name for name, rule in local["modes"].items() if head or not rule.get("optional")]


def uids(local, scope):
    body = local["scope"][scope]
    return [f"{t}/{i}" for t in body["task_ids"] for i in range(body["trials_per_task"])]


def cell(m, model, mode, calibration=None):
    """Compute the local expectation independently of tail_spec.condition."""
    loc = m["local"]
    rule = loc["modes"][mode]
    k = m["paper"]["models"][model]["K"]
    p = rule["p"]
    lead = ceiling(k * p, 100)
    # Local Object's reference D is half K even when sync has L=0.
    d = k // 2
    values = {"K": k, "D": d, "L": lead, "K-D": k-d, "0": 0}
    tick = loc["mujoco_tick_ns"]
    if rule["C"] == "fixed":
        target = Fraction(loc["fixed_action_ns"])
    elif calibration is None:
        target = None
    else:
        total, count = calibration["R_ns"]
        check(type(total) is int and total > 0 and type(count) is int and count > 0 and lead > 0,
              "calibration mean or L")
        target = Fraction(total, count) * Fraction(*m["paper"]["calibration"]["headroom"]) / lead
    rounded = ceiling(target, tick) * tick if target is not None else None
    phys = rounded if rule["F"] == "C" else loc["fixed_action_ns"]
    return dict(model=model, condition_id=mode, suite=loc["suite"], H=k, K=k, L=lead, D=k-lead,
        reference_D=d, p=p, effective_pct=100*lead/k, budget=loc["budget_actions"],
        first_take=values[rule["first"]], steady_take=values[rule["steady"]],
        next_prefix_drop=values[rule["prefix_drop"]], next_suffix_drop=values[rule["suffix_drop"]],
        next_offset_steps=values[rule["offset"]], queue=loc["queue"], clocks=loc["clocks"],
        target_ns=fraction_pair(target) if target is not None else None,
        control_period_ns=rounded, physics_period_ns=phys, physics_ticks=phys//tick if phys is not None else None,
        rounding_ns=fraction_pair(rounded-target) if target is not None else None,
        calibration_group=model+"/sync_k" if p or mode=="sync_k" else None)


def base(m):
    return dict(protocol_schema=m["schema"], manifest_sha256=digest(m), source=m["source"],
        reproduction_status="diagnostic_only", can_claim_paper_reproduced=False)


def preview(m, scope, allocation, head):
    loc = m["local"]
    count = len(uids(loc, scope))
    return dict(base(m), audit_status="preview", allocation_checked=False, allocation=allocation, scope=scope,
        expected_order=uids(loc, scope),
        cells=[dict(cell(m, model, mode), planned=count) for mode in onoff(loc, head) for model in loc["models"]])


def condition_binding(condition, expected):
    keys = ("model","suite","K","L","D","p","effective_pct","reference_D","budget","condition_id",
            "first_take","steady_take","target_ns","control_period_ns","physics_period_ns","physics_ticks",
            "calibration_group","rounding_ns")
    for key in keys:
        check(type(condition[key]) is type(expected[key]) and condition[key] == expected[key],
              "manifest condition mismatch: "+key)


def collect_cell(m, root, profile, mode, calibration):
    from object_diag import audited
    from tail_audit import trial_seed
    model = profile["model"]
    expected = cell(m, model, mode, calibration[1] if calibration else None)
    ids = uids(m["local"], profile["scope"])
    path = root/model/mode/"plan.json"
    out = dict(expected, planned=len(ids), audited=0, missing=ids,
        profile_sha256=digest(profile), revision=profile["revision"],
        device=profile["device"], assets_sha256=profile["assets_sha"],
        condition_plan_sha256=None, calibration_sha256=None, status="missing")
    if not path.is_file():
        check(not path.parent.exists(), "unrecognized partial condition: "+str(path.parent))
        return out
    check(not expected["p"] or calibration, "asynchronous condition before both sync calibrations")
    pin = sha(path)
    plan = read(path)
    check(plan["profile"] == profile and plan["trials"] == ids, "local condition profile or trial coordinates")
    condition_binding(plan["condition"], expected)
    check(plan["calibration_sha"] == (calibration[0] if calibration else None), "calibration SHA mismatch")
    trials = audited(root, profile, mode)
    check(sha(path) == pin and set(trials) <= set(ids), "condition plan or registry changed")
    rows = []
    for uid in ids:
        if uid not in trials:
            continue
        s = trials[uid]["summary"]
        # Event ordering, action hashes, request/response/trace, and seed/initial
        # configuration binding were already verified by the underlying auditor.
        check(s["P_ns"] == s["N"] * expected["physics_period_ns"]
              and s["V_ns"] == s["N"] * expected["control_period_ns"] + s["wait_ns"]
              and s["W_ns"] == s["end_ns"] - s["start_ns"], "clock conservation")
        # Use the audit object just verified, not a second unaudited read of a ledger path.
        audit_pin = hashlib.sha256(encode(trials[uid])+b"\n").hexdigest()
        entry = read(path.parent/"ledger"/(uid.replace("/","-")+".json"))
        check(entry["id"] == uid and entry["audit_sha"] == audit_pin, "trial registry changed")
        rows.append(dict(uid=uid, initial_sha256=profile["initial"][uid], seed=trial_seed(profile, uid),
            success=s["success"], N=s["N"], P_ns=s["P_ns"], V_ns=s["V_ns"], W_ns=s["W_ns"],
            audit_sha256=audit_pin))
    missing = [uid for uid in ids if uid not in trials]
    return dict(out, audited=len(trials), missing=missing, status="partial" if missing else "complete",
        condition_plan_sha256=pin, calibration_sha256=plan["calibration_sha"],
        measurement_id=plan["measurement_id"], trials=rows)


def audit(m, root):
    from object_diag import calibrations, header
    local = m["local"]
    header_path = root/"sweep.json"
    pin = sha(header_path)
    h = header(root)
    scope = h["scope"]
    profiles = h["profiles"]
    ids = uids(local, scope)
    check(h["schema"] in local["source_schema"] and h["trials"] == ids
          and set(profiles) == set(local["models"]), "unsupported local scope or profile")
    check(h["conditions"] == onoff(local, profiles[local["models"][0]]["with_head"]), "local mode set")
    for p in profiles.values():
        check(all(p[key] == local[key] for key in ("suite","seed","env_seed","warmups","stabilize"))
              and p["K"] == m["paper"]["models"][p["model"]]["K"]
              and p["tick_ns"] == local["mujoco_tick_ns"]
              and p["budget"] == local["budget_actions"], "local model/profile protocol")
    paths = {model:root/model/"calibration.json" for model in profiles}
    present = [model for model, p in paths.items() if p.is_file()]
    cals = calibrations(root, h) if len(present) == len(paths) else {}
    # Validate a published single lane even when the peer is not ready.
    if present and not cals:
        import calibrate
        for model in present:
            p = paths[model]
            sha_at_start = sha(p)
            valid = calibrate.verified(p, profiles[model], scope)
            check(valid["source"] == str(p.parent/"sync_k") and sha(p) == sha_at_start,
                  "foreign partial calibration")
    cells = [collect_cell(m,root,profiles[model],mode,cals.get(model) if local["modes"][mode]["p"] else None)
             for mode in h["conditions"] for model in local["models"]]
    check(sha(header_path) == pin and all(sha(paths[k]) == c[0] for k,c in cals.items()),
          "sweep or calibration changed during audit")
    total = len(cells)*len(ids)
    audited = sum(c["audited"] for c in cells)
    cals_state = "verified" if cals else "partial" if present else "absent"
    return dict(base(m), audit_status="complete" if audited == total and cals else "incomplete",
        measurement_schema=h["schema"], calibration_status=cals_state, scope=scope,
        scope_sha256=digest(ids), task_identity_sha256=digest(profiles[local["models"][0]]["tasks"]),
        initial_state_sha256=digest(profiles[local["models"][0]]["initial"]),
        sweep_sha256=pin, planned=total, audited=audited, cells=cells,
        limitations=local["differences"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("manifest")
    commands.add_parser("table7")
    plan = commands.add_parser("dry-run")
    plan.add_argument("--scope", choices=("smoke","pilot"), required=True)
    plan.add_argument("--allocation", choices=("serial","dual"), required=True)
    plan.add_argument("--with-head", action="store_true")
    real = commands.add_parser("audit")
    real.add_argument("--root", required=True, type=Path)
    a = p.parse_args()
    try:
        m = manifest()
        if a.command == "manifest":
            output = m
        elif a.command == "table7":
            rows = table7(m["paper"])
            output = dict(base(m), table="§5.1 Table 7", rounding="closed interval, requires positive width",
                          rows=rows, consistent_values=sum(len(r["L"]) for r in rows))
        elif a.command == "dry-run":
            output = preview(m, a.scope, a.allocation, a.with_head)
        else:
            output = audit(m, a.root.resolve())
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
        return 2 if output.get("audit_status") == "incomplete" else 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(json.dumps(dict(audit_status="error", reason=str(exc), can_claim_paper_reproduced=False)))
        return 3


if __name__ == "__main__":
    sys.exit(main())
