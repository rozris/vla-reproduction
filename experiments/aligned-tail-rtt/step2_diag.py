"""Single suite Step 2 queue-candidate front end. Uses object_diag's round dispatcher."""
import argparse
import fcntl
import json
from pathlib import Path

from object_diag import calibrations, header, mapping, measure
from object_spec import treatment
from p50_diag import MAP, slim_context, verified_assets
from tail_spec import (ALL_SUITES, DESIGNS, K, STEP2_MODES, STEP2_SCHEMAS,
                       check, digest, publish, read, sha)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", required=True, choices=("smoke", "pilot"))
    p.add_argument("--suite", required=True, choices=ALL_SUITES)
    p.add_argument("--phase", choices=("all", "sync", "compare"), default="all")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-map", type=mapping, required=True)
    p.add_argument("--assets", type=Path)
    p.add_argument("--analysis", type=Path)
    p.add_argument("--deadline")
    p.add_argument("--load-tag")
    for key in ("bytes", "reserve", "total-bytes"):
        p.add_argument("--" + key, type=int)
    for key in ("serial", "resume", "gpu-authorized"):
        p.add_argument("--" + key, action="store_true")
    ops = p.add_mutually_exclusive_group()
    for key in ("report", "dry-run", "check-assets"):
        ops.add_argument("--" + key, action="store_true")
    a = p.parse_args()
    a.out = a.out.resolve()
    a.with_head = False
    check(a.gpu_map == MAP, "GPU0 OFT / GPU1 pi05 only")
    schema = STEP2_SCHEMAS[0 if a.serial else 1]
    layout = DESIGNS[schema]
    h = header(a.out) if a.out.exists() else None
    if h:
        check((h["schema"], h["scope"], h.get("suite")) == (schema, a.scope, a.suite), "wrong root")
    if a.dry_run:
        cals = calibrations(a.out, h) if h and all((a.out / m / "calibration.json").exists() for m in K) else {}
        for mode in STEP2_MODES:
            period, pct = treatment(mode)
            if a.phase != "all" and (a.phase == "sync") != (pct == 0):
                continue
            for m in K:
                pin, cal = cals.get(m, (None, None)) if pct else (None, None)
                c = layout.condition(a.suite, m, mode, period, pct, cal, preview=True)
                print(json.dumps(dict(
                    c, H=K[m], scope=a.scope, trials=len(layout.trials(a.scope)),
                    gpu_index=MAP[m], calibration_sha=pin,
                    calibration_group=[a.suite, m, a.scope, schema],
                    allocation_checked=False, out=str(a.out / m / mode),
                )))
        return
    if a.report:
        from step2_report import report
        check(h and a.analysis, "existing root and external --analysis required")
        return report([a.out], a.analysis.resolve())
    check(a.assets, "--assets required")
    if a.check_assets:
        entries, tasks = verified_assets(a, schema)
        print(json.dumps(dict(
            models=list(entries), states=len(tasks["initial"]), assets_sha=sha(a.assets),
            task_digest=digest(tasks), simulator_freeze=entries["openvla_oft"]["simulator_freeze"],
        )))
        return

    from object_process import capacity
    check(a.suite == "libero_goal", "Stage 2-A is Goal only")
    from step2_protocol import smoke_gate, phase_review
    import subprocess
    check(a.gpu_authorized and a.total_bytes and a.bytes and a.reserve is not None,
          "explicit allocation required")
    check(a.load_tag == ("serial_peer_idle" if a.serial else "dual_peer_active"), "load tag")
    base = a.out.parents[1]
    check(a.out.parent.name == a.suite and a.out.name == (
        "pilot" if a.scope == "pilot" else "smoke-" + ("serial" if a.serial else "dual")
    ), "expected D/suite/scope")
    check(not (base/"manifest.json").exists(), "use a new Step 2 campaign")
    context = slim_context()
    check(context, "missing slim asset lock")
    if context:
        from slim import check_campaign
        _, receipt = check_campaign(base, a.suite, check_runtime=True)
        check(a.assets.resolve() == Path(receipt["model_ledger"]), "wrong campaign model ledger")
        a.slim_context = context
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = dict(
        revision=commit, assets=sha(a.assets), model_order=list(K), modes=list(STEP2_MODES),
        pilot_order=["libero_goal"],
        tasks=list(range(10)), trials=list(range(5)), gpu=MAP,
    )
    with (base / "step2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (base / "step2-manifest.json").exists():
            check(not a.resume, "missing campaign identity")
            publish(base / "step2-manifest.json", manifest)
        check(read(base / "step2-manifest.json") == manifest, "campaign drift")
        if a.scope == "pilot":
            check(not a.serial and a.phase != "all", "review sync separately; pilot dual only")
            smoke_gate(a.out.parent, manifest)
            if a.phase == "compare":
                phase_review(a.out, "sync")
        used = capacity(base, a.total_bytes, a.reserve)
        from smoke import disk_bytes
        check(used + a.bytes - (disk_bytes(a.out) if h else 0) <= a.total_bytes,
              "root exceeds total approval")
        measure(a, schema, MAP)
        capacity(base, a.total_bytes, a.reserve)


if __name__ == "__main__":
    main()
