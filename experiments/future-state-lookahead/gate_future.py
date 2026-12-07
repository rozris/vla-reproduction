"""Re-audit disk evidence and compare complete matched control trajectories."""

import argparse
import csv
import json
from pathlib import Path
import re
import sys
from evidence import audit, read_arrays, same, check
from verify_policy import compare
from run_future import SHORT
from contract import check_metadata, completed_folder, BASE_SHA
from audit import verify_frames


def read(p):
    return json.loads(p.read_text())


def validated(marker):
    root = marker.parent
    rel = Path(read(marker)["episode"])
    cfg = read(root / "plan.json")
    check(
        len(rel.parts) == 2
        and re.fullmatch(r"attempt-[a-f0-9]{32}", rel.parts[0])
        and rel.name == marker.stem,
        "marker path",
    )
    folder = root / rel
    check(folder.resolve() == root.resolve() / rel, "symlink marker")
    c = read(folder / "configuration.json")
    check(
        not (folder / "invalid.json").exists() and read(folder / "audit.json")["passed"] is True,
        "invalid or incomplete attempt",
    )
    check(
        all(c[k] == v for k, v in cfg.items())
        and not c.get("fixture")
        and rel.name == f"task{c['task']}-trial{c['trial']}"
        and dict(task=c["task"], trial=c["trial"]) in cfg["cells"],
        "episode identity",
    )
    check_metadata(c["policy_metadata"], cfg)
    check(
        c["policy_metadata"]["server_instance"]
        == read(folder.parent / "model/policy_metadata.json")["server_instance"],
        "model instance",
    )
    audit(folder)
    if c["video"]:
        verify_frames(folder / "physics.mp4", read(folder / "episode.json")["applied"])
    return folder


def legacy_match(folder, old, p, task, trial):
    from results import legacy, run_identity

    plan = read(old / "plan.json")
    run_identity(plan)
    check(plan["git_commit"] == BASE_SHA and plan["rtt_mode"] == "zero", "legacy source")
    prev = completed_folder(old, f"task{task}-trial{trial}-p{p}")
    cfg = read(folder / "configuration.json")
    oc = read(prev / "configuration.json")
    check(
        cfg["policy_metadata"]["checkpoint_manifest_sha256"]
        == oc["policy_metadata"]["checkpoint_manifest_sha256"]
        and oc["task_id"] == task
        and oc["trial"] == trial
        and oc["overlap_pct"] == p,
        "legacy identity",
    )
    check(
        cfg["initial_hash"] == oc["initial_state_sha"]
        and cfg["start_hash"] == oc["start_integration_sha"],
        "legacy initial state",
    )
    tr = prev / "trace"
    legacy.audit(tr, p, 220)
    ev = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]
    acts = [x for x in ev if x["kind"] == "action_end"]
    with (tr / "action_trace.csv").open() as f:
        for a, b in zip(acts, csv.DictReader(f), strict=True):
            check(
                a["state"] == json.loads(b["state_after"])
                and a["success"] == (b["success"] == "True"),
                "legacy trajectory",
            )
    receipts = [x for x in ev if x["kind"] == "receipt"]
    with (tr / "inference_requests.csv").open() as f:
        for r, b in zip(
            [x for x in ev if x["kind"] == "model_request"], csv.DictReader(f), strict=True
        ):

            def wire_tensors(trace, path):
                import numpy as np

                with np.load((trace / path).with_suffix(".npz"), allow_pickle=False) as z:
                    return {k: z[k] for k in z.files}

            check(
                same(
                    wire_tensors(folder / "trace", receipts[r["rid"] - 1]["wire"]),
                    wire_tensors(tr, b["model_trace"]),
                ),
                "legacy model inputs/outputs",
            )
            for key, new in [("snapshot", r["input"]), ("chunk", f"chunk-{r['rid']}")]:
                check(same(read_arrays(folder, new), read_arrays(tr, b[key][:-4])), "legacy " + key)


def gate(study, roots, historical):
    required = {("fifo", 0, 0.0), ("fifo", study["p"], 0.0), ("oracle", study["p"], 0.0)}
    if study["predictor"] == "gain_mismatch":
        required.add(("gain_mismatch", study["p"], study["delta"]))
    cells = {}
    for root in roots:
        pl = read(root / "plan.json")
        varying = {"phase", "cells", "predictor", "delta", "p", "L", "effective_overlap"}
        check(set(study) == set(pl), "plan fields")
        for key in study.keys() - varying:
            check(study[key] == pl[key], key)
        check(pl["cells"] == [dict(task=t, trial=0) for t in (0, 6)], "smoke cells")
        length = {0: 0, 10: 1, 25: 2, 50: 4}.get(pl["p"])
        check(length is not None and pl["L"] == length and pl["effective_overlap"] == length / 8,
              "smoke overlap")
        condition = (pl["predictor"], pl["p"], pl["delta"])
        check(
            pl["phase"] == "smoke" and condition in required and condition not in cells,
            "smoke phase/condition",
        )
        cells[condition] = [validated(root / f"task{t}-trial0.json") for t in (0, 6)]
    check(set(cells) == required, "missing smoke")
    for j, t in enumerate((0, 6)):
        a = cells["fifo", 0, 0.0][j]
        c = cells["oracle", study["p"], 0.0][j]
        compare(a, c)
        for p in (0, study["p"]):
            legacy_match(cells["fifo", p, 0.0][j], historical, p, t, 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--marker", type=Path)
    p.add_argument("--historical", type=Path)
    p.add_argument("roots", nargs="*", type=Path)
    a = p.parse_args()
    if a.marker:
        folder = validated(a.marker)
        cfg = read(folder / "configuration.json")
        if cfg["phase"] == "study" and cfg["predictor"] == "oracle":
            if not a.historical:
                raise ValueError("sync reference required")
            legacy_match(folder, a.historical, 0, cfg["task"], cfg["trial"])
    else:
        gate(json.load(sys.stdin), a.roots, a.historical)
