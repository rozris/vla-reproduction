"""Require exactly the suite-specific smoke grid and re-audit the saved evidence."""

import json
from pathlib import Path
import sys

from audit import audit
from contract import completed_folder, design, marker, read


def validate_smoke(root, study):
    smoke = read(root / "plan.json")
    for key in (
        "schema",
        "git_commit",
        "scripts",
        "manifest_sha256",
        "suite",
        "policy_action_budget",
        "checkpoint_revision",
        "model_id",
        "rtt_mode",
        "fixed_ms",
        "env_seed",
        "warmups",
        "stabilize_native_steps",
        "sensor_phase_ms",
        "sensor_latency_ms",
        "extra_transport_ms",
        "precision",
        "seed",
        "gpu",
        "chunk",
        "stall",
        "integrator_ms",
        "physics_ms",
        "compile",
    ):
        if smoke[key] != study[key]:
            raise ValueError(f"smoke contract mismatch: {key}")
    tasks, trials, ps, policies, video = design(study["suite"], "smoke")
    if [
        smoke[k] for k in ("phase", "tasks", "trials", "overlaps", "policies", "video", "episodes")
    ] != [
        "smoke",
        tasks,
        trials,
        ps,
        policies,
        video,
        len(tasks) * trials * len(ps) * len(policies),
    ]:
        raise ValueError("incorrect smoke coverage")
    from prefix import compare_prefix

    for t in tasks:
        for i in range(trials):
            for p in ps:
                matched = []
                for policy in policies:
                    name = marker(t, i, p, policy)
                    folder = completed_folder(root, name)
                    cfg = read(folder / "configuration.json")
                    if folder.name != name or [cfg["task_id"], cfg["trial"], cfg["policy"]] != [
                        t,
                        i,
                        policy,
                    ]:
                        raise ValueError("wrong smoke marker")
                    audit(folder / "trace", p, smoke["policy_action_budget"])
                    matched.append(folder)
                if len(matched) == 2 and compare_prefix(*matched) != 8:
                    raise ValueError("alignment smoke did not exercise the eight-action prefix")


if __name__ == "__main__":
    validate_smoke(Path(sys.argv[1]), json.load(sys.stdin))
