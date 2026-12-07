"""Project full-budget disk usage from a completed smoke of the same condition."""

import argparse
import json
from pathlib import Path


def estimate(root):
    plan = json.loads((root / "plan.json").read_text())
    if plan["phase"] != "smoke" or plan["predictor"] not in ("oracle", "gain_mismatch"):
        raise ValueError("expected a completed smoke")
    samples = []
    for cell in plan["cells"]:
        name = "task{task}-trial{trial}".format(**cell)
        rel = json.loads((root / (name + ".json")).read_text())["episode"]
        folder = root / rel
        if folder.name != name or not json.loads((folder / "audit.json").read_text())["passed"]:
            raise ValueError("wrong or unaudited smoke marker")
        ep = json.loads((folder / "episode.json").read_text())
        events = [json.loads(s) for s in (folder / "events.jsonl").read_text().splitlines()]
        episode_bytes = sum(
            f.stat().st_size for f in folder.rglob("*") if f.is_file() and not f.is_symlink()
        )
        cfg = json.loads((folder / "configuration.json").read_text())
        traces = cfg["warmups"] + [e["wire"] for e in events if e["kind"] == "receipt"]
        sizes = []
        for ref in traces:
            f = folder / "trace" / ref
            sizes.append(f.stat().st_size + f.with_suffix(".npz").stat().st_size)
        stages = [plan["budget"] / ep["applied"], 28 / ep["issued"]]
        if plan["predictor"] != "fifo":
            if not ep["forecasts"]:
                raise ValueError("smoke ended before first forecast; no full-budget estimate")
            stages += [27 / ep["forecasts"]]
        samples.append(
            dict(
                episode_bytes=episode_bytes,
                max_wire_bytes=max(sizes),
                projected_episode_bytes=max(stages) * episode_bytes + 30 * max(sizes),
                offline_wire_bytes=54 * max(sizes) if plan["predictor"] == "gain_mismatch" else 0,
            )
        )
    return dict(
        samples=samples,
        projected_20_online_gib=20 * max(x["projected_episode_bytes"] for x in samples) / 2**30,
        projected_20_offline_wire_gib=20 * max(x["offline_wire_bytes"] for x in samples) / 2**30,
        excludes=[
            "failed attempts",
            "offline metrics and metadata",
            "archives",
            "filesystem overhead",
        ],
        basis="220 main actions, 28 model requests plus 2 warmups; up to 27 installed forecasts",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("smoke", type=Path)
    print(json.dumps(estimate(p.parse_args().smoke), indent=2))
