"""Estimate uncompressed run space using one completed episode on the same server."""

import argparse
import csv
import json
from pathlib import Path
from math import ceil
from contract import BUDGET, design, read


def sizes(episode, suite, phase):
    trace = episode / "trace"

    def rows(name):
        with (trace / name).open() as f:
            return list(csv.DictReader(f))

    actions = rows("action_trace.csv")
    requests = rows("inference_requests.csv")
    warmups = read(episode / "configuration.json")["warmup_trace_paths_relative_to_trace"]
    refs = [trace / r["model_trace"] for r in requests] + [trace / k for k in warmups]
    model_bytes = max(
        path.stat().st_size + path.with_suffix(".npz").stat().st_size for path in refs
    )
    artifact_bytes = max(
        sum((trace / r[k]).stat().st_size for k in ("snapshot", "chunk")) for r in requests
    )
    remaining = sum(
        f.stat().st_size for f in episode.rglob("*") if f.is_file() and not f.is_symlink()
    )
    remaining -= sum((trace / r[k]).stat().st_size for r in requests for k in ("snapshot", "chunk"))
    video = episode / "physics.mp4"
    video_bytes = video.stat().st_size if video.exists() else 0
    tasks, trials, overlaps, policies, want_video = design(suite, phase)
    n = BUDGET[suite]
    total = 0
    for p in overlaps:
        for policy in policies:
            count = 1 + len(range(8 - ceil(8 * p / 100), n, 4 if policy == "aligned_tail" else 8))
            total += (
                count * artifact_bytes
                + (count + 2) * model_bytes
                + n * (remaining - video_bytes) / len(actions)
            )
            if want_video:
                total += n * video_bytes / len(actions)
    return dict(
        reference=str(episode),
        reference_actions=len(actions),
        reference_requests=len(requests),
        max_model_bytes_per_request=model_bytes,
        max_snapshot_and_chunk_bytes=artifact_bytes,
        estimated_episode_artifacts_gib=total * len(tasks) * trials / (1024**3),
        video_size_unknown=want_video and not video_bytes,
        excludes=[
            "checkpoints",
            "archive copies",
            "failed attempts",
            "acceptance fixtures",
            "filesystem overhead",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--suite", choices=BUDGET, required=True)
    parser.add_argument("--phase", choices=["smoke", "study"], required=True)
    a = parser.parse_args()
    print(json.dumps(sizes(a.episode, a.suite, a.phase), indent=2))
