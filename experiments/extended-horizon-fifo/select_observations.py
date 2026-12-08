"""List video-backed H8 requests or export manually labeled rows for compatibility.freeze."""
import argparse
import csv
import json
from pathlib import Path


def candidates(root, out):
    writer = csv.writer(out, delimiter="\t")
    writer.writerow(["stage", "task", "trial", "request", "capture_n", "video_s", "episode", "snapshot"])
    for task in (0, 6):
        for trial in range(10):
            marker = root / f"task{task}-trial{trial}-p50-aligned_tail.json"
            if not marker.is_file():
                continue
            episode = root / json.loads(marker.read_text())["episode"]
            if not (episode / "physics.mp4").is_file():
                continue
            with (episode / "trace/inference_requests.csv").open() as f:
                for row in csv.DictReader(f):
                    n = int(row["capture_count"])
                    writer.writerow(["", task, trial, row["request_id"], n,
                                     f"{(n-1)/20:.2f}" if n else "", episode,
                                     episode / "trace" / row["snapshot"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("list", "export"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "list":
        with args.output.open("x") as out:
            candidates(args.source.resolve(), out)
    else:
        with args.source.open() as f:
            selection = [dict(episode=r["episode"], request=int(r["request"]), stage=r["stage"].strip())
                         for r in csv.DictReader(f, delimiter="\t") if r["stage"].strip()]
        with args.output.open("x") as out:
            json.dump(selection, out, indent=2)
