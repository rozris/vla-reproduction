"""Compare complete CPU test-policy trajectories; source hashes alone cannot prove order."""

import argparse, json
from pathlib import Path
from episode import run
from evidence import same, read_arrays, audit


def compare(a, b):
    ev = lambda p: [json.loads(x) for x in (p / "events.jsonl").read_text().splitlines()]
    aa, bb = ev(a), ev(b)

    def ends(events):
        return [(x["state"], x["success"]) for x in events if x["kind"] == "action_end"]

    if ends(aa) != ends(bb):
        raise ValueError("main trajectories differ")
    ids = [x["rid"] for x in aa if x["kind"] == "model_request"]
    if ids != [x["rid"] for x in bb if x["kind"] == "model_request"]:
        raise ValueError("request count")
    for i in ids:
        for k in ("input", "chunk"):
            if not same(read_arrays(a, f"{k}-{i}"), read_arrays(b, f"{k}-{i}")):
                raise ValueError(k)
    for left, right in zip(
        (e for e in aa if e["kind"] == "receipt"),
        (e for e in bb if e["kind"] == "receipt"),
        strict=True,
    ):
        if left["wire"] == "scripted" and right["wire"] == "scripted":
            continue

        def tensors(root, e):
            from numpy import load

            with load((root / "trace" / e["wire"]).with_suffix(".npz"), allow_pickle=False) as z:
                return {k: z[k] for k in z.files}

        if not same(tensors(a, left), tensors(b, right)):
            raise ValueError("model input/output tensors differ")
    return len(ids)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir()
    for task in (0, 6):
        for trial in (0, 1):
            root = args.out / f"{task}-{trial}"
            root.mkdir()
            for name, pred, overlap, d in [("sync", "fifo", 0, 0.0), ("oracle", "oracle", 50, 0.0)]:
                run(
                    root / name,
                    dict(
                        fixture=True,
                        task=task,
                        trial=trial,
                        predictor=pred,
                        p=overlap,
                        delta=d,
                        budget=17,
                    ),
                )
            print(task, trial, compare(root / "sync", root / "oracle"), flush=True)
    for delta in (-0.25, -0.1, 0.0, 0.1, 0.25):
        root = args.out / f"gain-{delta}"
        run(
            root,
            dict(
                fixture=True,
                task=0,
                trial=0,
                predictor="gain_mismatch",
                p=50,
                delta=delta,
                budget=17,
            ),
        )
        if not delta:
            compare(args.out / "0-0/oracle", root)
