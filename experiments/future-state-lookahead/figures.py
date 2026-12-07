"""Render study figures from audited reports, matched artifacts and offline diagnostics."""

import argparse, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(report, out, offline, episode):
    out.mkdir()

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / (name + ".png"), dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots()
    for y, (name, trigger, target) in enumerate(
        [("sync", 8, 8), ("FIFO", 4, 4), ("Oracle", 4, 8), ("gain mismatch", 4, 8)]
    ):
        ax.plot([trigger, 8], [y, y], color="grey")
        ax.scatter(trigger, y, marker="o", color="tab:blue", label="Trigger" if not y else None)
        ax.scatter(
            target, y, marker="x", color="tab:orange", label="Input state time" if not y else None
        )
        ax.scatter(8, y + 0.08, marker="v", color="black", label="First apply" if not y else None)
    ax.set(
        yticks=range(4),
        yticklabels=["A Sync", "B FIFO", "C Oracle", "D Gain mismatch"],
        xlabel="Completed main actions (p50)",
    )
    ax.legend()
    save(fig, "01-timeline")
    fig, ax = plt.subplots()
    series = defaultdict(list)
    for row in report["task_equal"]:
        if row["sr"] is not None:
            mode, p, d = row["condition"]
            series[(mode, d)].append((p, row["sr"]))
    for k, points in series.items():
        x, y = zip(*sorted(points))
        ax.plot(x, y, "o-", label=str(k))
    ax.set(xlabel="Nominal overlap (%)", ylabel="Task-equal SR", ylim=(-0.03, 1.03))
    if series:
        ax.legend()
    save(fig, "02-success")
    trial_rows = [r for r in report["trials"] if r["status"] == "valid"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig5, axes5 = plt.subplots(1, 2, figsize=(10, 4))
    bins = defaultdict(list)
    data = defaultdict(list)
    state_errors = {}
    for r in trial_rows:
        key = tuple(r["condition"])
        data[key].append(r)
        errs = r.get("observations", [])
        if not errs:
            continue
        vals = [v["metrics"]["eef_l2_mm"] for v in errs]
        bowl = [v["metrics"]["objects"]["akita_black_bowl_1"]["l2_mm"] for v in errs]
        bins[key].append((np.mean(vals), np.mean(bowl)))
        state_errors[(key, r["task"], r["trial"])] = {
            v["n"]: v["metrics"]["eef_l2_mm"] for v in errs
        }
        axes5[0].scatter(
            np.mean(vals), int(r["success"]), label=None, marker="o" if r["task"] == 0 else "x"
        )
        axes5[1].scatter(vals[0], int(r["success"]), marker="o" if r["task"] == 0 else "x")
    for i, label in enumerate(["EEF", "Target bowl"]):
        for k, vs in bins.items():
            axes[i].scatter([str(k)] * len(vs), [v[i] for v in vs])
        axes[i].set_ylabel(label + " error (mm), trial mean")
        axes[i].tick_params(axis="x", labelrotation=65)
    save(fig, "03-forecast-error")
    for ax, title in zip(axes5, ["All reached boundaries", "First reached boundary"]):
        ax.set(title=title, xlabel="EEF error (mm)", ylabel="Success (o task 0, x task 6)")
    save(fig5, "05-error-vs-outcome")
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(
        axes.flat, ["physical_s", "issued", "service_s", "virtual_s", "rtt_s", "host_wall_s"]
    ):
        for k, rs in data.items():
            vals = [
                sum(r[col]) if col in ("service_s", "rtt_s") else r[col] for r in rs if col in r
            ]
            ax.scatter([str(k)] * len(vals), vals)
        ax.set_ylabel(col)
        ax.tick_params(axis="x", labelrotation=65)
    save(fig, "07-times-and-requests")
    if offline:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for path in offline:
            completed = json.loads((path / "complete.json").read_text())
            identity = json.loads((path / "source.json").read_text())
            if [r["cell"] for r in completed] != identity["cells"]:
                raise ValueError("incomplete offline run")
            k = ("gain_mismatch", identity["p"], identity["delta"])
            for f in path.glob("task*-trial*/[0-9]*.json"):
                j = json.loads(f.read_text())
                task, trial = map(int, f.parent.name.replace("task", "").split("-trial"))
                x = state_errors[(k, task, trial)][j["target"]]
                for idx, y in enumerate(j["metrics"]["canonical"]["translation"]["rmse"]):
                    axes[0].scatter(x, y, c=[idx], vmin=0, vmax=7, cmap="viridis")
                a, b = j["first_close_index"]
                if a is not None and b is not None:
                    axes[1].scatter(x, a - b)
        axes[0].set(xlabel="EEF error (mm)", ylabel="Canonical XYZ RMSE by index 1..8")
        axes[1].set(xlabel="EEF error (mm)", ylabel="First close index difference")
        save(fig, "04-offline-actions")
    if episode:
        import subprocess

        fig, axes = plt.subplots(2, 2)
        for ax, col in zip(axes[0], ["pred", "true"]):
            with np.load(episode / (col + "-8.npz")) as z:
                ax.imshow(z["agentview_image"][::-1, ::-1])
            ax.set_title(col + " at n=8")
        ev = [json.loads(s) for s in (episode / "events.jsonl").read_text().splitlines()]
        close = next(
            (e["n"] for e in ev if e["kind"] == "action_begin" and e["action"][-1] > 0), None
        )
        for ax, offset in zip(axes[1], [-1, 0]):
            if close is not None:
                j = max(0, close + offset)
                img = subprocess.check_output(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        str(episode / "physics.mp4"),
                        "-vf",
                        f"select=eq(n\\,{j})",
                        "-frames:v",
                        "1",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-",
                    ]
                )
                ax.imshow(np.frombuffer(img, np.uint8).reshape(256, 256, 3))
                ax.set_title(f"Close command vicinity, frame {j + 1}")
        for ax in axes.flat:
            ax.axis("off")
        save(fig, "06-matched-images")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--offline", type=Path, nargs="+")
    p.add_argument("--episode", type=Path, help="D trial with reached A8 and main video")
    a = p.parse_args()
    render(json.loads(a.report.read_text()), a.out, a.offline, a.episode)
