"""Read-only discovery. A marker is a candidate until its versioned audit and bridge pass."""
import hashlib
import json
import re
from pathlib import Path

from design import coordinates, expected_source, digest

ROOTS=dict(ref="simple-study-20261204-021214",remaining="simple-spatial-p50-20261204-193625",
           h12="h12-433270b7cd6d-zdY42vdI/study",future="oracle-rng-08292f86bac5/new-runs",
           tail="short-20261205-libero_spatial-study")
PIN="2ca38e6a23c4e883334e8dcc1642e54c603b9668831b110b83f3114817b0becd"

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()

def marker_name(c,kind):
    base=f"task{c['task']}-trial{c['trial']}"
    if kind=="future": return base
    base+=f"-p{c['p']}"
    if kind=="h12": base+="-align12" if c["policy"]=="align12" else "-fifo_full"
    if kind=="tail": base+="-aligned_tail"
    return base

def scan(root,tail=False):
    root=root.resolve(strict=True)
    if not root.is_dir(): raise ValueError("historical root must be a directory")
    futures={}
    errors=[]
    for plan_path in sorted((root/ROOTS["future"]).glob("*/plan.json")):
        try:
            plan=read(plan_path)
            if plan["phase"]=="study":
                key=(plan["predictor"],plan["p"],plan["delta"])
                futures.setdefault(key,[]).append(plan_path.parent)
        except (ValueError,OSError,KeyError) as exc:
            errors.append(dict(path=str(plan_path),reason=str(exc)))
    rows=[]
    for c in coordinates(tail):
        kind=expected_source(c)
        if not kind: continue
        key=(c["policy"],c["p"],c["delta_pct"]/100)
        roots=futures.get(key,[]) if kind=="future" else [root/ROOTS[kind]]
        row=dict(coordinate=c,provisional_id=digest(c),source=kind)
        rows.append(row)
        if len(roots)!=1:
            row["status"]="duplicate" if roots else "missing"
            continue
        run=roots[0]
        name=marker_name(c,kind)
        marker=run/(name+".json")
        if not marker.exists():
            row["status"]="incomplete" if list(run.glob("attempt-*/"+name)) else "missing"
            continue
        try:
            path=Path(read(marker)["episode"])
            if not re.fullmatch("attempt-[a-f0-9]{32}/"+name,path.as_posix()):
                raise ValueError("invalid marker target")
            ep=run/path
            if ep.resolve()!=ep or not ep.is_relative_to(root): raise ValueError("escaped episode")
            cfg=read(ep/"configuration.json")
            plan=read(run/"plan.json")
            md=cfg["policy_metadata"]
            if (plan["phase"]!=("spatial-p50-extension" if kind=="remaining" else "study")
                or cfg.get("task_id",cfg.get("task"))!=c["task"] or cfg["trial"]!=c["trial"]
                or cfg.get("overlap_pct",cfg.get("p"))!=c["p"]
                or md["checkpoint_manifest_sha256"]!=PIN or md["precision"]!="bf16"
                or md.get("model_id")!="moojink/openvla-7b-oft-finetuned-libero-spatial"
                or md.get("checkpoint_revision")!="6d0231af0e48c5985f1ff86908f4674b84bc049b"
                or (kind=="h12" and cfg["policy"]!=("align12" if c["policy"]=="align12" else "fifo_full"))
                or md["load_in_4bit"] or md.get("synthetic_fixture") or (ep/"invalid.json").exists()):
                raise ValueError("source identity or episode status")
            initial=cfg.get("initial_state_sha",cfg.get("initial_hash"))
            if not re.fullmatch("[a-f0-9]{64}",initial or ""): raise ValueError("initial hash")
            row.update(status="candidate",marker=str(marker),marker_sha256=sha(marker),
                       plan_sha256=sha(run/"plan.json"),config_sha256=sha(ep/"configuration.json"),
                       initial=initial,video_encoding=plan["video"],episode=str(ep))
        except (OSError,KeyError,ValueError,TypeError) as exc:
            row.update(status="invalid",reason=str(exc))
    return dict(schema="spatial10-inventory-v3",root=str(root),rows=rows,discovery_errors=errors)
