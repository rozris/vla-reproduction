"""Short experiment contract, derived from the fixed native50 evaluator."""

import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = HERE.parent / "simplified-time-control"
sys.path.append(str(BASELINE))  # native Physics, model boundary recorder and test fixtures
BASE_SHA = "ded5a498b6af7ed53a8fa80c3b50b0389564db74"
SPATIAL_SHA = "2ca38e6a23c4e883334e8dcc1642e54c603b9668831b110b83f3114817b0becd"
BUDGET = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300}
REV = {
    "libero_spatial": "6d0231af0e48c5985f1ff86908f4674b84bc049b",
    "libero_object": "4c89574e1c538b6c102f43f0526d60a9d3650148",
    "libero_goal": "c2d0f9fbbd82674683b397ff923168a12f6a307b",
}
SCHEMA = "short-native50-v2"


def model_id(suite):
    return "moojink/openvla-7b-oft-finetuned-" + suite.replace("_", "-")


def read(path):
    return json.loads(Path(path).read_text())


def check_metadata(md, plan):
    suite = plan["suite"]
    pin = plan["manifest_sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", pin or "") or (
        suite == "libero_spatial" and pin != SPATIAL_SHA
    ):
        raise ValueError("invalid pinned manifest identity")
    expected = dict(
        model="openvla_oft",
        suite=suite,
        model_id=model_id(suite),
        checkpoint_revision=REV[suite],
        checkpoint_manifest_sha256=plan["manifest_sha256"],
        precision="bf16",
        load_in_4bit=False,
        seed=7,
        compilation="disabled",
        chunk_size=8,
    )
    if any(md.get(k) != v for k, v in expected.items()):
        raise ValueError("model/suite/manifest contract mismatch")
    if md.get("unnorm_key") not in (suite, suite + "_no_noops"):
        raise ValueError("invalid action normalization key")
    if md.get("component_dtypes", {}).get("vla") != "torch.bfloat16":
        raise ValueError("unexpected backbone dtype")


def verify_manifest(plan, contents=False):
    path = Path(plan["manifest"])
    if not re.fullmatch(r"[0-9a-f]{64}", plan["manifest_sha256"] or ""):
        raise ValueError("a pinned manifest SHA256 is required for execution")
    if hashlib.sha256(path.read_bytes()).hexdigest() != plan["manifest_sha256"]:
        raise ValueError("manifest SHA256 mismatch")
    m = read(path)
    suite = plan["suite"]
    if (
        m["model_id"] != model_id(suite)
        or m["resolved_revision"] != REV[suite]
        or not m["snapshot"]
    ):
        raise ValueError("checkpoint identity mismatch")
    if contents:
        names = set()
        for item in m["files"]:
            name = item["path"]
            if not name or Path(name).name != name or name in names:
                raise ValueError("invalid manifest file name")
            names.add(name)
            file = Path(m["snapshot"]) / name
            size = file.stat().st_size
            if size != item["size"]:
                raise ValueError(f"checkpoint size changed: {name}")
            lfs = item.get("lfs")
            expected = lfs["sha256"] if lfs else item["blob_id"]
            h = hashlib.sha256() if lfs else hashlib.sha1(f"blob {size}\0".encode())
            with file.open("rb") as f:
                for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
                    h.update(block)
            if h.hexdigest() != expected:
                raise ValueError(f"checkpoint digest mismatch: {name}")
        if not {"config.json", "dataset_statistics.json"} <= names or not any(
            n.endswith(".safetensors") for n in names
        ):
            raise ValueError("incomplete checkpoint")
    return m


def marker(task, trial, p, policy):
    return f"task{task}-trial{trial}-p{p}-{policy}"


def design(suite, phase):
    if suite == "libero_spatial" and phase in ("smoke", "study"):
        return (
            [0, 6],
            (1 if phase == "smoke" else 10),
            [50],
            (["fifo_full", "aligned_tail"] if phase == "smoke" else ["aligned_tail"]),
            True,
        )
    if suite not in ("libero_object", "libero_goal") or phase not in ("smoke", "study"):
        raise ValueError("suite experiment requires Object or Goal smoke/study")
    if phase == "smoke":
        return [0, 6], 1, [0, 50], ["fifo_full"], True
    return list(range(10)), 10, [50], ["fifo_full"], False


def completed_folder(root, name):
    """Markers refer to precisely one owned attempt and one experiment cell."""
    root = Path(root).resolve()
    relative = Path(read(root / (name + ".json"))["episode"])
    if (
        len(relative.parts) != 2
        or not re.fullmatch(r"attempt-[a-f0-9]{32}", relative.parts[0])
        or relative.name != name
    ):
        raise ValueError("unexpected marker path")
    folder = root / relative
    if folder.resolve() != folder or not read(folder / "trace/timing_audit.json").get("passed"):
        raise ValueError("marker refers to an unaudited or displaced folder")
    return folder
