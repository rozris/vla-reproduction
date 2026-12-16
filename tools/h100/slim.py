"""H100 slim checkout: verify/bind fixed assets and delegate p50 to its existing runners."""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import uuid

from slim_assets import (ROOT, ContractError, bind, binding, canonical, code_sha, contract,
                         data, git, home_base, private_dir, read, regular, require, sha, write_new)

HERE = ROOT / "experiments/aligned-tail-rtt"
SUITES = ("libero_goal", "libero_10", "libero_spatial")
MODELS = ("openvla_oft", "pi05")
PHASES = ("serial", "dual", "sync", "compare")
SCHEMA = "vla_slim_campaign_v1"
GIB = 1 << 30


def environment():
    return dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
                HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", GIT_OPTIONAL_LOCKS="0")


def invoke(cmd, *, capture=False, stdin=None):
    return subprocess.run(cmd, cwd=HERE, check=True, text=True, env=environment(),
                          stdout=subprocess.PIPE if capture else None, input=stdin).stdout


def sim(*args, **kwargs):
    return invoke(["bash", "h100.sh", *map(str, args)], **kwargs)


def plan(suite, scope):
    preview = Path("/dev/null") / "slim-no-write" / suite / scope
    args = ["p50_diag.py", "--suite", suite, "--scope", scope, "--out", preview,
            "--gpu-map", "openvla_oft=0,pi05=1", "--dry-run"]
    raw = sim(*args, capture=True)
    rows = [json.loads(line) for line in raw.splitlines()]
    require(len(rows) == 6 and sum(r["trials"] for r in rows) == (12 if scope == "smoke" else 300),
            "unexpected plan count")
    print(raw, end="")


def path_ledger(explicit=None):
    base = home_base() / "h100-runs"
    if explicit is not None:
        candidates = [Path(explicit).expanduser().resolve(strict=True)]
    else:
        candidates = sorted(p for p in base.glob("*/assets.json") if not p.is_symlink()
                            and p.parent.is_dir() and not p.parent.is_symlink())
    expected = {s+"__"+m for s in (*SUITES, "libero_object") for m in MODELS}
    by_hash = {}
    for p in candidates:
        try:
            doc = read(regular(p))
            if (doc.get("schema") == "libero4_b_v1.assets" and
                isinstance(doc.get("approved_by"), str) and doc["approved_by"].strip() and
                isinstance(doc.get("groups"), dict) and doc["groups"].keys() == expected):
                by_hash.setdefault(sha(p), p)
        except (OSError, KeyError, TypeError, ValueError, ContractError):
            continue
    require(len(by_hash) == 1, "missing or ambiguous approved eight-group ledger; specify --assets PATH")
    pin, p = next(iter(by_hash.items()))
    return p, pin


def doctor():
    spec, _ = contract()
    try:
        pin, error = binding(), None
    except (ContractError, OSError, ValueError, KeyError) as exc:
        pin, error = None, str(exc)
    try:
        ledger, ledger_sha = path_ledger()
        led = dict(path=str(ledger), sha256=ledger_sha)
    except (ContractError, OSError, ValueError) as exc:
        led = dict(error=str(exc))
    base = home_base()
    space = shutil.disk_usage(base) if base.is_dir() else None
    python = base / ".venv-libero-h100/bin/python"
    print(json.dumps(dict(revision=code_sha(), dirty=bool(git(ROOT, "status", "--porcelain")),
                          source=spec["source_revision"], locked_libero=spec["libero"]["git_tree"],
                          binding=pin, binding_error=error, ledger=led, capacity_bytes=space.free if space else None,
                          sim_python=str(python), simulator_available=python.is_file()), indent=2))


def run_path(p):
    p = canonical(Path(p).expanduser().absolute())
    parent = canonical(home_base() / "h100-runs")
    require(p.parent == parent and not p.is_relative_to(ROOT) and p.is_dir()
            and re.fullmatch(r"slim-[0-9a-f]{12}-[0-9a-f]{12}", p.name), "invalid slim campaign directory")
    return p


def check_campaign(p, suite, *, check_runtime=False):
    p = run_path(p)
    doc = read(regular(p / "runtime.receipt.json"))
    require(doc["schema"] == SCHEMA and doc["revision"] == code_sha() and doc["suite"] == suite
            and p.name.startswith("slim-"+doc["revision"][:12]+"-"), "wrong slim campaign/suite/revision")
    a = Path(doc["model_ledger"])
    require(a.is_absolute(), "campaign ledger path must be absolute")
    if check_runtime:
        require(sha(regular(canonical(a))) == doc["model_ledger_sha256"], "campaign model ledger changed")
    require(regular(p / "code.sha").read_text() == doc["revision"] + "\n"
            and regular(p / "assets.path").read_text() == str(a) + "\n"
            and regular(p / "assets.sha256").read_text() == f'{doc["model_ledger_sha256"]}  {a}\n',
            "campaign files changed")
    # Reports need no local models or simulator binding, but use the supported
    # campaign code SHA; no writing or resuming directories from another revision.
    if check_runtime:
        require(doc["binding"] == binding(full=False), "campaign runtime binding changed")
    return p, doc


def prepare(suite, explicit):
    info = binding()
    require(not git(ROOT, "status", "--porcelain"), "dirty checkout")
    ledger, pin = path_ledger(explicit)
    runs = private_dir(home_base() / "h100-runs")
    p = runs / ("slim-" + info["revision"][:12] + "-" + uuid.uuid4().hex[:12])
    preview = sim("p50_diag.py", "--check-assets", "--scope", "pilot", "--suite", suite,
                  "--gpu-map", "openvla_oft=0,pi05=1", "--assets", ledger, "--out", p/"preview",
                  capture=True)
    verify = json.loads(preview.splitlines()[-1])
    spec, _ = contract()
    require(verify["models"] == list(MODELS) and verify["states"] == 50
            and verify["assets_sha"] == pin == sha(ledger)
            and verify["task_digest"] == spec["task_digests"][suite]
            and verify["simulator_freeze"], "unexpected runtime or asset check evidence")
    require(info == binding(full=False) and not git(ROOT, "status", "--porcelain"), "checkout/binding changed")
    require("\n" not in str(ledger) and "\\" not in str(ledger), "unsupported ledger path")
    p.mkdir(mode=0o700)
    write_new(p / "code.sha", (info["revision"] + "\n").encode())
    write_new(p / "assets.path", (str(ledger) + "\n").encode())
    write_new(p / "assets.sha256", f"{pin}  {ledger}\n".encode())
    write_new(p / "runtime.receipt.json", data(dict(schema=SCHEMA, suite=suite, revision=info["revision"],
              binding=info, model_ledger=str(ledger), model_ledger_sha256=pin,
              tasks_sha256=verify["task_digest"], simulator_freeze_sha256=verify["simulator_freeze"])))
    check_campaign(p, suite, check_runtime=True)
    print(p)


def phase_root(campaign, suite, phase):
    return campaign / suite / ("pilot" if phase in ("sync","compare") else "smoke-"+phase)


def review(p, suite, phase):
    return json.loads(sim("slim_review.py", "--root", phase_root(p, suite, phase), "--phase", phase, capture=True))


def valid_policy(args, now=None):
    now = now or datetime.now(timezone.utc)
    end = datetime.fromisoformat(args.deadline) if args.deadline else now + timedelta(hours=24)
    require(end.utcoffset() is not None and end.timestamp() > now.timestamp() + 240, "deadline requires timezone and >4 min left")
    require(0 < args.bytes <= args.total_bytes and args.reserve >= 0, "invalid 3 storage values")
    return end.astimezone(timezone(timedelta(hours=9))).isoformat(timespec="seconds")


def run(args):
    suite, phase = args.suite,args.phase
    require(args.authorize == f"{suite}/{phase}", f"after lab/GPU authorization pass --authorize {suite}/{phase}")
    if args.resume:
        require(phase != "compare", "compare already resumes the identical pilot")
    deadline = valid_policy(args)
    p,_ = check_campaign(args.run, suite, check_runtime=True)
    require(not git(ROOT, "status", "--porcelain"), "dirty checkout")
    free = shutil.disk_usage(p).free
    require(free >= args.reserve + args.bytes, "insufficient free bytes before launch")
    if phase == "compare":
        # Resuming a partially completed comparison is done via --phase compare
        # after reviewing the unmodified evidence; v1 only accepts clean sync here.
        review(p, suite, "sync")
    if phase in ("sync","compare"):
        review(p, suite, "serial")
        review(p, suite, "dual")
        if not (p / suite / "load-comparison/loads.json").is_file():
            with_run_path(p, "loads", suite)
    line = f"{deadline}\n{args.bytes} {args.total_bytes} {args.reserve}\n{args.authorize}\n"
    with_run_path(p, phase, suite, *(["resume"] if args.resume else []), stdin=line)
    print(json.dumps(review(p, suite, phase), indent=2))


def with_run_path(p, *args, stdin=None):
    # Do not mutate the caller's environment or inherit the value of D.
    return subprocess.run(["bash","p50_h100.sh", *args], cwd=HERE, check=True, text=True,
                          input=stdin, env=dict(environment(), D=str(p)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    b = sub.add_parser("bind")
    b.add_argument("--materialize-from", type=Path)
    for name in ("plan","prepare","run","review","export"):
        q = sub.add_parser(name)
        q.add_argument("--suite", required=True, choices=SUITES)
        if name == "plan":
            q.add_argument("--scope", choices=("smoke","pilot"))
        elif name == "prepare":
            q.add_argument("--assets", type=Path)
        else:
            q.add_argument("--run", type=Path, required=True)
        if name in ("run","review"):
            q.add_argument("phase", choices=PHASES)
        if name == "run":
            q.add_argument("--authorize", required=True)
            q.add_argument("--deadline", help="ISO-8601 with time zone (defaults to 24 hours)")
            q.add_argument("--bytes", type=int, default=10*GIB)
            q.add_argument("--total-bytes", type=int, default=100*GIB)
            q.add_argument("--reserve", type=int, default=100*GIB)
            q.add_argument("--resume", action="store_true")
    a = p.parse_args()
    try:
        if a.command == "doctor":
            doctor()
        elif a.command == "bind":
            print(json.dumps(bind(materialize=a.materialize_from), indent=2))
        elif a.command == "plan":
            for scope in (a.scope,) if a.scope else ("smoke","pilot"):
                plan(a.suite, scope)
        elif a.command == "prepare":
            prepare(a.suite, a.assets)
        elif a.command == "run":
            run(a)
        elif a.command == "review":
            campaign, _ = check_campaign(a.run, a.suite)
            print(json.dumps(review(campaign, a.suite, a.phase), indent=2))
        else:
            campaign, _ = check_campaign(a.run, a.suite)
            out = campaign.with_name(campaign.name+"-report.tar.gz")
            checksum = out.with_suffix(out.suffix+".sha256")
            require(not out.exists() and not out.is_symlink() and not checksum.exists()
                    and not checksum.is_symlink(), "export already exists")
            with_run_path(campaign, "export")
            print(out)
    except (OSError, ContractError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"slim {a.command}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
