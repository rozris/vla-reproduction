#!/usr/bin/env python3
"""Modular runner adding ON/OFF toggles for torch.compile and NVML energy.

This file is intentionally separate from ``run_sweep.py`` and ``paired_study.py``
so existing H100 experiment scripts remain completely unchanged.

Supported toggles:
  - ``--compile-mode {off,default,reduce-overhead,max-autotune}``
      When ``off`` (default), launches the original ``tools/h100/serve_oft.py``.
      When enabled, launches ``compile_wrapper.py`` with Table-5 torch.compile
      and LIBERO prompt prewarming.
  - ``--nvml-energy {off,on}``
      When ``on``, wraps each benchmark job with ``GpuEnergyMonitor`` and saves
      ``gpu_energy_summary.json`` / ``gpu_energy_trace.jsonl`` alongside the job.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from compile_wrapper import COMPILE_MODES, apply_torch_compile
from nvml_energy import EnergySample, GpuEnergyMonitor, integrate_energy


def build_server_command(
    *,
    model_python: Path,
    repo: Path,
    manifest: Path,
    precision: str,
    seed: int,
    port: int,
    output_dir: Path,
    compile_mode: str,
    prewarm_suite: Optional[str] = None,
) -> list[str]:
    """Return the policy-server command according to the compile ON/OFF switch."""
    if compile_mode == "off":
        return [
            str(model_python),
            str(repo / "tools" / "h100" / "serve_oft.py"),
            "--manifest",
            str(manifest),
            "--precision",
            precision,
            "--gpu-authorized",
            "--seed",
            str(seed),
            "--port",
            str(port),
            "--output-dir",
            str(output_dir),
        ]

    cmd = [
        str(model_python),
        str(THIS_DIR / "compile_wrapper.py"),
        "--repo",
        str(repo),
        "--manifest",
        str(manifest),
        "--precision",
        precision,
        "--gpu-authorized",
        "--seed",
        str(seed),
        "--port",
        str(port),
        "--output-dir",
        str(output_dir),
        "--compile-mode",
        compile_mode,
    ]
    if prewarm_suite is not None:
        cmd.extend(["--prewarm-suite", prewarm_suite])
    return cmd


def run_preflight() -> int:
    """CPU-only self-test verifying compile toggle and NVML integrator."""
    class _DummyTorch:
        def __init__(self):
            self.calls = []

        def compile(self, model, mode="default"):
            self.calls.append((model, mode))
            return f"compiled:{model}:{mode}"

    class _DummyBackend:
        def __init__(self):
            self.vla = "backbone"
            self.predicted = []

        def predict(self, obs, prompt):
            self.predicted.append(prompt)
            return [[0.0] * 7] * 8

        def synchronize(self):
            return None

    b_off = _DummyBackend()
    info_off = apply_torch_compile(b_off, "off")
    assert info_off["compilation"] == "disabled" and b_off.vla == "backbone"

    b_on = _DummyBackend()
    dt = _DummyTorch()
    info_on = apply_torch_compile(
        b_on,
        "max-autotune",
        prewarm_prompts=["pick up bowl", "open drawer"],
        dummy_obs={"dummy": True},
        torch_module=dt,
    )
    assert info_on["compilation"] == "torch.compile(max-autotune)"
    assert b_on.vla == "compiled:backbone:max-autotune"
    assert b_on.predicted == ["pick up bowl", "open drawer"]

    dur, ej, mean_w, peak_w, min_w = integrate_energy(
        [EnergySample(0.0, 100.0), EnergySample(1.0, 200.0), EnergySample(2.0, 200.0)]
    )
    assert abs(dur - 2.0) < 1e-9
    assert abs(ej - 350.0) < 1e-9
    assert abs(mean_w - 175.0) < 1e-9
    assert peak_w == 200.0 and min_w == 100.0

    with GpuEnergyMonitor(0, enabled=False) as mon_off:
        pass
    assert mon_off.summary is not None and not mon_off.summary.enabled and mon_off.summary.energy_j is None

    with GpuEnergyMonitor(0, enabled=True, interval_ms=10.0, reader=lambda: 250.0, backend_name="mock") as mon_on:
        time.sleep(0.05)
    assert mon_on.summary is not None and mon_on.summary.enabled and mon_on.summary.samples >= 2
    assert mon_on.summary.mean_power_w is not None and abs(mon_on.summary.mean_power_w - 250.0) < 1e-3

    cmd_off = build_server_command(
        model_python=Path("/venv/python"),
        repo=Path("/repo"),
        manifest=Path("/state/m.json"),
        precision="bf16",
        seed=7,
        port=8000,
        output_dir=Path("/out"),
        compile_mode="off",
    )
    assert cmd_off[1].endswith("tools/h100/serve_oft.py")

    cmd_on = build_server_command(
        model_python=Path("/venv/python"),
        repo=Path("/repo"),
        manifest=Path("/state/m.json"),
        precision="bf16",
        seed=7,
        port=8000,
        output_dir=Path("/out"),
        compile_mode="max-autotune",
        prewarm_suite="libero_spatial",
    )
    assert cmd_on[1].endswith("compile_wrapper.py") and "--compile-mode" in cmd_on

    print("PREFLIGHT PASS: compile_wrapper + nvml_energy + server command dispatch verified")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run paired_study.py with modular ON/OFF torch.compile and NVML energy monitoring."
    )
    p.add_argument("--compile-mode", choices=COMPILE_MODES, default="off")
    p.add_argument(
        "--prewarm-suite",
        choices=("none", "libero_spatial", "libero_object", "libero_goal", "libero_10", "all"),
        default=None,
    )
    p.add_argument("--nvml-energy", choices=("off", "on"), default="off")
    p.add_argument("--energy-interval-ms", type=float, default=50.0)
    p.add_argument("--gpu", type=int, choices=(0, 1), default=0)
    p.add_argument("--preflight", action="store_true", help="Run CPU-only self-test and exit.")
    p.add_argument("--dry-run", action="store_true", help="Print resolved toggle configuration and exit.")
    p.add_argument(
        "paired_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments forwarded to paired_study.py (prefix with `--`).",
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.preflight:
        return run_preflight()

    forwarded = list(args.paired_args)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]

    config = {
        "compile_mode": args.compile_mode,
        "prewarm_suite": args.prewarm_suite or ("libero_spatial" if args.compile_mode != "off" else "none"),
        "nvml_energy": args.nvml_energy,
        "energy_interval_ms": args.energy_interval_ms,
        "gpu": args.gpu,
        "forwarded_paired_args": forwarded,
    }
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return 0

    env = os.environ.copy()
    env["H100_COMPILE_MODE"] = args.compile_mode
    env["H100_PREWARM_SUITE"] = config["prewarm_suite"]
    env["H100_NVML_ENERGY"] = "1" if args.nvml_energy == "on" else "0"

    cmd = [sys.executable, "-u", str(THIS_DIR / "paired_study.py"), "--gpu", str(args.gpu), *forwarded]
    with GpuEnergyMonitor(
        args.gpu,
        enabled=(args.nvml_energy == "on"),
        interval_ms=args.energy_interval_ms,
    ) as mon:
        proc = subprocess.run(cmd, env=env)

    summary = mon.summary
    if summary is not None and summary.enabled:
        runs_dir = Path(os.environ.get("RUNS", Path.home() / "vla-reproduction" / "h100-runs"))
        pointer = runs_dir / "latest-h100-paired.txt"
        out_dir = Path(pointer.read_text().strip()) if pointer.exists() else Path.cwd()
        mon.save(out_dir, prefix="batch_gpu_energy")
        csv_path = out_dir / "batch_gpu_energy.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(summary).keys()))
            writer.writeheader()
            writer.writerow(asdict(summary))
        print(f"Saved batch GPU energy summary to {out_dir / 'batch_gpu_energy_summary.json'}")

    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
