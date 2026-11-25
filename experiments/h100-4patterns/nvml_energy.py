#!/usr/bin/env python3
"""Standalone ON/OFF NVML GPU power & energy monitor for Beyond LLM Serving.

Measures GPU power draw over a job or episode window and integrates energy (J)
using trapezoidal integration. Prefers ``pynvml`` (NVML) and falls back to
``nvidia-smi`` polling if ``pynvml`` is not installed in the active venv.

Paper Section 3.3 / 5.2-5.4 (ASPLOS '27):
  - Discrete GPU energy is measured via NVML and reported in Joules (J) and
    average Power (W) per episode/condition.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Optional


@dataclass(frozen=True)
class EnergySample:
    timestamp_s: float
    power_w: float


@dataclass(frozen=True)
class EnergySummary:
    enabled: bool
    backend: str
    gpu_index: int
    duration_s: float
    samples: int
    energy_j: Optional[float]
    mean_power_w: Optional[float]
    peak_power_w: Optional[float]
    min_power_w: Optional[float]


def integrate_energy(samples: list[EnergySample]) -> tuple[float, float, float, float, float]:
    """Compute (duration_s, energy_j, mean_power_w, peak_power_w, min_power_w)."""
    if not samples:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    powers = [s.power_w for s in samples]
    if len(samples) == 1:
        return 0.0, 0.0, powers[0], powers[0], powers[0]

    energy_j = 0.0
    for prev, curr in zip(samples, samples[1:]):
        dt = max(0.0, curr.timestamp_s - prev.timestamp_s)
        energy_j += 0.5 * (prev.power_w + curr.power_w) * dt

    duration_s = max(0.0, samples[-1].timestamp_s - samples[0].timestamp_s)
    mean_w = (energy_j / duration_s) if duration_s > 0 else (sum(powers) / len(powers))
    return duration_s, energy_j, mean_w, max(powers), min(powers)


def _make_pynvml_reader(gpu_index: int) -> tuple[Callable[[], float], Callable[[], None]]:
    import pynvml  # type: ignore

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)

    def read_w() -> float:
        return float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0

    def close() -> None:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

    return read_w, close


def _make_nvidiasmi_reader(gpu_index: int) -> tuple[Callable[[], float], Callable[[], None]]:
    cmd = [
        "nvidia-smi",
        "-i",
        str(gpu_index),
        "--query-gpu=power.draw",
        "--format=csv,noheader,nounits",
    ]

    def read_w() -> float:
        out = subprocess.check_output(cmd, text=True).strip()
        return float(out.splitlines()[0].strip())

    return read_w, (lambda: None)


class GpuEnergyMonitor:
    """Context manager for background GPU power sampling with ON/OFF toggle."""

    def __init__(
        self,
        gpu_index: int = 0,
        *,
        enabled: bool = True,
        interval_ms: float = 50.0,
        reader: Optional[Callable[[], float]] = None,
        backend_name: Optional[str] = None,
    ) -> None:
        self.gpu_index = int(gpu_index)
        self.enabled = bool(enabled)
        self.interval_s = max(0.005, float(interval_ms) / 1000.0)
        self._custom_reader = reader
        self._backend = backend_name or "disabled"
        self._closer: Callable[[], None] = lambda: None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: list[EnergySample] = []
        self.summary: Optional[EnergySummary] = None

    def _resolve_reader(self) -> Callable[[], float]:
        if self._custom_reader is not None:
            self._backend = self._backend if self._backend != "disabled" else "custom"
            return self._custom_reader
        try:
            read_w, close = _make_pynvml_reader(self.gpu_index)
            self._backend = "pynvml"
            self._closer = close
            return read_w
        except Exception:
            read_w, close = _make_nvidiasmi_reader(self.gpu_index)
            self._backend = "nvidia-smi"
            self._closer = close
            return read_w

    def start(self) -> "GpuEnergyMonitor":
        self.samples = []
        self.summary = None
        if not self.enabled:
            self._backend = "disabled"
            return self

        read_w = self._resolve_reader()
        self._stop.clear()

        def loop() -> None:
            while not self._stop.is_set():
                ts = time.perf_counter()
                try:
                    pw = read_w()
                    self.samples.append(EnergySample(timestamp_s=ts, power_w=pw))
                except Exception:
                    pass
                self._stop.wait(self.interval_s)
            try:
                self.samples.append(EnergySample(timestamp_s=time.perf_counter(), power_w=read_w()))
            except Exception:
                pass

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> EnergySummary:
        if not self.enabled:
            self.summary = EnergySummary(
                enabled=False,
                backend="disabled",
                gpu_index=self.gpu_index,
                duration_s=0.0,
                samples=0,
                energy_j=None,
                mean_power_w=None,
                peak_power_w=None,
                min_power_w=None,
            )
            return self.summary

        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._closer()

        duration_s, energy_j, mean_w, peak_w, min_w = integrate_energy(self.samples)
        self.summary = EnergySummary(
            enabled=True,
            backend=self._backend,
            gpu_index=self.gpu_index,
            duration_s=round(duration_s, 6),
            samples=len(self.samples),
            energy_j=round(energy_j, 6),
            mean_power_w=round(mean_w, 4),
            peak_power_w=round(peak_w, 4),
            min_power_w=round(min_w, 4),
        )
        return self.summary

    def save(self, out_dir: Path, prefix: str = "gpu_energy") -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.summary is None:
            self.stop()
        assert self.summary is not None
        (out_dir / f"{prefix}_summary.json").write_text(json.dumps(asdict(self.summary), indent=2))
        if self.samples:
            t0 = self.samples[0].timestamp_s
            lines = [
                json.dumps({"elapsed_s": round(s.timestamp_s - t0, 6), "power_w": s.power_w})
                for s in self.samples
            ]
            (out_dir / f"{prefix}_trace.jsonl").write_text("\n".join(lines) + "\n")

    def __enter__(self) -> "GpuEnergyMonitor":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Smoke-test NVML/nvidia-smi GPU energy measurement.")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--duration", type=float, default=2.0)
    p.add_argument("--interval-ms", type=float, default=50.0)
    p.add_argument("--off", action="store_true", help="Test disabled (OFF) mode")
    p.add_argument("--output-dir", type=Path, default=None)
    args = p.parse_args(argv)

    with GpuEnergyMonitor(args.gpu, enabled=(not args.off), interval_ms=args.interval_ms) as mon:
        time.sleep(max(0.0, args.duration))
    summary = mon.summary
    assert summary is not None
    if args.output_dir is not None:
        mon.save(args.output_dir)
    print(json.dumps(asdict(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
