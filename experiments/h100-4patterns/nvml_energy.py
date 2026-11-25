#!/usr/bin/env python3
"""Board-wide wall-clock power sampling; missing measurements are never zero J."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import subprocess
import threading
import time


@dataclass(frozen=True)
class EnergySample:
    timestamp_s: float
    power_w: float


@dataclass(frozen=True)
class EnergySummary:
    enabled: bool
    valid: bool
    backend: str
    gpu_index: int
    gpu_uuid: str | None
    duration_s: float
    monitor_wall_s: float
    samples: int
    energy_j: float | None
    mean_power_w: float | None
    peak_power_w: float | None
    min_power_w: float | None
    read_errors: int
    errors: list[str]
    max_sample_gap_s: float | None
    max_allowed_gap_s: float
    requested_interval_ms: float
    scope: str = "GPU board, all processes; sampled wall-clock span only"
    power_semantics: str = "Device/API dependent averaging; on H100 power.draw is ~1s averaged"
    peak_semantics: str = "Maximum observed averaged sample, not instantaneous peak"
    schema: int = 2


def gpu_identity(gpu_index):
    """Resolve the physical nvidia-smi index, never CUDA's remapped logical index."""
    result = subprocess.run(
        ["nvidia-smi", "-i", str(gpu_index), "--query-gpu=index,uuid,name,pci.bus_id",
         "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=5)
    rows = list(csv.reader(result.stdout.strip().splitlines()))
    if len(rows) != 1 or len(rows[0]) != 4:
        raise RuntimeError("Expected exactly one physical GPU identity")
    index, uuid, name, bus = [s.strip() for s in rows[0]]
    if int(index) != gpu_index or not uuid.startswith("GPU-"):
        raise RuntimeError("GPU identity mismatch")
    return dict(gpu_index=gpu_index, gpu_uuid=uuid, gpu_name=name, pci_bus_id=bus)


def integrate_energy(samples):
    """Return duration, joules, mean, observed maximum/minimum, or reject missing data."""
    if len(samples) < 2:
        raise ValueError("At least two valid power samples are required")
    if any(not math.isfinite(s.power_w) or s.power_w < 0 or not math.isfinite(s.timestamp_s)
           for s in samples):
        raise ValueError("Invalid power or timestamp")
    gaps = [b.timestamp_s-a.timestamp_s for a, b in zip(samples, samples[1:])]
    if any(dt <= 0 for dt in gaps):
        raise ValueError("Power timestamps must increase strictly")
    duration = samples[-1].timestamp_s-samples[0].timestamp_s
    joules = sum((a.power_w+b.power_w)*dt/2
                 for a, b, dt in zip(samples, samples[1:], gaps))
    powers = [s.power_w for s in samples]
    return duration, joules, joules/duration, max(powers), min(powers)


class GpuEnergyMonitor:
    def __init__(self, gpu_index=0, *, enabled=True, interval_ms=50., reader=None,
                 backend_name=None, identity=None):
        if not math.isfinite(interval_ms) or interval_ms < 5:
            raise ValueError("interval_ms must be finite and >=5")
        if not isinstance(gpu_index, int) or gpu_index < 0:
            raise ValueError("gpu_index must be a non-negative physical index")
        self.gpu_index, self.enabled = gpu_index, bool(enabled)
        self.interval_s = interval_ms/1000
        self.identity = identity
        self._reader, self._backend = reader, backend_name or "disabled"
        self._close = lambda: None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._started = False
        self._frozen = False
        self._errors = []
        self._read_errors = 0
        self.samples = []
        self.summary = None

    def _error(self, exc):
        with self._lock:
            if self._frozen:
                return
            self._read_errors += 1
            if len(self._errors) < 5:
                self._errors.append(f"{type(exc).__name__}: {exc}")

    def _resolve_reader(self):
        if self._reader is not None:
            self._backend = "custom" if self._backend == "disabled" else self._backend
            return
        self.identity = self.identity or gpu_identity(self.gpu_index)
        if self.identity["gpu_index"] != self.gpu_index:
            raise ValueError("Monitor identity/index mismatch")
        uuid = self.identity["gpu_uuid"]
        try:
            import pynvml
        except ImportError:
            pynvml = None
        if pynvml is not None:
            initialized = False
            try:
                pynvml.nvmlInit()
                initialized = True
                handle = pynvml.nvmlDeviceGetHandleByUUID(uuid.encode())
                actual = pynvml.nvmlDeviceGetUUID(handle)
                if isinstance(actual, bytes):
                    actual = actual.decode()
                if actual != uuid:
                    raise RuntimeError("NVML GPU UUID mismatch")
                self._reader = lambda: float(pynvml.nvmlDeviceGetPowerUsage(handle))/1000
                self._close = pynvml.nvmlShutdown
                self._backend = "pynvml"
                return
            except Exception:
                if initialized:
                    pynvml.nvmlShutdown()
                # The fallback still resolves and queries the SAME physical UUID.
        self._backend = "nvidia-smi"

        def read():
            result = subprocess.run(
                ["nvidia-smi", "-i", uuid, "--query-gpu=power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=True, timeout=2)
            return float(result.stdout.strip())
        self._reader = read

    def _sample(self):
        before = time.perf_counter()
        try:
            power = float(self._reader())
            if not math.isfinite(power) or power < 0:
                raise ValueError("Non-finite/negative power")
            sample = EnergySample((before+time.perf_counter())/2, power)
            with self._lock:
                if not self._frozen:
                    self.samples.append(sample)
        except Exception as exc:
            self._error(exc)

    def start(self):
        if self._started:
            raise RuntimeError("Monitor instances cannot be restarted")
        self._started = True
        if self.enabled:
            self._resolve_reader()  # Identity/init failure prevents launching the job.
        self._start_time = time.perf_counter()
        if not self.enabled:
            return self  # No imports, GPU queries or sampling thread in OFF mode.

        def loop():
            try:
                self._sample()
                while not self._stop.wait(self.interval_s):
                    self._sample()
                self._sample()
            finally:
                try:
                    self._close()
                except Exception as exc:
                    self._error(exc)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self.summary is not None:
            return self.summary
        if not self._started:
            raise RuntimeError("Monitor has not started")
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        wall = time.perf_counter()-self._start_time
        with self._lock:
            if self._thread and self._thread.is_alive():
                self._errors.append("Sampling thread did not stop within 5s")
            self._frozen = True  # No late samples/errors may mutate the saved result.
            samples, errors = list(self.samples), list(self._errors)
        duration = samples[-1].timestamp_s-samples[0].timestamp_s if len(samples) >= 2 else 0.
        gaps = [b.timestamp_s-a.timestamp_s for a, b in zip(samples, samples[1:])]
        limit = max(4*self.interval_s, .25)
        values = (None, None, None, None)
        valid = False
        if self.enabled:
            try:
                duration, energy, mean, peak, minimum = integrate_energy(samples)
                if errors or max(gaps) > limit or duration < .9*wall:
                    raise ValueError("Read failure or inadequate sampling coverage")
                values = energy, mean, peak, minimum
                valid = True
            except ValueError as exc:
                errors.append(str(exc))
        self.summary = EnergySummary(
            enabled=self.enabled, valid=valid, backend=self._backend,
            gpu_index=self.gpu_index,
            gpu_uuid=self.identity.get("gpu_uuid") if self.identity else None,
            duration_s=duration, monitor_wall_s=wall, samples=len(samples),
            energy_j=values[0], mean_power_w=values[1], peak_power_w=values[2], min_power_w=values[3],
            read_errors=self._read_errors, errors=errors, max_sample_gap_s=max(gaps) if gaps else None,
            max_allowed_gap_s=limit, requested_interval_ms=self.interval_s*1000)
        return self.summary

    def save(self, out_dir, prefix="gpu_energy"):
        """Exclusive file creation; refuse any existing output (including OFF traces)."""
        if not prefix or Path(prefix).name != prefix:
            raise ValueError("prefix must be a simple filename")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        names = [out_dir/f"{prefix}_{suffix}" for suffix in ("summary.json", "trace.jsonl", "summary.csv")]
        if any(p.exists() for p in names):
            raise FileExistsError("Energy output exists; choose a new directory/prefix")
        summary = asdict(self.stop())
        with names[0].open("x") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
        with names[1].open("x") as f:
            for sample in self.samples:
                f.write(json.dumps(dict(elapsed_s=sample.timestamp_s-self._start_time,
                                        power_w=sample.power_w), allow_nan=False)+"\n")
        with names[2].open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary))
            writer.writeheader()
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v
                             for k, v in summary.items()})

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True, help="Physical nvidia-smi index")
    p.add_argument("--duration", type=float, default=2.)
    p.add_argument("--interval-ms", type=float, default=50.)
    p.add_argument("--off", action="store_true")
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args(argv)
    if not math.isfinite(args.duration) or not 0 < args.duration <= 60:
        p.error("duration must be >0 and <=60 seconds")
    with GpuEnergyMonitor(args.gpu, enabled=not args.off, interval_ms=args.interval_ms) as mon:
        time.sleep(args.duration)
    if args.output_dir:
        mon.save(args.output_dir)
    print(json.dumps(asdict(mon.summary), indent=2, allow_nan=False))
    return 0 if args.off or mon.summary.valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
