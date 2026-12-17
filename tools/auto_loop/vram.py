"""GPU VRAM inspection and Ollama unload helpers for single-GPU time-division."""

from __future__ import annotations

from dataclasses import dataclass
import json
import subprocess
import time
import urllib.error
import urllib.request


@dataclass(frozen=True)
class GpuSnapshot:
    available: bool
    name: str = "unavailable"
    memory_used_mb: int | None = None
    memory_total_mb: int | None = None
    error: str | None = None


def query_gpu_vram() -> GpuSnapshot:
    """Query GPU 0 VRAM via nvidia-smi. Never raises if nvidia-smi is missing."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except FileNotFoundError:
        return GpuSnapshot(available=False, error="nvidia-smi not found")
    except Exception as exc:
        return GpuSnapshot(available=False, error=str(exc))

    if res.returncode != 0 or not res.stdout.strip():
        return GpuSnapshot(available=False, error=(res.stderr or "empty nvidia-smi output").strip())

    first = res.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 3:
        return GpuSnapshot(available=False, error=f"Unexpected nvidia-smi line: {first}")
    try:
        return GpuSnapshot(
            available=True,
            name=parts[0],
            memory_used_mb=int(float(parts[1])),
            memory_total_mb=int(float(parts[2])),
        )
    except ValueError as exc:
        return GpuSnapshot(available=False, error=str(exc))


def _http_json(url: str, payload: dict | None = None, timeout: int = 15) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace").strip()
        return json.loads(body) if body else {}


def list_ollama_loaded_models(ollama_base: str, timeout: int = 10) -> list[str]:
    """Return currently loaded Ollama model names, or [] if server is unreachable."""
    url = f"{ollama_base.rstrip('/')}/api/ps"
    try:
        data = _http_json(url, payload=None, timeout=timeout)
    except Exception:
        return []
    models = data.get("models", [])
    names: list[str] = []
    for item in models:
        if isinstance(item, dict):
            name = item.get("name") or item.get("model")
            if name:
                names.append(str(name))
    return names


def unload_ollama_models(ollama_base: str, models: list[str] | None = None, timeout: int = 20) -> list[str]:
    """Ask Ollama to evict loaded models from VRAM immediately (keep_alive=0)."""
    base = ollama_base.rstrip("/")
    targets = list(models) if models else list_ollama_loaded_models(base)
    unloaded: list[str] = []
    for model in dict.fromkeys(targets):
        try:
            _http_json(
                f"{base}/api/generate",
                payload={"model": model, "prompt": "", "keep_alive": 0, "stream": False},
                timeout=timeout,
            )
            unloaded.append(model)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            continue
    return unloaded


def wait_for_vram_below(max_used_mb: int, timeout_sec: int = 60, poll_sec: float = 2.0) -> GpuSnapshot:
    """Wait until GPU VRAM usage drops below max_used_mb, or return latest snapshot."""
    deadline = time.monotonic() + max(0, timeout_sec)
    snap = query_gpu_vram()
    while snap.available and snap.memory_used_mb is not None and snap.memory_used_mb > max_used_mb:
        if time.monotonic() >= deadline:
            break
        time.sleep(poll_sec)
        snap = query_gpu_vram()
    return snap
