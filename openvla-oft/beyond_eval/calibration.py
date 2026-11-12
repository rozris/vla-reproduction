"""Paper Eq. (5) scheduling calibration from a *synchronous* run.

This is a local-thread round-trip proxy: it does not include WebSocket transfer.
The paper defines RTT_max as the mean across episodes of the largest request
RTT in each episode (not the max of all requests and not their global mean).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path
from statistics import fmean


@dataclass(frozen=True)
class Calibration:
    baseline_dir: str
    episode_count: int
    request_count: int
    rtt_max_ms: float
    per_episode_max_ms: tuple[float, ...]
    rtt_measurement: str = "local_observation_capture_to_inference_finish_no_websocket"

    def period_ms(self, overlap: float, chunk_size: int = 8, factor: float = 1.5) -> float:
        if not (0 < overlap <= 1) or chunk_size < 1 or factor <= 0:
            raise ValueError("overlap must be in (0, 1], chunk_size >= 1, factor > 0")
        return factor * self.rtt_max_ms / ceil(chunk_size * overlap)

    def as_json(self) -> dict:
        return {
            "baseline_dir": self.baseline_dir,
            "episode_count": self.episode_count,
            "request_count": self.request_count,
            "rtt_max_ms": self.rtt_max_ms,
            "rtt_measurement": self.rtt_measurement,
            "per_episode_max_ms": list(self.per_episode_max_ms),
        }


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def load_sync_calibration(directory: str | Path) -> Calibration:
    folder = Path(directory)
    config = json.loads((folder / "configuration.json").read_text(encoding="utf-8"))
    if config.get("mode") != "sync":
        raise ValueError(f"Calibration requires a sync baseline, got {config.get('mode')!r}")
    episodes = _read_csv(folder / "episodes.csv")
    requests = _read_csv(folder / "inference_requests.csv")
    if not episodes or not requests:
        raise ValueError("Sync baseline must include nonempty episodes and inference_requests")

    expected = {(str(e["task_id"]), str(e["trial"])) for e in episodes}
    if len(expected) != len(episodes):
        raise ValueError("Duplicate episodes in baseline")
    is_virtual = config.get('timeline') == 'virtual_event'
    metric = 'virtual_observation_to_ready_ms' if is_virtual else 'capture_to_finish_ms'
    maxima: dict[tuple[str, str], float] = defaultdict(float)
    for request in requests:
        key = (str(request["task_id"]), str(request["trial"]))
        if key not in expected:
            raise ValueError(f"Inference record without an episode: {key}")
        if metric not in request or request[metric] == "":
            raise ValueError(f"Calibration missing {metric}; do not mix timelines")
        rtt = float(request[metric])
        if not isfinite(rtt) or rtt <= 0:
            raise ValueError(f"Invalid {metric}={rtt!r} for {key}")
        maxima[key] = max(maxima[key], rtt)
    if set(maxima) != expected:
        raise ValueError(f"Missing inference data for {len(expected - set(maxima))} episodes")

    values = tuple(maxima[key] for key in sorted(expected))
    return Calibration(
        baseline_dir=str(folder), episode_count=len(episodes),
        request_count=len(requests), rtt_max_ms=fmean(values),
        per_episode_max_ms=values,
        rtt_measurement=('virtual_sensor_sample_to_prediction_ready_includes_websocket_and_server_pipeline' if config.get('policy_url') else
                         'virtual_sensor_sample_to_prediction_ready_includes_sensor_and_local_pipeline_no_websocket'
                         if is_virtual else 'local_observation_capture_to_inference_finish_no_websocket'),
    )
