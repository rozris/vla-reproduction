"""Types shared by inference and queue; no runtime ML imports."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Prediction:
    actions: np.ndarray
    captured_at: float
    requested_at: float
    inference_started_at: float
    finished_at: float
    request_id: int
    server_inference_ms: float | None = None

    @property
    def inference_ms(self) -> float:
        return self.server_inference_ms if self.server_inference_ms is not None else 1000.0 * (self.finished_at - self.inference_started_at)

    @property
    def turnaround_ms(self) -> float:
        return 1000.0 * (self.finished_at - self.requested_at)
