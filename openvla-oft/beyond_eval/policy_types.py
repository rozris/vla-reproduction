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

    @property
    def inference_ms(self) -> float:
        return 1000.0 * (self.finished_at - self.inference_started_at)

    @property
    def turnaround_ms(self) -> float:
        return 1000.0 * (self.finished_at - self.requested_at)
