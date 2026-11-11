"""Pure-Python chunk scheduling logic, independently unit-testable."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil
from typing import Optional

import numpy as np

from .policy_types import Prediction


@dataclass
class Command:
    values: np.ndarray
    source: str  # 'policy' or 'hold'
    request_id: Optional[int] = None
    captured_at: Optional[float] = None
    prediction_finished_at: Optional[float] = None


class ActionQueue:
    """At most one pending next chunk. A request is made only once per chunk.

    Async: submit with ceil(K*p) actions left. Sync: submit when queue empties.
    The caller is responsible for stepping physics continuously in both modes.
    """

    def __init__(self, mode: str, overlap: float, chunk_size: int):
        if mode not in ("sync", "async"):
            raise ValueError("mode must be sync or async")
        if not (0 < overlap <= 1):
            raise ValueError("overlap must be in (0, 1]")
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        self.mode = mode
        self.chunk_size = chunk_size
        self.threshold = max(1, ceil(chunk_size * overlap))
        self.queue: deque[Command] = deque()
        self.pending: Optional[Prediction] = None
        self.request_outstanding = False
        self.prefetch_requested_for_chunk = False
        # robosuite expects [-1, +1] gripper command; -1 is initially open.
        self.gripper = -1.0
        self.chunks_installed = 0
        self.last_processed_action: Optional[np.ndarray] = None

    def wants_request(self) -> bool:
        if self.request_outstanding or self.pending is not None:
            return False
        if not self.queue:
            return True
        return (self.mode == "async" and
                not self.prefetch_requested_for_chunk and
                len(self.queue) <= self.threshold)

    def mark_requested(self) -> None:
        if not self.wants_request():
            raise RuntimeError("An inference request is already pending or not due")
        self.request_outstanding = True
        if self.queue:
            self.prefetch_requested_for_chunk = True

    def complete(self, prediction: Prediction) -> None:
        if not self.request_outstanding:
            raise RuntimeError("Unexpected prediction")
        self.request_outstanding = False
        if self.queue:
            self.pending = prediction
        else:
            self._install(prediction)

    def _install(self, prediction: Prediction) -> None:
        if self.queue:
            raise RuntimeError("Cannot replace an unfinished action chunk")
        self.queue = deque(
            Command(np.array(a, copy=True), "policy", prediction.request_id,
                    prediction.captured_at, prediction.finished_at)
            for a in prediction.actions[:self.chunk_size]
        )
        self.chunks_installed += 1
        self.prefetch_requested_for_chunk = False

    def pop(self) -> Command:
        if not self.queue and self.pending is not None:
            pred, self.pending = self.pending, None
            self._install(pred)
        if not self.queue:
            return self.hold()
        cmd = self.queue.popleft()
        return cmd

    def hold(self, policy: str = "zero_delta") -> Command:
        # Delta position/rotation is *not* a target pose: repeating the last
        # delta generates additional movement. Keep it only as an ablation.
        if policy == "zero_delta":
            return Command(np.array([0., 0., 0., 0., 0., 0., self.gripper]), "hold")
        if policy == "repeat_last":
            if self.last_processed_action is not None:
                return Command(np.array(self.last_processed_action, copy=True), "hold")
            return self.hold("zero_delta")
        raise ValueError("policy must be zero_delta or repeat_last")

    def record_applied(self, processed_action: np.ndarray) -> None:
        self.last_processed_action = np.array(processed_action, copy=True)
        self.gripper = float(processed_action[-1])
