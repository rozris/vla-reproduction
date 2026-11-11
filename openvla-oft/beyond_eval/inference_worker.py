"""Single-worker inference. This module never touches a MuJoCo environment."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from time import perf_counter
from typing import Any

import numpy as np
import torch

from experiments.robot.robot_utils import get_action
from .policy_types import Prediction


class InferenceWorker:
    """Only this worker thread accesses the policy's forward pass.

    Do not access MuJoCo, OpenGL contexts, or the live observation dictionary here.
    """

    def __init__(self, cfg: Any, model: Any, processor: Any, action_head: Any,
                 proprio_projector: Any, noisy_action_projector: Any):
        self.cfg = cfg
        self.model = model
        self.processor = processor
        self.action_head = action_head
        self.proprio_projector = proprio_projector
        self.noisy_action_projector = noisy_action_projector
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vla-inference")
        self.next_id = 0

    def submit(self, observation: dict, task_description: str,
               captured_at: float) -> Future:
        self.next_id += 1
        request_id = self.next_id
        requested_at = perf_counter()
        # Explicit defensive copies. Environment may step while inference is running.
        obs_copy = {key: np.array(value, copy=True) if isinstance(value, np.ndarray)
                    else value for key, value in observation.items()}
        return self.executor.submit(self._predict, request_id, obs_copy, task_description,
                                    captured_at, requested_at)

    def _predict(self, request_id: int, observation: dict, task_description: str,
                 captured_at: float, requested_at: float) -> Prediction:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started_at = perf_counter()
        with torch.inference_mode():
            actions = get_action(
                self.cfg, self.model, observation, task_description,
                processor=self.processor, action_head=self.action_head,
                proprio_projector=self.proprio_projector,
                noisy_action_projector=self.noisy_action_projector,
                use_film=self.cfg.use_film,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        finished_at = perf_counter()
        arr = np.asarray(actions, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != 7 or len(arr) == 0:
            raise ValueError(f"Unexpected action shape: {arr.shape}; expected (K, 7)")
        return Prediction(arr, captured_at, requested_at, started_at, finished_at, request_id)

    def close(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=False)
