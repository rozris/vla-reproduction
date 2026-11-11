"""Explicit, opt-in camera acquisition policy for closed-loop ablation.

`all_ticks`: baseline. `on_request`: prior force-update ablation (known
2ms sensor-phase mismatch on target setup). `native_on_request`: keep all
robosuite Observable timers untouched and call the original camera sensor
only during the env.step() that will provide a policy observation; return
cheap blank image buffers on other ticks. Physics and non-camera sensors
continue on every env.step().

This is an engineering alternative, not a claim about unpublished paper code.
Do not use without checking image/proprio and state equivalence on the target
LIBERO / robosuite installation.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import wraps
import numpy as np
from time import perf_counter
from typing import Any

MODES = ("all_ticks", "on_request", "native_on_request")


@dataclass(frozen=True)
class Snapshot:
    observation: dict
    captured_at: float
    refresh_ms: float


class CameraSampler:
    def __init__(self, env: Any, initial_observation: dict, mode: str = "all_ticks") -> None:
        if mode not in MODES:
            raise ValueError(f"observation mode must be one of {MODES}")
        self.mode = mode
        self.core = getattr(env, "env", env)
        self.camera_names = tuple(sorted(k for k in initial_observation
                                         if k.endswith(("_image", "_depth")) or "_segmentation" in k))
        self._enabled_names: tuple[str, ...] = ()
        self._closed = False
        self._armed = False
        self._native_ready = False
        self._native_captured_names: set[str] = set()
        self._native_original_sensors: dict[str, Any] = {}
        if mode in ("on_request", "native_on_request"):
            if not self.camera_names:
                raise RuntimeError("camera-on-request modes require initial camera keys")
            observables = getattr(self.core, "_observables", None)
            modifier = getattr(self.core, "modify_observable", None)
            getter = getattr(self.core, "_get_observations", None)
            if not isinstance(observables, dict) or not callable(modifier) or not callable(getter):
                raise RuntimeError("robosuite camera observable interface is unavailable; use all_ticks")
            missing = set(self.camera_names) - set(observables)
            if missing:
                raise RuntimeError(f"Camera observables missing from robosuite: {sorted(missing)}")
            # Leave initially disabled sensors untouched on restoration.
            self._enabled_names = tuple(name for name in self.camera_names if observables[name].is_enabled())
            if set(self._enabled_names) != set(self.camera_names):
                raise RuntimeError("Some required camera observables were initially disabled")
            if mode == "on_request":
                try:
                    self._set_enabled(False)
                except BaseException:
                    self._set_enabled(True)
                    raise
            else:
                # Preserve Observable timers and sampling phase!  set_enabled()
                # calls reset() in robosuite 1.4.1, so we never toggle it here.
                # Instead, leave each observable enabled and exchange only the
                # expensive camera _sensor function with a lightweight proxy.
                try:
                    for name in self._enabled_names:
                        observable = observables[name]
                        original = observable._sensor
                        self._native_original_sensors[name] = original
                        blank = np.zeros_like(np.asarray(initial_observation[name]))
                        @wraps(original)
                        def proxy(obs_cache, *, _name=name, _original=original, _blank=blank):
                            if self._armed:
                                self._native_captured_names.add(_name)
                                return _original(obs_cache)
                            return _blank
                        observable._sensor = proxy
                except BaseException:
                    for name, original in self._native_original_sensors.items():
                        observables[name]._sensor = original
                    raise

    def _set_enabled(self, enabled: bool) -> None:
        for name in self._enabled_names:
            self.core.modify_observable(observable_name=name, attribute="enabled", modifier=enabled)

    def prepare_step(self, capture_needed: bool) -> None:
        """Allow the original camera sensor to run at its native update phase.

        In native_on_request mode the Observable stays enabled and its time
        counter is untouched. A proxy returns a cheap placeholder on other
        ticks, or calls the actual camera sensor on the requested step.
        """
        if self._closed:
            raise RuntimeError("CameraSampler is closed")
        if self.mode != "native_on_request":
            return
        if self._armed:
            raise RuntimeError("A camera step is already armed")
        self._native_ready = False
        self._native_captured_names.clear()
        self._armed = bool(capture_needed)

    def finish_step(self) -> None:
        """Record completed native camera sample(s) without forcing a read."""
        if self.mode == "native_on_request" and self._armed:
            self._armed = False
            self._native_ready = True

    def capture(self, current_step_observation: dict) -> Snapshot:
        if self._closed:
            raise RuntimeError("CameraSampler is closed")
        start = perf_counter()
        if self.mode == "all_ticks":
            return Snapshot(current_step_observation, start, 0.0)
        if self.mode == "native_on_request":
            if not self._native_ready:
                raise RuntimeError("Camera was not enabled during the preceding env.step()")
            self._native_ready = False
            missing = set(self.camera_names) - set(current_step_observation)
            unsampled = set(self.camera_names) - self._native_captured_names
            if missing or unsampled:
                raise RuntimeError(f"Native camera not sampled during the preceding env.step: "
                                   f"missing={sorted(missing)}, unsampled={sorted(unsampled)}")
            # Rendering took place inside env.step, not in this capture call;
            # refresh_ms=0 means no separate post-step refresh, not free rendering.
            return Snapshot(current_step_observation, start, 0.0)
        # Capture after env.step, before inference submission. Always restore
        # disabled state, even if the rendering backend raises an exception.
        self._set_enabled(True)
        try:
            observation = self.core._get_observations(force_update=True)
        finally:
            self._set_enabled(False)
        missing = set(self.camera_names) - set(observation)
        if missing:
            raise RuntimeError(f"Camera refresh did not return {sorted(missing)}")
        return Snapshot(observation, start, (perf_counter() - start) * 1000)

    def close(self) -> None:
        if not self._closed:
            if self.mode == "on_request":
                self._set_enabled(True)
            elif self.mode == "native_on_request":
                for name, original in self._native_original_sensors.items():
                    self.core._observables[name]._sensor = original
            self._closed = True
