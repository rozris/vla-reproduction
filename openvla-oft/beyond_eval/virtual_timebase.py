"""Pure Python virtual clock / inference readiness logic; no ML/MuJoCo dependency.

This is a *trace-driven counterfactual*: inference is actually measured on the
host while the simulated world is frozen, then replayed on virtual time.
Simulated async overlap is causal, even though GPU and MuJoCo calculations are
not performed simultaneously in host wall time. The latter is a limitation,
not a reproduction of live WebSocket/CPU/GPU resource contention.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite

EPS = 1e-9


def validate_positive(name: str, value: float, allow_zero: bool = False):
    if not isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")


@dataclass
class VirtualControlClock:
    """Action deadlines at continuous virtual times; dispatched on env tick boundary.

    If period is not divisible by MuJoCo control_dt, action timing is rounded
    UP to the next tick. We expose the difference instead of silently claiming
    sub-tick control accuracy. A period smaller than dt is not allowed.
    """
    period_s: float
    dt_s: float
    next_deadline_s: float = 0.0
    dispatched: int = 0

    def __post_init__(self):
        validate_positive('action period', self.period_s)
        validate_positive('environment dt', self.dt_s)
        if self.period_s < self.dt_s - EPS:
            raise ValueError('virtual_event action period below env.control_timestep; '
                             'reduce the MuJoCo control interval before this experiment')

    def due(self, sim_time_s: float) -> bool:
        return sim_time_s + EPS >= self.next_deadline_s

    def pop(self, sim_time_s: float) -> tuple[float, float]:
        if not self.due(sim_time_s):
            raise RuntimeError('not yet due')
        deadline = self.next_deadline_s
        # At period>=dt, no control slots should be silently dropped.
        self.next_deadline_s += self.period_s
        self.dispatched += 1
        return deadline, max(0., sim_time_s - deadline)


@dataclass(frozen=True)
class VirtualReadyEvent:
    request_time_s: float
    native_sample_time_s: float
    available_time_s: float
    ready_time_s: float
    measured_pipeline_s: float
    measured_inference_s: float
    sensor_latency_configured_s: float

    def __post_init__(self):
        if self.native_sample_time_s > self.request_time_s + EPS:
            raise ValueError('future sensor sample is not available')
        if self.available_time_s < self.request_time_s - EPS:
            raise ValueError('sample cannot arrive before env.step output exists')
        if self.ready_time_s < self.available_time_s - EPS:
            raise ValueError('prediction cannot be available before the observation')
        for name in ('measured_pipeline_s', 'measured_inference_s', 'sensor_latency_configured_s'):
            validate_positive(name, getattr(self, name), allow_zero=True)

    def due(self, now_s: float) -> bool:
        return now_s + EPS >= self.ready_time_s


def schedule_prediction(*, request_time_s: float, native_sample_time_s: float,
                        sensor_latency_ms: float, pipeline_wall_s: float,
                        inference_wall_s: float, extra_transport_ms: float = 0.) -> VirtualReadyEvent:
    """Map measured host inference/pipeline latency onto a causal virtual axis.

    Sensor value is physically sampled at native_sample_time. The observation
    can only be passed to inference once env.step completed at request_time.
    An optional sensor delivery delay extends that availability time.
    """
    for name, value in (('sensor latency', sensor_latency_ms),
                        ('pipeline wall', pipeline_wall_s),
                        ('inference wall', inference_wall_s),
                        ('transport', extra_transport_ms)):
        validate_positive(name, float(value), allow_zero=True)
    # No independent virtual physical time spent for the simulator's wall work.
    available_s = max(request_time_s, native_sample_time_s + sensor_latency_ms / 1000.)
    return VirtualReadyEvent(
        request_time_s=request_time_s,
        native_sample_time_s=native_sample_time_s,
        available_time_s=available_s,
        ready_time_s=available_s + pipeline_wall_s + extra_transport_ms / 1000.,
        measured_pipeline_s=pipeline_wall_s,
        measured_inference_s=inference_wall_s,
        sensor_latency_configured_s=sensor_latency_ms / 1000.,
    )


def native_sensor_phase_s(env) -> float:
    """Robosuite samples observables one MuJoCo integration step before tick end.

    Verified by sensor-phase instrumentation on LIBERO-Spatial / robosuite 1.4.1.
    This is a documented assumption and should be rechecked for any upgrade.
    """
    core = getattr(env, 'env', env)
    dt = getattr(core, 'model_timestep', None)
    if dt is None:
        sim = getattr(core, 'sim', None)
        dt = getattr(getattr(getattr(sim, 'model', None), 'opt', None), 'timestep', None)
    if dt is None:
        raise RuntimeError('Cannot identify MuJoCo model_timestep for sensor phase')
    validate_positive('MuJoCo model timestep', float(dt))
    return float(dt)
