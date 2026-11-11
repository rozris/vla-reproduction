"""Manage robosuite horizons without hiding LIBERO goal success or elapsed time.

LIBERO's BDDLBaseDomain.step() returns goal_success as done, while robosuite
tracks the fixed episode horizon separately in env.done.  A control-opportunity
budget at a period longer than 50 ms may exceed the default 1000 env steps.
"""
from __future__ import annotations

from contextlib import contextmanager
from math import ceil, isfinite


def required_environment_steps(*, budget: str, max_steps: int,
                               period_s: float, environment_dt_s: float,
                               stabilize_steps: int) -> int:
    """Upper bound of robosuite steps, including untimed stabilization.

    For a control budget N, action opportunities are at virtual times
    0, period, ... (N-1)*period; the last command is followed by one env.step.
    Floating-point tolerance prevents spurious ceil to the following tick.
    """
    if budget not in ('control', 'env'):
        raise ValueError(f'Unknown step budget: {budget}')
    if max_steps < 1 or stabilize_steps < 0:
        raise ValueError('max_steps must be positive; stabilize_steps nonnegative')
    if not (isfinite(period_s) and isfinite(environment_dt_s)
            and period_s > 0 and environment_dt_s > 0):
        raise ValueError('period and environment_dt must be positive and finite')
    if budget == 'env':
        timed_ticks = max_steps
    else:
        timed_ticks = ceil((max_steps-1)*period_s/environment_dt_s - 1e-9) + 1
    return stabilize_steps + timed_ticks


@contextmanager
def managed_episode_horizon(env, settings):
    """Temporarily extend robosuite horizon if required, restoring on exit.

    The default 'extend' policy preserves the experiment's *control* budget,
    but is a documented deviation from LIBERO's original horizon=1000.
    'truncate' instead preserves the original horizon and records truncation.
    """
    policy = getattr(settings, 'env_horizon_policy', 'extend')
    if policy not in ('extend', 'truncate'):
        raise ValueError('env_horizon_policy must be extend or truncate')
    core = getattr(env, 'env', env)
    dt = float(getattr(core, 'control_timestep', 0))
    required = required_environment_steps(
        budget=settings.step_budget, max_steps=settings.max_action_steps,
        period_s=settings.period_ms/1000., environment_dt_s=dt,
        stabilize_steps=settings.stabilize_steps,
    )
    original = getattr(core, 'horizon', None)
    if original is not None:
        original = int(original)
        if original < 1:
            raise ValueError('Invalid robosuite horizon')
    # +1 keeps the built-in horizon from firing on the *last permitted* tick.
    effective = (max(original, required + 1) if original is not None and policy == 'extend'
                 else original)
    report = {
        'env_horizon_policy': policy,
        'env_horizon_original': original if original is not None else '',
        'env_horizon_effective': effective if effective is not None else '',
        'env_horizon_required_steps': required,
        'env_horizon_extended': bool(original is not None and effective > original),
    }
    if original is not None:
        core.horizon = effective
    try:
        yield report
    finally:
        if original is not None:
            core.horizon = original
