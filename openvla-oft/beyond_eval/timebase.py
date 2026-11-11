"""Explicit timing and actuation options for Beyond LLM reproduction ablations.

The source paper does NOT uniquely specify the simulator's stepping semantics.
These modes are experimentally distinct hypotheses, not claims about author code.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import floor, isfinite

TIMELINES = ("sim_continuous", "wall_continuous", "wall_action_only", "virtual_event")
HOLD_POLICIES = ("zero_delta", "repeat_last", "hold_target")


def validate_options(timeline: str, hold_between: str, hold_stall: str) -> None:
    if timeline not in TIMELINES:
        raise ValueError(f"Unknown timeline {timeline!r}; expected {TIMELINES}")
    if hold_between not in HOLD_POLICIES or hold_stall not in HOLD_POLICIES:
        raise ValueError(f"Hold policy must be one of {HOLD_POLICIES}")


@dataclass
class DispatchClock:
    """Tracks time deadlines; never fabricates intermediate policy actions.

    `sim_continuous`: action deadlines in simulated seconds; env ticks each dt.
    `wall_continuous`: action deadlines in real seconds; env ticks each dt.
    `wall_action_only`: action deadlines in real seconds; env advances once/action.

    Wall deadlines are anchored at the first nominal environment tick (dt).
    When late, elapsed slots are counted as missed rather than replaying
    several old policy actions instantly. Actual action count remains separate.
    """
    period_s: float
    env_dt_s: float
    timeline: str
    start_wall: float
    next_sim_s: float = 0.0
    next_wall_s: float = 0.0
    missed_control_slots: int = 0
    dispatches: int = 0

    def __post_init__(self) -> None:
        if not isfinite(self.period_s) or self.period_s <= 0:
            raise ValueError("period_s must be > 0")
        if not isfinite(self.env_dt_s) or self.env_dt_s <= 0:
            raise ValueError("env_dt_s must be > 0")
        if self.timeline not in TIMELINES or self.timeline == "virtual_event":
            raise ValueError("DispatchClock is only for legacy timelines; use VirtualControlClock")
        if self.timeline == "sim_continuous" and self.period_s < self.env_dt_s - 1e-9:
            raise ValueError("sim_continuous requires period >= env_dt")
        self.next_wall_s = self.start_wall + self.env_dt_s

    @property
    def action_only(self) -> bool:
        return self.timeline == "wall_action_only"

    def is_due(self, wall_now: float, sim_elapsed_s: float) -> bool:
        if self.timeline == "sim_continuous":
            return sim_elapsed_s + 1e-8 >= self.next_sim_s
        return wall_now + 1e-8 >= self.next_wall_s

    def wait_until(self, physics_deadline: float) -> float:
        """Next target time; action-only runs no intermediate environment ticks."""
        return self.next_wall_s if self.action_only else physics_deadline

    def consume(self, wall_now: float, sim_elapsed_s: float) -> tuple[float, int]:
        """Advance one control opportunity; return deadline and skipped slots."""
        if not self.is_due(wall_now, sim_elapsed_s):
            raise RuntimeError("Cannot consume before control deadline")
        self.dispatches += 1
        if self.timeline == "sim_continuous":
            deadline = self.next_sim_s
            self.next_sim_s += self.period_s
            return deadline, 0
        deadline = self.next_wall_s
        # Count deadlines skipped due to environment/update overrun.
        skipped = max(0, floor((wall_now - deadline) / self.period_s + 1e-9))
        self.missed_control_slots += skipped
        self.next_wall_s += (1 + skipped) * self.period_s
        return deadline, skipped
