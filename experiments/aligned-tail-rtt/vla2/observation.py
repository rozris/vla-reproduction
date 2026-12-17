"""Diagnostic-only boundary sampling; does not schedule requests or process actions."""
from .base import MS, check, digest

DEFAULT = ('scratch', 0)


def settings(condition):
    """Older v2 conditions deliberately omit both keys."""
    return condition.get('obs_source', 'scratch'), condition.get('obs_delay_actions', 0)


def phase_ms(source):
    # Nominal native sampling phase observed with the pinned robosuite 1.4.1.
    # Not part of the action-boundary age or a measured timestamp for each frame.
    return -2.0 if source == 'native' else 0.0


def _freeze_native(obs):
    import numpy as np
    from beyond_eval.serving.protocol import RAW_KEYS, validate_observation
    check(isinstance(obs, dict) and all(k in obs for k in RAW_KEYS), 'missing native observation')
    clean = {k: np.array(obs[k], copy=True, order='C') for k in RAW_KEYS}
    validate_observation(clean)
    for value in clean.values():
        value.setflags(write=False)
    return clean


class Observer:
    """Wrap a single ObjectWorld; only the selected sensor input changes."""
    def __init__(self, world, native0=None, source='scratch', delay_actions=0):
        check(source in ('scratch', 'native'), 'invalid obs_source')
        check(type(delay_actions) is int and 0 <= delay_actions <= 10, 'invalid obs_delay_actions')
        self.world = world
        self.source = source
        self.delay_actions = delay_actions
        self.boundary = 0
        self.history = {}
        self.records = []
        self.passthrough = (source, delay_actions) == DEFAULT
        if not self.passthrough:
            # Physics.capture already returns independently owned, read-only arrays.
            self.history[0] = _freeze_native(native0) if source == 'native' else world.capture()

    def warmup_capture(self):
        check(self.boundary == 0 and not self.records, 'warmup after evaluation')
        return self.world.capture() if self.passthrough else self.history[0]

    def apply(self, action, q):
        if self.passthrough:
            return self.world.apply(action, q)
        if self.source == 'native':
            from unittest.mock import patch
            env = self.world.env
            step = env.step
            returned = []

            def observed_step(*args, **kwargs):
                result = step(*args, **kwargs)
                # Freeze before a subsequent simulator read can alias these buffers.
                returned.append(_freeze_native(result[0]))
                return result

            with patch.object(env, 'step', observed_step):
                result = self.world.apply(action, q)
            check(len(returned) == 1, 'expected one native step per action')
            obs = returned[0]
        else:
            result = self.world.apply(action, q)
            obs = self.world.capture()
        self.boundary += 1
        self.history[self.boundary] = obs
        self.history.pop(self.boundary - self.delay_actions - 1, None)
        return result

    def capture(self):
        if self.passthrough:
            return self.world.capture()
        n, d = self.boundary, self.delay_actions
        observed = max(0, n - d)
        obs = self.history[observed]
        self.records.append(dict(call_index=len(self.records), phase='eval',
                                 request_boundary=n, observed_boundary=observed,
                                 delay_actions_configured=d, delay_actions_effective=n-observed,
                                 clamped=n < d))
        return obs

    def evidence(self, events):
        """Map real evaluation captures, never warmups, to the engine's actual rids."""
        submits = [e for e in events if e['event'] == 'submit']
        check(not self.passthrough and len(submits) == len(self.records), 'capture count mismatch')
        check(all(r['call_index'] == i and r['phase'] == 'eval' and
                  r['delay_actions_configured'] == self.delay_actions for i, r in enumerate(self.records)),
              'capture order, phase or configured delay mismatch')
        rows = [dict(rid=e['rid'], **{k: r[k] for k in
                     ('request_boundary', 'observed_boundary', 'delay_actions_effective', 'clamped')})
                for e, r in zip(submits, self.records)]
        doc = dict(obs_source=self.source, obs_delay_actions=self.delay_actions,
                   native_sensor_phase_ms=phase_ms(self.source),
                   warmup_observed_boundary=0, eval_captures=rows)
        verify_log(doc, self.source, self.delay_actions, events)
        return doc


def verify_log(doc, source, delay, events):
    """Reconstruct the sidecar independently of Observer's ring and record list."""
    captures = []
    for event in events:
        if event['event'] == 'submit':
            n = event['n']
            actual = min(n, delay)
            captures.append(dict(rid=event['rid'], request_boundary=n, observed_boundary=n-actual,
                                 delay_actions_effective=actual, clamped=actual != delay))
    expected = dict(obs_source=source, obs_delay_actions=delay,
                    native_sensor_phase_ms=phase_ms(source),
                    warmup_observed_boundary=0, eval_captures=captures)
    check(captures and digest(doc) == digest(expected), 'observation/submit evidence mismatch')


def action_ages(condition, events):
    """Yield boundary ages for executed actions only, including actions from old chunks."""
    _, delay = settings(condition)
    f = condition['F_ns']
    requested = {}
    for e in events:
        if e['event'] == 'submit':
            requested[e['rid']] = e['n']
        elif e['event'] == 'action':
            observed = max(0, requested[e['rid']] - delay)
            yield dict(n=e['n'], rid=e['rid'], age_p_ns=e['age_p_ns'],
                       effective_age_p_ns=(e['n'] - observed) * f)


def age_summary(condition, events):
    """Per-trial action means. Native phase is a *separate* estimate, not injected delay."""
    total = effective = count = 0
    for row in action_ages(condition, events):
        total += row['age_p_ns']
        effective += row['effective_age_p_ns']
        count += 1
    phase = phase_ms(settings(condition)[0])
    check(count > 0, 'no actions for age accounting')
    return dict(mean_age_p_ns=total/count, mean_effective_age_p_ns=effective/count,
                mean_phase_adjusted_age_p_ns=effective/count - phase*MS)
