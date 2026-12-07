"""Evaluate full chunks at virtual zero latency. Only main actions advance the budget."""

from pathlib import Path
import json
import pickle
import hashlib
from time import perf_counter_ns
import numpy as np
import mujoco
from shadow import state, digest, synchronize, isolated_rng, rng


def rng_components(states=None):
    return {
        name: hashlib.sha256(pickle.dumps(value, protocol=4)).hexdigest()
        for name, value in zip(("python_rng", "numpy_rng"), rng() if states is None else states)
    }


def comparison(world, obs, done, states=None):
    return dict(physics_control=digest(state(world)), observation=digest(obs),
                success=bool(done), **rng_components(states))


def write_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False)


class Trace:
    def __init__(self, root):
        self.root = Path(root)
        self.saved_rng = set()
        self.seq = 0
        self.checksums = {}
        self.events = (self.root / "events.jsonl").open("x")

    def event(self, kind, n, **kw):
        self.seq += 1
        print(
            json.dumps(
                dict(seq=self.seq, host_ns=perf_counter_ns(), kind=kind, n=n, **kw), allow_nan=False
            ),
            file=self.events,
            flush=True,
        )

    def record_rng(self):
        states = rng()
        keys = rng_components(states)
        directory = self.root / "rng-states"
        for name, key in keys.items():
            if key in self.saved_rng:
                continue
            directory.mkdir(exist_ok=True)
            if name == "python_rng":
                write_json(directory / (key + ".json"), states[0])
            else:
                algorithm, keys_mt, position, has_gauss, cached = states[1]
                with (directory / (key + ".npz")).open("xb") as f:
                    np.savez(f, algorithm=algorithm, keys=keys_mt, position=position,
                             has_gauss=has_gauss, cached=cached)
            self.saved_rng.add(key)
        return keys

    def probe(self, world, n, operation, fn, *args):
        before = self.record_rng()
        try:
            return fn(*args)
        finally:
            self.event("rng_probe", n, world=world, operation=operation,
                       before=before, after=self.record_rng())

    def arrays(self, name, values):
        with (self.root / (name + ".npz")).open("xb") as f:
            np.savez_compressed(f, **values)
        self.checksums[name] = hashlib.sha256(
            (self.root / (name + ".npz")).read_bytes()
        ).hexdigest()
        return name

    def snapshot(self, name, w):
        # Keep values, including controller histories, for external inspection.
        values = {}

        def flatten(k, v):
            if isinstance(v, dict):
                for key, child in sorted(v.items()):
                    flatten(k + "/" + key, child)
            elif v is None:
                values[k] = np.asarray("None")
            else:
                values[k] = np.asarray(v)
                if values[k].dtype.hasobject:
                    raise TypeError(k)

        flatten("state", state(w))
        flatten("telemetry", w.telemetry())
        return self.arrays(name, values)


def evaluate(main, shadow, predict, root, *, predictor, p, delta=0.0, budget=220, frame=None, after_frame=None):
    if (
        predictor not in ("fifo", "oracle", "gain_mismatch")
        or p not in (0, 10, 25, 50)
        or not 1 <= budget <= 220
    ):
        raise ValueError("invalid plan")
    if delta not in ((-0.25, -0.10, 0.0, 0.10, 0.25) if predictor == "gain_mismatch" else (0.0,)):
        raise ValueError("unregistered gain")
    L = {0: 0, 10: 1, 25: 2, 50: 4}[p]
    low, high = main.core.action_spec
    if not np.array_equal(low, -np.ones(7)) or not np.array_equal(high, np.ones(7)):
        raise ValueError("expected seven normalized OSC_POSE + gripper inputs")
    trace = Trace(root)
    n = issued = forecasts = shadow_steps = used_chunks = 0
    started = perf_counter_ns()

    def request(obs, origin, source, target):
        nonlocal issued
        issued += 1
        io_start = perf_counter_ns()
        key = trace.arrays(f"input-{issued}", obs)
        trace.event(
            "model_request", n, rid=issued, origin=origin, input=key, source=source, target=target
        )
        model_start = perf_counter_ns()
        raw, cmd, rtt, wire = trace.probe("main", n, "model_call", predict, obs)
        predicted_at = perf_counter_ns()
        raw, cmd = np.asarray(raw), np.asarray(cmd)
        if any(x.shape != (8, 7) or not np.isfinite(x).all() for x in (raw, cmd)):
            raise ValueError("invalid model chunk")
        trace.arrays(f"chunk-{issued}", dict(raw=raw, canonical=cmd))
        trace.event("receipt", n, rid=issued, wire=wire, measured_rtt_s=rtt)
        trace.event(
            "ready",
            n,
            rid=issued,
            virtual_s=n * 0.05,
            model_call_s=(predicted_at - model_start) / 1e9,
            model_rtt_s=rtt,
            request_with_io_s=(perf_counter_ns() - io_start) / 1e9,
        )
        return issued, cmd.copy(), source, target

    try:
        active = request(trace.probe("main", n, "capture", main.capture), "live", 0, 0)
        reason = None
        while not reason:
            rid, cmd, source, target = active
            used_chunks += 1
            trace.event("install", n, rid=rid)
            pending = None
            predictions = {}
            unavailable = False
            for i, action in enumerate(cmd):
                if L and i == 8 - L:
                    if predictor == "fifo":
                        pending = request(trace.probe("main", n, "capture", main.capture), "live", n, n)
                    elif budget - n <= L:
                        trace.event("skip", n, reason="insufficient_remaining_budget")
                    else:
                        forecasts += 1
                        capture_start = perf_counter_ns()
                        before = digest(state(main)), digest(rng())
                        trace.probe("main", n, "state_save", trace.snapshot, f"source-state-{n}", main)
                        trace.arrays(f"source-obs-{n}", trace.probe("main", n, "capture", main.capture))
                        trace.event("forecast_trigger", n, rid=rid, L=L, delta=delta)
                        with isolated_rng(rng()):
                            sync_start = perf_counter_ns()
                            synchronize(main, shadow)
                            sync_end = perf_counter_ns()
                            trace.probe("shadow", n, "state_save", trace.snapshot, f"synced-{n}", shadow)
                            trace.event(
                                "synced",
                                n,
                                sync_s=(sync_end - sync_start) / 1e9,
                                source_with_io_s=(sync_start - capture_start) / 1e9,
                            )
                            for j in range(i, 8):
                                effective = cmd[j].copy()
                                scaled = (1 + delta) * effective[:3]
                                if predictor == "gain_mismatch":
                                    effective[:3] = np.clip(scaled, low[:3], high[:3])
                                if shadow.core.done:
                                    if predictor == "oracle":
                                        raise ValueError("unexpected shadow horizon")
                                    unavailable = True
                                    trace.event("forecast_unavailable", n, reason="shadow_done")
                                    break
                                step_start = perf_counter_ns()
                                try:
                                    done = trace.probe("shadow", n + j - i + 1, "env.step", shadow.step, effective)
                                except (RuntimeError, mujoco.FatalError) as exc:
                                    if predictor != "gain_mismatch" or not (
                                        isinstance(exc, mujoco.FatalError)
                                        or str(exc) == "unexpected environment horizon"
                                    ):
                                        raise
                                    unavailable = True
                                    trace.event("forecast_unavailable", n, reason=str(exc))
                                    break
                                step_end = perf_counter_ns()
                                shadow_steps += 1
                                at = n + j - i + 1
                                future = trace.probe("shadow", at, "capture", shadow.capture)
                                capture_end = perf_counter_ns()
                                pred = trace.arrays(f"pred-{at}", future)
                                sh = trace.probe("shadow", at, "state_save", trace.snapshot, f"pred-state-{at}", shadow)
                                states = rng()
                                shadow_rng = digest(states)
                                predictions[at] = comparison(shadow, future, done, states), shadow_rng
                                trace.event(
                                    "shadow_step",
                                    n,
                                    at=at,
                                    rid=rid,
                                    index=j + 1,
                                    command=effective.tolist(),
                                    clipped=np.flatnonzero(
                                        (scaled < low[:3]) | (scaled > high[:3])
                                    ).tolist(),
                                    step_s=(step_end - step_start) / 1e9,
                                    render_s=(capture_end - step_end) / 1e9,
                                    rng_sha=shadow_rng,
                                    ticks=shadow.last_ticks,
                                    done=bool(done),
                                    obs=pred,
                                    state=sh,
                                )
                                if predictor == "oracle" and done:
                                    break
                        if before != (digest(state(main)), digest(rng())):
                            raise ValueError("shadow modified main")
                        trace.event(
                            "source_unchanged",
                            n,
                            state_sha=before[0],
                            rng_sha=before[1],
                            rng_after=digest(rng()),
                            state_after=digest(state(main)),
                        )
                        if not unavailable and (predictor != "oracle" or not done):
                            trace.event("forecast_observation", n, origin=pred, target=n + L)
                            pending = request(future, pred, n, n + L)
                            trace.event(
                                "service_end",
                                n,
                                service_with_diagnostics_s=(perf_counter_ns() - capture_start)
                                / 1e9,
                            )
                trace.event(
                    "action_begin",
                    n,
                    rid=rid,
                    index=i + 1,
                    action=action.tolist(),
                    source_age_s=(n - source) * 0.05,
                    target_age_s=(n - target) * 0.05,
                    alignment_error_s=(n - target - i) * 0.05,
                )
                action_start = perf_counter_ns()
                success = trace.probe("main", n + 1, "env.step", main.step, action.copy())
                step_time = (perf_counter_ns() - action_start) / 1e9
                n += 1
                telemetry = trace.probe("main", n, "telemetry", main.telemetry)
                trace.event(
                    "action_end",
                    n,
                    step_s=step_time,
                    ticks=main.last_ticks,
                    success=bool(success),
                    state=telemetry,
                )
                if n in predictions:
                    obs = trace.probe("main", n, "capture", main.capture)
                    trace.arrays(f"true-{n}", obs)
                    trace.probe("main", n, "state_save", trace.snapshot, f"true-state-{n}", main)
                    states = rng()
                    actual = comparison(main, obs, success, states)
                    expected, expected_rng = predictions[n]
                    actual_rng = digest(states)
                    matches = {key: value == actual[key] for key, value in expected.items()}
                    exact = all(matches.values()) and expected_rng == actual_rng
                    trace.event("live_forecast_match", n, exact=exact,
                                rng_sha=actual_rng, expected=expected, actual=actual, matches=matches)
                    if predictor == "oracle" and not exact:
                        failed = [key for key, matched in matches.items() if not matched]
                        raise ValueError(f"oracle differs at {n}: {', '.join(failed) or 'combined_rng'}")
                if frame:
                    trace.probe("main", n, "video_capture", frame, main)
                if after_frame:
                    after_frame(n, main, shadow)
                if success or n == budget:
                    reason = "success" if success else "policy_budget"
                    break
            if not reason:
                if unavailable:
                    reason = "prediction_unavailable"
                elif pending is not None:
                    active = pending
                elif not L:
                    active = request(trace.probe("main", n, "capture", main.capture), "live", n, n)
                else:
                    raise ValueError("missing pending chunk")
        result = dict(
            reason=reason,
            applied=n,
            issued=issued,
            used_requests=used_chunks,
            forecasts=forecasts,
            shadow_steps=shadow_steps,
            unused=issued * 8 - n,
            physical_s=main.elapsed(),
            virtual_s=n * 0.05,
            host_wall_s=(perf_counter_ns() - started) / 1e9,
        )
        trace.event("terminal", n, **result)
        write_json(Path(root) / "checksums.json", trace.checksums)
        write_json(Path(root) / "episode.json", result)
        return result
    finally:
        trace.events.close()
