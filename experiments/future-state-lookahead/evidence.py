"""Read saved NPZs and reconstruct expected branch and request boundaries."""

import hashlib
import json
from pathlib import Path
import numpy as np


def read_arrays(root, key):
    with np.load(root / (key + ".npz"), allow_pickle=False) as z:
        return {k: z[k] for k in z}


def same(a, b):
    return a.keys() == b.keys() and all(
        a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes()
        for k in a
    )


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def audit(root, *, pi_receiver=None):
    root = Path(root)
    pins = json.loads((root / "checksums.json").read_text())
    check(set(pins) == {f.stem for f in root.glob("*.npz")}, "missing or extra evidence")
    for name, sha in pins.items():
        check(
            hashlib.sha256((root / (name + ".npz")).read_bytes()).hexdigest() == sha,
            "evidence digest mismatch",
        )
    c = json.loads((root / "configuration.json").read_text())
    events = [json.loads(x) for x in (root / "events.jsonl").read_text().splitlines()]
    result = json.loads((root / "episode.json").read_text())
    n = result["applied"]
    mode, p, d = c["predictor"], c["p"], c["delta"]
    L = {0: 0, 10: 1, 25: 2, 50: 4}[p]
    check(
        0 < n <= c["budget"]
        and d in ((-0.25, -0.1, 0.0, 0.1, 0.25) if mode == "gain_mismatch" else (0.0,)),
        "contract",
    )
    check(
        all(e["seq"] == i + 1 for i, e in enumerate(events))
        and all(a["host_ns"] <= b["host_ns"] for a, b in zip(events, events[1:])),
        "host ordering",
    )

    def rows(k):
        return [e for e in events if e["kind"] == k]

    actions, ends = rows("action_begin"), rows("action_end")
    req, receipts = rows("model_request"), rows("receipt")
    installs = rows("install")
    check(
        len(actions) == len(ends) == n and len(req) == len(receipts) == result["issued"],
        "accounting",
    )
    check(
        [e["n"] for e in installs] == list(range(0, n, 8))
        and result["used_requests"] == len(installs),
        "install count",
    )
    check(
        result["unused"] == 8 * len(req) - n
        and abs(result["physical_s"] - 0.05 * n) < 2e-7
        and abs(result["virtual_s"] - 0.05 * n) < 2e-7,
        "clocks",
    )
    check(
        events[-1]["kind"] == "terminal"
        and events[-1]["n"] == n
        and all(events[-1][k] == v for k, v in result.items()),
        "terminal",
    )
    check(
        not any(e["success"] for e in ends[:-1])
        and result["reason"]
        == (
            "success"
            if ends[-1]["success"]
            else "policy_budget"
            if n == c["budget"]
            else "prediction_unavailable"
        ),
        "outcome",
    )
    check(
        result["reason"] != "prediction_unavailable"
        or (mode == "gain_mismatch" and rows("forecast_unavailable")),
        "forecast available",
    )
    ready = rows("ready")
    check(len(ready) == len(req), "ready count")
    for r, t, rd in zip(req, receipts, ready):
        check(
            r["rid"] == rd["rid"]
            and t["seq"] < rd["seq"] < actions[r["n"]]["seq"]
            and rd["n"] == r["n"]
            and abs(rd["virtual_s"] - 0.05 * r["n"]) < 1e-9,
            "ready order",
        )
    check(mode in ("fifo", "oracle", "gain_mismatch"), "unknown predictor")
    check([e["rid"] for e in installs] == list(range(1, len(installs) + 1)), "install identity")
    if pi_receiver is None and not c.get("fixture"):
        from audit import model_record

        check(len(c["warmups"]) == 2, "warmup count")
        for index, path in enumerate(c["warmups"], 1):
            model_record(
                root / "trace", path, c["policy_metadata"]["trace_session"], index, c["language"]
            )
    chunks = {}
    for i, (r, t) in enumerate(zip(req, receipts), 1):
        expected = max(0, (i - 1) * 8 - L)
        check(
            r["rid"] == t["rid"] == i
            and r["n"] == r["source"] == expected
            and t["n"] == expected
            and r["seq"] < t["seq"] < actions[expected]["seq"],
            "early receipt",
        )
        predicted = i > 1 and L and mode != "fifo"
        target = expected + (L if predicted else 0)
        origin = f"pred-{target}" if predicted else "live"
        check(r["target"] == target and r["origin"] == origin, "wrong input origin")
        check(
            r["input"] == f"input-{i}" and (expected == 0 or ends[expected - 1]["seq"] < r["seq"]),
            "request source boundary",
        )
        observation = read_arrays(root, r["input"])
        chunk = read_arrays(root, f"chunk-{i}")
        check(
            set(chunk) == {"canonical", "raw"}
            and all(v.shape == (8, 7) and np.isfinite(v).all() for v in chunk.values()),
            "invalid generated chunk",
        )
        chunks[i] = chunk["canonical"]
        if predicted:
            check(same(observation, read_arrays(root, origin)), "substituted input")
        if pi_receiver is not None:
            pi_receiver(i,t["wire"],observation,chunk)
        elif t["wire"] != "scripted":
            path = (root / "trace" / t["wire"]).resolve()
            md = c["policy_metadata"]
            from audit import model_record

            model_record(root / "trace", t["wire"], md["trace_session"], i + 2, c["language"])
            check(
                path.parent.name == md["trace_session"] and path.stem == f"{i + 2:05d}",
                "session/path",
            )
            rec = json.loads(path.read_text())
            payload = path.with_suffix(".npz")
            check(
                rec["request_id"] == i + 2
                and rec["session"] == md["trace_session"]
                and hashlib.sha256(payload.read_bytes()).hexdigest() == rec["sha256"]
                and rec["obs_hash"]
                == {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in observation.items()},
                "wire identity",
            )
            with np.load(payload, allow_pickle=False) as z:
                check(
                    all(np.array_equal(z[k], chunk[k]) for k in ("raw", "canonical")),
                    "model output",
                )
        else:
            check(c.get("fixture") is True, "missing model")
    for j, (a, b) in enumerate(zip(actions, ends)):
        rid, i = divmod(j, 8)
        r = req[rid]
        check(
            (a["n"], b["n"], a["rid"], a["index"], b["ticks"]) == (j, j + 1, rid + 1, i + 1, 25)
            and np.array_equal(a["action"], chunks[rid + 1][i]),
            "main action",
        )
        if rid > 0 and i == 0:
            check(ends[j - 1]["seq"] < installs[rid]["seq"], "previous chunk end/install order")
        check(a["seq"] < b["seq"], "action begin/end order")
        check(
            ready[rid]["seq"] < installs[rid]["seq"] < a["seq"]
            and (j == 0 or ends[j - 1]["seq"] < a["seq"]),
            "action order",
        )
        for key, age in [
            ("source_age_s", j - r["source"]),
            ("target_age_s", j - r["target"]),
            ("alignment_error_s", j - r["target"] - i),
        ]:
            check(abs(a[key] - age * 0.05) < 1e-9, key)
    candidates = list(range(8 - L, n, 8)) if L and mode != "fifo" else []
    triggers = rows("forecast_trigger")
    check(
        [t["n"] for t in triggers] == [j for j in candidates if c["budget"] - j > L],
        "forecast boundaries",
    )
    check(
        [e["n"] for e in rows("skip")] == [j for j in candidates if c["budget"] - j <= L],
        "skipped boundaries",
    )
    errors = []
    steps = rows("shadow_step")
    for t in triggers:
        j = t["n"]
        check(
            t["delta"] == d
            and t["L"] == L
            and same(read_arrays(root, f"source-state-{j}"), read_arrays(root, f"synced-{j}")),
            "source sync",
        )
        frozen = [e for e in rows("source_unchanged") if e["n"] == j]
        synced = [e for e in rows("synced") if e["n"] == j]
        check(
            len(frozen) == len(synced) == 1
            and ends[j - 1]["seq"]
            < t["seq"]
            < synced[0]["seq"]
            < frozen[0]["seq"]
            < actions[j]["seq"]
            and frozen[0]["rng_sha"] == frozen[0]["rng_after"]
            and frozen[0]["state_sha"] == frozen[0]["state_after"],
            "main mutated",
        )
        block = [s for s in steps if s["n"] == j]
        unavailable = any(e["n"] == j for e in rows("forecast_unavailable"))
        check(
            len(block) == L or (mode == "oracle" and block and block[-1]["done"]) or unavailable,
            "rollout length",
        )
        for off, s in enumerate(block):
            at = j + off + 1
            i = 8 - L + off
            cmd = chunks[j // 8 + 1][i].copy()
            scaled = cmd[:3] * (1 + d)
            check(
                s["clipped"] == np.flatnonzero((scaled < -1) | (scaled > 1)).tolist(),
                "clipped components",
            )
            if mode == "gain_mismatch":
                cmd[:3] = np.clip(scaled, -1, 1)
            check(
                s["rid"] == j // 8 + 1
                and s["at"] == at
                and s["index"] == i + 1
                and s["ticks"] == 25
                and np.array_equal(s["command"], cmd)
                and (block[off - 1]["seq"] if off else synced[0]["seq"])
                < s["seq"]
                < frozen[0]["seq"],
                "shadow command",
            )
            if at <= n:
                pred = read_arrays(root, f"pred-{at}")
                actual = read_arrays(root, f"true-{at}")
                matches = [e for e in rows("live_forecast_match") if e["n"] == at]
                check(
                    len(matches) == 1 and matches[0]["seq"] > ends[at - 1]["seq"],
                    "live target order",
                )
                if mode == "oracle" or d == 0:
                    check(matches[0]["rng_sha"] == s["rng_sha"], "rng mismatch")
                    check(
                        same(pred, actual)
                        and same(
                            read_arrays(root, f"pred-state-{at}"),
                            read_arrays(root, f"true-state-{at}"),
                        )
                        and s["done"] == ends[at - 1]["success"],
                        "oracle mismatch",
                    )
                extra = {}
                if "robot0_eef_pos" in pred:
                    from error_metrics import metrics

                    extra = metrics(
                        pred,
                        actual,
                        read_arrays(root, f"pred-state-{at}"),
                        read_arrays(root, f"true-state-{at}"),
                    )
                errors.append(
                    dict(
                        n=at,
                        metrics=extra,
                        **{
                            k: float(np.abs(v.astype(float) - actual[k]).mean())
                            for k, v in pred.items()
                        },
                    )
                )
        matching = [r for r in req if r["n"] == j and r["origin"] != "live"]
        check(
            len(matching) == int(not unavailable and not (mode == "oracle" and block[-1]["done"])),
            "forecast requests",
        )
        if matching:
            origins = [e for e in rows("forecast_observation") if e["n"] == j]
            check(
                len(origins) == 1
                and origins[0]["origin"] == matching[0]["origin"]
                and block[-1]["seq"] < frozen[0]["seq"] < origins[0]["seq"] < matching[0]["seq"],
                "forecast after inference",
            )
    check(
        result["forecasts"] == len(triggers) and result["shadow_steps"] == len(steps),
        "forecast totals",
    )
    return dict(passed=True, matched_boundaries=len(errors), observation_mae=errors)
