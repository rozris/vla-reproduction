"""Matched A/B evidence through the first change of action selection."""

import numpy as np
from audit import read_csv
from contract import read


def compare_prefix(a, b, *, fixture=False):
    ca, cb = (read(f / ("fixture.json" if fixture else "configuration.json")) for f in (a, b))
    for key in ("task_id", "trial", "suite", "initial_state_sha", "start_integration_sha"):
        if ca[key] != cb[key]:
            raise ValueError(f"paired {key} differs")
    ta, tb = a / "trace", b / "trace"
    ra, rb = (read_csv(f / "inference_requests.csv")[0] for f in (ta, tb))
    for key in ("snapshot", "chunk"):
        with (
            np.load(ta / ra[key], allow_pickle=False) as aa,
            np.load(tb / rb[key], allow_pickle=False) as bb,
        ):
            if set(aa) != set(bb) or any(not np.array_equal(aa[k], bb[k]) for k in aa):
                raise ValueError(f"first {key} differs")
    aa, bb = (read_csv(f / "action_trace.csv")[:8] for f in (ta, tb))
    if len(aa) != len(bb) or any(
        (x["applied"], x["state_after"], x["success"])
        != (y["applied"], y["state_after"], y["success"])
        for x, y in zip(aa, bb)
    ):
        raise ValueError("paired initial actions/trajectory differ")
    return len(aa)
