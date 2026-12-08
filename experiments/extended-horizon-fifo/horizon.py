"""Install the horizon in the two loaded inference modules in a single-purpose process."""
import hashlib
import inspect
import sys
from pathlib import Path


def configure(backend, h):
    import torch
    from contract import ROOT
    model, head = backend.parts[:2]
    if h not in (8, 12) or type(head).__name__ != "L1RegressionActionHead":
        raise ValueError("unsupported horizon or head")
    proof = {}
    for obj, rel in [(model.predict_action, "extern/hf/modeling_prismatic.py"),
                     (head.predict_action, "models/action_heads.py")]:
        mod = sys.modules[obj.__module__]
        path = Path(inspect.getfile(mod))
        src = ROOT / "openvla-oft/prismatic" / rel
        if path.read_bytes() != src.read_bytes() or mod.NUM_ACTIONS_CHUNK != 8 or mod.ACTION_DIM != 7:
            raise RuntimeError(f"unrecognized loaded OFT implementation {path}")
        proof[rel] = dict(path=str(path), module=mod.__name__, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        mod.NUM_ACTIONS_CHUNK = h
    proof["weights"] = {k: dict(shape=list(v.shape), dtype=str(v.dtype),
                          sha256=hashlib.sha256(v.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
                        for k,v in head.state_dict().items()}
    prepare = model._prepare_input_for_action_prediction
    def check_tokens(ids, mask):
        result, attention = prepare(ids, mask)
        if result.shape[-1]-ids.shape[-1] != 7*h+1 or attention.shape != result.shape:
            raise ValueError("placeholder/stop count")
        return result, attention
    model._prepare_input_for_action_prediction = check_tokens
    predict = head.predict_action
    def check_hidden(hidden):
        if hidden.ndim != 3 or hidden.shape[:2] != (1,7*h):
            raise ValueError("action hidden shape")
        output = predict(hidden)
        if output.shape != (1,h,7) or not torch.isfinite(output).all():
            raise ValueError("normalized head output")
        backend.hidden_shape = list(hidden.shape)
        backend.normalized = output.detach().float().cpu().numpy()[0].copy()
        return output
    head.predict_action = check_hidden
    backend.generated_horizon = h
    return proof
