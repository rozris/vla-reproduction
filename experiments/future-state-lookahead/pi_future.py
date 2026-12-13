"""π0.5 H10/K8 adapter for engine.evaluate on initialized worlds and a warmed policy."""
from pathlib import Path

import numpy as np
from engine import evaluate


def rollout(main,shadow,infer,root,*,predictor,p,delta,budget=220,horizon=10):
    """infer(obs) returns the official native, canonical, wall RTT and request record."""
    if predictor not in ("oracle","gain_mismatch"):
        raise ValueError("expected registered future predictor")
    if horizon not in (10,16):raise ValueError("unexpected native H")
    full=Path(root)/f"generated-h{horizon}"
    full.mkdir()
    ordinal=0
    def request(obs):
        nonlocal ordinal
        native,canonical,rtt,wire=infer(obs)
        raw=np.asarray(native)
        action=np.asarray(canonical)
        if (raw.shape!=(horizon,7) or raw.dtype!=action.dtype or raw.shape!=action.shape
                or not np.issubdtype(raw.dtype,np.floating) or not np.isfinite(raw).all()
                or raw.tobytes()!=action.tobytes()):
            raise ValueError("expected finite unmodified canonical H actions")
        ordinal+=1
        with (full/f"{ordinal:05}.npy").open("xb") as f:
            np.save(f,raw,allow_pickle=False)
        return raw[:8].copy(),action[:8].copy(),rtt,wire
    result=evaluate(main,shadow,request,root,predictor=predictor,p=p,delta=delta,budget=budget)
    if result["issued"]!=ordinal:raise ValueError("policy call count")
    for rid in range(1,ordinal+1):
        chunk=np.load(full/f"{rid:05}.npy",allow_pickle=False)
        with np.load(Path(root)/f"chunk-{rid}.npz",allow_pickle=False) as z:
            for k in ("raw","canonical"):
                if z[k].dtype!=chunk.dtype or z[k].shape!=(8,7) or z[k].tobytes()!=chunk[:8].tobytes():
                    raise ValueError("future row mapping")
    return result
