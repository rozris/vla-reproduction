"""Model-side seed installation and auditable request ordering; no simulator RNG mutation."""
import hashlib
import random
import numpy as np
from design import digest

def setup(model, seed, policy=None):
    if model=="pi05":
        import jax
        if policy._is_pytorch_model: raise ValueError("expected pinned JAX policy")
        policy._rng=jax.random.key(seed)
        return lambda: hashlib.sha256(np.asarray(jax.random.key_data(policy._rng)).tobytes()).hexdigest()
    if model=="cosmos_policy":
        if seed!=7: raise ValueError("expected stateless Cosmos seed 7")
        return lambda:digest(dict(seed=7,randomize_seed=False))
    if model!="gr00t_n16":raise ValueError("unsupported sampler")
    import torch
    # Called in the isolated model process for each cell before its two warmups.
    if torch.cuda.device_count() != 1:
        raise ValueError("isolate the single allocated GPU before GR00T initialization")
    random.seed(seed);np.random.seed(seed & 0xffffffff);torch.manual_seed(seed)
    def state():
        import pickle
        h=hashlib.sha256(pickle.dumps((random.getstate(),np.random.get_state()),protocol=4))
        for v in [torch.get_rng_state(),*torch.cuda.get_rng_state_all()]:
            h.update(v.cpu().numpy().tobytes())
        return h.hexdigest()
    return state

def validate_trace(records, contract, expected_initial):
    if len(records)<3: raise ValueError("two warmups and at least one request required")
    prior=expected_initial
    for i,r in enumerate(records):
        role,ordinal=("warmup",i+1) if i<2 else ("policy",i-1)
        if (r["role"],r["ordinal"],r["group"],r["before"])!=(role,ordinal,contract["group_sha256"],prior):
            raise ValueError("sampling contract or RNG continuity")
        if not r["after"]: raise ValueError("missing RNG state")
        if contract["group"]["model"]=="cosmos_policy" and r["after"]!=prior:
            raise ValueError("Cosmos fixed seed")
        prior=r["after"]
