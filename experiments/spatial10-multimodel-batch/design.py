"""Spatial10 preregistration. Provisional coordinates aren't approved logical cell IDs."""
import hashlib
import json
from itertools import product

MODELS = {"pi05":10, "gr00t_n16":16, "cosmos_policy":16, "openvla_oft":8}
OFT = "openvla_oft"
PS = (0,10,25,50)
DELTAS = (-25,-10,10,25)  # integer percent, unambiguous serialization
CLOCK = dict(suite="libero_spatial", seed=7, env_seed=0, native_ms=50, tick_ms=2,
             stabilize_steps=10, warmups=2, budget=220, virtual_rtt_ms=0, stall="freeze",
             sensor_ms=0, transport_ms=0)

def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()

def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()

def coordinates(tail=False):
    conditions=[(m,"fifo",k,k,p,0) for m,k in MODELS.items() for p in PS]
    conditions += [(OFT,"fifo",12,8,0,0),(OFT,"fifo",12,8,50,0),(OFT,"align12",12,8,50,0)]
    conditions += [(OFT,"oracle",8,8,p,0) for p in PS[1:]]
    conditions += [(OFT,"gain_mismatch",8,8,p,d) for p,d in product(PS[1:],DELTAS)]
    if tail: conditions.append((OFT,"aligned_tail",8,8,50,0))
    for model,policy,h,k,p,d in conditions:
        for task,trial in product(range(10),repeat=2):
            yield dict(model=model,policy=policy,H=h,K=k,p=p,L=(k*p+99)//100,
                       delta_pct=d,task=task,trial=trial)

def expected_source(c):
    if c["model"]!=OFT: return None
    if c["task"] not in (0,6):
        return "remaining" if (c["policy"],c["H"],c["p"])==("fifo",8,50) else None
    if c["H"]==12: return "h12"
    return {"fifo":"ref","oracle":"future","gain_mismatch":"future","aligned_tail":"tail"}[c["policy"]]

def dependencies(c):
    if c["policy"] not in ("oracle","gain_mismatch"): return []
    fifo=dict(c,policy="fifo",delta_pct=0)
    deps=[dict(fifo,p=0,L=0),fifo]
    if c["policy"]=="gain_mismatch": deps.append(dict(c,policy="oracle",delta_pct=0))
    return [digest(x) for x in deps]

def sampling(c, initial, checkpoint, config):
    group=dict(rng_contract_version=1,suite="libero_spatial",model=c["model"],
               immutable_checkpoint_contract_sha256=checkpoint,task=c["task"],trial=c["trial"],
               initial_state_sha256=initial,base_seed=7,env_seed=0,H=c["H"],K=c["K"],
               sampling_config_sha256=config)
    key=digest(group)
    widths={"pi05":32,"gr00t_n16":64}
    if c["model"] in widths:
        seed=int.from_bytes(bytes.fromhex(key)[:widths[c["model"]]//8],"big")
    else: seed=7
    return dict(group=group,group_sha256=key,seed=seed)

def design(tail=False):
    cells=[]
    for c in coordinates(tail):
        cells.append(dict(coordinate=c,provisional_id=digest(c),expected_source=expected_source(c),
                          requires=dependencies(c)))
    reuse=sum(bool(row["expected_source"]) for row in cells)
    return dict(schema="spatial10-design-v3",clock=CLOCK,cells=cells,total=len(cells),
                expected_reuse=reuse,expected_new=len(cells)-reuse,verified_reuse=None)
