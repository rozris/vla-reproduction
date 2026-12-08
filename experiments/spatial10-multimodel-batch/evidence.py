"""Semantic comparisons after per-schema integrity, request and endpoint audits."""
import numpy as np
from design import encode

TENSORS={"input_ids","attention_mask","pixel_values","proprio"}
SCALARS={"unnorm_key","do_sample","use_film","action_head","proprio_projector","noisy_action_projector"}
OBS={"agentview_image","robot0_eye_in_hand_image","robot0_eef_pos","robot0_eef_quat","robot0_gripper_qpos"}

def require(ok,message):
    if not ok: raise ValueError(message)

def identical(a,b,label):
    a,b=np.asarray(a),np.asarray(b)
    require(not a.dtype.hasobject and a.dtype==b.dtype and a.shape==b.shape and
            a.tobytes(order="C")==b.tobytes(order="C"),label)

def wire(a,b,*,schema_a,schema_b,signature_a,signature_b):
    for data,schema,sig in [(a,schema_a,signature_a),(b,schema_b,signature_b)]:
        require(schema in ("oft-h8","oft-h8-normalized"),"unknown wire schema")
        extras={"normalized"} if schema=="oft-h8-normalized" else set()
        require(set(data)==TENSORS|{"raw","canonical"}|extras,"wire fields")
        require(set(sig)==TENSORS|SCALARS,"effective signature fields")
        for key in TENSORS:
            dtype=sig[key]["dtype"].removeprefix("torch.")
            expected="uint16" if dtype=="bfloat16" else dtype
            require(data[key].dtype.name==expected and list(data[key].shape)==sig[key]["shape"],key)
        for key in {"raw","canonical"}|extras:
            v=data[key]
            require(v.shape==(8,7) and np.issubdtype(v.dtype,np.floating) and np.isfinite(v).all(),key)
    require(encode(signature_a)==encode(signature_b),"effective arguments")
    for key in sorted(TENSORS|{"raw","canonical"}): identical(a[key],b[key],key)
    if "normalized" in a and "normalized" in b: identical(a["normalized"],b["normalized"],"normalized")

def compare_trials(a,b):
    # Input records are canonicalized by their versioned readers; no intersection of keys.
    for key in ("task","trial","language","initial","start","model_contract","clock","outcome"):
        require(encode(a[key])==encode(b[key]),key)
    for rid,(x,y) in enumerate(zip(a["requests"],b["requests"],strict=True),1):
        require(x["rid"]==y["rid"]==rid and x["target"]==y["target"]==(rid-1)*8,"request order")
        require(set(x["obs"])==set(y["obs"])==OBS,"observation fields")
        for key in OBS: identical(x["obs"][key],y["obs"][key],key)
        wire(x["payload"],y["payload"],schema_a=a["wire_schema"],schema_b=b["wire_schema"],
             signature_a=x["signature"],signature_b=y["signature"])
    for n,(x,y) in enumerate(zip(a["actions"],b["actions"],strict=True)):
        for action in (x,y):
            require((action["start_n"],action["rid"],action["index"])==(n,n//8+1,n%8),"action identity")
        identical(x["canonical"],y["canonical"],"applied")
        for key in ("before","after","ticks","success"):
            require(encode(x[key])==encode(y[key]),key)

def ninth(actions,chunk,policy,terminal):
    require(policy in ("fifo","align12"),"policy")
    require(terminal["applied"]==len(actions) and len(actions)>0,"action count")
    if len(actions)<9:
        require(terminal["reason"]=="success" and actions[-1]["success"] is True,"early termination")
        return "N/A"
    a=actions[8]
    i=4 if policy=="align12" else 0
    require((a["start_n"],a["end_n"],a["rid"],a["index"])==(8,9,2,i),"action9 index")
    require(chunk.shape==(12,7),"H12")
    identical(a["action"],chunk[i],"action9 command")
    return "PASS"

def canonical(model,native,k):
    if model=="gr00t_n16":
        keys=["action."+key for key in ("x","y","z","roll","pitch","yaw","gripper")]
        require(all(np.asarray(native[key]).shape==(1,k,1) for key in keys),"GR00T component shape")
        values=np.concatenate([native[key][0] for key in keys],axis=-1).astype(float)
        values[:,-1]=-np.sign(2*values[:,-1]-1)
    elif model in ("pi05","cosmos_policy"):
        values=np.asarray(native["actions"])
        if model=="cosmos_policy" and values.shape==(1,k,7): values=values[0]
    else: raise ValueError("unknown native schema")
    require(values.shape==(k,7) and np.isfinite(values).all(),"native horizon/finite")
    return np.asarray(values,dtype=np.float64)
