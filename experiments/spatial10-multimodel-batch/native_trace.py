"""Model-process boundary recorder. A call records exactly one official policy evaluation."""
from pathlib import Path
from time import perf_counter
import numpy as np
from evidence import canonical
from batch import output
from inventory import sha


def save(path,arrays):
    with path.open("xb") as f:np.savez_compressed(f,**arrays)
    return sha(path)


class Recorder:
    def __init__(self,folder,model,k,context,rng_state,synchronize=None):
        self.folder=Path(folder)
        self.folder.mkdir()
        self.model=model;self.k=k;self.context=context
        self.rng_state=rng_state;self.sync=synchronize
        self.count=0

    def call(self,obs,language,prepare,invoke,convert):
        self.count+=1
        warm=self.count<=2
        start=perf_counter()
        wire={"wire/"+k:np.asarray(v).copy() for k,v in obs.items()}
        args=prepare(obs,language)
        captures={}
        for key,value in args.items():
            arr=np.asarray(value)
            if arr.dtype.hasobject:raise ValueError(f"unrecorded structured input {key}")
            captures["input/"+key]=arr.copy()
        preprocessed=perf_counter()
        before=self.rng_state()
        if self.sync:self.sync()
        api_start=perf_counter()
        native=invoke(args)
        if self.sync:self.sync()
        api_end=perf_counter()
        after=self.rng_state()
        native_copy={"native/"+k:np.asarray(v).copy() for k,v in native.items()}
        result=convert(native)
        if result.shape!=(self.k,7) or not np.isfinite(result).all():
            raise ValueError("model contract: native horizon/action")
        arrays={**captures,**wire,**native_copy,"canonical":result}
        if any(np.asarray(v).dtype.hasobject for v in arrays.values()):
            raise ValueError("native trace contains non-array data")
        name=f"{self.count:05d}"
        payload=self.folder/(name+".npz")
        io_start=perf_counter()
        checksum=save(payload,arrays)
        output(self.folder/(name+".json"),dict(**self.context,model=self.model,sequence=self.count,
               role="warmup" if warm else "policy",ordinal=self.count if warm else self.count-2,
               language=language,before=before,after=after,payload_sha256=checksum,
               preprocess_s=preprocessed-start,server_api_s=api_end-api_start,
               postprocess_s=io_start-api_end,trace_io_s=perf_counter()-io_start,
               internal_noise=None,internal_normalized=None,
               internal_unavailable="official boundary exposes returned actions only",
               model_compute_s=None,model_compute_unavailable="no internal synchronized compute probe"))
        return result


def audit(record,wire,applied_chunk):
    from inventory import read
    from evidence import identical,require
    meta=read(record);path=record.with_suffix(".npz")
    require(sha(path)==meta["payload_sha256"],"native trace checksum")
    with np.load(path,allow_pickle=False) as data:
        require({k[5:] for k in data if k.startswith("wire/")}==set(wire),"wire fields")
        for k,value in wire.items():identical(data["wire/"+k],value,k)
        native={k[7:]:data[k] for k in data if k.startswith("native/")}
        cmd=canonical(meta["model"],native,len(applied_chunk))
        identical(cmd,data["canonical"],"native to canonical")
        identical(cmd,applied_chunk,"canonical to receiver")
