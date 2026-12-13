"""Two genuine independent worker loads, with the same archived observations and seed order."""
from pathlib import Path
import uuid
import numpy as np
import paths
from inventory import read
from batch import output
from design import sampling,digest
from native_trace import save
from evidence import identical,require,canonical
from episode import rpc
from local_runtime import assets


def fixed_probe(profile,home):
    from runtime import server
    cfg=read(profile)
    assets(cfg["fixed_inputs"])
    for attempt in ("A","B"):
        with server(profile,home) as (ch,instance):
            for task in (0,6):
                item=cfg["fixed_inputs"][str(task)]
                old=read(item["configuration.json"]["path"])
                cond=dict(old["conditions"],model="gr00t_n16",H=16,K=16,L=0,p=0)
                require(cond["task"]==task and cond["trial"]==0,"fixed observation identity")
                pins=cfg["contract_sha256"]
                cond["normalization"]=pins["normalization"]
                cond["sampling"]=sampling(cond,cond["initial"],pins["checkpoint"],pins["sampling"])
                ep=home/f"fixed-{attempt}-{task}";ep.mkdir()
                config=dict(conditions=cond,phase="official-sync",language=old["language"],model="gr00t_n16",
                            cell_id=digest(cond),attempt_id=uuid.uuid4().hex,server_instance=instance)
                config.update(rpc(ch,command="begin",episode=str(ep),config=config))
                output(ep/"configuration.json",config)
                with np.load(item["sent-00001.npz"]["path"],allow_pickle=False) as z:obs=dict(z)
                for seq in range(1,4):
                    name=f"{seq:05d}"
                    save(ep/f"sent-{name}.npz",obs)
                    reply=rpc(ch,command="predict")
                    require(reply["sequence"]==seq and reply["instance"]==instance,"fixed receipt")
                    save(ep/f"received-{name}.npz",dict(canonical=np.asarray(reply["canonical"])))
                    from gr00t_contract import audit_request
                    audit_request(ep,seq)
                    with np.load(ep/"model"/(name+".npz")) as z:
                        native={k[7:]:z[k] for k in z if k.startswith("native/")}
                        identical(canonical("gr00t_n16",native,16),reply["canonical"],"fixed native result")
                        if attempt=="B":
                            first=home/f"fixed-A-{task}"
                            with np.load(first/"model"/(name+".npz")) as a:
                                require(set(a)==set(z),"fixed fields")
                                for k in a:identical(a[k],z[k],k)
                            r,s=(read(x/"model"/(name+".json")) for x in (first,ep))
                            require(r["server_instance"]!=s["server_instance"] and
                                    all(r[k]==s[k] for k in ("before","after","group","ordinal","role")),"fixed RNG")
                            require(read(first/f"gr00t-{seq:05d}.json")==read(ep/f"gr00t-{seq:05d}.json"),"fixed tensors")
    output(home/"fixed-ab.json",dict(status="PASS",tasks=[0,6],compared_requests=6))
