"""CPU EGL experiment: keep versus omit the legacy end-of-action camera read (no encoder)."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import random
import sys
import numpy as np
from design import encode
from fifo import evaluate

def run(repo, task, keep):
    sys.path.insert(0,str(repo/"experiments/simplified-time-control"))
    from beyond_eval.environment import create_libero_env
    from libero.libero import benchmark
    from physics import Physics,stabilize
    suite=benchmark.get_benchmark_dict()["libero_spatial"]()
    initial=suite.get_task_init_states(task)[0]
    random.seed(7);np.random.seed(7)
    env,_=create_libero_env(suite.get_task(task),resolution=256)
    h=hashlib.sha256()
    def record(kind,row):
        h.update(kind.encode())
        for k,v in row.items():
            if k=="rtt_s":continue
            if k=="observation":
                for key,t in sorted(v.items()):
                    h.update(encode([key,t.dtype.str,t.shape]));h.update(t.tobytes())
            elif isinstance(v,np.ndarray):
                h.update(encode([k,v.dtype.str,v.shape]));h.update(v.tobytes())
            else:h.update(encode([k,v]))
        h.update(pickle.dumps((random.getstate(),np.random.get_state()),protocol=4))
    try:
        stabilize(env,initial)
        def fixture(obs,rid):
            action=np.zeros((8,7));action[:,:3]=obs["robot0_eef_pos"]*.05
            action[:,0]+=np.arange(8)*.015;action[:,-1]=-1
            return action
        result=evaluate(Physics(env),fixture,record,k=8,p=50,budget=17,extra_capture=keep)
        return dict(sha256=h.hexdigest(),steps=result["n"],requests=result["requests"])
    finally:env.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path);p.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[2])
    a=p.parse_args()
    with a.output.open("x") as f:
        for t in (0,6):
            keep=run(a.repo,t,True);omit=run(a.repo,t,False)
            print(json.dumps(dict(task=t,trial=0,keep=keep,omit=omit,equal=keep==omit)),file=f,flush=True)
            if keep!=omit:raise ValueError("capture path changed the trajectory")
