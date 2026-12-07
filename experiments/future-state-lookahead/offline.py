"""Re-infer all reached D targets in a separate, supervised model session."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
from run_future import HERE,REPO,SHORT,child,job,monitor,idle,port_open
from contract import verify_manifest
from evidence import check,read_arrays,same
from gate_future import validated
from run_episode import ModelClient


def differences(a,b):
    diff=a-b
    def metrics(x):return dict(mae=np.abs(x).mean(axis=1).tolist(),rmse=np.sqrt((x*x).mean(axis=1)).tolist())
    return dict(translation=metrics(diff[:,:3]),rotation=metrics(diff[:,3:6]),rotation_abs=np.abs(diff[:,3:6]).tolist(),
                gripper_abs=np.abs(diff[:,6]).tolist())


def replay(root,output,server):
    pl=json.loads((root/'plan.json').read_text())
    for cell in pl['cells']:
        name='task{task}-trial{trial}'.format(**cell)
        episode=validated(root/(name+'.json'))
        dest=output/name
        (dest/'trace').mkdir(parents=True)
        policy=ModelClient(SimpleNamespace(server=server,config=pl,output=dest,url='ws://127.0.0.1:8765'))
        cfg=json.loads((episode/'configuration.json').read_text())
        try:
            check(policy.md['server_instance']!=cfg['policy_metadata']['server_instance'],'reuse of online server')
            events=[json.loads(x) for x in (episode/'events.jsonl').read_text().splitlines()]
            installed={e['rid'] for e in events if e['kind']=='install'}
            for e in events:
                if e['kind']!='model_request' or e['rid']==1 or e['rid'] not in installed: continue
                def infer(key):
                    raw,cmd,_,path=policy.predict(read_arrays(episode,key),cfg['language'])
                    return dict(raw=raw,canonical=cmd),path
                pred,rp=infer(e['origin'])
                check(same(pred,read_arrays(episode,f"chunk-{e['rid']}")),'offline prediction differs from online')
                true,rt=infer(f"true-{e['target']}")
                metrics={k:differences(pred[k],true[k]) for k in pred}
                closed=[np.flatnonzero(x['canonical'][:,6]>0) for x in (pred,true)]
                row=dict(rid=e['rid'],target=e['target'],predicted_wire=rp,true_wire=rt,metrics=metrics,
                         gripper_disagreement=(pred['canonical'][:,6]!=true['canonical'][:,6]).tolist(),
                         first_close_index=[int(v[0])+1 if len(v) else None for v in closed])
                (dest/f"{e['rid']:04}.json").write_text(json.dumps(row,allow_nan=False))
        finally:policy.worker.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--base',type=Path,default=Path.home()/'vla-reproduction')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--gpu-authorized',action='store_true')
    p.add_argument('--worker-server',type=Path,help=argparse.SUPPRESS)
    a=p.parse_args()
    pl=json.loads((a.run/'plan.json').read_text())
    check(pl['predictor']=='gain_mismatch','expected D run')
    print(json.dumps(dict(mode='offline',condition=pl['delta'],cells=pl['cells'],coverage='all installed forecasts')))
    if a.execute:
        check(a.gpu_authorized and os.environ.get('CUDA_VISIBLE_DEVICES')=='0','GPU0 authorization required')
        if a.worker_server:
            replay(a.run,a.output,a.worker_server)
        else:
            import subprocess
            check(subprocess.check_output(['git','-C',REPO,'rev-parse','HEAD'],text=True).strip()==pl['git_sha'],'revision differs')
            verify_manifest(pl)
            sys.path.insert(0,str(REPO/'experiments/h100-4patterns'))
            import run_sweep as core
            idle(core)
            check(not port_open(),'busy port')
            a.output.mkdir(parents=True)
            (a.output/'source.json').write_text(json.dumps(pl,indent=2))
            server=a.output.resolve()/'model'
            env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(REPO/'openvla-oft',REPO/'LIBERO'))),
                     HF_HOME=str(a.base/'h100-state/huggingface'),PYTHONHASHSEED='7')
            with child([a.base/'.venv-oft-h100/bin/python',SHORT/'serve.py','--manifest',pl['manifest'],'--plan',a.run.resolve()/'plan.json',
                        '--gpu-authorized','--precision','bf16','--port','8765','--output-dir',server],dict(env,MUJOCO_GL='glfw'),a.output/'server.log',core) as srv:
                deadline=time.monotonic()+900
                while not ((server/'policy_metadata.json').exists() and port_open()):
                    monitor(core,[srv])
                    check(srv.poll() is None and time.monotonic()<deadline,'offline startup failed')
                    time.sleep(1)
                job([a.base/'.venv-libero-h100/bin/python',HERE/'offline.py',a.run.resolve(),'--output',a.output.resolve(),
                     '--execute','--gpu-authorized','--worker-server',server],env,a.output/'offline.log',core,srv)
