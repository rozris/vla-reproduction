"""Real LIBERO smoke of the virtual controller with scripted actions, no VLA.

Run from openvla-oft:
  python -m beyond_eval.tests.integration_libero_smoke --output-dir /tmp/libero-smoke

Only policy preprocessing/action adapters are replaced with identities. Physics,
OSC, native camera sampling, queueing and timestamp audit run their real code.
Requires an installed LIBERO/robosuite/MuJoCo environment and working GL backend.
"""
import json,sys,types,csv,time
from pathlib import Path
from concurrent.futures import Future
import numpy as np
from libero.libero import benchmark
from beyond_eval.environment import create_libero_env
from beyond_eval.policy_types import Prediction
from beyond_eval.verify_virtual_timing import check
lu=types.ModuleType('experiments.robot.libero.libero_utils')
lu.get_libero_dummy_action=lambda family:[0,0,0,0,0,0,-1]
lu.get_libero_image=lambda obs:obs['agentview_image']
ev=types.ModuleType('experiments.robot.libero.run_libero_eval')
ev.prepare_observation=lambda obs,size:(obs,None)
ev.process_action=lambda action,family:np.asarray(action)
sys.modules[lu.__name__]=lu;sys.modules[ev.__name__]=ev
from beyond_eval.virtual_controller import run_episode_virtual
class Worker:
 def __init__(self): self.id=0;self.images=0
 def submit(self,obs,desc,captured):
  for key in ('agentview_image','robot0_eye_in_hand_image'):
   assert np.any(obs[key]),f'Blank image: {key}'
   self.images+=1
  self.id+=1;t=time.perf_counter();time.sleep(.01);end=time.perf_counter()
  future=Future();future.set_result(Prediction(np.tile([.05,0,0,0,0,0,-1],(8,1)),captured,t,t,end,self.id));return future
suite=benchmark.get_benchmark_dict()['libero_spatial']();task=suite.get_task(0)
env,_=create_libero_env(task,resolution=64,env_step_ms=10)
worker=Worker()
settings=types.SimpleNamespace(mode='async',overlap=.25,period_ms=100.,chunk_size=8,max_action_steps=200,stabilize_steps=50,save_video=False,step_budget='env',observation_mode='native_on_request',warmup_inferences=0,sensor_latency_ms=2.,extra_transport_ms=0.,env_horizon_policy='extend',hold_between='hold_target',hold_stall='hold_target',prefetch_timing='boundary_before_dispatch')
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
out=args.output_dir
if out.exists() and any(out.iterdir()): parser.error('Use a new empty output directory')
out.mkdir(parents=True,exist_ok=True)
try:
 result,requests,actions=run_episode_virtual(env,suite.get_task_init_states(0)[0],task.language,types.SimpleNamespace(model_family='openvla'),worker,64,settings,out/'unused.mp4')
finally: env.close()
for name,records in [('episodes.csv',[result]),('inference_requests.csv',requests),('action_trace.csv',actions)]:
 records=[dict(task_id=0,trial=0,**r) for r in records]
 with (out/name).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
(out/'configuration.json').write_text(json.dumps(dict(timeline='virtual_event',control_semantics_version=2)))
audit=check(out)
summary=dict(scope='Real LIBERO Spatial task0 with scripted nonzero processed actions, no VLA; native_on_request',audit=audit,images_checked_nonzero=worker.images,physics_steps=result['physics_steps'],interstitial_hold_target_ticks=result['interstitial_hold_target_ticks'],stall_hold_target_ticks=result['stall_hold_target_ticks'])
summary['audit'].pop('directory',None)
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
assert audit['pass']
