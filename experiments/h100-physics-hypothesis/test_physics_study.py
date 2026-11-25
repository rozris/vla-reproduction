"""CPU integration tests using the evaluator's actual queue/clock/actuation APIs.
No CUDA, LIBERO assets or model download required. Run with the built overlay
at the front of PYTHONPATH. Fake environment is not real MuJoCo validation.
"""
from __future__ import annotations
import csv
import json
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS
from time import perf_counter
import numpy as np
from beyond_eval.physics_hypothesis_controller import run_episode, grid, slot_steps
from beyond_eval.policy_types import Prediction
from run_physics_study import audit, csv_out


class Controller:
    def __init__(self):
        self.goal_pos=np.zeros(3);self.goal_ori=np.eye(3)
    def set_goal(self, action):
        self.goal_pos=np.array(action[:3])

class Observable:
    def __init__(self,sensor):self._sensor=sensor
    def is_enabled(self):return True

class FakeEnv:
    model_timestep=.002
    def __init__(self,mode,success_after=None):
        self.control_timestep=.05 if mode=='native50' else .002
        self.env=self;self.horizon=1000;self.done=False
        self.controller=Controller();self.robots=[NS(controller=self.controller)]
        self.sim=NS(data=NS(time=0.,qpos=np.zeros(3),qvel=np.zeros(3)))
        self.success_after=success_after
        self.history=[]
        self._observables={'agentview_image':Observable(lambda _:np.full((4,4,3), (len(self.history)%251)+1,dtype=np.uint8))}
    def modify_observable(self,**kw):pass
    def _get_observations(self,force_update=False):return self.obs()
    def reset(self):
        self.sim.data.time=0.;self.sim.data.qpos[:]=0.;self.sim.data.qvel[:]=0.;self.done=False
        self.history=[]
    def obs(self):
        return {'agentview_image':self._observables['agentview_image']._sensor({}), 'robot0_eef_pos':self.sim.data.qpos.copy(),'robot0_gripper_qpos':np.zeros(2)}
    def set_init_state(self,initial):return self.obs()
    def step(self,action):
        self.controller.set_goal(action)
        self.history.append(list(action))
        self.sim.data.time+=self.control_timestep
        self.sim.data.qvel[:]=self.controller.goal_pos
        self.sim.data.qpos[:]+=self.sim.data.qvel*self.control_timestep
        self.done=len(self.history)>=self.horizon
        success=self.success_after is not None and self.sim.data.time>=.5+self.success_after-1e-8
        return self.obs(),0.,success,{}

class Worker:
    def __init__(self):self.n=0
    def submit(self,obs,task,captured):
        self.n+=1;now=perf_counter()
        a=np.tile([.02,0,0,0,0,0,-1.],(8,1))
        f=Future();f.set_result(Prediction(a,captured,now,now,now,self.n,server_inference_ms=1.0));return f


def execute(mode,p=.1,period=192.707,rtt=128.471,stall='advance',budget='control',max_steps=35,success_after=None,sync=False,observation_mode='all_ticks'):
    env=FakeEnv(mode,success_after)
    s=NS(timeline='virtual_event',prefetch_timing='boundary_before_dispatch',hold_between='hold_target',hold_stall='zero_delta',
         observation_mode=observation_mode,save_video=False,physics_mode=mode,period_ms=period,chunk_size=8,
         stabilize_steps=round(.5/env.control_timestep),max_action_steps=max_steps,physics_budget=budget,max_control_slots=880,
         warmup_inferences=2,mode='sync' if sync else 'async',overlap=p,stall_physics=stall,
         sensor_latency_ms=2.,extra_transport_ms=0.,fixed_rtt_ms=rtt)
    e,r,a=run_episode(env,np.zeros(3),'test',NS(model_family='remote_libero'),Worker(),256,s,Path('unused'))
    assert env.horizon==1000
    return e,r,a


def audit_fixture(root,e,r,a,mode,period,p,rtt=128.471,stall='advance',budget='control',max_steps=35,sync=False):
    cfg={'implementation_stage':'physics_hypothesis_v1_two_clocks','physics_mode':mode,'mode':'sync' if sync else 'async','hold_between':'hold_target','hold_stall':'zero_delta',
         'stall_physics':stall,'physics_budget':budget,'chunk_size':8,'env_step_ms':50 if mode=='native50' else 2,'seed':7,'task_id':0,'warmup_inferences':2,'sensor_latency_ms':2,'extra_transport_ms':0,'stabilize_steps':10 if mode=='native50' else 250,
         'control_period_ms':period,'overlap':p,'max_steps':max_steps,'fixed_rtt_ms':rtt,'policy_metadata':{'precision':'bf16','load_in_4bit':False,'compile_mode':'off'}}
    (root/'configuration.json').write_text(json.dumps(cfg))
    for name,rs in [('episodes.csv',[e]),('inference_requests.csv',r),('action_trace.csv',a)]:
        csv_out(root/name,[dict(task_id=0,trial=0,**v) for v in rs])
    expected={'physics_mode':mode,'period_ms':period,'mode':'sync' if sync else 'async','hold_stall':'zero_delta','stall_physics':stall,'budget':budget,'task':0,'trials':1,'fixed_rtt_ms':rtt,'compile_mode':'off','overlap':p,'max_steps':max_steps}
    return audit(root,expected)


class TestPhysics(unittest.TestCase):
    def test_nine_conditions_and_audit(self):
        for pct in (.1,.25,.5):
            p=1.5*128.471/np.ceil(8*pct)
            outputs={}
            for mode in ('continuous2','fixed2_50','native50'):
                with self.subTest(pct=pct,mode=mode):
                    e,r,a=execute(mode,pct,p)
                    with tempfile.TemporaryDirectory() as tmp:audit_fixture(Path(tmp),e,r,a,mode,p,pct)
                    outputs[mode]=(e,r,a)
                    for row in a:
                        if mode!='continuous2':self.assertAlmostEqual(row['physical_advance_ms'],50,places=5)
                    # The fixed-latency clock and FIFO must not change across modes.
                    self.assertEqual([(x['source'],x['slot_index']) for x in a],[(x['source'],x['slot_index']) for x in outputs['continuous2'][2]])
            self.assertAlmostEqual(outputs['fixed2_50'][0]['simulation_sec'],outputs['native50'][0]['simulation_sec'],places=6)
    def test_staleness_directions(self):
        continuous=[];fixed=[]
        for pct in (.1,.25,.5):
            period=1.5*128.471/np.ceil(8*pct)
            continuous.append(execute('continuous2',pct,period)[0]['mean_physical_staleness_ms'])
            fixed.append(execute('native50',pct,period)[0]['mean_physical_staleness_ms'])
        self.assertGreater(continuous[0],continuous[1]);self.assertGreater(continuous[1],continuous[2])
        self.assertLess(fixed[0],fixed[1]);self.assertLess(fixed[1],fixed[2])
    def test_freeze_wait(self):
        e,r,a=execute('native50',stall='freeze')
        self.assertTrue(any(x['source']=='hold' for x in a))
        self.assertTrue(all(x['actual_env_steps']==0 for x in a if x['source']=='hold'))
        with tempfile.TemporaryDirectory() as tmp:audit_fixture(Path(tmp),e,r,a,'native50',192.707,.1,stall='freeze')
    def test_policy_budget(self):
        e,r,a=execute('continuous2',budget='policy',max_steps=17,sync=True,period=50)
        self.assertEqual(e['policy_actions'],17);self.assertGreater(e['control_opportunities'],17)
        self.assertEqual(e['termination_reason'],'policy_budget')
        with tempfile.TemporaryDirectory() as tmp:audit_fixture(Path(tmp),e,r,a,'continuous2',50,.1,budget='policy',max_steps=17,sync=True)
    def test_terminal_partial_physics(self):
        e,r,a=execute('continuous2',success_after=.21)
        self.assertTrue(e['success']);self.assertLess(a[-1]['actual_env_steps'],a[-1]['planned_env_steps'])
        with tempfile.TemporaryDirectory() as tmp:audit_fixture(Path(tmp),e,r,a,'continuous2',192.707,.1)
    def test_tamper_physical_clock_fails(self):
        e,r,a=execute('native50');a[1]['physics_end_s']+=.01
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,'audit failed'):audit_fixture(Path(tmp),e,r,a,'native50',192.707,.1)
    def test_tamper_request_readiness_fails(self):
        e,r,a=execute('fixed2_50');r[0]['virtual_ready_sim_s']+=1.
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,'audit failed'):audit_fixture(Path(tmp),e,r,a,'fixed2_50',192.707,.1)
    def test_native_camera_path_and_frozen_stalls(self):
        for mode in ('continuous2','fixed2_50','native50'):
            e,r,a=execute(mode,p=.25,period=96.354,stall='freeze',observation_mode='native_on_request')
            self.assertGreater(len(r),2)
            # Native camera should not be consumed before armed; requests are
            # equivalent to all-ticks snapshots at dispatch boundaries.
            x,y,z=execute(mode,p=.25,period=96.354,stall='freeze')
            self.assertEqual([v['observation_sha256'] for v in r],[v['observation_sha256'] for v in y])
    def test_grid_quantization(self):
        self.assertAlmostEqual(grid(.04817675),.05);self.assertEqual(slot_steps('native50',.048,.05,is_policy=True,stall_physics='advance'),1)

if __name__=='__main__':unittest.main(verbosity=2)
