"""Real MuJoCo CPU probe: falling body, constant-speed body, controlled slider.
The controller-shaped adapter tests step/hold mechanics, not LIBERO robot fidelity.
No renderer, torch, model download, CUDA or NVML is used.
"""
from __future__ import annotations
from concurrent.futures import Future
import math
import json
import hashlib
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import mujoco
from common import load_controller,write_csv,write_json,new_output,provenance,PLATFORMS

XML='''<mujoco><option timestep="0.002" gravity="0 0 -9.81" integrator="Euler"/>
<worldbody>
 <body name="fall" pos="0 0 10"><freejoint name="fall_joint"/><geom type="sphere" size="0.02" mass="1" contype="0" conaffinity="0"/></body>
 <body name="mover" pos="0 1 0"><joint name="mover_joint" type="slide" axis="1 0 0" damping="0"/><geom type="sphere" size="0.02" mass="1" contype="0" conaffinity="0"/></body>
 <body name="probe_robot" pos="0 2 0"><joint name="driver_joint" type="slide" axis="1 0 0" damping="0"/><geom type="sphere" size="0.02" mass="1" contype="0" conaffinity="0"/><site name="eef" size="0.01"/></body>
</worldbody><actuator><position joint="driver_joint" kp="40" kv="10"/></actuator></mujoco>'''


class NativeSim:
    def __init__(self,model):self.model=model;self.data=mujoco.MjData(model)
    def step(self):mujoco.mj_step(self.model,self.data)


class Target:
    def __init__(self):self.goal_pos=np.zeros(3);self.goal_ori=np.eye(3)
    def set_goal(self,action):self.goal_pos[0]=self.position+float(action[0])*.02


class ProbeEnv:
    """Only set_goal/hold call boundaries mimic OSC; this is a scalar position servo."""
    def __init__(self,dt):
        self.env=self;self.control_timestep=dt;self.model_timestep=.002
        self.model=mujoco.MjModel.from_xml_string(XML);self.sim=NativeSim(self.model)
        self.target=Target();self.target.position=0.
        self.robots=[SimpleNamespace(controller=self.target,eef_site_id=0)]
        self.obj_body_id={name:mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,name) for name in ('fall','mover')}
        self.horizon=10**8;self.done=False;self.steps=0;self.integrations=0
        self.driver_qpos=self.model.jnt_qposadr[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,'driver_joint')]
        self.mover_dof=self.model.jnt_dofadr[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,'mover_joint')]
        self.reset()
    def reset(self):
        mujoco.mj_resetData(self.model,self.sim.data)
        self.sim.data.qvel[self.mover_dof]=.125
        self.target.goal_pos[:]=0.;self.target.position=0.
        self.steps=self.integrations=0;self.done=False
        mujoco.mj_forward(self.model,self.sim.data)
        return self.observation()
    def initial_state(self):return np.concatenate((self.sim.data.qpos,self.sim.data.qvel))
    def set_init_state(self,state):
        state=np.asarray(state);self.sim.data.qpos[:]=state[:self.model.nq];self.sim.data.qvel[:]=state[self.model.nq:]
        mujoco.mj_forward(self.model,self.sim.data);return self.observation()
    def observation(self):
        q=self.sim.data.qpos;v=self.sim.data.qvel
        return dict(agentview_image=np.zeros((8,8,3),dtype=np.uint8),robot0_eye_in_hand_image=np.zeros((8,8,3),dtype=np.uint8),
            robot0_eef_pos=np.array([q[self.driver_qpos],2.,0.]),robot0_eef_quat=np.array([0.,0.,0.,1.]),
            robot0_eef_velp=np.array([v[-1],0.,0.]),robot0_eef_velr=np.zeros(3),robot0_gripper_qpos=np.zeros(2))
    def step(self,action):
        self.target.position=float(self.sim.data.qpos[self.driver_qpos]);self.target.set_goal(action)
        count=round(self.control_timestep/self.model_timestep)
        for _ in range(count):
            self.sim.data.ctrl[0]=self.target.goal_pos[0]
            self.sim.step();self.integrations+=1
        self.steps+=1
        return self.observation(),0.,False,{}


class FixedChunks:
    """Identical deterministic chunks by request index, no inference or closed-loop policy."""
    def __init__(self):self.n=0
    def submit(self,obs,task,requested):
        from beyond_eval.policy_types import Prediction
        self.n+=1
        values=np.zeros((8,7));values[:,0]=.25*np.sin((np.arange(8)+(self.n-1)*8)/5);values[:,-1]=-1
        f=Future();f.set_result(Prediction(values,requested,requested,requested,requested+.001,self.n));return f


def settings(mode,period,rtt,p=.25,stall='advance',budget='policy',steps=24,cap=200):
    return SimpleNamespace(timeline='virtual_event',prefetch_timing='boundary_before_dispatch',hold_between='hold_target',
        hold_stall='zero_delta',observation_mode='all_ticks',save_video=False,physics_mode=mode,period_ms=period,
        chunk_size=8,stabilize_steps=round(.5/(.05 if mode=='native50' else .002)),max_action_steps=steps,
        physics_budget=budget,max_control_slots=cap,warmup_inferences=0,mode='async',overlap=p,
        sensor_latency_ms=2.,extra_transport_ms=0.,fixed_rtt_ms=rtt,stall_physics=stall)


def replay_case(mode,period,rtt,overlap,stall='advance',steps=24,instrument=True):
    c=load_controller(instrument)
    env=ProbeEnv(c.env_dt_for(mode));initial=env.initial_state()
    result,requests,slots=c.run_episode(env,initial,'scripted replay',SimpleNamespace(model_family='remote_libero'),
       FixedChunks(),8,settings(mode,period,rtt,overlap,stall,steps=steps),Path('/unused'))
    result.update(inference_source='fixed_action_replay',not_closed_loop_success_rate=True)
    return result,requests,slots


def free_motion(out,periods=(20.,50.,100.,200.,400.,800.),slots=10):
    """F1 executes actual mj_step; Stage E grid/slot_steps/actuation are reused."""
    c=load_controller(False)
    from beyond_eval.actuation import step_with_hold
    from telemetry import PhysicsProbe
    rows=[]
    for mode in c.MODES:
      for period in periods:
       for scenario in ('all_policy','stalls_advance','stalls_freeze'):
        env=ProbeEnv(c.env_dt_for(mode));probe=PhysicsProbe(env)
        policy_index=0
        try:
         for i in range(slots):
            start=c.grid(i*period/1000);end=c.grid((i+1)*period/1000)
            policy=scenario=='all_policy' or i not in (0,1,6)
            stall='freeze' if scenario=='stalls_freeze' else 'advance'
            count=c.slot_steps(mode,end-start,env.control_timestep,is_policy=policy,stall_physics=stall)
            before=float(env.sim.data.time);n0=env.integrations;state0=env.initial_state().copy()
            wall0=perf_counter()
            for j in range(count):step_with_hold(env,[.2 if policy else 0.,0,0,0,0,0,-1],None if j==0 else 'hold_target')
            wall1=perf_counter();t=float(env.sim.data.time)
            state=env.initial_state()
            if not policy and stall=='freeze' and not np.array_equal(state,state0):raise AssertionError('freeze changed state')
            # Free joint translation z: actual qpos, not a fabricated time trajectory.
            fall_z=float(env.sim.data.qpos[2]);fall_vz=float(env.sim.data.qvel[2])
            analytic=10.-.5*9.81*t*t
            error=abs(fall_z-analytic);bound=.5*9.81*.002*t+1e-9
            if error>bound:raise AssertionError('gravity integration outside semi-implicit Euler bound')
            if abs(fall_vz+9.81*t)>1e-8:raise AssertionError('actual falling velocity mismatch')
            mover=float(env.sim.data.qpos[7])
            if abs(mover-.125*t)>1e-9:raise AssertionError('actual constant velocity mismatch')
            rows.append(dict(experiment='F1',physics_mode=mode,period_ms=period,scenario=scenario,slot_index=i,
                source='policy' if policy else 'hold',policy_index=policy_index,scheduler_start_s=start,scheduler_end_s=end,
                mujoco_start_s=before,mujoco_end_s=t,physical_advance_s=t-before,physical_scheduler_ratio=(t-before)/(end-start),
                env_step_calls=count,actual_internal_integrations=env.integrations-n0,
                fall_z=fall_z,fall_vz=fall_vz,mover_x=mover,mover_vx=float(env.sim.data.qvel[env.mover_dof]),
                analytic_fall_z=analytic,fall_abs_error=error,euler_error_bound=bound,
                probe_robot_x=float(env.sim.data.qpos[env.driver_qpos]),slot_host_start_s=wall0,slot_host_end_s=wall1))
            policy_index+=int(policy)
        finally:probe.close()
    write_csv(Path(out)/'free_motion.csv',rows)
    return rows


def fixed_replays(out,steps=24):
    all_slots=[];all_requests=[];episodes=[];comparisons=[]
    for period_source in ('table7','eq5_from_printed_rtt','fixed50_scheduler'):
     for platform,config in PLATFORMS.items():
      for p in (10,25,50):
       eq5=1.5*config['rtt_ms']/math.ceil(8*p/100)
       period=(config['periods_ms'][p] if period_source=='table7' else
               50. if period_source=='fixed50_scheduler' else eq5)
       for mode in ('continuous2','fixed2_50','native50'):
        for stall in ('advance','freeze'):
         key=dict(platform=platform,overlap_pct=p,physics_mode=mode,stall_physics=stall,period_source=period_source,
                  period_ms=period,eq5_from_printed_rtt_ms=eq5,table7_period_ms=config['periods_ms'][p],rtt_ms=config['rtt_ms'])
         result,requests,slots=replay_case(mode,period,config['rtt_ms'],p/100,stall,steps)
         episodes.append({**key,**result})
         all_slots.extend({**key,'task_id':0,'trial':0,**s} for s in slots)
         all_requests.extend({**key,'task_id':0,'trial':0,**r} for r in requests)
         points=[json.loads(s['physical_state_before_json'])['eef']['robot0_eef_pos'][0] for s in slots if s['source']=='policy']
         policy_rows=[s for s in slots if s['source']=='policy']
         action_values=np.asarray([json.loads(s['applied_action']) for s in policy_rows],dtype=np.float64)
         comparisons.append({**key,'policy_trajectory':points,'initial_hash':result['initial_state_sha256'],
              'first_chunk_hash':result['first_action_chunk_sha256'],
              'action_sequence_sha256':hashlib.sha256(action_values.tobytes()).hexdigest(),
              'qpos_trajectory':np.asarray([json.loads(s['qpos_after']) for s in policy_rows]),
              'qvel_trajectory':np.asarray([json.loads(s['qvel_after']) for s in policy_rows]),
              'stall_slot_count':result['stalled_control_opportunities'],'physics_sec':result['simulation_sec']})
    invariant=[]
    for source in ('table7','eq5_from_printed_rtt','fixed50_scheduler'):
     for p in (10,25,50):
      for mode in ('continuous2','fixed2_50','native50'):
       for stall in ('advance','freeze'):
        group=[r for r in comparisons if r['period_source']==source and r['overlap_pct']==p and r['physics_mode']==mode and r['stall_physics']==stall]
        a=group[0]
        for b in group[1:]:
         same_shape=len(a['policy_trajectory'])==len(b['policy_trajectory'])
         error=max((abs(x-y) for x,y in zip(a['policy_trajectory'],b['policy_trajectory'])),default=0.) if same_shape else None
         qpos_error=float(np.max(np.abs(a['qpos_trajectory']-b['qpos_trajectory']))) if same_shape else None
         qvel_error=float(np.max(np.abs(a['qvel_trajectory']-b['qvel_trajectory']))) if same_shape else None
         invariant.append(dict(period_source=source,overlap_pct=p,physics_mode=mode,stall_physics=stall,
            platform_a=a['platform'],platform_b=b['platform'],same_initial=a['initial_hash']==b['initial_hash'],
            same_first_chunk=a['first_chunk_hash']==b['first_chunk_hash'],same_stall_count=a['stall_slot_count']==b['stall_slot_count'],
            same_policy_count=same_shape,max_policy_index_position_difference=error,
            same_applied_action_sequence=a['action_sequence_sha256']==b['action_sequence_sha256'],
            max_qpos_component_difference=qpos_error,max_qvel_component_difference=qvel_error,
            invariant=bool(error is not None and max(error,qpos_error,qvel_error)<1e-10
                and a['initial_hash']==b['initial_hash'] and a['action_sequence_sha256']==b['action_sequence_sha256']),
            scope='actual freefall/mover/scalar servo CPU state; does not prove LIBERO invariance'))
    write_csv(Path(out)/'replay_episodes.csv',episodes)
    write_csv(Path(out)/'replay_slots.csv',all_slots);write_csv(Path(out)/'replay_requests.csv',all_requests)
    write_csv(Path(out)/'replay_invariance.csv',invariant)
    return episodes,invariant


def main(argv=None):
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--stage',choices=('F1','F2','both'),default='both');p.add_argument('--policy-steps',type=int,default=24)
    args=p.parse_args(argv)
    if args.policy_steps<8: p.error('policy steps must be >=8')
    out=new_output(args.output_dir)
    write_json(out/'provenance.json',{**provenance(),'mujoco':mujoco.__version__,'numpy':np.__version__,
        'compute_device':'CPU','synthetic_images':True,'sensor_phase_scope':'all_ticks, not LIBERO camera phase validation',
        'servo_scope':'scalar position controller; not a physical Panda/OSC equivalence test'})
    if args.stage in ('F1','both'):free_motion(out)
    if args.stage in ('F2','both'):fixed_replays(out,args.policy_steps)
    print(str(out))

if __name__=='__main__':main()
