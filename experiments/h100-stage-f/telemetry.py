"""Read actual MuJoCo state and count actual sim.step calls. No clock interpolation."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def state_hash(core):
    return hashlib.sha256(np.concatenate((np.asarray(core.sim.data.qpos),np.asarray(core.sim.data.qvel))).tobytes()).hexdigest()


class PhysicsProbe:
    def __init__(self,core):
        import mujoco
        self.core=core;self.steps=0;self._old=core.sim.step
        self._sim=core.sim
        self._model=getattr(core.sim.model,'_model',core.sim.model)
        self._scratch=mujoco.MjData(self._model)
        self._state_spec=mujoco.mjtState.mjSTATE_INTEGRATION
        self._state=np.empty(mujoco.mj_stateSize(self._model,self._state_spec))
        self._had='step' in vars(core.sim);self._override=vars(core.sim).get('step')
        def counted(*args,**kwargs):
            before=float(core.sim.data.time)
            result=self._old(*args,**kwargs)
            after=float(core.sim.data.time)
            if not math.isclose(after-before,float(core.model_timestep),abs_tol=2e-7):
                raise RuntimeError('sim.step did not advance exactly one model timestep')
            self.steps+=1
            return result
        # Fails closed on an unsupported simulation wrapper.
        core.sim.step=counted

    def snapshot(self,obs):
        import mujoco
        sim=self.core.sim
        model=getattr(sim.model,'_model',sim.model)
        data=getattr(sim.data,'_data',sim.data)
        # mj_step may leave derived xpos/site data at the preceding integration
        # phase. Compute boundary kinematics in a SEPARATE data buffer, preserving
        # the running simulation and its native sensor phase/state exactly.
        mujoco.mj_getState(model,data,self._state,self._state_spec)
        if not np.isfinite(self._state).all():raise RuntimeError('Non-finite MuJoCo integration state')
        mujoco.mj_setState(model,self._scratch,self._state,self._state_spec)
        mujoco.mj_forward(model,self._scratch)
        boundary=self._scratch
        objects={}
        ids=getattr(self.core,'obj_body_id',{})
        for name,body_id in ids.items():
            body_id=int(body_id); velocity=np.empty(6)
            mujoco.mj_objectVelocity(model,boundary,mujoco.mjtObj.mjOBJ_BODY,body_id,velocity,0)
            objects[str(name)]={'position':boundary.xpos[body_id].copy().tolist(),
                'quaternion_wxyz':boundary.xquat[body_id].copy().tolist(),
                'angular_velocity_world':velocity[:3].tolist(),'linear_velocity_world':velocity[3:].tolist()}
        # EEF sensors are logged as sensors; absent values stay null, never invented.
        eef={key:np.asarray(obs[key]).reshape(-1).tolist() if key in obs else None for key in
             ('robot0_eef_pos','robot0_eef_quat','robot0_eef_velp','robot0_eef_velr')}
        robots=getattr(self.core,'robots',())
        site=getattr(robots[0],'eef_site_id',None) if robots else None
        if isinstance(site,dict):site=site.get('right')
        if site is not None:
            velocity=np.empty(6)
            mujoco.mj_objectVelocity(model,boundary,mujoco.mjtObj.mjOBJ_SITE,int(site),velocity,0)
            quat=np.empty(4);mujoco.mju_mat2Quat(quat,boundary.site_xmat[int(site)])
            eef['measured_site_position_world']=boundary.site_xpos[int(site)].tolist()
            eef['measured_site_quaternion_wxyz']=quat.tolist()
            eef['measured_site_linear_velocity_world']=velocity[3:].tolist()
            eef['measured_site_angular_velocity_world']=velocity[:3].tolist()
        return {'sim_time':float(data.time),'integrations_total':self.steps,
                'state_sha256':hashlib.sha256(self._state.tobytes()).hexdigest(),
                'mechanical_state_sha256':state_hash(self.core),
                'eef':eef,'objects':objects,'objects_available':bool(ids),
                'boundary_kinematics':'mj_forward on separate copied state; native sensor fields separately labeled'}

    def close(self):
        if self._had:self._sim.step=self._override
        else:del self._sim.step
