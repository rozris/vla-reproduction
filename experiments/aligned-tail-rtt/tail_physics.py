"""Reconfigure only after the original native50 stabilization has finished."""
import math
from unittest.mock import patch
from tail_spec import TICK, check
from physics import Physics


class PeriodWorld(Physics):
    def __init__(self, env, ticks):
        super().__init__(env)
        check(type(ticks) is int and ticks>0, "invalid period")
        self.q = ticks
        dt = ticks*TICK/1e9
        freq = 1/dt
        ctrl = self.robot.controller
        check(getattr(ctrl,"interpolator_pos",None) is None and
              getattr(ctrl,"interpolator_ori",None) is None and ctrl.control_freq==20,
              "unreviewed OSC interpolation or frequency")
        self.core.control_freq = self.robot.control_freq = ctrl.control_freq = freq
        self.robot.controller_config["policy_freq"] = freq
        # robosuite 1.4.1 truncates int(dt/h); avoid losing one tick to binary rounding.
        if int(dt/self.core.model_timestep)<ticks:
            dt = math.nextafter(dt,math.inf)
        self.core.control_timestep = dt
        self.control_origin = self.core.cur_time
        self.actions = 0

    def snapshot(self):
        # Read endpoint kinematics only on the same scratch MjData used by capture.
        before, data = self.synchronized_data()
        site = self.robot.eef_site_id
        fields = dict(qpos=data.qpos, qvel=data.qvel, eef=data.site_xpos[site],
                      eef_rotation=data.site_xmat[site], gripper=data.qpos[self.robot._ref_gripper_joint_pos_indexes])
        for name, idx in self.objects.items():
            fields["object/"+name+"/pos"] = data.xpos[idx]
            fields["object/"+name+"/quat"] = data.xquat[idx]
        import numpy as np
        check(np.array_equal(before,self.integration()),"telemetry changed live state")
        check(all(x.dtype==np.float64 and np.isfinite(x).all() for x in fields.values()),"state dtype/value")
        return {k:v.tolist() for k,v in fields.items()}

    def apply(self, action, q):
        ctrl = self.robot.controller
        dt = self.core.control_timestep
        check(q==self.q==int(dt/self.core.model_timestep) and self.model.opt.timestep==0.002
              and self.core.control_freq==ctrl.control_freq==self.robot.control_freq==
              self.robot.controller_config["policy_freq"]==1/(q*TICK/1e9),"control period changed")
        counters = dict(ticks=0,goals=0,commands=0)
        original_step, original_goal, original_control = self.sim.step,ctrl.set_goal,self.robot.control

        def count_step():
            before = self.data.time
            original_step()
            check(abs(self.data.time-before-.002)<1e-9,"integration step")
            counters["ticks"] += 1

        def goal(*args,**kwargs):
            check(counters["ticks"]==0,"goal updated after first tick")
            counters["goals"] += 1
            return original_goal(*args,**kwargs)

        def control(action,policy_step=False):
            if policy_step:
                counters["commands"] += 1
            return original_control(action,policy_step=policy_step)

        before = self.data.time
        with patch.object(self.sim,"step",count_step), patch.object(ctrl,"set_goal",goal), \
             patch.object(self.robot,"control",control):
            _,_,success,_ = self.env.step(action)
        self.actions += 1
        elapsed = round(self.elapsed()*1e9)
        check(counters==dict(ticks=q,commands=1,goals=1) and (not self.core.done or success)
              and abs(elapsed-self.actions*q*TICK)<=200 and
              abs((self.core.cur_time-self.control_origin)*1e9-elapsed)<=200,"control/physics divergence")
        return bool(success), dict(**counters,delta_ns=round((self.data.time-before)*1e9),elapsed_ns=elapsed,state=self.snapshot())
