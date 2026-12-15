"""Endpoint diagnostics for Object only. Preserve the existing control path."""
import numpy as np
from tail_physics import PeriodWorld
from tail_spec import check


class ObjectWorld(PeriodWorld):
    def apply(self,action,q):
        done,details=super().apply(action,q)
        before=self.integration()
        contacts=[name for name,obj in self.core.objects_dict.items()
                  if self.core._check_grasp(self.robot.gripper,obj)]
        success=bool(self.env.check_success())
        check(done==success and np.array_equal(before,self.integration()),"endpoint check changed state or done differs")
        details.update(two_pad_contacts=sorted(contacts),env_done=done,task_success=success,
                       core_done=bool(self.core.done),timestep=self.core.timestep,horizon=self.core.horizon)
        return done,details
