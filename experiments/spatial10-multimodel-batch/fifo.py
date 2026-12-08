"""Sequential host / zero virtual RTT. Native step is the only physics advance."""
from time import perf_counter
import numpy as np

def evaluate(world,predict,record,*,k,p,budget=220,extra_capture=False):
    if k not in (8,10,16) or p not in (0,10,25,50) or not 1<=budget<=220:
        raise ValueError("unregistered FIFO")
    lead=(k*p+99)//100
    n=rid=0
    def issue():
        nonlocal rid
        rid+=1
        obs=world.capture()
        start=perf_counter()
        output=np.asarray(predict(obs,rid))
        elapsed=perf_counter()-start
        if output.shape!=(k,7) or not np.issubdtype(output.dtype,np.floating) or not np.isfinite(output).all():
            raise ValueError("invalid canonical chunk")
        output=output.copy()
        record("request",dict(n=n,rid=rid,observation=obs,canonical=output.copy(),rtt_s=elapsed))
        record("ready",dict(n=n,rid=rid))
        return rid,n,output
    active=issue()
    while True:
        current,capture,chunk=active
        record("install",dict(n=n,rid=current))
        pending=None
        for index,action in enumerate(chunk):
            if lead and index==k-lead: pending=issue()
            before=world.telemetry()
            record("action_begin",dict(n=n,rid=current,index=index,action=action.copy(),
                   source_age_ms=(n-capture)*50,error_ms=(n-capture-index)*50,state=before))
            t=world.elapsed()
            success=bool(world.step(action.copy()))
            n+=1
            if world.last_ticks!=25 or abs(world.elapsed()-t-.05)>2e-7:
                raise ValueError("native50 clock")
            record("action_end",dict(n=n,ticks=25,state=world.telemetry(),success=success))
            if extra_capture: world.capture()
            if success or n==budget:
                result=dict(n=n,success=success,reason="success" if success else "policy_budget",
                            remaining=k-index-1,pending=pending[0] if pending else None,requests=rid)
                record("terminal",result)
                return result
        active=pending if pending else issue()
