#!/usr/bin/env python3
"""GPU-free control contract test using the pinned actual ActionQueue and clock.

Checks K=8, p=10/25/50% prefetch thresholds, no dropped old-chunk
actions, successive dispatches separated by calibrated delta-t
(rounded to 2ms MuJoCo ticks), and 8*delta-t chunk interval.
"""
import json, math, sys
from pathlib import Path
from statistics import mean

BASE=Path("/home/natsuki/vla-reproduction")
ROOT=BASE/"vla-reproduction-h100-port"/"openvla-oft"
if not ROOT.is_dir():
    raise SystemExit("Missing pinned repository: "+str(ROOT))
sys.path.insert(0,str(ROOT))
import numpy as np
from beyond_eval.action_queue import ActionQueue
from beyond_eval.policy_types import Prediction
from beyond_eval.virtual_timebase import VirtualControlClock

def prediction(req_id,start):
    a=np.zeros((8,7),dtype=float)
    a[:,0]=np.arange(start,start+8)
    return Prediction(a,0,0,0,.1,req_id)
def check_case(period_ms,p):
    clock=VirtualControlClock(period_ms/1000,.002)
    q=ActionQueue("async",p,8)
    assert q.wants_request()
    q.mark_requested()
    q.complete(prediction(1,1))
    expected_trigger=8-math.ceil(8*p)
    trigger=None
    first_times=[]
    for index in range(8):
        t=math.ceil((clock.next_deadline_s-1e-10)/.002)*.002
        assert clock.due(t)
        if q.wants_request():
            assert trigger is None, "duplicate prefetch"
            trigger=index
            q.mark_requested()
            q.complete(prediction(2,101))
        cmd=q.pop()
        assert cmd.source=="policy" and cmd.request_id==1, "lost old chunk"
        assert float(cmd.values[0])==index+1
        clock.pop(t)
        first_times.append(t)
    assert trigger==expected_trigger,(trigger,expected_trigger,p)
    t=math.ceil((clock.next_deadline_s-1e-10)/.002)*.002
    assert q.pending is not None
    cmd=q.pop()
    assert cmd.source=="policy" and cmd.request_id==2
    assert float(cmd.values[0])==101
    intervals=[(b-a)*1000 for a,b in zip(first_times,first_times[1:])]
    for value in intervals:
        assert abs(value-period_ms)<=2.02,(value,period_ms)
    chunk_ms=(t-first_times[0])*1000
    assert abs(chunk_ms-8*period_ms)<=2.02,(chunk_ms,period_ms)
    return {"p":p,"period_ms":period_ms,"threshold_remaining_actions":math.ceil(8*p),
            "prefetch_before_action_index_zero_based":trigger,
            "first_chunk_actions":8,"next_chunk_first_action":int(cmd.values[0]),
            "mean_intra_chunk_interval_ms":round(mean(intervals),6),
            "chunk_to_next_start_ms":round(chunk_ms,6)}
def main():
    cases=[]
    for p,paper in [(0.1,223.0),(0.25,111.5),(0.5,55.8)]:
        cases.append(check_case(paper,p))
        cases.append(check_case(1.5*132.51/math.ceil(8*p),p))
    print(json.dumps({"pass":True,"tests":len(cases),"cases":cases},
                     indent=2,ensure_ascii=False))
if __name__=="__main__":main()
