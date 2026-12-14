"""CPU software-rendered integration test. No model or policy measurements."""
import numpy as np
from tail_physics import PeriodWorld
from physics import stabilize
from libero.libero import benchmark
from beyond_eval.environment import create_libero_env
from tail_spec import check, SUITE, condition, CAL, CAL50, FIXED


def main():
    suite = benchmark.get_benchmark_dict()[SUITE]()
    fixed = []
    from replay_physics import reapply
    for mode,p,r in ((FIXED,25,None),(CAL50,25,130),(CAL50,50,100),(CAL,25,130),(CAL,50,100),
                     (CAL,50,130),(CAL,10,130),(CAL,25,65),(CAL,25,132)):
        model = "pi05" if p==50 else "openvla_oft"
        c = condition(model,"aligned_tail",mode,p,{"R_ns":[r*1_000_000,1]} if r else None)
        q = c["physics_ticks"]
        np.random.seed(7)
        env,_ = create_libero_env(suite.get_task(0))
        try:
            stabilize(env,suite.get_task_init_states(0)[0])
            w = PeriodWorld(env,q)
            obs = w.capture()
            if mode==CAL50 and p==50:
                # Replay the same fixed sequence at a virtual period below 50 ms.
                check(reapply(w,fixed[:12]) is None,"fixed vs B command replay")
                print("replayed",mode,c["control_period_ns"],q,w.actions,flush=True)
                continue
            count = 220 if mode==FIXED or (p==25 and r==130) or q==20 else 12
            for i in range(count):
                success,actual = w.apply(np.array([0.01*(-1)**i,0,0,0,0,0,-1.]),q)
                state = actual.pop("state")
                if mode==FIXED:
                    fixed.append(dict(event="action",n=i,rid=1,state=state,success=success,
                                      action=[0.01*(-1)**i,0,0,0,0,0,-1.]))
                if mode==CAL50:check(state==fixed[i]["state"] and q==25,"fixed vs B trajectory")
                check(not success,"unexpected success")
            check(obs.keys()==w.capture().keys(),"capture")
            print("verified",mode,c["control_period_ns"],q,count,actual,flush=True)
        finally:
            env.close()


if __name__=="__main__":main()
