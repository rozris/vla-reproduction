"""CPU software-rendered integration test. No model or policy measurements."""
import numpy as np
from tail_physics import PeriodWorld
from physics import stabilize
from libero.libero import benchmark
from beyond_eval.environment import create_libero_env
from tail_spec import check, SUITE


def main():
    suite = benchmark.get_benchmark_dict()[SUITE]()
    for q in (25,49,20,33,50,98):
        env,_ = create_libero_env(suite.get_task(0))
        try:
            stabilize(env,suite.get_task_init_states(0)[0])
            w = PeriodWorld(env,q)
            obs = w.capture()
            count = 220 if q in (25,49,20) else 3
            for _ in range(count):
                success,actual = w.apply(np.zeros(7),q)
                check(not success,"unexpected success")
            check(obs.keys()==w.capture().keys(),"capture")
            print("verified",q,count,actual,flush=True)
        finally:
            env.close()


if __name__=="__main__":main()
