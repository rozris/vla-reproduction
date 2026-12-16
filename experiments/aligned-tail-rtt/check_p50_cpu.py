"""Explicit CPU-only LIBERO integration check with software Mesa."""
import os
import random
import numpy as np
from tail_spec import ALL_SUITES, FOUR_PLAN, check, go_tasks


def main():
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("LIBGL_ALWAYS_SOFTWARE")=="1"
          and os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES")=="/usr/share/glvnd/egl_vendor.d/50_mesa.json"
          and os.environ.get("EGL_PLATFORM")=="surfaceless", "Mesa only")
    from object_physics import ObjectWorld
    from tail_physics import PeriodWorld
    from beyond_eval.environment import create_libero_env
    from libero.libero import benchmark
    from physics import stabilize
    for suite,budget in ALL_SUITES.items():
        data=go_tasks(suite,"trials5",FOUR_PLAN)
        check(len(data["initial"])==50,"states")
        bench=benchmark.get_benchmark_dict()[suite](task_order_index=0)
        for t in range(10):
            reference=[]
            for cls in ([PeriodWorld,ObjectWorld] if not t else [ObjectWorld]):
                random.seed(7)
                np.random.seed(7)
                env,_=create_libero_env(bench.get_task(t),resolution=256)
                try:
                    stabilize(env,bench.get_task_init_states(t)[0])
                    w=cls(env,25)
                    check(w.core.horizon>10+budget and w.core.timestep==10,"horizon")
                    for i in range(budget if not t else 1):
                        done,row=w.apply([0.]*6+[-1.],25)
                        check(not done and row["ticks"]==25,"unexpected termination/ticks")
                        if cls is PeriodWorld:
                            reference.append(w.integration().copy())
                        elif not t:
                            check(np.array_equal(reference[i],w.integration()),"changed dynamics")
                finally:
                    env.close()
            print("PASS",suite,t,i+1,flush=True)


if __name__=="__main__":
    main()
