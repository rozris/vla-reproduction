"""Explicit CPU software rendering only. Check real native50 horizons, no model."""
import os
from tail_spec import SUITES, check, go_tasks


def main():
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("LIBGL_ALWAYS_SOFTWARE")=="1"
          and os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES")=="/usr/share/glvnd/egl_vendor.d/50_mesa.json"
          and os.environ.get("EGL_PLATFORM")=="surfaceless","require CPU Mesa EGL")
    import numpy as np
    import random
    from tail_physics import PeriodWorld
    from physics import stabilize, digest
    from libero.libero import benchmark
    from beyond_eval.environment import create_libero_env
    for name,budget in SUITES.items():
        ids = go_tasks(name,"pilot")
        suite = benchmark.get_benchmark_dict()[name]()
        state = suite.get_task_init_states(0)[0]
        check(len(ids["initial"])==50 and digest(state)==ids["initial"]["0/0"],"UID mismatch")
        random.seed(7)
        np.random.seed(7)
        env,_ = create_libero_env(suite.get_task(0),resolution=256)
        try:
            stabilize(env,state)
            w = PeriodWorld(env,25)
            w.capture()
            check(w.core.horizon>w.core.timestep+budget,"short horizon")
            for i in range(budget):
                success,a = w.apply(np.zeros(7),25)
                check(not success,"unexpected early success")
            w.capture()
            print(name,len(ids["initial"]),w.core.horizon,w.actions,a["elapsed_ns"],flush=True)
        finally:
            env.close()


if __name__=="__main__":main()
