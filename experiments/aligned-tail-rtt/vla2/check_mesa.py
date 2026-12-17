"""Optional CPU-only integration with a bound slim checkout; NOT a policy evaluation."""
import os
import random
from time import perf_counter_ns
from .base import ALL_SUITES, K, STATES, check
from .engine import evaluate
from .audit import replay
from .plan import make


def main():
    expected = dict(CUDA_VISIBLE_DEVICES='', LIBGL_ALWAYS_SOFTWARE='1', EGL_PLATFORM='surfaceless',
                    __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json')
    check(all(os.environ.get(k)==v for k,v in expected.items()),'require software Mesa and hidden CUDA')
    os.environ['MUJOCO_EGL_DEVICE_ID']='0'  # sole software Mesa renderer, not a CUDA ordinal
    from p50_diag import slim_context
    slim_context()
    import numpy as np
    from libero.libero import benchmark
    from beyond_eval.environment import create_libero_env
    from object_physics import ObjectWorld
    from physics import stabilize, digest
    from vla2.inventory import inventory
    check(inventory()==STATES, "state hashes changed")
    print("PASS: 40 tasks x 50 initial states; pinned SHA-256 inventory",flush=True)
    for suite in ALL_SUITES:
        bench = benchmark.get_benchmark_dict()[suite](task_order_index=0)
        for task in range(10):
            m = list(K)[task%2]
            mode = 'tail_b' if task%2==0 else 'tail_a'
            n = 14 if task<2 else 1
            p = make(dict(suite=suite,model=m,policy=mode,tasks=str(task),trials='0',budget=n,
                          rtt_ms='126.648' if task%2==0 else '96.648',overlap_pct='50'))
            job = p['jobs'][0]
            c = p['conditions'][job['condition']]
            init = bench.get_task_init_states(task)[0]
            check(digest(init)==job["initial"],"initial-state drift")
            random.seed(job['seed'])
            np.random.seed(job['seed'])
            env,_ = create_libero_env(bench.get_task(task),resolution=256)
            try:
                stabilize(env,init)
                world = ObjectWorld(env,c['physics_ticks'])
                check(world.core.horizon>world.core.timestep+ALL_SUITES[suite] and
                      world.core.timestep==10,"simulator horizon")
                def rpc(rid,obs):
                    start = perf_counter_ns()
                    check(obs['agentview_image'].shape==(256,256,3),'bad frame')
                    actions = np.tile([0.]*6+[-1.],(K[m],1))
                    return dict(send=start,received=perf_counter_ns(),actions=actions,rid=rid)
                events = evaluate(c,world.capture,rpc,world.apply,trace="full")
                result = replay(c,events)
                check(result["N"]==n and result['P_ns']==n*c['F_ns'],'physical accounting')
                print("PASS",suite,task,"mock",m,mode,n,"actions",c["physics_ticks"],"ticks/action",flush=True)
            finally:
                env.close()


if __name__=='__main__':
    main()
