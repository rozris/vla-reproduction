"""Short software-rendered Native/Scratch check, independent of lab logs."""
import os
from observation_check import replay
from tail_spec import check


def main():
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("LIBGL_ALWAYS_SOFTWARE")=="1"
          and os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES")=="/usr/share/glvnd/egl_vendor.d/50_mesa.json"
          and os.environ.get("EGL_PLATFORM")=="surfaceless" and os.environ.get("MUJOCO_GL")=="egl"
          and os.environ.get("PYOPENGL_PLATFORM")=="egl","software Mesa EGL only")
    os.environ["MUJOCO_EGL_DEVICE_ID"]="0"
    from libero.libero import benchmark
    suite=benchmark.get_benchmark_dict()["libero_object"](task_order_index=0)
    initial=suite.get_task_init_states(0)[0]
    pair=[]
    for mode in ("native","scratch"):
        result=replay(suite.get_task(0),initial,25,[[0]*6+[-1]]*3,[None]*3,mode,"pi05")
        check(result["error"] is None and len(result["frames"])==4,str(result["error"]))
        pair.append(result)
    check(pair[0]["stabilization"]==pair[1]["stabilization"],"initialization drift")
    for x,y in zip(*(v["frames"] for v in pair)):
        check(x["before"]==x["after"]==y["before"]==y["after"],"integration drift")
        print(x["n"],{key:[k for k in x[key] if x[key][k]!=y[key][k]] for key in ("raw","processed")},
              "proprio max abs",{k:max(abs(a-b) for a,b in zip(x["proprio"][k],y["proprio"][k]))
                                   for k in x["proprio"]})


if __name__=="__main__":
    main()
