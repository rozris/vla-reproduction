"""Diagnostic only. Reapply an audited fixed or B command sequence without model inference."""
import argparse
import json
import os
from pathlib import Path
import random
import numpy as np
from tail_spec import CAL50, FIXED, SUITE, check, load_plan, publish, read, sha
from comparison import arrays_diff


def verified(root,uid,mode):
    from tail_audit import audit
    plan = load_plan(root)
    check(uid in plan["trials"] and plan["condition"]["period_mode"]==mode,"wrong replay condition")
    record = read(root/"ledger"/(uid.replace("/","-")+".json"))
    folder = root/"attempts"/record["attempt"]
    check(record["id"]==uid and folder.resolve().parent==root.resolve()/"attempts"
          and sha(folder/"audit.json")==record["audit_sha"],"unverified source")
    audit(folder,plan,uid)
    return plan,folder,record


def reapply(world,events):
    world.capture()  # pre-warmup capture in open_trial
    for e in events:
        if e["event"]=="submit":
            world.capture()
        elif e["event"]=="action":
            success,actual = world.apply(np.asarray(e["action"],dtype=np.float64),25)
            diff = arrays_diff(e["state"],actual["state"])
            if diff or success!=e["success"]:
                return dict(n=e["n"]+1,rid=e["rid"],success=success,expected=e["success"],difference=diff)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir",type=Path)
    parser.add_argument("--p",type=int,choices=(10,25,50),required=True)
    parser.add_argument("--uid",required=True)
    parser.add_argument("--source",choices=("fixed","b"),default="fixed")
    parser.add_argument("--out",type=Path,required=True)
    a = parser.parse_args()
    driver = os.environ.get("MUJOCO_GL")
    software_egl = (driver=="egl" and os.environ.get("LIBGL_ALWAYS_SOFTWARE")=="1"
                    and os.environ.get("EGL_PLATFORM")=="surfaceless"
                    and os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES")=="/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("PYOPENGL_PLATFORM")==driver
          and (driver=="osmesa" or software_egl),"use CPU OSMesa or software Mesa EGL only")
    fixed = verified(a.model_dir/f"fixed_{a.p}",a.uid,FIXED)
    b = verified(a.model_dir/f"cal_phys50_{a.p}",a.uid,CAL50)
    check(fixed[0]["profile"]==b[0]["profile"] and fixed[0]["scope"]==b[0]["scope"]
          and all(x[0]["condition"]["p"]==a.p and x[0]["condition"]["physics_ticks"]==25
                  for x in (fixed,b)),"unpaired source")
    plan,folder,record = fixed if a.source=="fixed" else b
    events = [json.loads(line) for line in (folder/"events.jsonl").read_text().splitlines()]
    from tail_physics import PeriodWorld
    from physics import stabilize,digest
    from libero.libero import benchmark
    from beyond_eval.environment import create_libero_env
    task,trial = map(int,a.uid.split("/"))
    suite = benchmark.get_benchmark_dict()[SUITE]()
    initial = suite.get_task_init_states(task)[trial]
    check(digest(initial)==plan["profile"]["initial"][a.uid],"initial state")
    result = dict(diagnostic_only=True,uid=a.uid,source=a.source,record=record,p=a.p)
    for label,target in (("fixed",fixed),("b",b)):
        random.seed(7)
        np.random.seed(7)
        env,_ = create_libero_env(suite.get_task(task),resolution=256)
        try:
            stabilize(env,initial)
            world = PeriodWorld(env,target[0]["condition"]["physics_ticks"])
            result[label] = reapply(world,events)
        finally:
            env.close()
    publish(a.out,result)
    print(json.dumps(result))


if __name__=="__main__":main()
