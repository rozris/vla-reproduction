"""Read-only audit of the unique pre-EGL H10 run. Never import trials or approvals."""
import ast
import copy
import fcntl
from pathlib import Path
import re
import subprocess
import sys
import numpy as np

import paths
from batch import artifacts,check,code,output
from inventory import read,sha
from egl_check import gate
from evidence import identical

REV="470d2f0b3e56e6781606a4becf599be0fa3f23b4"
PIN="66ca750cf3693fb511d32a582513d16f32a115bbf98832dcf56f0398908d6110"


def compatible():
    def git(*args):
        return subprocess.check_output(["git","-C",paths.ROOT,*args],text=True)
    check(not git("status","--porcelain"),"dirty checkout")
    git("merge-base","--is-ancestor",REV,"HEAD")
    prefix="experiments/spatial10-stage1/"
    allowed={"unattended.py","test_unattended.py","PI_BATCH_JA.md","gpu1_batch.sh","egl_check.py","import_h10.py","pi_device.py","pi_batch.py",
             "test_pi_batch.py","test_pi_device.py","test_egl_nv.py"}
    changed=git("diff","--name-only",REV,"HEAD").splitlines()
    check(set(changed)<={prefix+k for k in allowed},"changes outside EGL and import scope")
    for file,names in (("pi_device.py",("cuda","jax_proof","environment","discover")),
                       ("pi_batch.py",("probe","selected","inspect_episode"))):
        def functions(text):
            # Only H12 authorization dispatch differs. Reference inference stays on the original path.
            text=text.replace('(approval if reference else getattr(a,"approve_probe",approval))(', 'approval(')
            return {f.name:ast.dump(f) for f in ast.parse(text).body if isinstance(f,ast.FunctionDef) and f.name in names}
        expected=functions(git("show",REV+":"+prefix+file))
        check(len(expected)==len(names) and functions((paths.HERE/file).read_text())==expected,"probe dependency changed")
    return changed


def replay(folder,spec,profile):
    from local_runtime import pi_v4_paths
    a=read(folder/"h10-1.json")
    check(a==read(folder/"h10-2.json") and a["h"]==10 and a["seed"]==spec["reference_seed"]
          and a["gpu"]["device"]==spec["allocation"] and a["gpu"]["jax_id"]==a["gpu"]["logical"]==0
          and a["runtime"]==dict(jax_enable_compilation_cache=False,ptxas=str(pi_v4_paths(profile)))
          and a["noise_shape"][:2]==[1,10] and all(re.fullmatch("[a-f0-9]{64}",a[k]) for k in ("weights","noise_sha")),
          "independent H10 metadata/weights")
    x=np.load(folder/"h10-1.npy",allow_pickle=False)
    y=np.load(folder/"h10-2.npy",allow_pickle=False)
    check(x.shape==(10,7) and np.isfinite(x).all(),"invalid H10 actions")
    identical(x,y,"H10 repeatability")
    with np.load(spec["reference"],allow_pickle=False) as z:
        identical(x,z["native/actions"],"GPU0 reference")
    comparison=read(folder/"comparison.json")
    check(comparison==dict(max_abs=0.,bitwise=True,reference=spec["reference_sha256"],allocation=spec["allocation"])
          and comparison["bitwise"] is True,"archived comparison")
    return a


def audit(source,device):
    from priority_plan import validate_pi
    from smoke import inspect
    from verify import request
    from pi_batch import selected
    changed=compatible()
    root=source/"h10"
    folder=source/"compatibility"
    plan=read(root/"plan.json")
    check(sha(root/"plan.json")==PIN and plan["code"]["commit"]==REV and plan["part"]=="h10"
          and plan["gpu"]==device["uuid"] and plan["allocation"]==device
          and read(source/"allocation.json")==dict(device=device,retune=False)
          and read(root/"approval.json")==dict(plan=PIN,decision="yes"),"original H10 approval/allocation")
    proof=source/"compatibility-proof.json"
    check(sha(proof)==plan["compatibility"],"original proof changed")
    pins=read(proof)
    required=[source/"compatibility.json",source/"compatibility-approval.json",
              *[folder/n for n in ("h10-1.json","h10-2.json","h10-1.npy","h10-2.npy","result.json","comparison.json","process.log")]]
    check({str(p) for p in required}<=pins.keys(),"missing original evidence")
    artifacts(pins)
    path=source/"compatibility.json"
    spec=read(path)
    result=read(folder/"result.json")
    check(spec["allocation"]==device and spec["gpu_uuid"]==device["uuid"] and spec["code"]==REV
          and "h10_autotune" not in spec and "h12_autotune" not in spec and
          read(source/"compatibility-approval.json")==dict(stage="compatibility",spec=sha(path),scope=spec,decision="yes")
          and result["spec"]==sha(path) and result["repeatable"] is True and result["reference_equal"] is True,
          "original compatibility approval")
    for key in ("profile","configuration","wire","reference"):
        check(sha(spec[key])==spec[key+"_sha256"],key+" changed")
        pins[spec[key]]=spec[key+"_sha256"]
    ep=Path(spec["configuration"]).parent
    check(ep==source.parent/"priority-YJaBCiNJ/pi-smoke/pi05/fifo-smoke-0-0"
          and Path(spec["reference"])==ep/"model/00001.npz" and Path(spec["wire"])==ep/"sent-00001.npz",
          "reference location")
    cfg=read(spec["configuration"])
    meta,_=request(ep,1,cfg)
    check(meta["before"]==cfg["initial_rng"]==spec["reference_rng"] and
          spec["reference_seed"]==cfg["conditions"]["sampling"]["seed"],"reference RNG")
    profile=read(spec["profile"])
    check(sha(root/"profile.json")==plan["profile_sha"] and spec["profile_sha256"]==plan["source_profile"],
          "source profile changed")
    inspect(profile,True,{"pi05"})
    c=profile["models"]["pi05"]
    validate_pi(c)
    check(all(cfg[k]==c[k] for k in ("runtime_env","runtime_assets","contracts")),"runtime drift")
    a=replay(folder,spec,c)
    expected=copy.deepcopy(profile)
    expected["code_commit"]=REV
    expected["models"]["pi05"].update(alignment_k8=True,generation_horizon=10,allocation=device,gpu_proof=a["gpu"])
    check(read(root/"profile.json")==expected and
          plan["cells"]==selected("h10",plan["states"],c["contract_sha256"]),"old profile or cells")
    for f in (root/"profile.json",root/"plan.json",root/"approval.json",source/"allocation.json",proof):
        pins[str(f)]=sha(f)
    return pins,dict(source=str(source),source_sha=REV,source_plan=PIN,import_sha=code()["commit"],
        changed=changed,device=device,weights=a["weights"],checkpoint=c["contract_sha256"]["checkpoint"],
        autotuning=c["runtime_assets"]["autotuning"],inference_files_unchanged=True)


def main(base):
    base=base.resolve(strict=True)
    source=base.parent/"pi-k8-hlpe914v"
    check(base!=source and (base/"gpu1-revision").read_text().strip()==code()["commit"],"use new worktree/run")
    with (base/"runner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import_locked(base,source)


def import_locked(base,source):
    device=read(source/"allocation.json")["device"]
    render=gate(base,device)
    pins,record=audit(source,device)
    record["egl"]=render
    target=base/"compatibility-import.json"
    if not target.exists():output(target,record)
    check(read(target)==record,"conflicting import")
    pins[str(target)]=sha(target)
    dest=base/"compatibility-proof.json"
    if not dest.exists():output(dest,pins)
    check(read(dest)==pins,"conflicting compatibility proof")
    print("Revalidated archived H10; no trials or approvals transferred",sha(dest))


if __name__=="__main__":main(Path(sys.argv[1]))
