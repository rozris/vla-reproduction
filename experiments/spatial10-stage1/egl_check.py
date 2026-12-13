"""Model-free, separately approved enumeration and minimal MuJoCo EGL readback."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import uuid

import paths
from batch import artifacts,check,code,output
from inventory import read,sha
import pi_device as hw

GPU1="GPU-b0d51d59-4a63-409b-02d3-43791d745be3"
PCI1="0000:a8:00.0"


def target(device):
    check((device["index"],device["uuid"],device["pci"])==(1,GPU1,PCI1),"expected lab GPU1")


def render(display):
    import mujoco as mj
    import numpy as np
    from robosuite.renderers.context.egl_context import EGLGLContext
    model=mj.MjModel.from_xml_string('<mujoco><visual><global offwidth="32" offheight="32"/></visual></mujoco>')
    contexts=[]
    readings=[]
    try:
        for color in ((255,0,0),(0,255,0)):
            ctx=EGLGLContext(32,32,device_id=display.index)
            contexts.append(ctx)
            ctx.make_current()
            proof=display.current_context()
            con=mj.MjrContext(model,mj.mjtFontScale.mjFONTSCALE_100)
            try:
                mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN,con)
                rect=mj.MjrRect(0,0,32,32)
                mj.mjr_rectangle(rect,*(x/255 for x in color),1.)
                pixels=np.empty((32,32,3),dtype=np.uint8)
                mj.mjr_readPixels(pixels,None,rect,con)
                check(np.all(pixels==color),"offscreen pixel mismatch")
                readings.append(dict(renderer=proof,rgb=list(color)))
            finally:con.free()
        contexts[0].make_current()
        check(display.current_context()==readings[0]["renderer"],"context switch")
    finally:
        for ctx in reversed(contexts):ctx.free()
    return readings


def gate(base,device,phase="render"):
    target(device)
    for name in ("identify","render"):
        proof=read(base/f"egl-{name}.json")
        artifacts(proof["files"])
        folder=Path(proof["folder"])
        check(folder.parent==base and all(str(folder/file) in proof["files"]
              for file in ("approval.json","result.json","process.log")),"diagnostic paths")
        approval=read(folder/"approval.json")
        result=read(folder/"result.json")
        check(approval["decision"]=="yes" and approval["device"]==device and approval["phase"]==name
              and approval["commit"]==code()["commit"] and result["approval"]==sha(folder/"approval.json"),"EGL gate")
        hw.select(device,[tuple(result["identity"])])
        if name=="render":
            check(approval["identify"]==sha(base/"egl-identify.json") and
                  [x["rgb"] for x in result["pixels"]]==[[255,0,0],[0,255,0]],"render gate")
            for x in result["pixels"]:
                r=x["renderer"]
                check(r["current"] and r["cuda"]["device"]==device and r["cuda"]["logical"]==0,"display proof")
                hw.select(device,[(r["uuid"],r["pci"])])
        if phase==name:return sha(base/f"egl-{name}.json")


def child(folder):
    check(os.environ.get("SPATIAL10_SUPERVISED")==str(os.getpid())==str(os.getpgrp()),"supervisor")
    a=read(folder/"approval.json")
    target(a["device"])
    check(a["decision"]=="yes" and a["commit"]==code()["commit"],"diagnostic approval")
    display=hw.Display(a["device"])
    pixels=render(display) if a["phase"]=="render" else []
    output(folder/"result.json",dict(approval=sha(folder/"approval.json"),identity=list(display.identity),
           selected=display.record,index=display.index,pixels=pixels))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("identify","render","child"))
    p.add_argument("root",type=Path)
    args=p.parse_args()
    base=args.root.resolve(strict=True)
    if args.phase=="child":return child(base)
    check(not subprocess.check_output(["git","-C",paths.ROOT,"status","--porcelain"]),"dirty checkout")
    check((base/"gpu1-revision").read_text().strip()==code()["commit"],"use new D for this commit")
    device=hw.discover(1,GPU1)
    target(device)
    with (base.parent/".pi-k8-1.lock").open("a") as lock,(base/"runner.lock").open("a") as runlock:
        for f in (lock,runlock):fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hw.oft_active(base.parent,device)
        diagnostic(base,device,args.phase)


def diagnostic(base,device,name,grant=None):
    from smoke import supervise
    target(device)
    receipt=base/f"egl-{name}.json"
    if receipt.exists():
        print("Existing verified receipt",gate(base,device,name))
        return
    prior=gate(base,device,"identify") if name=="render" else None
    folder=base/(name+"-"+uuid.uuid4().hex)
    folder.mkdir()
    scope=dict(device=device,commit=code()["commit"],phase=name,identify=prior,seconds=120,
               budget_bytes=64*1024**2,decision="yes")
    print(scope,folder,flush=True)
    if grant:
        grant.guard()
        scope["grant"]=grant.pin
        scope["budget_bytes"]=min(scope["budget_bytes"],grant.remaining())
    else:
        check(input("Approve this GPU1 diagnostic? yes/no ").strip()=="yes","declined")
    output(folder/"approval.json",scope)
    env=dict(os.environ,**hw.environment(device,folder),MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",
             PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1",MEASUREMENT_PHASE=name)
    env.pop("MUJOCO_EGL_DEVICE_ID",None)
    try:
        supervise([sys.executable,Path(__file__).resolve(),"child",folder],env,GPU1,folder,grant.reserve if grant else 0,
                  scope["seconds"],scope["budget_bytes"],device=device)
    finally:
        if (folder/"process.log").exists():print((folder/"process.log").read_text())
    output(receipt,dict(folder=str(folder),files={str(f):sha(f) for f in folder.glob("*") if f.is_file()}))
    print("Verified",name,gate(base,device,name))


if __name__=="__main__":main()
