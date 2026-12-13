"""Load one archived evaluator per process so its local imports resolve to its revision."""
import argparse
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument("op",choices=("plan","episode","audit"))
p.add_argument("family",choices=("h8","h12","future"))
p.add_argument("run",type=Path)
p.add_argument("--base",type=Path)
p.add_argument("--a1",type=Path)
p.add_argument("--predictor",default="oracle")
p.add_argument("--delta",type=float,default=0.)
p.add_argument("--p",type=int,default=0)
p.add_argument("--task",type=int)
p.add_argument("--trial",type=int,default=0)
p.add_argument("--study",action="store_true")
p.add_argument("--policy",default="fifo_full")
p.add_argument("--folder",type=Path)
p.add_argument("--keep",action="store_true")
a=p.parse_args()
root=HERE.parent/{"h8":"simplified-time-control","h12":"extended-horizon-fifo","future":"future-state-lookahead"}[a.family]
sys.path.insert(0,str(root))
if a.op=="plan":
    opts=SimpleNamespace(base=a.base,phase="smoke",mode="zero",fixed_ms=None,suite="libero_spatial",
                         manifest=None,manifest_sha256=None,compatibility_root=a.a1,
                         predictor=a.predictor,delta=a.delta,p=a.p)
    if a.family=="future":
        from run_future import plan
    else:
        from launch import plan
    cfg=plan(opts)
    cfg["video"]=False
    if a.family=="future":cfg["cells"]=[dict(task=t,trial=0) for t in (0,1,6)]
    else:cfg.update(tasks=[0,1,6],episodes=9 if a.family=="h12" else 12)
    from oft_preflight import validate_plan
    validate_plan(cfg,a.family,a.predictor,a.p,a.delta)
    if a.study:
        cfg["phase"]="study"
        if a.family=="future":
            cfg["cells"]=[dict(task=t,trial=i) for t in range(10) for i in range(10)]
        else:
            cfg.update(tasks=list(range(10)),trials=10,episodes=300 if a.family=="h12" else 400)
    with (a.run/"plan.json").open("x") as f:json.dump(cfg,f)
else:
    cfg=json.loads((a.run/"plan.json").read_text())
    md=a.folder.parent/"model"
    import os
    renderers=[]
    if a.op=="episode" and "UNIFIED_OFT_DEVICE" in os.environ:
        import pi_device
        pi_device.activate(json.loads(os.environ["UNIFIED_OFT_DEVICE"]))
        from robosuite.renderers.context.egl_context import EGLGLContext
        original=EGLGLContext.make_current
        def verified(self):
            result=original(self)
            if not any(obj is self for obj,_ in renderers):
                renderers.append((self,pi_device.active_display.current_context()))
            return result
        EGLGLContext.make_current=verified
    if a.family=="future":
        import episode as worker
    else:
        import run_episode as worker
    if a.op=="audit":
        if a.family=="future":
            result=worker.audit(a.folder)
            saved=a.folder/"audit.json"
        else:
            from audit import audit
            result=audit(a.folder/"trace",a.p,220)
            saved=a.folder/"trace/timing_audit.json"
        if result!=json.loads(saved.read_text()):raise ValueError("disk audit differs")
        sys.exit(0)
    if a.keep:
        evaluate=worker.evaluate
        def capture(*args,**kwargs):
            if kwargs.get("frame"):raise ValueError("unexpected encoder")
            kwargs["frame"]=lambda world,*unused:world.capture()
            return evaluate(*args,**kwargs)
        worker.evaluate=capture
    if a.family=="future":
        worker.run(a.folder,dict(cfg,task=a.task,trial=a.trial),md)
    else:
        args=SimpleNamespace(task=a.task,trial=a.trial,p=a.p,mode="zero",video=False,config=cfg,output=a.folder,
                             fixed_ms=None,server=md,url="ws://127.0.0.1:8765",policy=a.policy)
        a.folder.mkdir()
        worker.main(args)

    if "UNIFIED_OFT_DEVICE" in os.environ:
        if len(renderers)<(2 if a.family=="future" else 1):raise ValueError("missing EGL proof")
        with (a.folder/"unified-renderers.json").open("x") as stream:
            json.dump([v for _,v in renderers],stream)
