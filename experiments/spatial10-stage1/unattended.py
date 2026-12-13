"""One explicit, finite GPU1 grant. Derived approvals never read stdin."""
from datetime import datetime
from pathlib import Path
import json
import math
import shutil
import signal
import subprocess
import time

from batch import check, output, artifacts
from design import CLOCK, digest
from inventory import read, sha
import egl_check
import import_h10


def publish(path, value):
    if not path.exists():
        output(path, value)
    check(read(path)==value, f"immutable authorization changed: {path}")


def authority(path,value):
    # A stopped tuning attempt may be archived. Keep its authority under its own spec hash.
    suffix="."+value["spec"] if "spec" in value else ""
    return path.with_suffix(suffix+".authority.json")


def consent(scope, end):
    print(json.dumps(scope, indent=2), flush=True)
    wait=end-time.time()-180
    check(wait>0,"deadline too close")

    def expire(*_):
        raise TimeoutError("approval window expired")

    old=signal.signal(signal.SIGALRM,expire)
    try:
        signal.setitimer(signal.ITIMER_REAL,wait)
        check(input("Approve this entire GPU1 scope once? yes/no ").strip()=="yes","declined")
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old)
    check(time.time()+180<end,"approval expired")


def worker_gate(root,p,end,pin,phase):
    """Rebind the child after the supervisor's GPU idle wait and before EGL."""
    path=root.parent/"unattended.json"
    check(pin and sha(path)==pin,"worker grant changed")
    record=read(path)
    scope=record["scope"]
    part=root.name
    limit=scope["plans"][part]
    check(record["decision"]=="yes" and digest(scope)==record["scope_sha256"]
          and scope["code"]==p["code"] and scope["base"]==str(root.parent)
          and p["part"]==part and scope["device"]==p["allocation"]
          and time.time()<end==datetime.fromisoformat(scope["deadline"]).timestamp()-25
          and digest(p["cells"])==limit["rows_sha256"] and len(p["cells"])==limit["max_cells"],
          "worker outside approved scope")
    plan=sha(root/"plan.json")
    study=(root/"smoke.json").exists()
    check(phase==part+(" Study" if study else " Smoke"),"worker phase changed")
    for name in (["approval","study"] if study else ["approval"]):
        decision=dict(plan=plan,decision="yes")
        if name=="study":
            decision["smoke"]=sha(root/"smoke.json")
            check(read(root/"smoke-pass.json")==dict(grant=pin,exit_code=0,**decision),"Smoke exit proof")
        check(read(root/(name+".authority.json"))==dict(grant=pin,decision=decision,reason=name+".json"),
              "worker authority")


class Grant:
    def __init__(self,b,base,a):
        self.b,self.base,self.device=b,base,a.device
        egl_check.target(a.device)
        check(a.parts=="h10,h12,future" and not (a.retune_h10 or a.recheck_h10 or a.report)
              and a.seconds is None and a.deadline,"fixed unattended scope")
        dt=datetime.fromisoformat(a.deadline.replace("Z","+00:00"))
        check(dt.utcoffset() is not None,"absolute ISO deadline with offset required")
        self.end,self.cap,self.reserve=dt.timestamp(),a.bytes,a.reserve
        self.path=base/"unattended.json"
        self.source=b.RUNS/"pi-k8-hlpe914v"
        check(base.parent==b.RUNS and base!=self.source and
              (base/"gpu1-revision").read_text().strip()==b.code()["commit"],"new revision directory required")
        if not self.path.exists():
            check(not any((base/k).exists() for k in (*b.COUNTS,"allocation.json","probe.json","tuning.json"))
                  and not list(base.glob("lease-*.json")),"use a new run")
        folder=b.RUNS/"priority-YJaBCiNJ/pi-smoke"
        ep=folder/"pi05/fifo-smoke-0-0"
        self.inputs=dict(profile=folder/"approved-profile.json",wire=ep/"sent-00001.npz",
                         configuration=ep/"configuration.json")
        pins={str(f):sha(f) for f in self.inputs.values()}
        profile=read(self.inputs["profile"])
        b.inspect(profile,True,{b.PI})
        c=profile["models"][b.PI]
        b.validate_pi(c)
        states=b.initial_states()
        plans={}
        for part,n in b.COUNTS.items():
            rows=b.selected(part,states,c["contract_sha256"])
            kinds=[{k:v for k,v in r["coordinate"].items() if k not in ("task","trial")}
                   for r in rows if r["coordinate"]["task"]==r["coordinate"]["trial"]==0]
            check(len(rows)==len({r["cell_id"] for r in rows})==n and n==100*len(kinds),"condition count")
            plans[part]=dict(max_cells=n,conditions=kinds,rows_sha256=digest(rows))
        check(b.COUNTS==dict(h10=400,h12=300,future=1500),"unexpected design")
        self.scope=dict(schema="pi-gpu1-v1",base=str(base),code=b.code(),device=a.device,
            total_bytes=a.bytes,reserve=a.reserve,deadline=dt.isoformat(),max_cells=2200,
            order=list(plans),plans=plans,clock=CLOCK,initial_states=digest(states),inputs=pins,
            h10_source_plan=import_h10.PIN,diagnostics=["identify","render","import-h10"],
            h12=["tuning/h12.pbtxt","strict reuse","H10/H12 independent repeatability"],
            smoke_cases=dict(h10=14,h12=6,future=14),study_requires="supervisor exit 0, PASS audits and restart")
        record=dict(scope=self.scope,scope_sha256=digest(self.scope),decision="yes")
        self.guard()
        if not self.path.exists():
            consent(self.scope,self.end)
            self.guard()
            output(self.path,record)
        check(read(self.path)==record,"scope differs from prior grant")
        self.pin=sha(self.path)

    def remaining(self):
        return self.cap-self.b.disk_bytes(self.base)

    def guard(self):
        from smoke import gpu
        b=self.b
        if (self.base/"STOP").exists():
            raise SystemExit("STOP requested")
        if hasattr(self,"pin"):
            check(sha(self.path)==self.pin,"grant drift")
        check(b.code()==self.scope["code"] and not subprocess.check_output(
              ["git","-C",b.paths.ROOT,"status","--porcelain"]),"code drift")
        artifacts(self.scope["inputs"])
        gpu(self.device["uuid"],index=1)
        remaining=self.remaining()
        check(remaining>0 and shutil.disk_usage(self.base).free>=self.reserve+remaining,"capacity")
        check(time.time()+180<self.end,"deadline margin")

    def bootstrap(self):
        for phase in self.scope["diagnostics"][:2]:
            self.guard()
            egl_check.diagnostic(self.base,self.device,phase,self)
        self.guard()
        import_h10.import_locked(self.base,self.source)
        self.compat=sha(self.base/"compatibility-proof.json")
        self.egl=egl_check.gate(self.base,self.device)

    def derive(self,path,value):
        self.guard()
        receipt=dict(grant=self.pin,decision=value,reason=path.name)
        publish(authority(path,value),receipt)
        publish(path,value)

    def probe(self,path,value):
        stage=value["stage"]
        s=value["scope"]
        check(stage in ("tuning","probe") and path==self.base/(stage+"-approval.json")
              and value["spec"]==sha(self.base/(stage+".json")) and value["decision"]=="yes","probe approval")
        check(s["code"]==self.scope["code"]["commit"] and s["allocation"]==self.device
              and s["gpu_uuid"]==self.device["uuid"] and s["deadline"]==self.end-20
              and s["reserve_bytes"]==self.reserve and 0<s["budget_bytes"]<=self.cap,"probe limits")
        for k,f in self.inputs.items():
            check(s[k]==str(f) and s[k+"_sha256"]==self.scope["inputs"][str(f)],"probe inputs")
        if stage=="probe":
            self.manifest()
            tune=self.base/"tuning/h12.pbtxt"
            check(s["h12_autotune"]==str(tune) and s["h12_autotune_sha256"]==sha(tune),"probe tuning")
        self.derive(path,value)

    def manifest(self):
        f=self.base/"tuning/h12.pbtxt"
        m=read(f.parent/"manifest.json")
        check(m["path"]==str(f) and m["allocation"]==self.device and
              m["spec"]==sha(self.base/"tuning.json") and m["bytes"]==f.stat().st_size>0
              and sha(f)==m["sha256"],"H12 manifest")

    def technical(self):
        import numpy as np
        self.manifest()
        for stage in ("tuning","probe"):
            spec=self.base/(stage+".json")
            approval=self.base/(stage+"-approval.json")
            expected=dict(stage=stage,spec=sha(spec),scope=read(spec),decision="yes")
            check(read(approval)==expected and read(authority(approval,expected))==
                  dict(grant=self.pin,decision=expected,reason=approval.name),"technical authority")
        folder=self.base/"probe"
        result=read(folder/"result.json")
        check(result["spec"]==sha(self.base/"probe.json") and math.isfinite(result["prefix_rmse"]),"probe result")
        weights=read(self.base/"compatibility-import.json")["weights"]
        for h in (10,12):
            meta=read(folder/f"h{h}-1.json")
            x=np.load(folder/f"h{h}-1.npy",allow_pickle=False)
            check(meta==read(folder/f"h{h}-2.json") and meta["h"]==h and meta["weights"]==weights
                  and meta["gpu"]["device"]==self.device and meta["seed"]==7 and
                  x.shape==(h,7) and np.isfinite(x).all() and
                  sha(folder/f"h{h}-1.npy")==sha(folder/f"h{h}-2.npy"),"H12 repeatability")

    def plan(self,root):
        b=self.b
        part=root.name
        p,profile=b.validate(root)
        limit=self.scope["plans"][part]
        check(root.parent==self.base and p["part"]==part and p["allocation"]==self.device
              and p["compatibility"]==self.compat and p["egl"]==self.egl
              and digest(p["states"])==self.scope["initial_states"] and
              digest(p["cells"])==limit["rows_sha256"] and len(p["cells"])==limit["max_cells"]
              and profile==b.planned_profile(root,part,self.device,verify_assets=False),"outside grant")
        if part=="h12":
            self.technical()
        if part=="future":
            check(p["control_plan"]==sha(self.base/"h10/plan.json"),"control plan")
        return p

    def seal(self,root):
        # Only called after the supervised Smoke process returned successfully.
        p=self.plan(root)
        gate=read(root/"smoke.json")
        check(gate["plan"]==sha(root/"plan.json") and gate["restart"] is True
              and gate["cases"]==self.scope["smoke_cases"][root.name],"Smoke scope")
        files=gate["artifacts"]
        artifacts(files)
        audits=[Path(f) for f in files if Path(f).name=="audit.json"]
        homes={f.parent.parent for f in audits}
        check(len(homes)==1,"mixed Smoke sessions")
        home=homes.pop()
        rows=[r for r in p["cells"] if r["coordinate"]["task"] in (0,6) and r["coordinate"]["trial"]==0
              and (root.name!="future" or r["conditions"]["policy"]=="oracle" or r["conditions"]["p"]==50)]
        if root.name=="h10":
            check(home.name=="pi05" and home.parent.parent==root,"Smoke path")
            expected={f"fifo-smoke-{r['coordinate']['task']}-{r['coordinate']['p']}":r["cell_id"] for r in rows}
            expected.update({k:None for k in ("official-sync-0-0","official-sync-6-0","restart",
                                               "new-attempt","alternate-prefix","extra-capture")})
            comp=home/"comparisons.json"
            invalid=home/"interrupted/invalid.json"
            check(str(comp) in files and str(invalid) in files and "InterruptedAttempt" in read(invalid)["reason"]
                  and all(read(comp)[k] is True for k in ("restart","alternate_prefix","extra_capture")),"diagnostics")
        else:
            check(home.parent==root,"Smoke path")
            expected={r["cell_id"]:r["cell_id"] for r in rows}
            expected["restart"]=rows[-1 if root.name=="h12" else 0]["cell_id"]
        check(set(audits)=={home/k/"audit.json" for k in expected},"Smoke roster")
        for f in audits:
            audit=read(f)
            cid=expected[f.parent.name]
            check(audit["status"]=="PASS" and (cid is None or cid==audit["cell_id"])
                  and audit["artifacts"] and audit["artifacts"].items()<=files.items(),"Smoke evidence")
        publish(root/"smoke-pass.json",dict(grant=self.pin,exit_code=0,**self.b.study_scope(root)))

    def authorize(self,path,value):
        root=path.parent
        self.plan(root)
        if path.name=="study.json":
            check(value==self.b.study_scope(root) and read(root/"smoke-pass.json")==
                  dict(grant=self.pin,exit_code=0,**value),"missing supervised Smoke PASS")
            check(read(root/"approval.json")==dict(plan=value["plan"],decision="yes"),"plan approval changed")
        else:
            check(path.name=="approval.json" and value==dict(plan=sha(root/"plan.json"),decision="yes"),"plan binding")
        self.derive(path,value)

    def verify_finished(self,root):
        scope=self.b.study_scope(root)
        check(read(root/"finished.json")["plan"]==scope["plan"] and read(root/"study.json")==scope
              and read(root/"study.authority.json")==dict(grant=self.pin,decision=scope,reason="study.json")
              and read(root/"smoke-pass.json")==dict(grant=self.pin,exit_code=0,**scope),"completion authority")
        artifacts(read(root/"smoke.json")["artifacts"])
