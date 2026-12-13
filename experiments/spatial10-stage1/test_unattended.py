"""Run the actual scheduling loop, plans and authorization with synthetic GPU boundaries."""
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import subprocess
import sys
import tempfile
import unittest
import numpy as np

import pi_batch as b
import unattended as u
from batch import output
from design import digest
from inventory import read, sha
from egl_check import GPU1, PCI1


class Auto(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        runs=Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.base=runs/"pi-k8-test"
        self.base.mkdir()
        (self.base/"gpu1-revision").write_text(b.code()["commit"])
        self.device=dict(index=1,pci=PCI1,uuid=GPU1)
        self.args=SimpleNamespace(parts="h10,h12,future",seconds=None,bytes=10**8,reserve=1,
            retune_h10=False,recheck_h10=False,report=False,device=self.device,unattended=True,
            deadline=(datetime.now(timezone.utc)+timedelta(hours=24)).isoformat())
        source=runs/"priority-YJaBCiNJ/pi-smoke"
        ep=source/"pi05/fifo-smoke-0-0"
        ep.mkdir(parents=True)
        output(ep/"configuration.json",{})
        output(ep/"sent-00001.npz",{})
        tune=runs/"fixed"
        tune.write_text("h10")
        model=dict(priority_pi=True,contract_sha256={k:digest(k) for k in ("checkpoint","normalization","sampling")},
            runtime_assets=dict(autotuning=dict(path=str(tune),bytes=3,sha256=sha(tune))),
            runtime_env=dict(XLA_FLAGS=f"--xla_gpu_load_autotune_results_from={tune} --xla_gpu_require_complete_aot_autotune_results"))
        output(source/"approved-profile.json",dict(models=dict(pi05=model),sim_python=sys.executable,gpu0_uuid=b.UUID))
        old=runs/"pi-k8-hlpe914v/compatibility"
        old.mkdir(parents=True)
        output(old/"h10-1.json",dict(gpu=dict(device=self.device)))
        self.calls=[]
        self.mode=""
        def imported(base,source):
            target=base/"compatibility-import.json"
            u.publish(target,dict(source=str(source),device=self.device,weights="abc"))
            u.publish(base/"compatibility-proof.json",{str(target):sha(target)})
        def receipts(root):
            return dict.fromkeys(range({"h10":400,"h12":300,"future":1900}[root.name]))
        for name,value in [("pi_batch.RUNS",runs),("pi_batch.hw.oft_active",lambda *a:False),
          ("pi_batch.initial_states",lambda:{f"{t}/{i}":digest([t,i]) for t in range(10) for i in range(10)}),
          ("pi_batch.restore",receipts),("pi_batch.supervise",self.launch),
          ("pi_batch.egl_gate",lambda *a:"egl"),("egl_check.gate",lambda *a:"egl"),
          ("import_h10.import_locked",imported),("smoke.supervise",self.egl)]:
            stack.enter_context(patch(name,value))
        for name in ("pi_batch.inspect","pi_batch.validate_pi","pi_batch.media","pi_batch.status","builtins.print","signal.signal"):
            stack.enter_context(patch(name))
        self.gpu=stack.enter_context(patch("smoke.gpu"))
        self.answer=stack.enter_context(patch("builtins.input",side_effect=["yes"]))
        real=subprocess.run
        def dispatch(cmd,*args,**kw):
            if len(cmd)<2 or Path(cmd[1]).name!="pi_horizon_probe.py":
                return real(cmd,*args,**kw)
            spec,target=cmd[2:4]
            self.calls.append(target.name)
            if self.mode=="probe" and target.name=="probe":
                raise subprocess.CalledProcessError(1,cmd)
            target.mkdir()
            if target.name=="tuning":
                f=target/"h12.pbtxt"
                f.write_text("abc")
                output(target/"manifest.json",dict(path=str(f),spec=sha(spec),sha256=sha(f),bytes=3,allocation=self.device))
            else:
                for h in (10,12):
                    for i in (1,2):
                        np.save(target/f"h{h}-{i}.npy",np.zeros((h,7)))
                        output(target/f"h{h}-{i}.json",dict(h=h,seed=7,weights="abc",gpu=dict(device=self.device)))
                output(target/"result.json",dict(spec=sha(spec),prefix_rmse=0))
        stack.enter_context(patch("subprocess.run",dispatch))

    def egl(self,cmd,env,*args,**kw):
        self.calls.append(env["MEASUREMENT_PHASE"])
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"],GPU1)

    def launch(self,cmd,env,*args,**kw):
        self.calls.append(env["MEASUREMENT_PHASE"])
        root=cmd[3]
        u.worker_gate(root,read(root/"plan.json"),float(cmd[4]),env["PI_GRANT_SHA"],self.calls[-1])
        pin=sha(root/"plan.json")
        if self.calls[-1].endswith("Study"):
            output(root/"finished.json",dict(plan=pin))
            return
        if self.mode=="interrupt":
            (self.base/"STOP").touch()
            return
        rows=read(root/"plan.json")["cells"]
        home=root/"session"
        if root.name=="h10":
            home=home/"pi05"
            (home/"interrupted").mkdir(parents=True)
            output(home/"interrupted/invalid.json",dict(reason="InterruptedAttempt"))
            output(home/"comparisons.json",dict(restart=True,alternate_prefix=True,extra_capture=True))
        cases={}
        for row in rows:
            x=row["coordinate"]
            if x["task"] not in (0,6) or x["trial"]:continue
            if root.name=="future" and x["policy"]!="oracle" and x["p"]!=50:continue
            label=f"fifo-smoke-{x['task']}-{x['p']}" if root.name=="h10" else row["cell_id"]
            cases[label]=row["cell_id"]
        if root.name=="h10":
            for label in ("restart","alternate-prefix","new-attempt","extra-capture","official-sync-0-0","official-sync-6-0"):
                cases[label]="diagnostic"
        n=len(cases)
        if root.name!="h10":cases["restart"]=list(cases)[-1 if root.name=="h12" else 0]
        for label,cid in cases.items():
            ep=home/label
            ep.mkdir(parents=True)
            f=ep/"configuration.json"
            output(f,{})
            output(ep/"audit.json",dict(status="FAIL" if self.mode=="fail" else "PASS",cell_id=cid,artifacts={str(f):sha(f)}))
        pins={str(f):sha(f) for f in home.rglob("*") if f.is_file()}
        output(root/"smoke.json",dict(plan=pin,cases=n,restart=True,artifacts=pins))
        if self.mode=="exit":raise ValueError("nonzero")
        if self.mode=="drift":
            p=read(root/"plan.json")
            p["cells"][0]["conditions"]["K"]=10
            import json
            (root/"plan.json").write_text(json.dumps(p))

    def run_batch(self):
        b.run(self.base,self.args)

    def test_all_phases_single_consent(self):
        self.run_batch()
        calls=["identify","render","h10 Smoke","h10 Study","tuning","probe","h12 Smoke","h12 Study","future Smoke","future Study"]
        self.assertEqual(self.calls,calls)
        self.run_batch()
        self.assertEqual(self.calls,calls)
        self.answer.assert_called_once()
        for part in b.COUNTS:
            root=self.base/part
            authority=read(root/"study.authority.json")
            self.assertEqual(authority["grant"],sha(self.base/"unattended.json"))
            self.assertEqual(authority["decision"],b.study_scope(root))
        self.args.bytes+=1
        with self.assertRaises(ValueError):self.run_batch()

    def test_failed_audit(self):
        self.mode="fail"
        with self.assertRaises(ValueError):self.run_batch()
        self.assertFalse((self.base/"h10/study.json").exists())

    def test_nonzero_after_gate(self):
        self.mode="exit"
        with self.assertRaises(ValueError):self.run_batch()
        with self.assertRaises(FileNotFoundError):self.run_batch()
        self.assertNotIn("h10 Study",self.calls)

    def test_plan_drift(self):
        self.mode="drift"
        with self.assertRaises(ValueError):self.run_batch()
        self.assertNotIn("h10 Study",self.calls)

    def test_failed_probe(self):
        self.mode="probe"
        with self.assertRaises(subprocess.CalledProcessError):self.run_batch()
        self.assertEqual(self.calls[-1],"probe")

    def test_resume(self):
        self.mode="interrupt"
        self.run_batch()
        (self.base/"STOP").rename(self.base/"STOP.saved")
        self.mode=""
        self.run_batch()
        self.assertEqual(self.calls[-1],"future Study")
        self.answer.assert_called_once()

    def test_declined(self):
        self.answer.side_effect=["no"]
        with self.assertRaises(ValueError):self.run_batch()
        self.assertFalse((self.base/"unattended.json").exists())
        self.assertFalse(self.calls)

    def test_limits(self):
        with patch("pi_batch.disk_bytes",return_value=self.args.bytes),self.assertRaises(ValueError):self.run_batch()
        with patch("smoke.gpu",side_effect=ValueError("conflict")),self.assertRaises(ValueError):self.run_batch()
        self.args.deadline="2000-01-01T00:00:00+09:00"
        with self.assertRaises(ValueError):self.run_batch()
        self.answer.assert_not_called()
        self.assertFalse(self.calls)
