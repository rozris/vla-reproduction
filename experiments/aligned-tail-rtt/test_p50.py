import os
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from object_diag import dispatch,plan_header
from object_spec import allocation,treatment
from object_audit import replay
from p50_protocol import audit,expected,seed,SPEC,uids
from tail_spec import DESIGNS,HERE,K,P50_SCHEMAS,P50_MODES,publish,read,sha
from tail_audit import trial_seed
from test_libero4 import fixtures
from test_object import fake_group,make_header,simulate


def fixture(suite,schema,scope="smoke"):
    ps=make_header()["profiles"]
    devices={m:p["device"] for m,p in ps.items()}
    src=fixtures("trials5" if scope=="pilot" else "smoke")
    for m,p in ps.items():
        p.update(src[suite+"__"+m])
        p.update(experiment=schema,with_head=False,scope=scope,device=devices[m],
                 allocation_sha=allocation(devices,schema),seed_rule=SPEC["seed_rule"])
        p["trial_seeds"]={u:trial_seed(p,u) for u in uids(scope)}
    return plan_header(ps)


class Inline:
    """Fix mock wall ordering for trace equality. Supervisor tests use real workers."""
    def __init__(self,**kwargs): pass
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def submit(self,fn,*args):
        from concurrent.futures import Future
        f=Future()
        f.set_result(fn(*args))
        return f


class Plans(unittest.TestCase):
    def test_matrix(self):
        for suite in SPEC["budget"]:
            for scope,count in [("smoke",12),("pilot",300)]:
                h=fixture(suite,P50_SCHEMAS[1],scope)
                for m,p in h["profiles"].items():
                    for u in h["trials"]:
                        self.assertEqual(seed(p,u),trial_seed(p,u))
                        if suite=="libero_object":
                            self.assertEqual(seed(p,u),trial_seed(dict(p,experiment="object_queue_diag_v1"),u))
                with TemporaryDirectory() as d:
                    dest=Path(d)/"preview"
                    for phase,n in [("all",count),("sync",count//3),("compare",2*count//3)]:
                        raw=subprocess.check_output([sys.executable,"-S",HERE/"p50_diag.py","--suite",suite,
                            "--scope",scope,"--out",dest,"--gpu-map","openvla_oft=0,pi05=1",
                            "--phase",phase,"--dry-run"])
                        rows=list(map(json.loads,raw.splitlines()))
                        self.assertEqual(sum(r["trials"] for r in rows),n)
                        for r in rows:
                            self.assertEqual(r["physics_ticks"],25)
                            self.assertEqual(r["budget"],SPEC["budget"][suite])
                            self.assertEqual(r["control_period_ns"],None if r["p"] else 50000000)
                    self.assertFalse(dest.exists())
        layout=DESIGNS[P50_SCHEMAS[0]]
        for bad in ["sync_d","head_d","tail_a"]:
            with self.assertRaises(ValueError):
                layout.condition("libero_goal","pi05",bad,*treatment(bad),preview=True)

    @patch("object_queue.ThreadPoolExecutor",Inline)
    def test_queue_parity(self):
        for suite,budget in SPEC["budget"].items():
            for mode in P50_MODES:
                for model,k in K.items():
                    for n in (range(1,budget+2) if os.getenv("P50_ALL_N") else (1,k-1,k,k+1,budget,budget+1)):
                        for jitter in ((0,) if os.getenv("P50_ALL_N") else (-500,0,500)):
                            original=simulate(mode,model,n,jitter) if suite=="libero_object" else None
                            with patch("test_object.DUAL",P50_SCHEMAS[0]),patch("test_object.SUITE",suite):
                                c,ev=simulate(mode,model,n,jitter)
                            s,req,actions=replay(c,ev)
                            self.assertEqual((s["success"],s["N"]),(n<=budget,min(n,budget)))
                            if original:
                                self.assertEqual(ev,original[1])
                            actions[0]["ticks"]=24
                            with self.assertRaises(ValueError):replay(c,ev)

    def test_supervisors(self):
        with TemporaryDirectory() as d:
            for schema in P50_SCHEMAS:
                root=Path(d)/schema
                root.mkdir()
                h=fixture("libero_10",schema)
                publish(root/"sweep.json",h)
                a=SimpleNamespace(out=root,phase="sync",fault="")
                dispatch(a,h,fake_group)
                def status():
                    cmd=[sys.executable,HERE/"p50_protocol.py","audit","--root",root]
                    proc=subprocess.run(cmd,capture_output=True)
                    return proc.returncode,json.loads(proc.stdout)
                rc,data=status()
                self.assertEqual((rc,data.get("valid")),(2,4),data)
                a.phase="compare"
                dispatch(a,h,fake_group)
                dispatch(a,h,lambda *_:self.fail("duplicate"))
                rc,data=status()
                self.assertEqual((rc,data.get("valid")),(0,12),data)
                from p50_report import report
                report([root],Path(d)/(schema+"-report"))
                path=root/"pi05"/"calibration.json"
                path.write_bytes((root/"openvla_oft"/"calibration.json").read_bytes())
                self.assertEqual(status()[0],3)
