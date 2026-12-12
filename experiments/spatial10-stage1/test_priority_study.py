import copy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import paths
from batch import output,code
from design import CLOCK,digest,sampling
from inventory import read,sha
from priority_plan import conditions,load,OFT,PI
from priority_runner import launchable,restore,signature
from priority_report import summarize


class Priority(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states={f"{t}/{i}":digest([t,i]) for t in range(10) for i in range(10)}
        cls.pins={m:{k:digest([m,k]) for k in ("normalization","sampling","checkpoint")} for m in (OFT,PI)}
        cls.rows=conditions(cls.states,cls.pins)

    def test_full_ids_and_scope(self):
        from collections import Counter
        seen=set()
        for row in self.rows:
            c=row["coordinate"];m=c["model"];self.assertIn(m,(PI,OFT))
            initial=self.states[f"{c['task']}/{c['trial']}"];pin=self.pins[m]
            full=dict(**CLOCK,**c,initial=initial,normalization=pin["normalization"],
                      sampling=sampling(c,initial,pin["checkpoint"],pin["sampling"]))
            self.assertEqual(row["cell_id"],digest(full))
            self.assertTrue(set(row["requires"])<=seen);seen.add(row["cell_id"])
        self.assertEqual(len(seen),2600)
        self.assertEqual(Counter(r["priority"] for r in self.rows if r["source"]),{1:160,2:60,3:60,4:240})

    def test_approval_and_tampered_scope(self):
        from oft_preflight import UUID
        with TemporaryDirectory() as t:
            root=Path(t)
            r=dict(code=code(),states=self.states,pins=self.pins,adopted={},max_priority=1);output(root/"review.json",r)
            p=dict(cells=self.rows,priority=1,scope=[OFT,PI],gpu=UUID,code=r["code"],review_sha256=sha(root/"review.json"))
            output(root/"plan.json",p)
            with self.assertRaises(FileNotFoundError):load(root)
            output(root/"approval.json",dict(schema="priority-approval-v1",subject="fixture",plan_sha256="wrong"))
            with self.assertRaisesRegex(ValueError,"approval"):load(root)
            (root/"plan.json").unlink()
            output(root/"plan.json",dict(p,priority=2))
            with self.assertRaisesRegex(ValueError,"priority exceeds"):load(root,False)
            (root/"plan.json").unlink()
            output(root/"plan.json",dict(p,scope=[PI,"cosmos_policy"]))
            with self.assertRaises(ValueError):load(root,False)

    def test_resume_and_corruption(self):
        row=self.rows[0];cid=row["cell_id"];p=dict(cells=[row]);r=dict(adopted={})
        with TemporaryDirectory() as t:
            root=Path(t);ledger=root/"ledger";ledger.mkdir()
            ep=root/"partial";ep.mkdir()
            self.assertFalse(restore(root,p,r,"plan"))
            payload=ep/"data";payload.write_bytes(b"12")
            proof=ep/"audit.json"
            output(proof,dict(cell_id=cid,plan_sha256="plan",episode=str(ep),metrics={},
                              pins={str(payload):sha(payload)},signatures={str(payload):signature(payload)}))
            entry=dict(cell_id=cid,plan_sha256="plan",episode=str(ep),metrics={},dependencies={},
                       receipt=str(proof),sha256=sha(proof),audit="PASS")
            output(ledger/(cid+".json"),entry)
            self.assertEqual(list(restore(root,p,r,"plan")),[cid])
            with self.assertRaises(FileExistsError):output(ledger/(cid+".json"),entry)
            with self.assertRaises(KeyError):restore(root,dict(cells=[dict(row,requires=["missing"])]),r,"plan")
            payload.write_bytes(b"34")
            with self.assertRaisesRegex(ValueError,"changed evidence"):restore(root,p,r,"plan")
            proof.unlink()
            with self.assertRaises(FileNotFoundError):restore(root,p,r,"plan")

    def test_deadline_and_partial_statistics(self):
        self.assertFalse(launchable(93,100,3,[4]))
        self.assertTrue(launchable(92,100,3,[4]))
        with TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"ledger").mkdir()
            output(root/"review.json",dict(adopted={}))
            output(root/"plan.json",dict(cells=self.rows,priority=1,review_sha256=sha(root/"review.json"),code=code()))
            summary,rows,_=summarize(root)
            self.assertEqual(summary["priority"][1]["remaining"],800)
            self.assertEqual(set(summary["priority"]),{1})
            self.assertEqual(rows,[])
            self.assertTrue(all(c["success_rate"] is None for c in summary["conditions"]))

    def test_unfinished_episode_rejected(self):
        from priority_evidence import audit_new
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                audit_new(Path(tmp),next(r for r in self.rows if r["conditions"]["model"]==PI),{},{})

    def test_gpu_index(self):
        from smoke import query
        with patch("smoke.subprocess.check_output",return_value="GPU0") as run:
            query("--query-gpu=uuid")
            self.assertEqual(run.call_args.args[0][:3],["nvidia-smi","-i","0"])

    def test_worker_safe_stop_resume_and_retry(self):
        from contextlib import contextmanager
        import time
        from priority_runner import worker
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for k in ("pi","oft","ledger","runs"):(root/k).mkdir()
            output(root/"pi/approved-profile.json",{"models":{PI:{}}})
            output(root/"oft/approved-profile.json",{})
            end=time.time()+10000
            pirows=[x for x in self.rows if x["conditions"]["model"]==PI][:3]
            plan=dict(cells=pirows,priority=1,margin=1,deadline=end)
            review=dict(pi=str(root/"pi"),oft=str(root/"oft"),adopted={})
            starts=[];sessions=[];attempts=[]
            @contextmanager
            def server(config,session):
                sessions.append(session)
                yield None,"cpu-double"
            def measure(ep,ch,instance,pi,t,p,phase,trial):
                ep.mkdir();starts.append(ep.name);attempts.append(ep)
                if len(starts)==1:(root/"STOP").touch()
            def audit(ep,row,review,done):
                if len(starts)==2:raise ValueError("injected incomplete evidence")
                return {},dict(episode_wall_s=None)
            with (patch.dict(os.environ,SPATIAL10_SUPERVISED=str(os.getpgrp()),CUDA_VISIBLE_DEVICES="0"),
                  patch("priority_runner.load",return_value=(plan,review,"pin")),
                  patch("runtime.server",server),patch("episode.episode",measure),patch("priority_runner.audit_new",audit)):
                worker(root,1,end)
                self.assertEqual(len(list((root/"ledger").iterdir())),1)
                (root/"STOP").unlink()
                with self.assertRaisesRegex(ValueError,"injected"):worker(root,1,end)
                worker(root,1,end)
                worker(root,1,end)
            self.assertEqual(starts,[pirows[i]["cell_id"] for i in (0,1,1,2)])
            self.assertEqual(len(sessions),3)
            self.assertNotEqual(attempts[1],attempts[2])
            self.assertTrue(attempts[1].exists())

    def test_native_study_plans(self):
        import subprocess
        import sys
        from oft_preflight import groups,validate_plan
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            for i,(family,policy,p,delta) in enumerate(groups()):
                folder=base/str(i)
                folder.mkdir()
                subprocess.run([sys.executable,paths.HERE/"oft_child.py","plan",family,folder,
                                "--study","--base",base,"--a1",base,"--p",str(p),"--delta",str(delta),
                                "--predictor",policy],check=True)
                cfg=read(folder/"plan.json")
                validate_plan(cfg,family,policy,p,delta,study=True)
                with self.assertRaises(ValueError):
                    validate_plan(dict(cfg,seed=42),family,policy,p,delta,study=True)

    def test_historical_normalization_requires_wire_agreement(self):
        from bridge import effective_unnorm
        with TemporaryDirectory() as tmp:
            ep=Path(tmp)/"episode"
            session=ep.parent/"model/requests/archived"
            session.mkdir(parents=True)
            md=dict(trace_session="archived")
            with self.assertRaises(ValueError):effective_unnorm(ep,md)
            output(session/"00001.json",dict(signature=dict(unnorm_key="libero_spatial")))
            self.assertEqual(effective_unnorm(ep,md),"libero_spatial")
            with self.assertRaises(ValueError):effective_unnorm(ep,dict(md,unnorm_key="other"))
            output(session/"00002.json",dict(signature=dict(unnorm_key="different")))
            with self.assertRaises(ValueError):effective_unnorm(ep,md)
