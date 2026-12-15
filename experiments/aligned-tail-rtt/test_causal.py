"""Synthetic source and wire faults. Nothing is fetched from the lab."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import prefix_report as prefix
import spatial_plan
from tail_spec import CAL50, sha, read, K, publish
from test_go import profiles,mock_launch
from tail_audit import done


class Sources(unittest.TestCase):
    def test_prefix(self):
        x=np.zeros((8,7))
        actions=[dict(n=i,rid=1 if i<8 else 2,index=i if i<8 else 4,action=[0.]*7) for i in range(9)]
        req=[dict(rid=1,capture_n=0,installed_at=0),dict(rid=2,capture_n=4,installed_at=8),
             dict(rid=3,capture_n=8,installed_at=None,event="drain")]
        def compare():
            return prefix.analyze({},4,req,actions,lambda rid:x)
        steps,chunks,t=compare()
        self.assertEqual((len(steps),len(chunks),t["drain"],t["initial"],t["warmup"]),(4,1,1,1,2))
        self.assertEqual(t["translation_l2_mean"],0)
        x[1,0]=3
        steps,chunks,t=compare()
        self.assertEqual([r["translation_l2"] for r in steps],[0,3,0,0])
        self.assertEqual(chunks[0]["switch_translation_l2"],0)
        actions[8]["index"]=0
        with self.assertRaises(ValueError):compare()
        actions[8]["index"]=4
        req[1]["capture_n"]=3
        with self.assertRaises(ValueError):compare()
        with TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):prefix.decode(Path(d),2)
            src=Path(d)/"source"
            src.mkdir()
            report=prefix.report(src,Path(d)/"report")
            self.assertEqual(report["status"],"unavailable")
            self.assertFalse(list(src.iterdir()))

    def test_read_only_b(self):
        import calibrate
        with TemporaryDirectory() as d:
            root=Path(d)/"study"
            pr=profiles("smoke")["libero_object__pi05"]
            cal=root/"calibration.json"
            for p in (0,50):
                path=root/("sync" if not p else "cal_phys50_50")
                mock_launch(SimpleNamespace(go_profile=pr,out=path,scope="smoke",mode="aligned_tail" if p else "sync",
                           period_mode=CAL50 if p else "fixed_50ms",overlap_pct=p,
                           calibration=cal if p else None,resume=False))
                if not p:publish(cal,calibrate.build(path))
            def source(folder,wt):
                plan=read(folder/"plan.json")
                return plan,{u:dict(folder=str(folder/"attempts"/u[0]),summary=r["summary"],
                             audit_sha=sha(folder/"attempts"/u[0]/"audit.json")) for u,r in done(folder,plan).items()}
            with patch("prefix_report.audited",source):
                before={f:sha(f) for f in root.rglob("*") if f.is_file()}
                result=prefix.report(root,Path(d)/"analysis")
                self.assertEqual((result["read"],result["status"]),(2,"PASS"))
                self.assertEqual(before,{f:sha(f) for f in root.rglob("*") if f.is_file()})
                wire=next(path.glob("attempts/*/wire-2.npz"))
                wire.write_bytes(b"altered")
                self.assertEqual(prefix.report(root,Path(d)/"bad")["read"],0)
                wire.unlink()
                self.assertEqual(prefix.report(root,Path(d)/"missing")["conditions"][0]["status"],"unavailable")

    def test_import_provenance(self):
        rows={"0/0":{"audit_sha":"a"}}
        self.assertEqual(spatial_plan.merge(rows,{},{}),rows)
        with self.assertRaises(ValueError):spatial_plan.merge(rows,rows,{})
        with self.assertRaises(ValueError):spatial_plan.merge(rows,rows,{"0/0":"b"})
        self.assertEqual(spatial_plan.merge(rows,rows,{"0/0":"a"}),rows)
