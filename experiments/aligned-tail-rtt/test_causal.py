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

    def test_prefix_does_not_count_a_copy_twice(self):
        import shutil
        import calibrate
        with TemporaryDirectory() as d:
            root=Path(d)/"raw"
            pr=profiles("smoke")["libero_object__pi05"]
            cal=root/"calibration.json"
            for level in (0,50):
                path=root/("sync" if not level else "cal_phys50_50")
                mock_launch(SimpleNamespace(go_profile=pr,out=path,scope="smoke",
                    mode="aligned_tail" if level else "sync",period_mode=CAL50 if level else "fixed_50ms",
                    overlap_pct=level,calibration=cal if level else None,resume=False))
                if not level:publish(cal,calibrate.build(path))
            shutil.copytree(path,root/"copy")
            def source(folder,wt):
                plan=read(folder/"plan.json")
                return plan,{u:dict(folder=str(folder/"attempts"/u[0]),summary=r["summary"],
                    audit_sha=sha(folder/"attempts"/u[0]/"audit.json")) for u,r in done(folder,plan).items()}
            with patch("prefix_report.audited",source):
                cov=prefix.report(root,Path(d)/"analysis")
                self.assertEqual((cov["status"],cov["planned"],cov["read"]),("incomplete",2,2))
                self.assertIn("duplicate",str(cov["conditions"]))

    def test_prefix_whole_condition_missing(self):
        from go_sweep import header
        from tail_spec import GO_PLAN
        with TemporaryDirectory() as d:
            root=Path(d)/"go"
            root.mkdir()
            ps=profiles("smoke")
            h=header("smoke",ps)
            publish(root/"sweep.json",h)
            # One of the eight B conditions exists. A scan of existing paths alone says PASS.
            job=next(j for j in h["jobs"] if j["condition"]["p"])
            child=root/job["path"]
            child.mkdir(parents=True)
            publish(child/"plan.json",dict(profile=ps[job["group"]],schema=GO_PLAN.schema,
                    condition=job["condition"],scope="smoke",trials=h["trials"],measurement_id="demo"))
            rows=[dict(warmup=2,initial=1,drain=0,not_installed=0)]*2
            with patch("prefix_report.condition_data",return_value=([],[],rows,[])):
                cov=prefix.report(root,Path(d)/"analysis")
            self.assertEqual((cov["status"],cov["planned"],cov["read"]),("incomplete",16,2))
            self.assertEqual(sum(c["status"]=="missing" for c in cov["conditions"]),7)

    def test_verified_paths_cli(self):
        import subprocess
        import sys
        from go_sweep import header
        from tail_spec import SCHEMA, trials, GO_PLAN
        from source_audit import GO, SPATIAL
        with TemporaryDirectory() as d:
            base=Path(d)
            go=base/"go-b-experiment"/"pilot"
            go.mkdir(parents=True)
            ps=profiles("pilot")
            groups={}
            for key,pr in ps.items():
                f=go.parent/(key+".json")
                publish(f,{"id":key})
                pr.update(revision=GO,profile_file=str(f),profile_sha=sha(f))
                groups[key]=dict(profile=str(f),profile_sha=sha(f),model=pr["model"],suite=pr["suite"])
            ledger=go.parent/"assets.json"
            publish(ledger,dict(schema=GO_PLAN.schema+".assets",groups=groups,approved_by="test"))
            for pr in ps.values():pr.update(assets_sha=sha(ledger))
            publish(go/"sweep.json",header("pilot",ps))
            def cli(item,*args):
                return subprocess.run([sys.executable,"causal_paths.py",item,"--runs",base,*args],
                    capture_output=True,text=True)
            for item,expected in [("go",go),("assets",ledger)]:
                result=cli(item)
                self.assertEqual((result.returncode,result.stdout.strip()),(0,str(expected)),result.stderr)
            f.write_text("modified")
            self.assertNotEqual(cli("assets").returncode,0)
            self.assertNotEqual(cli("study").returncode,0)
            for k in (1,2):
                study=base/f"aligned-tail-ab-{k}"/"study"
                for m in K:
                    sync=study/m/"sync"
                    sync.mkdir(parents=True)
                    path=sync/"plan.json"
                    publish(path,dict(schema=SCHEMA,scope="study",trials=trials("study"),
                        condition=dict(mode="sync"),profile=dict(revision=SPATIAL,suite="libero_spatial",model=m)))
                    publish(sync.parent/"calibration.json",dict(source=str(sync),source_sha=sha(path),scope="study"))
                result=cli("study")
                if k==1:
                    self.assertEqual(result.stdout.strip(),str(study),result.stderr)
                else:
                    self.assertNotEqual(result.returncode,0)
                    self.assertEqual(cli("study","--study",study).stdout.strip(),str(study))
            path.write_text("changed")
            self.assertNotEqual(cli("study","--study",study).returncode,0)

    def test_prefix_partial_study_cli(self):
        import subprocess
        import sys
        from tail_spec import HERE
        with TemporaryDirectory() as d:
            root=Path(d)/"study"
            root.mkdir()
            result=subprocess.run([sys.executable,HERE/"prefix_report.py","--spatial-baseline",
                "--root",root,"--out",Path(d)/"out"],capture_output=True,text=True)
            self.assertEqual(result.returncode,2,result.stderr)
            cov=json.loads(result.stdout)
            self.assertEqual((cov["planned"],cov["read"],cov["status"]),(400,0,"incomplete"))
            self.assertFalse(any("_25" in item["root"] for item in cov["conditions"]))
            self.assertFalse(list(root.iterdir()))
