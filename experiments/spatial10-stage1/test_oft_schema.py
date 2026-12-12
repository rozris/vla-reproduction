"""Exercise Stage 1 readers against files written by the three native evaluators."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import paths
from oft import compare_capture, request_count, rows
from priority_evidence import metrics
from priority_plan import PI_SMOKE_REV, pi_source


class SchemaTests(unittest.TestCase):
    def test_native_outputs(self):
        for family, folder, h in (("h8","simplified-time-control",8),
                                  ("h12","extended-horizon-fifo",12),
                                  ("future","future-state-lookahead",8)):
            with self.subTest(family=family), TemporaryDirectory() as tmp:
                root=Path(tmp)
                script="""
import sys
from pathlib import Path
root=Path(sys.argv[1])
if sys.argv[2]=="future":
    from test_future import Tests
    for name in ("omit","keep"):
        Tests().case(root/name,frame=(lambda world:world.capture()) if name=="keep" else None)
else:
    from evaluate import evaluate
    from test_scheduler import ClockFixture, scripted
    if sys.argv[2]=="h12":
        from test_extended import scripted
    for name in ("omit","keep"):
        (root/name).mkdir()
        evaluate(ClockFixture(),scripted,root/name/"trace",p=50,limit=17,
                 frame=(lambda world,*args:world.capture()) if name=="keep" else None)
"""
                subprocess.run([sys.executable,"-c",script,root,family],
                               cwd=paths.HERE.parent/folder,check=True)
                for name in ("omit","keep"):
                    ep=root/name
                    cfg=ep/"configuration.json"
                    data=json.loads(cfg.read_text()) if cfg.exists() else {}
                    data.update(overlap_pct=50,policy_metadata=dict(chunk_size=h,trace_session=name))
                    cfg.write_text(json.dumps(data))
                    if family=="future":
                        count=json.loads((ep/"episode.json").read_text())["issued"]
                    else:
                        count=request_count(ep,h)
                        self.assertEqual(count,3)
                    session=root/"model/requests"/name
                    session.mkdir(parents=True)
                    for i in range(1,count+3):
                        file=session/f"{i:05d}.npz"
                        np.savez(file,canonical=np.zeros((h,7)))
                        record=dict(request_id=i,task="fixture",signature={},obs_hash={})
                        if h==12:record["action_hidden_shape"]=[1,84,1]
                        file.with_suffix(".json").write_text(json.dumps(record))
                    result=metrics(ep,dict(model="openvla_oft",H=h,policy="oracle" if family=="future" else "fifo"))
                    self.assertEqual(result["actions"],17)
                compare_capture(root/"omit",root/"keep",family=="future")
                if h==12:
                    path=root/"keep/trace/episodes.csv"
                    terminal,=rows(path)
                    for value in ("2",None):
                        if value is None:terminal.pop("issued_requests")
                        else:terminal["issued_requests"]=value
                        with path.open("w") as stream:
                            writer=csv.DictWriter(stream,fieldnames=list(terminal))
                            writer.writeheader()
                            writer.writerow(terminal)
                        with self.assertRaisesRegex(ValueError,"issued_requests"):
                            compare_capture(root/"omit",root/"keep",False)
                if family=="h8":
                    path=root/"keep/trace/inference_requests.csv"
                    path.write_text("".join(path.read_text().splitlines(True)[:-1]))
                    with self.assertRaises(ValueError):compare_capture(root/"omit",root/"keep",False)

    def test_reject_unknown_pi_source(self):
        profile=dict(code_commit="0"*40,approved_scope="pi05")
        receipt=dict(code=dict(commit=profile["code_commit"]),status="awaiting_review",subject="pi05",fifo_smokes=8)
        with self.assertRaisesRegex(ValueError,"unreviewed"):pi_source(receipt,profile)
        receipt["code"]=dict(commit=PI_SMOKE_REV,scripts={})
        with self.assertRaisesRegex(ValueError,"manifest|identity"):pi_source(receipt,dict(profile,code_commit=PI_SMOKE_REV))
