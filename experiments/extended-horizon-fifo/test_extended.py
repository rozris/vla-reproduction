import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from evaluate import evaluate
from audit import audit,read_csv
from test_scheduler import ClockFixture


def scripted(obs,rid):
    a=np.tile(np.arange(12)[:,None]+100*rid,(1,7)).astype(float)
    a[:,-1]=1
    return a,a.copy(),.01,"scripted"


class ExtendedTests(unittest.TestCase):
    def test_boundaries(self):
        for p,policy in ((0,"fifo_full"),(50,"align12"),(50,"fifo_full")):
            for n in (1,4,5,8,9,12,16,17,220):
                with self.subTest(p=p,policy=policy,n=n), TemporaryDirectory() as tmp:
                    root=Path(tmp)/"trial"
                    evaluate(ClockFixture(),scripted,root,p=p,policy=policy,limit=n)
                    audit(root,p,n)
                    for j,a in enumerate(read_csv(root/"action_trace.csv")):
                        offset=4 if policy=="align12" and j>=8 else 0
                        self.assertEqual(json.loads(a["applied"])[0],100*(1+j//8)+j%8+offset)

    def test_faults(self):
        for filename,old,new in [("events.jsonl",'"action_begin"','"action_end"'),
                                ("inference_requests.csv","[1, 2, 3, 4]","[1, 2, 3, 3]"),
                                ("inference_requests.csv",",12,8,4,",",8,12,4,")]:
            with TemporaryDirectory() as tmp:
                root=Path(tmp)/"trial"
                evaluate(ClockFixture(),scripted,root,p=50,policy="align12",limit=17)
                path=root/filename
                text=path.read_text()
                self.assertIn(old,text)
                path.write_text(text.replace(old,new))
                with self.assertRaises(ValueError):audit(root,50,17)

    def test_fixed_input_actual_placeholder_and_head_methods(self):
        # Execute the pinned pure tensor methods without loading CUDA/remote weights.
        import ast
        import torch
        from contract import ROOT
        prismatic=ROOT/"openvla-oft/prismatic"
        def method(path,cls,name,scope):
            module=ast.parse(path.read_text())
            owner=next(c for c in module.body if getattr(c,"name",None)==cls)
            fn=next(f for f in owner.body if getattr(f,"name",None)==name)
            exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),scope)
            return scope[name]
        from types import SimpleNamespace
        head=torch.nn.Linear(7*3,7)
        ids=torch.tensor([[1,2,3]])
        for h in (8,12):
            scope=dict(torch=torch,NUM_ACTIONS_CHUNK=h,ACTION_DIM=7,STOP_INDEX=2)
            prepare=method(prismatic/"extern/hf/modeling_prismatic.py","OpenVLAForActionPrediction",
                           "_prepare_input_for_action_prediction",scope)
            tokens,mask=prepare(None,ids,torch.ones_like(ids))
            self.assertEqual(tuple(tokens.shape),(1,3+7*h+1))
            self.assertEqual(mask.shape,tokens.shape)
            hidden=torch.arange(7*h*3,dtype=torch.float32).reshape(1,7*h,3)
            apply=method(prismatic/"models/action_heads.py","L1RegressionActionHead","predict_action",scope)
            out=apply(SimpleNamespace(model=head),hidden)
            self.assertTrue(torch.equal(out,head(hidden.reshape(1,h,21))))
