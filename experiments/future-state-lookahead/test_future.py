from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from engine import evaluate,write_json
from evidence import audit


class World:
    def __init__(self,end=None,done_at=None):
        self.x=0.
        self.n=0
        self.end=end
        self.done_at=done_at
        self.core=SimpleNamespace(done=False,action_spec=(-np.ones(7),np.ones(7)))
        self.last_ticks=25
    def step(self,a):
        self.n+=1
        self.x+=a[0]
        self.core.done=self.n==self.done_at
        return self.n==self.end
    def capture(self):return {'x':np.array([self.x])}
    def elapsed(self):return self.n*.05
    def telemetry(self):return {'x':self.x}


def predict(obs):
    a=np.ones((8,7))*.25
    a[:,0]=np.arange(8)*.01+obs['x'][0]*.001
    return a,a.copy(),0.,'scripted'


class Tests(unittest.TestCase):
    def case(self,root,p=50,n=17,mode='oracle',d=0.,end=None,shadow_end=None,done_at=None):
        root.mkdir()
        c=dict(fixture=True,p=p,predictor=mode,delta=d,budget=n)
        write_json(root/'configuration.json',c)
        def sync(a,b):b.x,b.n=a.x,a.n
        with patch('engine.synchronize',sync),patch('engine.state',lambda w:w.capture()):
            result=evaluate(World(end),World(end if mode=='oracle' else shadow_end,done_at),predict,root,
                            predictor=mode,p=p,delta=d,budget=n)
        audit(root)
        return result

    def test_boundaries(self):
        with TemporaryDirectory() as tmp:
            for p,L in ((0,0),(10,1),(25,2),(50,4)):
                for n in (1,4,5,8,9,12,16,17,220):
                    res=self.case(Path(tmp)/f'{p}-{n}',p,n)
                    self.assertEqual(res['issued'],(n+7)//8)
                    self.assertEqual(res['shadow_steps'],L*((n-1)//8))
    def test_success_and_unavailable(self):
        with TemporaryDirectory() as tmp:
            r=Path(tmp)
            for n in (4,6,8,11):
                self.assertEqual(self.case(r/str(n),end=n)['reason'],'success')
            for success,reason in [(None,'prediction_unavailable'),(8,'success')]:
                self.assertEqual(self.case(r/reason,mode='gain_mismatch',d=.1,end=success,done_at=6)['reason'],reason)
            self.assertEqual(self.case(r/'shadow-success',mode='gain_mismatch',d=-.1,shadow_end=6)['reason'],'policy_budget')
    def test_corruption(self):
        with TemporaryDirectory() as tmp:
            for fault in ('oracle','sign','origin','order','rng','gain','main','skip'):
                root=Path(tmp)/fault
                self.case(root,mode='oracle' if fault=='oracle' else 'gain_mismatch',d=0. if fault=='oracle' else -.25)
                path=root/'events.jsonl'
                rows=[json.loads(x) for x in path.read_text().splitlines()]
                def ev(kind):return next(e for e in rows if e['kind']==kind and e['n']>=4)
                if fault=='oracle':
                    np.savez(root/'true-5.npz',x=np.array([1e-16]))
                elif fault=='sign':ev('shadow_step')['command'][0]*=-1
                elif fault=='origin':ev('model_request')['origin']='true-8'
                elif fault=='order':ev('receipt')['host_ns']+=10**16
                elif fault=='rng':ev('source_unchanged')['rng_after']='modified'
                elif fault=='gain':ev('forecast_trigger')['delta']+=.2
                elif fault=='main':ev('action_end')['ticks']+=1
                else:ev('action_begin')['index']=8
                path.write_text(''.join(json.dumps(e)+'\n' for e in rows))
                with self.assertRaises(ValueError):audit(root)
