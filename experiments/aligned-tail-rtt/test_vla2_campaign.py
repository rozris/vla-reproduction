"""Full CPU orchestrator rehearsal. Patches only site access, permission and GPU process launch."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
import uuid

from vla2 import engine, ledger, plan, report
from vla2.base import GPU, checked, locked, publish, read
from vla2.run import run
from vla2.worker import claim
from test_vla2_runtime import SITE, who


class Campaign(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        temp = Path(stack.enter_context(TemporaryDirectory()))
        self.root = temp/'study'
        self.calls = []
        self.fail_once = False
        stack.enter_context(patch('vla2.run.exclusive',return_value=nullcontext()))
        stack.enter_context(patch('vla2.run.preflight',return_value=dict(SITE,devices={str(i):dict(index=i,uuid=GPU[i][0]) for i in GPU})))
        stack.enter_context(patch('vla2.run.guard'))
        allocation = dict(end=time.time()+1000,cap=1<<30,reserve=1<<30,approval='CPU_TEST_ONLY')
        stack.enter_context(patch('vla2.run.authorize',return_value=allocation))
        stack.enter_context(patch('smoke.supervise',side_effect=self.process))

    def prepare(self,**kwargs):
        self.p = plan.make(kwargs)
        plan.save(self.p,self.root)

    def process(self,command,environment,device_uuid,*args,**kwargs):
        session=Path(command[-1])
        stage=session.parent
        area=stage.parent.parent
        info=checked(stage/'round.json')
        rt=checked(area/'runtime.json')
        worker=info['workers'][session.name]
        m=worker['model']
        idx=worker['index']
        assert environment['CUDA_VISIBLE_DEVICES']==device_uuid
        jobs={j['uid']:j for j in self.p['jobs']}
        conditions=(checked(area/'resolved.json') if info['async_phase'] else self.p)['conditions']
        publish(session/'loaded.json',locked(dict(model=m)))
        until=time.monotonic()+8
        while not (stage/'evaluate').exists():
            assert time.monotonic()<until and not (stage/'abort').exists()
            time.sleep(.005)
        seen=[]
        for uids in claim(stage,info['blocks'],session.name,m):
            # Force enough work for both homogeneous claimants to participate.
            time.sleep(.003)
            for uid in uids:
                if self.fail_once and idx==1:
                    self.fail_once=False
                    raise RuntimeError('simulated loss of one lane')
                j=jobs[uid]
                c=conditions[j['condition']]
                delay=126648000 if m=='openvla_oft' else 96648000
                e=engine.mock(c,[delay],13)
                shift=len(seen)*10**10
                for x in e:
                    for k in ('send','received','wall','begin','end'):
                        if k in x:
                            x[k]+=shift
                d=dict(who(j,rt['topology'],idx),round_id=stage.name,worker_id=session.name)
                ledger.commit_record(area,rt,j,c,e,d,uuid.uuid4().hex)
                self.calls.append((str(area),uid))
                seen.append(uid)
        publish(session/'completed.json',locked(dict(uids=seen)))

    def test_full_long_700(self):
        self.prepare(preset='long-pilot')
        smoke=run(self.root,dict(load='serial,dual'),True)
        self.assertEqual([x['valid'] for x in smoke],[28,28])
        prior=None
        for stage,total in [('B',300),('C',500),('D',700)]:
            run(self.root,dict(stage=stage,resume=True))
            report1=report.document(self.root,{},brief=True)
            self.assertEqual(report1['valid'],total)
            seal=checked(self.root/'resolved.json')
            self.assertEqual([v["episodes"] for v in seal['calibrations'].values()],[50,50])
            if prior:
                self.assertEqual(prior,seal)
            prior=seal
            print("CPU-only full coordinator",stage,total,seal['sha256'])
        self.assertEqual(run(self.root,dict(stage='D',resume=True))[0]['pending'],0)
        self.assertEqual(len(set(self.calls)),len(self.calls))
        self.assertEqual(len(self.calls),756)
        full=report.document(self.root,{})
        self.assertEqual(len(full['summary']),14)
        self.assertEqual(len(full['tasks']),140)
        child=self.root.parent/'long-30'
        expanded=ledger.extend(self.root,child,dict(trials='0-29'),True)
        self.assertEqual((expanded['planned'],expanded['reused'],expanded['remaining']),(4200,700,3500))
        self.assertEqual(report.document(child,{},brief=True)['valid'],700)

    def test_lane_failure_does_not_discard_peer(self):
        self.prepare(model='openvla_oft,pi05',tasks='0,6',trials='0',overlap_pct='50')
        run(self.root,dict(load='serial,dual'),True)
        self.fail_once=True
        with self.assertRaisesRegex(RuntimeError,'loss'):
            run(self.root,{})
        before=report.document(self.root,{},brief=True)
        self.assertEqual(before['valid'],2)
        run(self.root,dict(resume=True))
        after=report.document(self.root,{},brief=True)
        self.assertEqual((after['valid'],after['planned']),(8,8))
        self.assertEqual(len(set(self.calls)),len(self.calls))

    def test_one_model_both_and_each(self):
        self.prepare(model='openvla_oft',tasks='0,6',trials='0',overlap_pct='50')
        for gpu in ['both','0','1']:
            options=dict(gpus=gpu)
            run(self.root,dict(options,load='serial,dual' if gpu=='both' else 'serial'),True)
            run(self.root,options)
            scan=report.document(self.root,options,brief=True)
            self.assertEqual(scan['valid'],4)
        self.assertEqual(len(set(self.calls)),len(self.calls))
