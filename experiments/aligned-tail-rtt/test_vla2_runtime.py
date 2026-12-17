"""Closed-loop CPU tests of storage, real local WebSocket, topology and recovery."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock, Thread
from unittest.mock import patch
import unittest
import json
import os
import time
import uuid

from vla2 import audit, dispatch, engine, hardware, ledger, plan, report
from vla2.base import GPU, K, MS, checked, locked, publish, read, sha
from vla2.run import batches, run, smoke_gate, validate_rounds
from vla2.worker import claim, connect_trial

OFT='openvla_oft'
PI='pi05'
SITE={'runtime':'cpu-fixture'}


def who(job,topo,i=None):
    index = topo['model_map'][job['model']][0] if i is None else i
    return dict(index=index,uuid=GPU[index][0],logical_cuda=0,topology=topo,
                worker_id='mock-'+str(index),round_id='cpu-'+str(index))


def snapshot(path):
    return {str(p):sha(p) for p in path.rglob('*') if p.is_file()}


class SmokeRounds(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.area = Path(tmp.name)

    def add_round(self, name, *uids):
        stage = self.area/'rounds'/name
        (stage/'lane').mkdir(parents=True)
        rd = locked(dict(workers={'lane':{}}, blocks={PI:[list(uids)]}))
        publish(stage/'round.json', rd)
        publish(stage/'end.json', locked(dict(success=True, round_sha=rd['sha256'])))
        publish(stage/'lane'/'completed.json', locked(dict(uids=list(uids))))

    def test_disjoint_rounds(self):
        self.add_round('first', 'a', 'b')
        self.add_round('second', 'c')
        validate_rounds(self.area, dict.fromkeys('abc'))

    def test_duplicate_across_rounds(self):
        self.add_round('first', 'a', 'b')
        self.add_round('second', 'b', 'c')
        with self.assertRaisesRegex(ValueError, 'duplicate Smoke'):
            validate_rounds(self.area, dict.fromkeys('abc'))

    def test_uncovered_record(self):
        self.add_round('first', 'a')
        with self.assertRaisesRegex(ValueError, 'unmatched Smoke'):
            validate_rounds(self.area, dict.fromkeys('ab'))

    def test_unknown_uid(self):
        self.add_round('first', 'a', 'b')
        with self.assertRaisesRegex(ValueError, 'bad completed worker set'):
            validate_rounds(self.area, {'a':None})

    def test_missing_rounds(self):
        (self.area/'rounds').mkdir()
        with self.assertRaisesRegex(ValueError, 'missing Smoke rounds'):
            validate_rounds(self.area, {})


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        self.root=self.base/'plan'

    def start(self,**config):
        self.p=plan.make(dict({'tasks':'0,6','trials':'0','model':OFT,'overlap_pct':'50','budget':'20'},
                              **config))
        self.top=self.p['topology']
        plan.save(self.p,self.root)
        self.area,self.rt=ledger.scope(self.root,self.p,self.top,False,SITE)

    def drive(self, interrupt=None):
        prior,seal,_,_ = ledger.scan(self.root,self.p,self.top)
        done=[]
        for async_phase in [False,True]:
            for j in self.p['jobs']:
                c=self.p['conditions'][j['condition']]
                if bool(c['L']) != async_phase or j['uid'] in prior:
                    continue
                if async_phase:
                    c = seal['conditions'][j['condition']]
                delay = 100*MS if j['task']==0 else 120*MS
                events=engine.mock(c,[delay],11 if j['task']==0 else None)
                ledger.commit_record(self.area,self.rt,j,c,events,who(j,self.top),uuid.uuid4().hex)
                done.append(j['uid'])
                if interrupt and len(done)==interrupt:
                    return done
            if not async_phase:
                records=ledger.scan(self.root,self.p,self.top)[0]
                seal=ledger.seal(self.area,self.p,self.top,False,records,self.rt)
        return done

    def test_interruption_seal_resume(self):
        self.start()
        before=sha(self.root/'plan.json')
        first=self.drive(1)
        self.assertFalse((self.area/'resolved.json').exists())
        with self.assertRaises(ValueError):
            ledger.seal(self.area,self.p,self.top,False,{},self.rt)
        second=self.drive(2)
        cal=checked(self.area/'resolved.json')
        self.assertEqual(next(iter(cal['calibrations'].values()))['R_ns'],110*MS)
        last=self.drive()
        self.assertEqual(len(set(first+second+last)),4)
        self.assertEqual(len(first+second+last),4)
        self.assertEqual(self.drive(),[])
        self.assertEqual(sha(self.root/'plan.json'),before)
        self.assertEqual(report.document(self.root,{},brief=True)['failures'],2)
        self.assertEqual(run(self.root,dict(dry_run=True,resume=True))[0]['pending'],0)
        for g in ['0','1']:
            x=run(self.root,dict(dry_run=True,resume=True,gpus=g))[0]
            self.assertEqual(x['pending'],4)
            self.assertFalse(x['calibration_sealed'])
        with self.assertRaises(ValueError):
            ledger.scope(self.root,self.p,self.top,False,dict(runtime='different'))
        with self.assertRaises(ValueError):
            smoke_gate(self.root,self.p,self.top,SITE)

    def test_status_read_only_and_filters(self):
        self.start(model=OFT+','+PI,policy='tail_b,rtt_drop_fifo',overlap_pct='10,50')
        self.drive()
        before=snapshot(self.root)
        r=report.document(self.root,{})
        self.assertTrue(all(row["energy_j"] is None for row in r["trials"]))
        self.assertTrue(r['coverage']['complete'])
        self.assertEqual(r['coverage']['sr'],.5)
        self.assertTrue(all(t['zero_success_tasks']==1 for t in r['summary']))
        self.assertTrue(any(t['p10_minus_p50_pp']==0 for t in r['comparisons']))
        self.assertTrue(any(t['versus_sync_pp']==0 for t in r['comparisons']))
        self.assertEqual(len(report.document(self.root,dict(policy='tail_b',tasks='0',model=PI,
                                                           overlap_pct='10'))['trials']),1)
        report.export(self.root,r,self.base/'report')
        report.export(self.root,r,self.base/'report.tar.gz',True)
        with self.assertRaises(ValueError):
            report.export(self.root,r,self.root/'old')
        self.assertEqual(snapshot(self.root),before)

    def test_coverage_bounds_and_retry_conversions(self):
        self.start()
        j=self.p['jobs'][0]
        path=self.area/'attempts'/'abc'
        path.mkdir()
        info=dict(uid=j['uid'],attempt='abc',started_ns=1,worker='test')
        publish(path/'attempt.json',locked(info))
        partial=report.document(self.root,{},brief=True)
        self.assertEqual(partial['interrupted_or_running'],1)
        publish(path/'invalid.json',locked(dict(info,category='ValueError',reason='strict: later_wait_ns',
                                                terminal_success=False,terminal_n=20)))
        self.drive(1)
        p=report.document(self.root,{},brief=True)
        self.assertEqual((p['valid_sr'],p['sr'],p['sr_planned_lower'],p['sr_planned_upper']),(1,None,.25,1))
        self.assertEqual((p['retry_successes'],p['failure_to_success'],p['invalid_attempts']),(1,1,1))
        self.drive()
        r=report.document(self.root,{})
        self.assertEqual((r['coverage']['sr'],r['coverage']['sr_first_pass_floor']),(.5,.25))
        self.assertTrue(r['invalid'][0]['final_success'])

    def test_tamper_ledger_and_calibration(self):
        self.start()
        self.drive()
        for f in [self.area/'runtime.json',self.area/'resolved.json',self.root/'plan.json',
                  next((self.area/'ledger').glob('*.json'))]:
            content=f.read_bytes()
            f.write_text('{"sha256":"invalid"}')
            with self.assertRaises(ValueError):
                report.document(self.root,{})
            f.write_bytes(content)
        f=self.area/'resolved.json'
        doc=read(f)
        doc.pop('sha256')
        next(iter(doc["calibrations"].values()))["R_ns"]+=1
        f.write_text(json.dumps(locked(doc)))
        with self.assertRaises(ValueError):
            ledger.scan(self.root,self.p,self.top)

    def test_extend_parent_immutable(self):
        self.start()
        self.drive()
        before=snapshot(self.root)
        child=self.base/'child'
        output=ledger.extend(self.root,child,dict(trials='0-2'),True)
        self.assertEqual((output['reused'],output['remaining']),(4,8))
        self.assertEqual(report.document(child,{},brief=True)['valid'],4)
        variant=self.base/'variant'
        output=ledger.extend(self.root,variant,dict(trials='0-2'),False)
        self.assertEqual((output['reused'],output['remaining']),(0,12))
        self.assertEqual(report.document(variant,{},brief=True)['valid'],0)
        self.assertEqual(snapshot(self.root),before)
        with self.assertRaises(ValueError):
            plan.save(self.p,self.root/'old-subdir')
        f=next((self.area/'ledger').glob('*.json'))
        f.write_text('{"sha256":"bad"}')
        with self.assertRaises(ValueError):
            report.document(child,{})

    def test_long_stage_and_gate(self):
        p=plan.make(dict(preset='long-pilot'))
        plan.save(p,self.root)
        self.assertEqual(run(self.root,dict(load='serial,dual',dry_run=True),smoke=True)[0]['pending'],28)
        self.assertEqual(run(self.root,dict(stage='C',dry_run=True))[0]['previous_stage_missing'],300)
        with self.assertRaises(ValueError):
            run(self.root,dict(dry_run=True))
        with patch('vla2.run.exclusive',return_value=nullcontext()),patch('vla2.run.preflight',return_value=SITE),\
             patch('vla2.run.authorize') as approve,patch('vla2.run.allocation_round') as launch:
            with self.assertRaisesRegex(ValueError,'Smoke'):
                run(self.root,dict(stage='B'))
            approve.assert_not_called()
            launch.assert_not_called()

    def test_hardware_noninteractive_block(self):
        self.start()
        with patch("sys.stdin.isatty",return_value=False):
            with self.assertRaisesRegex(ValueError,'interactive'):
                hardware.authorize(self.p,self.top,self.root,'test',1)

    def test_nvml_synthetic_boundary(self):
        from board_energy import settings
        uid,bus=GPU[0]
        dev=dict(uuid=uid,index=0,pci=bus)
        trace=dict(device=dev,identity=dict(gpu_index=0,gpu_uuid=uid,pci_bus_id=bus),config=settings('on',10),
                   probe_mj=100,probe_error=None,
                   samples=[dict(t_ns=i*10*MS,power_w=100,error=None,counter_ns=i*10*MS+2,
                                 counter_mj=100+1000*i,counter_error=None) for i in range(10)])
        proof=dict(trace=trace,other_processes=False)
        rt=dict(site=dict(devices={'0':dev}))
        events=[dict(event=k,wall=t*MS) for k,t in [('start',5),('terminal',35),('closed',45)]]
        result=ledger.energy_summary(proof,events,rt,0)
        self.assertAlmostEqual(result['energy_j'],3.)
        self.assertAlmostEqual(result['counter_j'],3.)
        self.assertAlmostEqual(result['drain']['energy_j'],1.)
        proof['other_processes']=True
        with self.assertRaises(ValueError):
            ledger.energy_summary(proof,events,rt,0)


class Dispatch(unittest.TestCase):
    def test_all_topologies(self):
        for models in ([OFT],[PI],[OFT,PI]):
            for g in ('0','1','both'):
                p=plan.make(dict(model=','.join(models),trials='0-1',gpus=g))
                topo=p['topology']
                self.assertEqual(topo['gpu_topology'],('single_gpu'+g if g!='both' else
                                                        ('dual_homo' if len(models)==1 else 'dual_hetero')))
                issued=[]
                first=set()
                gate=Barrier(2)
                lock=Lock()
                def work(i,m,block):
                    self.assertTrue(all(j['model']==m for j in block))
                    self.assertEqual(len({(x['task'],x['condition']) for x in block}),1)
                    self.assertIn(i,topo['model_map'][m])
                    if i not in first and g=='both':
                        first.add(i)
                        gate.wait(timeout=5)
                    with lock:
                        issued.extend(x['uid'] for x in block)
                dispatch.dispatch(topo,p['jobs'],work)
                self.assertEqual(sorted(issued),sorted(x['uid'] for x in p['jobs']))
                if g=='both':
                    self.assertEqual(first,{0,1})
                self.assertEqual(sum(len(rows) for suite,rows,workers in batches(topo,p['jobs'])),len(issued))
        self.assertEqual(dispatch.topology([OFT,PI],gpu_map='openvla_oft=1,pi05=0')['model_map'],
                         {OFT:[1],PI:[0]})

    def test_worker_atomic_claims(self):
        with TemporaryDirectory() as d:
            folder=Path(d)
            (folder/'claims').mkdir()
            blocks={OFT:[[i] for i in range(100)]}
            start=Barrier(2)
            def worker(name):
                start.wait(timeout=5)
                return [j for unit in claim(folder,blocks,name,OFT) for j in unit]
            with ThreadPoolExecutor(max_workers=2) as workers:
                a,b=workers.map(worker,['gpu0','gpu1'])
            self.assertEqual(sorted(a+b),list(range(100)))
            self.assertEqual(len(set(a)&set(b)),0)

    def test_real_websocket_mock_policy(self):
        from tail_wire import service
        from tail_spec import FOUR_PLAN
        from websockets.sync.server import serve
        from test_tail import fake_apply
        import numpy as np
        class World:
            n=0
            def capture(self):
                image = np.full((8,8,3),self.n,np.uint8)
                return dict(agentview_image=image,robot0_eye_in_hand_image=image,robot0_eef_pos=np.zeros(3),
                            robot0_eef_quat=np.array([0.,0.,0.,1.]),robot0_gripper_qpos=np.zeros(2))
            def apply(self,a,q):
                self.n+=1
                return fake_apply(self.n,q,14)
        for model,k in K.items():
            p=plan.make(dict(model=model,tasks='0',trials='0',rtt_ms='128',overlap_pct='50'))
            j=p['jobs'][0]
            c=p['conditions'][j['condition']]
            profile=dict(experiment=FOUR_PLAN.schema,model=model,suite=j['suite'],seed=7,
                         tasks={'0':{'language':'test'}},trial_seeds={'0/0':j['seed']})
            called=[]
            def predict(obs,task):
                called.append(int(obs['agentview_image'][0,0,0]))
                raw=np.zeros((k,7))
                return dict(example=[1]),{},raw,raw
            def handle(ws):
                service(ws,model,'test',lambda seed:lambda:'rng',predict,profile)
            with serve(handle,'127.0.0.1',0,compression=None) as server,TemporaryDirectory() as d:
                thread=Thread(target=server.serve_forever,daemon=True)
                thread.start()
                ready=dict(identity='test',port=server.socket.getsockname()[1])
                try:
                    events,power=connect_trial(Path(d),ready,j,c,World(),'test',profile,'events')
                finally:
                    server.shutdown()
                    thread.join(5)
                self.assertEqual(called[:4],[0,0,0,k//2])
                self.assertIsNone(power)
                self.assertEqual(audit.replay(c,events)['N'],14)
                self.assertFalse(list(Path(d).glob('wire-*')))
                self.assertTrue((Path(d)/'warmup.json').is_file())
