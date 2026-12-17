"""System 2: boundary selection, sealed evidence, CPU transport and directory races."""
from copy import deepcopy
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from vla2 import audit, engine, ledger, observation, plan, report, worker
from vla2.base import GPU, K, MS, TICK, checked, digest, publish, read, sha
from vla2.observation import Observer
from tail_spec import FOUR_PLAN
from beyond_eval.serving.protocol import RAW_KEYS
import smoke
import vla_cli


def fixture(**options):
    return plan.make(dict(dict(model='openvla_oft', policy='tail_b', overlap_pct='50',
                               tasks='0', trials='0'), **options))


def frame(value):
    # The native frame also contains an unrelated, non-wire field and a strided image.
    image = np.full((6, 8, 3), value, np.uint8)
    return dict(agentview_image=image[::-1], robot0_eye_in_hand_image=image,
                robot0_eef_pos=np.array([value, 0., 0.]), robot0_eef_quat=np.array([0., 0., 0., 1.]),
                robot0_gripper_qpos=np.zeros(2), ignored=object())


def pixel(obs):
    return int(obs['agentview_image'][0, 0, 0])


class Env:
    n = 0
    closed = False

    def step(self, action):
        self.n += 1
        return frame(100 + self.n), 0, False, {}

    def close(self):
        self.closed = True


class World:
    core = SimpleNamespace(timestep=10, horizon=2000)

    def __init__(self, env=None, ticks=None):
        self.env = env or Env()
        self.renders = []

    def capture(self):
        self.renders.append(self.env.n)
        return observation._freeze_native(frame(self.env.n))

    def apply(self, action, q):
        obs = self.env.step(action)[0]
        # Simulate a backend recycling its buffers after step.
        obs['agentview_image'].fill(255)
        return False, dict(ticks=q, commands=1, goals=1, delta_ns=q*TICK, elapsed_ns=self.env.n*q*TICK)


class Boundary(unittest.TestCase):
    def test_all_delays_both_sources(self):
        for source in ('scratch', 'native'):
            offset = 100 if source == 'native' else 0
            for d in range(11):
                with self.subTest(source=source, delay=d):
                    w = World()
                    initial = frame(100)
                    o = Observer(w, initial, source, d)
                    initial['robot0_eye_in_hand_image'].fill(255)
                    self.assertEqual(pixel(o.warmup_capture()), offset)
                    self.assertEqual(o.records, [])
                    for n in range(25):
                        if n:
                            o.apply([n], 25)
                        obs = o.capture()
                        self.assertEqual(pixel(obs), offset+max(0,n-d))
                        self.assertEqual(set(obs), set(RAW_KEYS))
                        self.assertTrue(all(v.flags.c_contiguous and not v.flags.writeable
                                            for v in obs.values()))
                        self.assertLessEqual(len(o.history), d+1)
                        if not o.passthrough:
                            self.assertEqual(o.records[-1], dict(call_index=n, phase='eval',
                                request_boundary=n, observed_boundary=max(0,n-d),
                                delay_actions_configured=d, delay_actions_effective=min(n,d), clamped=n<d))
                    if source=='native':
                        self.assertEqual(w.renders, [])
                    elif d:
                        self.assertEqual(w.renders, list(range(25)))

    def test_passthrough_is_lazy(self):
        world = World()
        obs = Observer(world)
        for i in range(14):
            obs.apply(i, 25)
        self.assertEqual(world.renders, [])
        self.assertEqual(pixel(obs.capture()), 14)
        self.assertEqual(world.renders, [14])
        self.assertFalse(obs.records or obs.history)

    def test_reject_bad_frames_or_arguments(self):
        for bad in (None, {}, dict(frame(1), robot0_eef_pos=np.full(3, np.nan)),
                    dict(frame(0), agentview_image=np.ones((5,5,3)))):
            with self.assertRaises(ValueError):
                Observer(World(), bad, 'native')
        for options in (dict(source='other'), dict(delay_actions=True),
                        dict(delay_actions=-1), dict(delay_actions=11)):
            with self.assertRaises(ValueError):
                Observer(World(), **options)

    def test_step_hook_restored_even_on_error(self):
        w = World()
        original = w.env.step
        observer = Observer(w, frame(100), 'native', 1)
        with patch.object(w, 'apply', side_effect=RuntimeError('simulator')):
            with self.assertRaisesRegex(RuntimeError, 'simulator'):
                observer.apply(0, 25)
        self.assertEqual(w.env.step, original)
        with patch.object(w, 'apply', return_value=(False, {})):
            with self.assertRaisesRegex(ValueError, 'one native step'):
                observer.apply(0,25)
        self.assertEqual(observer.boundary, 0)
        self.assertEqual(w.env.step, original)

    def test_sidecar_and_tamper(self):
        observer = Observer(World(), frame(100), 'native', 2)
        observer.warmup_capture()
        observer.capture()
        for i in range(4):
            observer.apply(i, 25)
        observer.capture()
        events = [dict(event='submit', rid=1, n=0), dict(event='action',rid=1,n=0),
                  dict(event='submit', rid=2, n=4)]
        doc = observer.evidence(events)
        self.assertEqual(doc['eval_captures'],[
            dict(rid=1, request_boundary=0, observed_boundary=0, delay_actions_effective=0, clamped=True),
            dict(rid=2, request_boundary=4, observed_boundary=2, delay_actions_effective=2, clamped=False)])
        for field in ('rid','request_boundary','observed_boundary','delay_actions_effective','clamped'):
            bad = deepcopy(doc)
            bad['eval_captures'][1][field] = 123
            with self.assertRaisesRegex(ValueError,'observation/submit'):
                observation.verify_log(bad,'native',2,events)
        with self.assertRaisesRegex(ValueError, 'count'):
            observer.evidence(events[:-1])
        with self.assertRaisesRegex(ValueError, 'observation/submit'):
            observer.evidence([*events[:-1],dict(event='submit',rid=2,n=5)])

    def test_schedule_equivalence_and_drain(self):
        # RPC delay and output are held fixed. The engine must not see a changed trigger,
        # action, virtual clock, physics time or drain even for a stale pending request.
        for model in K:
            for policy in ('tail_b','rtt_drop_fifo','arr_head'):
                for budget in (6, 23):
                    snapshot = None
                    for source, delay in (('scratch',0),('scratch',3),('native',0),('native',10)):
                        p = fixture(model=model, policy=policy, rtt_ms='96', budget=budget,
                                    obs_source=source, obs_delay_actions=delay)
                        c, = p['conditions'].values()
                        w = Observer(World(), frame(100), source, delay)
                        received = []
                        ticks = [0]

                        def clock():
                            ticks[0] += 1
                            return ticks[0]

                        def rpc(rid, obs):
                            received.append(pixel(obs))
                            sent = clock()
                            ticks[0] += 70*MS
                            return dict(rid=rid,send=sent,received=ticks[0],
                                        actions=[[rid,i] for i in range(c['K'])])

                        events = engine.evaluate(c,w.capture,rpc,w.apply,clock=clock)
                        self.assertEqual(audit.replay(c, events)['N'], budget)
                        submitted = [e['n'] for e in events if e['event']=='submit']
                        self.assertEqual(received, [max(0,n-delay)+(100 if source=='native' else 0)
                                                    for n in submitted])
                        if not w.passthrough:
                            self.assertEqual(len(w.evidence(events)['eval_captures']),len(submitted))
                        if budget==6:
                            self.assertEqual(events[-2]['event'], 'drain')
                        projected = [{k:e[k] for k in ('event','rid','n','index','p','v','age_p_ns','indices',
                                                       'remaining','success','action_sha') if k in e} for e in events]
                        if snapshot is None:
                            snapshot = projected
                        self.assertEqual(projected,snapshot)


class Conditions(unittest.TestCase):
    def test_pinned_long_and_paper_default_identities(self):
        # Generated once by the unmodified 882488bab434e75ab9b7c58d223991b5fd9d0597 checkout.
        references = [
            ('long-pilot',14,700,'5362a46992e5f4f6715d6ed0fda499b8830928282633ecd60d5729ef5bff620d',
             'fcc98f2eab80a74bb2b0714f0f13c2ee597b541da4d468b98320c8ceccec62ee'),
            ('paper-grid',56,16800,'1f91f2a384e2a3683a978c0da6fe882aa967366e70995bcd8542741675d171db',
             'c4af39f4e3069abde804b6cdcdf089b8cb8308e2b4c8a258d7b051970ffcd2f7')]
        for preset, count, n, conditions, jobs in references:
            for args in ({},dict(obs_source='scratch',obs_delay_actions=0)):
                p = plan.make(dict(preset=preset,**args))
                self.assertEqual((len(p['conditions']),len(p['jobs'])),(count,n))
                self.assertEqual(digest(p['conditions']),conditions)
                self.assertEqual(digest(p['jobs']),jobs)

    def test_product_dedup_order_and_sync(self):
        p = fixture(obs_source='native,native,scratch', obs_delay_actions='0,1,2,03,3,1')
        asyncs = [c for c in p['conditions'].values() if c['L']]
        sync, = [c for c in p['conditions'].values() if not c['L']]
        self.assertEqual([observation.settings(c) for c in asyncs],
                         [(s,d) for s in ('native','scratch') for d in range(4)])
        self.assertEqual(observation.settings(sync), ('scratch',0))
        defaults = fixture()['conditions']
        for c in [sync,*asyncs]:
            if observation.settings(c) == ('scratch',0):
                self.assertEqual(c,defaults[c['condition']])
            else:
                self.assertTrue(c['exploratory'])
                self.assertEqual(c['wait_policy'],'record')
        self.assertEqual(len({j['seed'] for j in p['jobs']}),1)
        self.assertEqual(len({j['initial'] for j in p['jobs']}),1)
        # A pre-existing exploratory modification applies to all eight, including the control.
        changed = fixture(budget=20,obs_source='scratch,native',obs_delay_actions='0,1,2,3')
        self.assertTrue(all(c['exploratory'] for c in changed['conditions'].values() if c['L']))

    def test_nondefault_only_in_scientific_digest(self):
        for c in fixture(obs_source='scratch,native',obs_delay_actions=[0,1])['conditions'].values():
            keys = ('suite','model','K','L','T','budget','recipe','wait_policy','fixed_ms',
                    'physics_ms','quantize','multiplier','physics_round')
            expected = {k:c[k] for k in keys}
            src,delay = observation.settings(c)
            if src != 'scratch':
                expected['obs_source'] = src
            if delay:
                expected['obs_delay_actions'] = delay
            self.assertEqual(c['condition'],digest(expected)[:24])

    def test_cases_mixed_sync_and_wait_policy(self):
        p = fixture(obs_source='native', obs_delay_actions=[1,3], cases=[
            dict(policy='sync_k,tail_b', obs_delay_actions=0),
            dict(policy='rtt_drop_fifo',obs_source='scratch',wait_policy='strict')])
        self.assertEqual(sorted((c['policy'], *observation.settings(c), c['wait_policy'])
                                for c in p['conditions'].values()),
            [('rtt_drop_fifo','scratch',1,'strict'),('rtt_drop_fifo','scratch',3,'strict'),
             ('sync_k','scratch',0,'record'),('tail_b','native',0,'record')])
        p = plan.make(dict(preset='long-pilot',obs_source='native,scratch',obs_delay_actions='0,2'))
        self.assertEqual(len(p['conditions']), 50)
        for c in p['conditions'].values():
            default = observation.settings(c)==('scratch',0)
            self.assertEqual(c['wait_policy'], 'strict' if default else 'record')
            self.assertEqual(c['exploratory'], not default)

    def test_invalid_and_sync_rejected(self):
        for key,values in [('obs_source',['camera','native,','Scratch',[],True]),
                           ('obs_delay_actions',[-1,11,1.5,'2.5',False,'1,,2',[],[0,11]])]:
            for bad in values:
                with self.subTest(key=key,bad=bad), self.assertRaises(ValueError):
                    fixture(**{key:bad})
        for opts in (dict(obs_source='native'),dict(obs_delay_actions='0,1'),
                     dict(obs_source='scratch,native')):
            with self.assertRaisesRegex(ValueError,'sync_k'):
                plan.make(dict(policy='sync_k', **opts))
        self.assertEqual(len(plan.make(dict(policy='sync_k',obs_source='scratch',
                                            obs_delay_actions=0))['conditions']),2)

    def test_preview_fields(self):
        result = vla_cli.preview(dict(model='pi05',rtt_ms='95.107',overlap_pct='50',
                                      obs_source='scratch,native',obs_delay_actions='0,2'))
        self.assertIn('native/2',result['notice'])
        cells = result['preview']
        self.assertEqual([(c['obs_source'],c['obs_delay_actions']) for c in cells],
                         [('scratch',0),('scratch',2),('native',0),('native',2)])
        self.assertTrue(all(c['actions']==cells[0]['actions'] for c in cells))


class Reports(unittest.TestCase):
    def test_age_uses_originating_submit_clamping_and_physics(self):
        c = dict(obs_source='native',obs_delay_actions=3,F_ns=50*MS,C_ns=30*MS)
        events = [dict(event='submit',rid=1,n=0),dict(event='submit',rid=2,n=2),
                  dict(event='action',rid=1,n=3,age_p_ns=150*MS),
                  dict(event='action',rid=2,n=4,age_p_ns=100*MS),
                  dict(event='submit',rid=3,n=7),
                  dict(event='action',rid=3,n=9,age_p_ns=100*MS)]
        before = deepcopy(events)
        data = list(observation.action_ages(c,events))
        self.assertEqual([row['effective_age_p_ns'] for row in data],[150*MS,200*MS,250*MS])
        means = observation.age_summary(c,events)
        self.assertEqual(means['mean_age_p_ns'],350*MS/3)
        self.assertEqual(means['mean_effective_age_p_ns'],200*MS)
        self.assertEqual(means['mean_phase_adjusted_age_p_ns'],202*MS)
        self.assertEqual(events,before)

    def test_report_exports_pairs_and_invalid_denominators(self):
        p = fixture(overlap_pct='10,50',obs_source='scratch,native',obs_delay_actions='0,2',
                    tasks='0,1',trials='0,1',rtt_ms='96',budget=15)
        with TemporaryDirectory() as folder:
            root = Path(folder)/'study'
            plan.save(p,root)
            topo = p['topology']
            area,rt = ledger.scope(root,p,topo,False,dict(runtime='cpu-fixture'))
            cal = ledger.seal(area,p,topo,False,{},rt)
            for i,j in enumerate(p['jobs']):
                c = cal['conditions'][j['condition']]
                dev = dict(index=0,uuid=GPU[0][0],logical_cuda=0,topology=topo,
                           worker_id='cpu',round_id='round')
                if i==0:
                    continue
                events = engine.mock(c,[75*MS],13 if j['trial']==0 else None)
                ledger.commit_record(area,rt,j,c,events,dev,str(i))
            data = report.document(root,{})
            self.assertEqual([data['coverage'][k] for k in
                              ('planned','valid','successes','failures','missing')],[32,31,15,16,1])
            self.assertIsNone(data['coverage']['sr'])
            self.assertEqual(data['coverage']['sr_planned_lower'],15/32)
            self.assertEqual(len(data['groups']),8)
            output = Path(folder)/'csv'
            report.export(root,data,output)
            for key,n in [('trials',32),('tasks',16),('summary',8),('groups',8)]:
                with (output/(key+'.csv')).open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows),n)
                self.assertEqual({(r['obs_source'],r['obs_delay_actions']) for r in rows},
                                 {(s,str(d)) for s in ('scratch','native') for d in (0,2)})
                for r in rows:
                    if not r['mean_age_p_ns']:
                        continue
                    age = float(r['mean_age_p_ns'])
                    eff = float(r['mean_effective_age_p_ns'])
                    phase = float(r['mean_phase_adjusted_age_p_ns'])
                    self.assertEqual(eff==age, r['obs_delay_actions']=='0')
                    self.assertAlmostEqual(phase-eff, 2*MS if r['obs_source']=='native' else 0)
            with (output/'comparisons.csv').open() as f:
                pairs = list(csv.DictReader(f))
            self.assertEqual(len(pairs),16)  # 2 * C(4,2) + 4 matched p10/p50
            for row in pairs:
                same = all(row['left_'+k]==row['right_'+k] for k in ('obs_source','obs_delay_actions'))
                self.assertEqual(row['same_method'],str(same))
                self.assertEqual(row['left_p']!=row['right_p'],same)
                if not same:
                    self.assertFalse(row['p10_minus_p50_pp'])
            inherited = Path(folder)/'child'
            ledger.extend(root,inherited,dict(trials='0-2'),keep=True)
            child = report.document(inherited,{})
            self.assertEqual(child['coverage']['valid'],31)
            self.assertEqual(sum(r['mean_effective_age_p_ns'] is not None for r in child['trials']),31)


class CPUWorker(unittest.TestCase):
    """Real worker, service/client protocol, replay and SHA files. No model or GPU."""
    def test_execute_transport_and_evidence(self):
        from tail_wire import service
        from websockets.sync.server import serve
        for model,k in K.items():
            for source,delay,trace in [('scratch',0,'events'),('native',0,'full'),
                                       ('native',2,'events'),('scratch',10,'summary')]:
                with self.subTest(model=model,source=source,delay=delay), TemporaryDirectory() as td:
                    p = fixture(model=model,obs_source=source,obs_delay_actions=delay,
                                rtt_ms='100',budget=14,trace=trace)
                    j, = p['jobs']
                    area,rt = ledger.scope(Path(td),p,p['topology'],False,dict(runtime='cpu-fixture'))
                    cal = ledger.seal(area,p,p['topology'],False,{},rt)
                    c = cal['conditions'][j['condition']]
                    idx = p['topology']['model_map'][model][0]
                    dev = dict(index=idx,uuid=GPU[idx][0])
                    task = dict(language='test')
                    prof = dict(experiment=FOUR_PLAN.schema,model=model,suite=j['suite'],seed=7,
                                tasks={'0':task},trial_seeds={'0/0':j['seed']},device=dev,
                                initial={'0/0':j['initial']})
                    received = []
                    env = Env()
                    w = World(env)

                    def predict(obs, language):
                        received.append(pixel(obs))
                        actions = np.zeros((k,7))
                        return {},{},actions,actions

                    def handle(ws):
                        service(ws,model,'test',lambda seed:lambda:'initial',predict,prof)

                    suite = SimpleNamespace(get_task=lambda t:task,get_task_init_states=lambda t:[j['initial']])
                    benchmark = SimpleNamespace(get_benchmark_dict=lambda:{j['suite']:lambda **kw:suite})
                    modules = {
                        'pi_device': SimpleNamespace(active_display=SimpleNamespace(
                            current=lambda world:dict(current=True,uuid=dev['uuid']))),
                        'libero.libero': SimpleNamespace(benchmark=benchmark),
                        'beyond_eval.environment': SimpleNamespace(create_libero_env=lambda *a,**kw:(env,'test')),
                        'physics': SimpleNamespace(stabilize=lambda env,state:frame(100),digest=lambda x:x),
                        'object_physics': SimpleNamespace(ObjectWorld=lambda *a:w)}
                    session = area/'rounds'/'round'/'mock'
                    with patch.dict('sys.modules',modules), patch.object(worker,'sample_device',return_value={}), \
                         patch.object(worker,'task_identity',return_value=task), \
                         serve(handle,'127.0.0.1',0,compression=None) as server:
                        thread = Thread(target=server.serve_forever,daemon=True)
                        thread.start()
                        ready = dict(identity='test',port=server.socket.getsockname()[1],
                                     proof=dict(profile=digest(prof)))
                        try:
                            worker.execute(area,rt,p,session,prof,ready,j,c)
                        finally:
                            server.shutdown()
                            thread.join(5)
                    self.assertTrue(env.closed)
                    rec = checked(area/'ledger'/(j['uid']+'.json'))
                    events = rec['events']
                    self.assertEqual(ledger.scan(area,p,p['topology'])[0][j['uid']]['result']['N'],14)
                    submits = [e['n'] for e in events if e['event']=='submit']
                    base = 100 if source=='native' else 0
                    self.assertEqual(received,[base,base]+[base+max(0,n-delay) for n in submits])
                    folder = area/'attempts'/rec['attempt']
                    proof = checked(folder/'evidence.json')
                    self.assertEqual(proof['sha256'],rec['device']['evidence_sha'])
                    ledger.verify_trial_files(folder,proof,c,events)
                    self.assertEqual(bool(list(folder.glob('wire-*'))),trace=='full')
                    path = folder/'observation.json'
                    if (source,delay)==('scratch',0):
                        self.assertFalse(path.exists())
                        self.assertNotIn(path.name,proof['files'])
                        self.assertEqual(w.renders,[0]+submits)
                    else:
                        self.assertEqual(sha(path),proof['files'][path.name])
                        doc = read(path)
                        observation.verify_log(doc,source,delay,events)
                        self.assertEqual([e['request_boundary'] for e in doc['eval_captures']],submits)
                        self.assertEqual(doc['native_sensor_phase_ms'],-2 if source=='native' else 0)
                        self.assertEqual(w.renders,[] if source=='native' else list(range(15)))

    def test_sidecar_must_be_present_and_bound(self):
        events = [dict(event='submit',rid=1,n=0)]
        observer = Observer(World(),frame(100),'native',2)
        observer.capture()
        condition = dict(obs_source='native',obs_delay_actions=2)
        with TemporaryDirectory() as directory:
            trial = Path(directory)
            proof = dict(files={},wire={})
            ledger.verify_trial_files(trial,proof,{},events)
            with self.assertRaisesRegex(ValueError,'observation evidence'):
                ledger.verify_trial_files(trial,proof,condition,events)
            sidecar = trial/'observation.json'
            publish(sidecar,observer.evidence(events))
            with self.assertRaisesRegex(ValueError,'observation evidence'):
                ledger.verify_trial_files(trial,proof,condition,events)
            proof['files'][sidecar.name] = sha(sidecar)
            ledger.verify_trial_files(trial,proof,condition,events)
            with self.assertRaisesRegex(ValueError,'observation evidence'):
                ledger.verify_trial_files(trial,proof,{},events)
            sidecar.write_text('{}')
            with self.assertRaisesRegex(ValueError,'file drift'):
                ledger.verify_trial_files(trial,proof,condition,events)
            proof['files'][sidecar.name] = sha(sidecar)
            with self.assertRaisesRegex(ValueError,'observation/submit'):
                ledger.verify_trial_files(trial,proof,condition,events)


class Disk(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/'study'
        (self.root/'a'/'empty').mkdir(parents=True)
        (self.root/'data').write_bytes(b'123')
        (self.root/'a'/'trace').write_bytes(b'4567')

    def test_sizes_missing_and_links(self):
        (self.root/'link').symlink_to(self.root/'data')
        (self.root/'dir').symlink_to(self.root/'a',target_is_directory=True)
        (self.root/'cycle').symlink_to(self.root,target_is_directory=True)
        (self.root/'dangling').symlink_to(self.root/'missing')
        old = sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file() and not p.is_symlink())
        self.assertEqual(old,7)
        self.assertEqual(smoke.disk_bytes(self.root),old)
        self.assertEqual(smoke.disk_bytes(self.root/'dir'),0)
        self.assertEqual(smoke.disk_bytes(self.root/'none'),0)
        self.assertEqual(smoke.disk_bytes(self.root/'data'),0)

    def test_open_failure_does_not_skip_siblings(self):
        real = os.scandir
        for error in (FileNotFoundError,NotADirectoryError,PermissionError):
            def scan(path):
                if Path(path).name=='a':
                    raise error('scan')
                return real(path)
            with patch.object(smoke.os,'scandir',scan):
                if error is PermissionError:
                    with self.assertRaises(PermissionError):
                        smoke.disk_bytes(self.root)
                else:
                    self.assertEqual(smoke.disk_bytes(self.root),3)

    def test_iterator_and_stat_races(self):
        real = os.scandir

        class Raced:
            def __init__(self,path):
                self.it = real(path)
                self.i = 0
            def __enter__(self):
                return self
            def __exit__(self,*args):
                self.it.close()
            def __next__(self):
                self.i += 1
                if self.i==1:
                    raise FileNotFoundError()
                if self.i==2:
                    raise NotADirectoryError()
                entry = next(self.it)
                if entry.name == 'trace':
                    def gone(**kwargs):
                        raise FileNotFoundError()
                    return SimpleNamespace(is_symlink=entry.is_symlink,is_file=entry.is_file,
                                           is_dir=entry.is_dir,stat=gone)
                return entry

        with patch.object(smoke.os,'scandir',Raced):
            self.assertEqual(smoke.disk_bytes(self.root),3)
