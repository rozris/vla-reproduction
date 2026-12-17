"""Rev.2 acceptance. No model, GPU or site account is needed."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import csv
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Lock, Thread
import time
import unittest
from unittest.mock import patch
import uuid

from vla2 import audit, dispatch, engine, hardware, ledger, plan, recipes, report, timing
from vla2.base import GPU, HERE, K, MS, STATES, TICK, digest, locked, publish, read, sha
from vla2.run import run, batches, smoke_gate
from vla2.worker import claim, connect_trial
import vla_cli

OFT = 'openvla_oft'
PI = 'pi05'


def cond(model=OFT, policy='tail_b', p='50', **opts):
    cfg = dict(model=model,policy=policy,tasks='0',trials='0',
               overlap_pct='0' if policy=='sync_k' else str(p))
    if policy not in ('sync_k','tail_fixed') and 'control_ms' not in opts:
        cfg['rtt_ms'] = '126.648' if model==OFT else '96.648'
    return next(iter(plan.make({**cfg,**opts},preview=True)['conditions'].values()))


def actions(events):
    return [(e['rid'],e['index']) for e in events if e['event']=='action']


def terminals(events):
    return next(e for e in events if e['event']=='terminal')


class Campaigns(unittest.TestCase):
    def test_long_paper_and_legacy(self):
        p = plan.make(dict(preset='long-pilot'))
        self.assertEqual(plan.counts(p)['cumulative'],{'B':300,'C':500,'D':700})
        self.assertEqual(len(ledger.jobs_for(p,True)),28)
        self.assertEqual(len([j for j in p['jobs'] if p["conditions"][j['condition']]['L']==0]),100)
        self.assertTrue(all(c["status"]=='pending' for c in p['conditions'].values() if c['L']))
        self.assertTrue(all(c["wait_policy"]=='strict' for c in p['conditions'].values()))
        with self.assertRaises(ValueError):
            ledger.choose(p,None)
        for name,total in [('paper-grid',16800), ('legacy-tail-ab',2000),
                           ('legacy-p50',300), ('legacy-step2a',600)]:
            grid = plan.make(dict(preset=name))
            self.assertEqual(len(grid['jobs']),total)
            self.assertEqual(len({j['uid'] for j in grid['jobs']}),total)
        one = plan.make(dict(preset='paper-grid',model=OFT))
        self.assertEqual(len(one['jobs']),8400)
        self.assertEqual(one['topology']['gpu_topology'],'dual_homo')
        self.assertEqual(len({x for suite in STATES.values() for row in suite for x in row}),2000)

    def test_axes_and_aliases(self):
        p = plan.make(dict(policy='rtt_drop_fifo',switch='drain,arrival',round='floor,half_up,ceil',
                           skip_offset='-1,0,1',bounds='clamp',overlap_pct='10,25,50',rtt_source='auto'))
        self.assertEqual(len(p['jobs']),5500)
        p = plan.make(dict(model=OFT,overlap_pct='10:50:5',tasks='1,3-4',trials='0,2,4'))
        self.assertEqual(len(p['jobs']),45)
        self.assertEqual(sum(len(x['requested_pct']) for x in p['conditions'].values() if x['L']),9)
        p = plan.make(dict(model=PI,overlap_pct='10,15,20,25,37.5,50',rtt_ms='96.648'))
        self.assertEqual(len(p['jobs']),250)
        self.assertEqual(next(c for c in p['conditions'].values() if c['L']==2)['requested_pct'],['15','20'])
        p = plan.make(dict(model=OFT,all_leads=True,order='swap(0,1),reverse',rtt_ms='100'))
        self.assertEqual(len(p['conditions']),8)

    def test_periods(self):
        for model,expected in [(OFT,[(1,'190'),(2,'96'),(4,'48')]),(PI,[(1,'146'),(3,'50'),(5,'30')])]:
            for p,(lead,control) in zip((10,25,50),expected):
                c = cond(model,p=p)
                self.assertEqual((c['L'],c['C_ms'],c['F_ms']),(lead,control,'50'))
        self.assertEqual(cond(p=10)['effective_pct'],'12.5')
        self.assertEqual(cond(PI,p=25)['effective_pct'],'30')
        c = cond(PI,p=25,quantize='exact',rtt_ms='100.001')
        self.assertEqual(Fraction(c["C_ns"]),Fraction(100001000,2))
        c = cond(PI,p=25,quantize='exact',multiplier='1',rtt_ms='100')
        self.assertEqual(Fraction(c['C_ns']),Fraction(100*MS,3))
        events = engine.mock(c,[80*MS],23)
        s = audit.replay(c,events)
        self.assertEqual(Fraction(s['V_ns']),23*Fraction(100*MS,3)+80*MS)
        with self.assertRaises(ValueError):
            cond(policy='tail_a',quantize='exact')
        self.assertEqual(cond(policy='tail_a',quantize='exact',physics_round='ceil')['F_ms'],'48')

    def test_reference(self):
        for platform,expected in [('rtx4090',[1487,1361]),('thor',[3068,1806]),('orin',[5282,4573])]:
            p=plan.make(dict(rtt_table="paper",platform=platform))
            for j,m in enumerate(K):
                for c in p["conditions"].values():
                    if c["model"]==m:
                        self.assertEqual(c["R_ns"],expected[j]*100000)
                        self.assertTrue(c['table7_display_delta_ns'])

    def test_csv_json(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'r.csv'
            rows='episode_id,request_id,rtt_ns,phase\na,0,998000000,warmup\na,1,80000000,eval\na,2,120000000,eval\nb,1,90000000,eval\nb,2,100000000,eval\n'
            path.write_text(rows)
            p=plan.make(dict(model=OFT,rtt_file=str(path)))
            cal=next(iter(p["calibration_inputs"].values()))
            self.assertEqual(cal['R_ns'],110*MS)
            self.assertEqual(cal['episodes'],2)
            with self.assertRaises(ValueError):
                plan.make(dict(rtt_file=str(path)))
            path.write_text(rows.replace('90000000',''))
            with self.assertRaises(ValueError):
                plan.make(dict(model=OFT,rtt_file=str(path)))
            path=Path(d)/'r.json'
            path.write_text(json.dumps(cal))
            self.assertEqual(plan.make(dict(model=OFT,rtt_file=str(path)))['auto_groups'],[])
            with self.assertRaises(ValueError):
                plan.make(dict(model=OFT,rtt_file=str(path),gpus='1'))
            with self.assertRaises(ValueError):
                plan.make(dict(model=OFT,rtt_file=str(path),suite='libero_goal'))

    def test_conflicts(self):
        for case in [dict(rtt_ms='1',rtt_file='x'),dict(rtt_ms='1',control_ms='2'),
                     dict(rtt_source='auto',rtt_ms='1'),dict(control_ms='10',multiplier='1'),
                     dict(lead_actions='2',overlap_pct='10'),dict(trials='0,0'),dict(tasks='0-10'),
                     dict(trials='0-50'),dict(overlap_pct='0'),dict(overlap_pct='51'),
                     dict(lead_actions='5'),dict(trigger_offset='1',overlap_pct='50'),
                     dict(policy='arbitrary'),dict(gpu_map='openvla_oft=1'),
                     dict(indices='0,1',skip='zero'),dict(indices='1,1'),dict(indices='1,9'),
                     dict(order='perm(1,2,3)'),dict(policy='rtt_drop_fifo',order='swap(0,1)'),
                     dict(policy='arr_head',order='eval(os)'),
                     dict(config={'bogus':1}),dict(rtt_ms='NaN'),dict(rtt_ms='Inf'),
                     dict(rtt_ms='1ms'),dict(rtt_ms='0'),dict(rtt_ms='-1')]:
            with self.subTest(case=case),self.assertRaises(ValueError):
                plan.make(dict(model=OFT,**case))
        with self.assertRaises(ValueError):
            plan.make(dict(model="openvla_oft,pi05",rtt_ms="openvla_oft=100"))
        with self.assertRaises(ValueError):
            plan.make(dict(model='gr00t_n16'))

    def test_recipe_freeze_and_config_priority(self):
        with TemporaryDirectory() as d,patch.dict(os.environ, VLA_RECIPE_DIR=d):
            opts=dict(order='swap(0,1)',scope='subsequent')
            recipes.command('save','swap-first',base='tail_b',options=opts)
            with self.assertRaises(FileExistsError):
                recipes.command('save','swap-first',base='tail_b',options=opts)
            export=Path(d)/'data'
            recipes.command('export','swap-first',out=export)
            recipes.command('import','copy',source=export)
            self.assertEqual(recipes.command('show','copy')['options'],opts)
            p=plan.make(dict(config=dict(model=PI,overlap_pct='50',policy='copy'),model=OFT,rtt_ms='126.648'))
            c=next(iter(p['conditions'].values()))
            self.assertEqual(c['model'],OFT)
            self.assertEqual(actions(engine.mock(c,[10*MS],12))[8:12],[(2,5),(2,4),(2,6),(2,7)])
            self.assertIn("copy",p['recipes'])
            with self.assertRaises(ValueError):
                recipes.command('save','tail_b',base='tail_b',options=opts)
        cases=[dict(overlap_pct='10',order='reverse'),dict(overlap_pct='50',order='swap(0,1)')]
        g=plan.make(dict(cases=cases,model=OFT,rtt_ms='100'))
        self.assertEqual(len(g['conditions']),2)
        g=plan.make(dict(model=OFT,rtt_ms='100',overlap_pct='50',
                         ops=[{'order':'reverse'},{'order':'swap(0,1)'}]))
        c=next(iter(g['conditions'].values()))
        self.assertEqual(actions(engine.mock(c,[10*MS],12))[8:],[(2,6),(2,7),(2,5),(2,4)])


class Engine(unittest.TestCase):
    def test_offsets_and_transforms(self):
        for off,seq in [(-1,[3,4,5,6,7]),(0,[4,5,6,7]),(1,[5,6,7])]:
            c=cond(skip_offset=off)
            e=engine.mock(c,[20*MS],20)
            self.assertEqual(actions(e)[:8],[(1,x) for x in range(8)])
            self.assertEqual([i for rid,i in actions(e) if rid==2],seq)
            audit.replay(c,e)
        for key,seq in [('swap(0,1)',[5,4,6,7]),('move(-1,0)',[7,4,5,6]),('rotate(1)',[5,6,7,4]),
                        ('perm(2,0,3,1)',[6,4,7,5]),('reverse',[7,6,5,4])]:
            c=cond(order=key)
            e=engine.mock(c,[20*MS],12)
            self.assertEqual([i for rid,i in actions(e) if rid==2],seq)
            audit.replay(c,e)
        c=cond(indices='0,2,1,3:7')
        e=engine.mock(c,[20*MS],15)
        self.assertEqual([i for rid,i in actions(e) if rid==2],[0,2,1,3,4,5,6])
        audit.replay(c,e)

    def test_half_up(self):
        c=cond(policy='rtt_drop_fifo',control_ms='48')
        for delay,idx in [(119999000,2),(120000000,3),(120001000,3)]:
            e=engine.mock(c,[delay],15)
            self.assertEqual(actions(e)[8],(2,idx))
            audit.replay(c,e)

    def test_short_tail(self):
        c=cond(policy='rtt_drop_fifo',control_ms='48')
        e=engine.mock(c,[400*MS],16)
        r=audit.replay(c,e)
        self.assertGreater(r['clamp_count'],0)
        self.assertIn(1,r['request_remaining'])
        self.assertTrue(all(x>0 for x in r['request_intervals']))
        self.assertTrue(r['later_wait_flag'])
        with self.assertRaisesRegex(ValueError,'strict'):
            audit.replay(dict(c,wait_policy='strict'),e)
        self.assertEqual(plan.make(dict(preset='long-pilot',control_ms='8'))['auto_groups'],[])
        for option in [dict(control_ms='8'), dict(skip_offset='1'),dict(trigger_offset='0')]:
            g=plan.make(dict(preset='long-pilot',**option))
            self.assertTrue(all(c['wait_policy']=='record' for c in g['conditions'].values()))

    def test_arrivals_and_delays(self):
        for delay in (0,1,8):
            c=cond(policy='arr_align',control_ms='48',switch_delay_actions=delay)
            for delta in (-1,0,1):
                e=engine.mock(c,[96*MS+delta],19)
                got=next(e['n'] for e in e if e['event']=='install' and e['rid']==2)
                self.assertEqual(got,min(8,6+delay+(delta>0)))
                audit.replay(c,e)

    def test_all_leads(self):
        count=0
        for model,k in K.items():
            for name in recipes.RECIPES:
                for lead in ([0] if name=='sync_k' else range(1,k//2+1)):
                    c=cond(model,name,p=100*lead/k)
                    for rtt in (1, c['C_ns']-1, c['C_ns'],c['C_ns']+1,800*MS):
                        for stop in (1,k-1,k,k+1,2*k+3):
                            ev=engine.mock(c,[rtt],stop)
                            s=audit.replay(c,ev)
                            self.assertEqual(s['N'],stop)
                            self.assertEqual(s['P_ns'],stop*c['F_ns'])
                            count+=1
        self.assertEqual(count,1850)
        print("v2 all leads, RTT boundaries and terminations:",count)

    def test_reject_corruption(self):
        c=cond()
        e=engine.mock(c,[100*MS],17)
        for kind,key in [('submit','n'),('submit','remaining'),('install','ready'),('install','skip'),
                         ('install','selection_drop'),('action','index'),('action','v'),('action','ticks'),
                         ('terminal','p'),('terminal','remaining')]:
            altered=deepcopy(e)
            event=next(x for x in altered if x['event']==kind)
            event[key]+=1
            with self.assertRaises(ValueError):
                audit.replay(c,altered)
        e=engine.mock(c,[100*MS],5,post_terminal=True)
        a=audit.replay(c,e)
        self.assertEqual((a['after_terminal'],a['G'],a['terminal_unused']),(8,8,3))
        self.assertEqual(a['G']+a['after_terminal'],a['generated_total'])

    def test_legacy_queue_parity(self):
        from test_step2 import sim_step2
        from tail_spec import STEP2_MODES
        from test_p50 import Inline
        n=0
        for m in K:
            for name in STEP2_MODES:
                c=cond(m,name,**({} if name=='sync_k' else {'rtt_ms':'128'}))
                for rtt in (40*MS,96*MS,100*MS,270*MS):
                    for stop in (1,7,8,9,10,12,27,39):
                        _,old=sim_step2(name,m,stop,rtt)
                        with patch("vla2.engine.ThreadPoolExecutor",Inline):
                            new=engine.mock(c,[rtt],stop)
                        self.assertEqual(actions(old),actions(new))
                        self.assertEqual([x['capture_n'] for x in old if x['event']=='submit'],
                                         [x['n'] for x in new if x['event']=='submit'])
                        a,b = terminals(old),terminals(new)
                        self.assertEqual((a['success'],a['p_ns'],a['v_ns']),(b['success'],b['p'],b['v']))
                        audit.replay(c,new)
                        n+=1
        print("step2/v2 paired action, trigger, P/V and termination parity:",n)

    def test_same_observation_legacy_tail_and_p50(self):
        from test_p50 import Inline
        from test_tail import fake_apply
        from tail_spec import condition, matrix, CAL, CAL50, FIXED, DESIGNS, P50_SCHEMAS
        from object_spec import treatment
        import timeline, object_queue, numpy as np
        pairs=[]
        for m,mode,period,pct in matrix():
            name = 'sync_k' if not pct else {CAL:'tail_a',CAL50:'tail_b',FIXED:'tail_fixed'}[period]
            old = condition(m,mode,period,pct,None if period==FIXED else dict(R_ns=[130*MS,1]))
            pairs.append((timeline,old,m,name,pct))
        for m in K:
            for name in ('sync_k','tail_b','fifo_k'):
                period,pct=treatment(name)
                old=DESIGNS[P50_SCHEMAS[0]].condition('libero_10',m,name,period,pct,
                                                       dict(R_ns=[130*MS,1]) if pct else None)
                pairs.append((object_queue,old,m,name,pct))
        comparisons=0
        for module,old,m,name,pct in pairs:
            new=cond(m,name,p=pct,**({} if name in ('sync_k','tail_fixed') else {'rtt_ms':'130'}))
            for stop in (1,8,17,38):
                for latency in (1,129*MS,290*MS):
                    def episode(legacy):
                        stamp=[0]
                        count=[0]
                        log,requests,values=[],[],[]
                        def now():
                            stamp[0]+=1
                            return stamp[0]
                        def capture():
                            return dict(x=np.array([count[0]]))
                        def rpc(rid,obs):
                            self.assertFalse(obs["x"].flags.writeable)
                            requests.append(int(obs['x'][0]))
                            s=now()
                            stamp[0]+=latency
                            a=np.arange(K[m]*7,dtype=float).reshape(K[m],7)+rid*100
                            return dict(rid=rid,send=s,received=stamp[0],actions=a,evidence={})
                        def apply(a,q):
                            values.append(a.tolist())
                            count[0]+=1
                            return fake_apply(count[0],q,stop)
                        if legacy:
                            with patch.object(module,'ThreadPoolExecutor',Inline),patch.object(module,'now',now):
                                module.evaluate(old,capture,rpc,apply,log.append)
                            end=terminals(log)
                            return requests,values,actions(log),end['p_ns'],end['v_ns'],end['success']
                        with patch.object(engine,'ThreadPoolExecutor',Inline):
                            log=engine.evaluate(new,capture,rpc,apply,clock=now)
                        end=terminals(log)
                        audit.replay(new,log)
                        return requests,values,actions(log),end['p'],end['v'],end['success']
                    self.assertEqual(episode(True),episode(False))
                    comparisons+=1
        print('legacy tail + p50 identical observations/RTT:',comparisons)
        self.assertEqual(comparisons,312)

    def test_first_scope_and_summary_audit(self):
        c=cond(skip='fixed:1',scope='first')
        ev=engine.mock(c,[100*MS],14,trace='summary')
        self.assertEqual([e['indices'][0] for e in ev if e['event']=='install'][:2],[1,4])
        audit.replay(c,ev)
        self.assertTrue(all('action' not in e for e in ev))
        next(e for e in ev if e['event']=='action')['goals']=2
        with self.assertRaises(ValueError):
            audit.replay(c,ev)

    def test_legacy_archive_tables_regression(self):
        from step2_report import tables,screen,MODES,METRICS
        rows=[]
        for model in K:
            for m in MODES:
                for i in range(50):
                    rows.append(dict(suite='libero_goal',condition_id=m,model=model,uid=f"{i//5}/{i%5}",
                                     seed=i,initial=str(i),success=i<(48 if m=='sync_k' else (40 if model==PI else 35)),
                                     max_late_arrival_steps=0,late_arrival_count=0,**{k:1 for k in METRICS}))
        data=tables(rows,['libero_goal'],'pilot')
        self.assertEqual(screen(data['summary'])['status'],'descriptive')
        self.assertEqual(sum(x['successes'] for x in data['summary']),471)
