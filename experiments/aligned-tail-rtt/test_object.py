"""No GPU, model or simulation dependencies. Run two real mock supervisors."""
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import numpy as np
from tail_spec import K, DESIGNS, HERE, digest, check, publish, read, sha, make_plan
from object_spec import SERIAL, DUAL, SUITE, MODES, allocation, treatment
from object_diag import dispatch, mapping, header, plan_header, job, calibrations
from object_process import capacity, rendezvous, ready_barrier, model_ready
from object_report import report, intersection
from object_queue import evaluate
from object_audit import replay
from test_go import profiles, mock_launch
from test_tail import fake_apply


def make_header(schema=DUAL,head=True):
    from unified_design import GPU
    fixtures=profiles("smoke")
    devices={m:dict(index=i,uuid=GPU[i][0],pci=GPU[i][1]) for i,m in enumerate(K)}
    ps={}
    for m in K:
        peer,=set(K)-{m}
        ps[m]=dict(fixtures[SUITE+"__"+m],experiment=schema,device=devices[m],peer_model=peer,
                   peer_device=devices[peer],allocation_sha=allocation(devices,schema),with_head=head,host="CPU",boot="boot")
    return plan_header(ps)


def simulate(mode,m,n,late=0):
    period,p=treatment(mode)
    c=DESIGNS[DUAL].condition(SUITE,m,mode,period,p,dict(R_ns=[130000000,1]) if p else None)
    events=[]
    count=stamp=0
    def clock():
        nonlocal stamp
        stamp+=1
        return stamp
    def rpc(rid,obs):
        nonlocal stamp
        send=clock()
        stamp+=max(1,c["L"]*c["control_period_ns"]+late)
        return dict(rid=rid,send=send,received=stamp,actions=np.zeros((K[m],7)),
                    evidence=dict(entered=send,server_begin=send,server_end=stamp,trace_received=stamp,
                                  saved=stamp,raw_sha="fake",canonical_sha="fake"))
    def apply(x,ticks):
        nonlocal count
        count+=1
        return fake_apply(count,ticks,n)
    with patch("object_queue.now",clock):
        evaluate(c,lambda:{},rpc,apply,events.append)
    return c,events


def fake_child(stage,model,fault):
    out=stage.parents[1]
    h=header(out)
    pr=h["profiles"][model]
    mode=read(stage/"round.json")["mode"]
    a=SimpleNamespace(**job(out,pr,mode),stage=str(stage))
    plan=make_plan(pr,a.scope,a.mode,a.period_mode,a.overlap_pct,a.calibration)
    if not a.resume:
        a.out.mkdir(parents=True)
        for f in ("attempts","ledger"): (a.out/f).mkdir()
        publish(a.out/"plan.json",plan)
        a.resume=True
    if model=="pi05" and fault=="wrong":
        publish(stage/(model+".ready"),dict(model=model,profile="wrong"))
        time.sleep(5)
    ready_barrier(a,a.out,plan)
    model_ready(pr)
    if model=="pi05" and fault=="fail":
        sys.exit(5)
    start=time.perf_counter_ns()
    time.sleep(.3 if model=="pi05" else .2)
    publish(stage/(model+".work"),[start,time.perf_counter_ns()])
    mock_launch(a)


def fake_group(a,h,mode,models,pin):
    stage=a.out/"rounds"/uuid.uuid4().hex
    stage.mkdir(parents=True)
    spec=dict(mode=mode,models=models,approval=True,sweep=pin,profile={m:digest(h["profiles"][m]) for m in models})
    publish(stage/"round.json",spec)
    commands={m:([sys.executable,__file__,stage,m,a.fault],dict(os.environ,OBJECT_ROUND=str(stage))) for m in models}
    try:
        rendezvous(stage,spec,commands,lambda:None)
    except Exception:
        if not a.fault:
            for log in stage.glob("*.log"):print(log.read_text())
        raise
    if len(models)==2:
        spans=[read(stage/(m+".work")) for m in models]
        check(max(x for x,y in spans)<min(y for x,y in spans),"children not concurrent")
        check(read(stage/"end.json")["end_ns"]>=max(y for x,y in spans),"early join")


class ObjectQueue(unittest.TestCase):
    def test_all_terminals(self):
        with (HERE/"queue_expected.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),3360)
        self.assertEqual({(int(r["K"]),r["condition_id"],int(r["N"])) for r in rows},
                         {(k,m,n) for k in K.values() for m in MODES for n in range(1,281)})
        for row in rows:
            model=next(m for m,k in K.items() if k==int(row["K"]))
            c,events=simulate(row["condition_id"],model,int(row["N"]))
            summary,req,actions=replay(c,events)
            last=actions[-1]
            observed=dict(summary,K=c["K"],last_rid=last["rid"],last_source_index=last["index"],
                          last_offset=last["offset"],condition_id=c["mode"])
            self.assertEqual({k:str(observed[k]) for k in row},row)
            self.assertTrue(summary["success"])

    def test_timing_and_tampering(self):
        for mode in MODES:
            for jitter in (-1000,0,1000):
                c,events=simulate(mode,"pi05",11,jitter)
                s,req,_=replay(c,events)
                if c["p"]:self.assertEqual(req[1]["wait_ns"],max(jitter,0))
                events[-3]["event"]="wrong"
                with self.assertRaises(ValueError):replay(c,events)
        c,events=simulate("head_d","pi05",11)
        next(x for x in events if x["event"]=="action")["index"]=5
        with self.assertRaises(ValueError):replay(c,events)
        c,events=simulate("fifo_k","pi05",281)
        self.assertFalse(replay(c,events)[0]["success"])
        with self.assertRaises(ValueError):replay(dict(c,suite="libero_goal"),events)

    def test_mapping(self):
        for bad in ("pi05=1,openvla_oft=1","pi05=0","pi05=0,pi05=1"):
            with self.assertRaises(ValueError):mapping(bad)
        self.assertEqual(mapping("pi05=0,openvla_oft=1")["pi05"],0)
        h=make_header()
        h["profiles"]["pi05"]["device"]["uuid"]=h["profiles"]["openvla_oft"]["device"]["uuid"]
        with self.assertRaises(ValueError):plan_header(h["profiles"])
        self.assertEqual(intersection(0,10,[(1,5),(3,7),(9,12)]),7)
        for scope in ("smoke","pilot"):
            for head in (False,True):
                sets=[{(m,mode,uid) for mode in make_header(s,head)["conditions"] for m in K
                       for uid in DESIGNS[s].trials(scope)} for s in (SERIAL,DUAL)]
                self.assertEqual(sets[0],sets[1])
                self.assertEqual(len(sets[0]),(24 if head else 20)*(25 if scope=="pilot" else 1))

    def test_dual_and_restart(self):
        with TemporaryDirectory() as d:
            root=Path(d)/"dual"
            root.mkdir()
            h=make_header()
            publish(root/"sweep.json",h)
            a=SimpleNamespace(out=root,phase="all",fault="wrong")
            for bad in ("wrong","fail"):
                a.fault=bad
                with self.assertRaises(ValueError):dispatch(a,h,fake_group)
                self.assertTrue((root/"STOP").exists())
                (root/"STOP").rename(root/bad)
            with self.assertRaises(ValueError):capacity(root,10,0)
            a.fault=""
            dispatch(a,h,fake_group)
            rows,cov=report(root,h,None)
            self.assertEqual(cov["valid"],24)
            self.assertTrue(cov["complete"])
            dispatch(a,h,lambda *_:self.fail("duplicate"))
            serial=root.parent/"serial-test"
            serial.mkdir()
            sh=make_header(SERIAL)
            publish(serial/"sweep.json",sh)
            dispatch(SimpleNamespace(out=serial,phase="all",fault=""),sh,fake_group)
            from object_report import compare_loads
            with TemporaryDirectory() as dest:
                compare_loads(serial,root,Path(dest)/"reports")
            a1,b1=[root/m/"calibration.json" for m in K]
            a1.write_bytes(b1.read_bytes())
            with self.assertRaises(ValueError):calibrations(root,h)


if __name__=="__main__":
    fake_child(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
