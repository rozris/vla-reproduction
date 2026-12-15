"""Offline four-suite tests. Use real loopback RPC and independent ledger replay."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import calibrate
import go_sweep as sweep
from go_assets import OFT, OFT_SOURCES, oft_id, ready_binding, select_stats
from go_report import report, tables
from tail_audit import trial_seed, calibration_binding
from tail_spec import (ALL_SUITES, FOUR, FOUR_PLAN as layout, ROOT, SEED_RULE,
                       digest, independent_seed, publish, read, sha, validate_profile)
from test_go import mock_launch, profiles, proof_for
from test_tail import timed


def fixtures(scope):
    base = profiles("smoke")
    result = {}
    for key,(suite,model) in layout.groups.items():
        pr = deepcopy(base["libero_goal__"+model])
        ids = layout.trials(scope)
        pr.update(experiment=FOUR,budget=ALL_SUITES[suite],suite=suite,scope=scope,
                  tasks={uid.split("/")[0]:dict(language="move",language_sha=digest("move")) for uid in ids},
                  initial={uid:digest([suite,uid]) for uid in ids},profile_sha=model,seed_rule=SEED_RULE)
        if model==OFT:
            rev,inv,stats = OFT_SOURCES[suite]
            pr["asset"].update(model_id=oft_id(suite),unnorm_key=suite+"_no_noops",revision=rev,
                               inventory_sha=inv,statistics_sha=stats)
            pr["pins"]["normalization"] = stats
        pr["trial_seeds"] = {uid:independent_seed(pr,uid) for uid in ids}
        result[key] = pr
    return result


def dispatch(path,phase,stop=False):
    out = Path(path)
    args = SimpleNamespace(scope="smoke",phase=phase,resume=True,bytes=10**9)
    def launch(a):
        mock_launch(a)
        if stop:(out/"STOP").touch()
    with patch("run.launch",launch):
        sweep.dispatch(args,out,sweep.check_header(out,"smoke",layout),layout)


class FourSuites(unittest.TestCase):
    def test_matrix_and_official_limits(self):
        source = ROOT/"openvla-oft/experiments/robot/libero/run_libero_eval.py"
        node = next(n.value for n in ast.parse(source.read_text()).body
                    if isinstance(n,ast.Assign) and getattr(n.targets[0],"id","")=="TASK_MAX_STEPS")
        official = {k.attr.lower():v.value for k,v in zip(node.keys,node.values)}
        self.assertEqual(ALL_SUITES,{"libero_spatial":220,"libero_goal":300,"libero_object":280,"libero_10":520})
        self.assertEqual(ALL_SUITES,{s:official[s] for s in ALL_SUITES})
        for scope,count in [("smoke",64),("trials5",1600),("trials10",3200),("trials30",9600)]:
            with TemporaryDirectory() as tmp:
                out = Path(tmp)/"preview"
                output = subprocess.check_output([sys.executable,"-S",Path(__file__).with_name("libero4_sweep.py"),
                    "--scope",scope,"--out",out,"--dry-run"],text=True)
                self.assertFalse(out.exists())
            jobs = list(map(json.loads,output.splitlines()))
            self.assertEqual(len(jobs),32)
            self.assertEqual(len({(r["suite"],r["model"],r["p"]) for r in jobs}),32)
            self.assertEqual(sum(r["trials"] for r in jobs),count)
            self.assertEqual(sum(r["trials"] for r in jobs if not r["p"]),count//4)
            for r in jobs:
                self.assertEqual(r["K"],8 if r["model"]==OFT else 10)
                self.assertEqual(r["L"],(r["K"]*r["p"]+99)//100)
                self.assertEqual(r["physics_ticks"],25)
                self.assertEqual(r["physics_period_ns"],50_000_000)
                self.assertEqual(r["control_period_ns"],None if r["p"] else 50_000_000)
        for scope in ("pilot","study","trials6"):
            with self.assertRaises(ValueError):layout.trials(scope)

    def test_independent_states_and_seeds(self):
        full = fixtures("trials30")
        seeds = set()
        for key,pr in full.items():
            validate_profile(pr,"trials30")
            for uid in layout.trials("trials30"):
                seed = trial_seed(pr,uid)
                self.assertNotIn(seed,seeds)
                seeds.add(seed)
                self.assertEqual(seed,trial_seed(dict(pr,initial={uid:"unrelated"}),uid))
            for scope in ("trials5","trials10"):
                small = fixtures(scope)[key]
                for uid in small["initial"]:
                    self.assertEqual(trial_seed(pr,uid),trial_seed(small,uid))
                    self.assertEqual(pr["initial"][uid],small["initial"][uid])
            for field in ("initial","trial_seeds"):
                bad = deepcopy(pr)
                bad[field]["0/1"] = bad[field]["0/0"]
                with self.assertRaises(ValueError):validate_profile(bad,"trials30")
        self.assertEqual(len(seeds),2400)

    def test_suite_assets_and_horizon(self):
        for pr in fixtures("smoke").values():
            proof = proof_for(pr)
            if pr["model"]==OFT:
                a = pr["asset"]
                for field in ("revision","statistics_sha","inventory_sha"):
                    bad = deepcopy(pr)
                    bad["asset"][field] = "a"*len(a[field])
                    with self.assertRaises(ValueError):validate_profile(bad,"smoke")
            ready_binding(pr,proof)
            if pr["model"]==OFT:
                suite = pr["suite"]
                self.assertEqual(oft_id(suite),"moojink/openvla-7b-oft-finetuned-"+suite.replace("_","-"))
                other = "libero_10" if suite!="libero_10" else "libero_goal"
                with self.assertRaises(ValueError):
                    select_stats(suite,{other:dict(action=[1],proprio=[1])})
                proof["metadata"]["unnorm_key"] = other
            else:
                proof["chunk_size"] = 8
            with self.assertRaises(ValueError):ready_binding(pr,proof)

    def test_long_physics_and_p25(self):
        for key,p in sweep.jobs(layout=layout):
            if p!=25 and "libero_10" not in key:continue
            c = sweep.row(key,p,dict(R_ns=[101000000,1]) if p else None,layout=layout)
            if p==25:
                self.assertEqual((c["L"],c["D"],c["control_period_ns"]),
                                 (2,6,76000000) if c["model"]==OFT else (3,7,52000000))
            for last in (True,False):
                n = c["budget"]
                s,requests,actions = timed(c,n if last else n+1,130,400)
                self.assertEqual((s["success"],s["N"],s["P_ns"]),(last,n,n*50000000))
                self.assertEqual(s["issued"],(n+c["D"]-1)//c["D"])
                self.assertEqual(actions[c["K"]]["index"],c["L"])
                self.assertEqual(requests[1]["capture_n"],c["D"])

    def test_reject_old_sweeps_and_scope_before_launch(self):
        with TemporaryDirectory() as d:
            out = Path(d)
            for header in (sweep.header("smoke",profiles("smoke")),dict(schema="aligned-tail-rtt-v3"),
                           sweep.header("trials5",fixtures("trials5"),layout)):
                (out/"sweep.json").write_text(json.dumps(header))
                with self.assertRaisesRegex(ValueError,"foreign schema or scope"):
                    dispatch(out,"sync")
            ps = fixtures("smoke")
            ps["libero_goal__pi05"]["initial"]["0/0"] = digest("bad")
            (out/"sweep.json").write_text(json.dumps(sweep.header("smoke",ps,layout)))
            with self.assertRaisesRegex(ValueError,"different initial"):dispatch(out,"sync")

    def test_mock_stop_resume_and_independent_audit(self):
        with TemporaryDirectory() as d:
            out = Path(d)/"smoke"
            out.mkdir()
            ps = fixtures("smoke")
            publish(out/"sweep.json",sweep.header("smoke",ps,layout))
            with self.assertRaises(FileNotFoundError):dispatch(out,"b")
            with self.assertRaisesRegex(ValueError,"STOP"):dispatch(out,"sync",True)
            self.assertEqual(len(list(out.glob("*/sync/ledger/*.json"))),2)
            (out/"STOP").rename(out/"stop-history")
            dispatch(out,"sync")
            report(out,"smoke",Path(d)/"partial",layout)
            cov = read(Path(d)/"partial/coverage.json")
            self.assertTrue(cov["sync_complete"])
            self.assertEqual((cov["valid"],cov["missing"],cov["calibrations"]),(16,48,8))
            paths = [out/key/"calibration.json" for key in ps]
            pins = [(sha(p),p.stat().st_mtime_ns) for p in paths]
            with self.assertRaises(ValueError):calibrate.verified(paths[0],ps[paths[1].parent.name],"smoke")
            with self.assertRaises(ValueError):calibrate.verified(paths[0],ps[paths[2].parent.name],"smoke")
            subprocess.run([sys.executable,"-c","import test_libero4 as t,sys;t.dispatch(sys.argv[1],'b')",out],
                           cwd=Path(__file__).parent,check=True)
            dispatch(out,"all")
            self.assertEqual(len(list(out.glob("*/*/attempts/*"))),64)
            self.assertEqual([(sha(p),p.stat().st_mtime_ns) for p in paths],pins)
            report(out,"smoke",Path(d)/"full",layout)
            cov = read(Path(d)/"full/coverage.json")
            self.assertEqual((cov["complete"],cov["quartets"],cov["valid"]),(True,16,64))
            group = paths[0].parent
            plan = read(group/"cal_phys50_25/plan.json")
            plan["condition"]["target_ns"][0] += 1
            with self.assertRaises(ValueError):calibration_binding(plan)
            target = group/"cal_phys50_25/attempts/0/actions.csv"
            orig = target.read_bytes()
            target.write_text("changed")
            with self.assertRaises(ValueError):report(out,"smoke",None,layout)
            target.write_bytes(orig)
            (group/"sync/attempts/0/requests.csv").write_text("changed")
            with self.assertRaises(ValueError):dispatch(out,"b")

    def test_full_scope_aggregation(self):
        ps = fixtures("trials30")
        results,cals = {},{}
        for key,pr in ps.items():
            items = []
            for i,uid in enumerate(layout.trials("trials30")):
                items.append(dict(id=uid,status="PASS",files={"requests.csv":"pin"},
                                  summary=dict(success=i!=0,issued=3,max_rtt_ns=150000000 if not i else 100000000)))
            cal = calibrate.calculate(pr,"trials30",items)
            self.assertEqual(cal["R_ns"],[30050000000,300])
            self.assertEqual(cal["schema"],FOUR+".sync-max")
            cals[key] = dict(cal,source="mock",source_sha="mock"),digest(cal)
            for p in layout.folders:
                results[key,p] = {uid:dict(attempt="mock",seed=trial_seed(pr,uid),initial=initial,loads={},
                    summary=dict(N=8,success=p!=25,budget_hit=False,generated=10,P_ns=400000000,
                                 V_ns=500000000,W_ns=100000000,issued=1,mean_age_p_ns=0,mean_age_v_ns=0,
                                 max_rtt_ns=100000000)) for uid,initial in pr["initial"].items()}
        data,cov = tables("trials30",ps,results,cals,{},layout)
        self.assertTrue(cov["complete"])
        self.assertEqual((len(data["trials"]),len(data["paired"]),len(data["tasks"])),(9600,2400,320))
        self.assertTrue(all(x["p10_minus_p25_pp"]==100 for x in data["comparisons"]))
        results[key,25].pop("0/0")
        data,cov = tables("trials30",ps,results,cals,{},layout)
        self.assertFalse(cov["complete"])
        self.assertEqual((cov["quartets"],cov["missing"]),(2399,1))
        self.assertEqual(sum(r["audit"]=="missing" for r in data["trials"]),1)
