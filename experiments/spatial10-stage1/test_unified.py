from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import sys
import numpy as np

import paths
from batch import output
from inventory import read,sha
from design import digest
from pi_batch import signature,selected,worker,approval,study_scope,approved,restore
from pi_report import stats,plots
from pi_alignment import compare,events
from verify import verify_episode,reference_inputs
from native_trace import Recorder
from episode import episode
from beyond_eval.serving.registry import MODELS


import unified as u
from unified_design import G,C,PI,OFT,COUNT,OLD,design,combine,subset
from unified_report import summary,pairs,report
from alignment_design import stage_rows
import unified_engine as engine4


class Four(unittest.TestCase):
    def test_native_shadow(self):
        for model in (G,C):
            with self.subTest(model=model):self.native(model)

    def native(self,model):
        from evidence import canonical
        from gr00t_contract import HORIZONS
        rng=digest(dict(seed=7,randomize_seed=False)) if model==C else "rng"
        import engine
        import physics
        class World:
            last_ticks=25
            def __init__(self):
                self.n=0
                self.x=0.
                self.core=SimpleNamespace(done=False,action_spec=(-np.ones(7),np.ones(7)))
                self.env=SimpleNamespace(close=lambda:None)
            def step(self,a):
                self.n+=1
                self.x+=a[0]
                return self.n==17
            def telemetry(self):return dict(qpos=[self.x],qvel=[0.],objects={})
            def elapsed(self):return self.n*.05
            def capture(self):
                return dict(robot0_eef_pos=np.array([self.x,0.,0.]),robot0_eef_quat=np.array([0.,0.,0.,1.]),
                   robot0_gripper_qpos=np.zeros(2),agentview_image=np.zeros((8,8,3),np.uint8),
                   robot0_eye_in_hand_image=np.zeros((8,8,3),np.uint8))
        def sync(a,b):b.n,b.x=a.n,a.x
        suite=SimpleNamespace(get_task=lambda t:t,get_task_init_states=lambda t:[np.zeros(2)])
        benchmark=SimpleNamespace(get_benchmark_dict=lambda:{"libero_spatial":lambda:suite})
        def rpc(ch,command,**kw):
            nonlocal recorder,cfg,ep
            if command=="begin":
                cfg=kw["config"];ep=Path(kw["episode"])
                c=cfg["conditions"];spec=MODELS[model]
                context=dict(cell_id=cfg["cell_id"],attempt_id=cfg["attempt_id"])
                recorder=Recorder(ep/"model",model,cfg["H"],dict(context,server_instance="server",
                    group=c["sampling"]["group_sha256"]),lambda:rng)
                output(ep/"handshake.json",dict(context,instance="server",phase="alignment-smoke",initial_rng=rng,
                    model=model,group=c["sampling"]["group_sha256"],seed=c["sampling"]["seed"],
                    upstream=spec.revision,horizon=c["H"],denoising_steps=spec.denoising_steps,
                    runtime_assets_digest=digest({}),runtime_env={},contracts={k:sha(v) for k,v in cfg["contracts"].items()}))
                return dict(initial_rng=rng)
            if command=="verify":
                output(ep/"audit.json",verify_episode(ep,cfg["conditions"],"alignment-smoke"))
                return {}
            i=recorder.count+1
            with np.load(ep/f"sent-{i:05}.npz") as z:obs=dict(z)
            a=np.arange(cfg["H"]*7).reshape(-1,7)*.001+.01
            a[:,-1]=1.
            native=dict(actions=a) if model==C else {"action."+k:a[None,:,i:i+1]
                for i,k in enumerate(("x","y","z","roll","pitch","yaw","gripper"))}
            pred=recorder.call(obs,"test",lambda o,l:reference_inputs(model,o,l),lambda _:native,lambda d:canonical(model,d,16))
            return dict(instance="server",sequence=i,canonical=pred.tolist())
        recorder=cfg=ep=None
        with tempfile.TemporaryDirectory() as d,patch.dict(sys.modules,{"libero.libero":SimpleNamespace(benchmark=benchmark),
            "beyond_eval.environment":SimpleNamespace(create_libero_env=lambda *a,**k:(World().env,"test"))}),patch(
            "episode.rpc",rpc),patch("physics.Physics",lambda env:World()),patch("physics.stabilize",lambda *a:World().capture()),patch(
            "pi_alignment.worlds",lambda *a:(World(),World())),patch("engine.synchronize",sync),patch(
            "engine.state",lambda w:w.capture()),patch("local_runtime.validate"),patch("gr00t_contract.audit_request"):
            root=Path(d)
            output(root/"contract",dict(**HORIZONS,H=16,K=16,steps=4))
            contracts={k:str(root/"contract") for k in ("checkpoint","sampling","normalization")}
            for name,h,p,policy,delta in (("sync",16,0,"fifo",0),("fifo",16,50,"fifo",0),
                    ("align",16,50,"align12",0),("oracle",16,50,"oracle",0),("gain",16,50,"gain_mismatch",25)):
                config=dict(model=model,alignment_k8=True,generation_horizon=h,contracts=contracts,checkpoint_dir="x",upstream="x",gr00t_provenance_review="x",gr00t_review_sha256="x")
                episode(root/name,None,"server",config,0,p,"alignment-smoke",policy=policy,delta_pct=delta)
                self.assertEqual(read(root/name/"audit.json")["status"],"PASS")
            compare(root/"align",root/"fifo",False)
            compare(root/"oracle",root/"sync",True)
            ninth=[e for e in events(root/"align") if e["kind"]=="action_begin"][8]
            self.assertEqual((ninth["generated_index"],ninth["error_ms"]),(4,0))
            self.assertEqual(ninth["action"][-1],-1 if model==G else 1)
            self.assertGreater(read(root/"gain/audit.json")["shadow"]["observation_mae"][0]["metrics"]["eef_l2_mm"],0)

    @classmethod
    def setUpClass(cls):
        states={f"{t}/{i}":digest([t,i]) for t in range(10) for i in range(10)}
        pins={k:digest(k) for k in ("checkpoint","normalization","sampling")}
        cls.rows={m:design(m,states,pins) for m in COUNT}
        cls.old=[r for i in range(1,5) for r in stage_rows(i,states,{PI:pins,OFT:pins})]

    def test_design(self):
        self.assertEqual(len({r["cell_id"] for rows in self.rows.values() for r in rows}),8400)
        for m,rows in self.rows.items():
            ids=set()
            for r in rows:
                x=r["conditions"]
                self.assertEqual(x["K"],8)
                if x["p"]==10:self.assertEqual(r["effective_overlap_pct"],12.5)
                self.assertTrue(set(r["requires"])<=ids)
                ids.add(r["cell_id"])
            self.assertEqual(len(ids),COUNT[m])
            if m in OLD:self.assertEqual(ids,{r["cell_id"] for r in self.old if r["coordinate"]["model"]==m})
            else:self.assertEqual(len(subset(rows,["align"],set())),200)

    def test_partial_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"receipt"
            output(f,{"test":True})
            for m in OLD:
                rows=self.rows[m]
                r=rows[0]
                cid=r["cell_id"]
                entry=dict(receipt=f,receipt_sha=sha(f),conditions=r["conditions"],metrics={"success":False},auditor_sha=OLD[m])
                adopted={}
                for _ in range(2):combine(adopted,rows,{cid:entry})
                self.assertEqual(len(subset(rows,["all"],set(adopted))),COUNT[m]-1)
                for bad in (dict(entry,conditions=dict(r["conditions"],K=10)),dict(entry,metrics={"success":True}),
                            dict(entry,auditor_sha="bad"),dict(entry,receipt_sha="bad")):
                    with self.assertRaises(ValueError):combine(adopted,rows,{cid:bad})

    def test_reports(self):
        row=dict(model=C,condition="fifo-h16-p50-d0",H=16,p=50,policy="fifo",task=0,trial=0,
                 initial="x",sampling="group",success=True,delta_pct=0)
        self.assertTrue(summary([row])[0]["provisional"])
        self.assertEqual(summary([row])[0]["pooled"],1)
        target=dict(row,policy="align12",condition="align-h16-p50-d0")
        self.assertEqual(len(pairs([row,target])),1)
        with self.assertRaises(ValueError):pairs([row,dict(target,initial="y")])
        with tempfile.TemporaryDirectory() as tmp,patch("unified_report.records",return_value=[row,target]):
            base=Path(tmp)
            for k in ("plan","approval"):output(base/(k+".json"),{})
            self.assertEqual(len(list(report(base,{}).glob("*.svg"))),12)

    def test_lanes(self):
        self.assertEqual(u.lanes([OFT,PI,C,G],[0,1]),{0:[OFT,C],1:[PI,G]})
        self.assertEqual(u.lanes([C,G],[1]),{1:[C,G]})
        with self.assertRaises(ValueError):u.lanes([PI,PI],[0,1])

    def test_missing_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            output(root/"smoke.json",dict(job="wrong",status="PASS",cases=[],pins={}))
            with self.assertRaises(ValueError):engine4.verify_smoke({},root)

    def simulate(self,indices,failure=None,stop=False):
        from contextlib import ExitStack
        with ExitStack() as stack:
            base=Path(stack.enter_context(tempfile.TemporaryDirectory()))
            calls=[]
            jobs={m:dict(id=m,model=m,rows=[1],device={},reused=0,smoke_conditions=["sync"]) for m in (G,C)}
            p=dict(smoke_only=False,indices=indices,models=[G,C],jobs=jobs,deadline=10**10,bytes=10**7,quarantine=True)
            output(base/"approval.json",{})
            def spawn(b,p,j,phase,pin):
                m=j["model"]
                calls.append((m,phase))
                dest=base/(m+phase)
                dest.mkdir()
                if stop:(base/"STOP").touch()
                output(dest/"finished.json",dict(job=m,phase=phase))
                return SimpleNamespace(pid=1,poll=lambda:failure if failure and m==G else 0),dest,0
            for name in ("guard","release","free_device","gate","adopted","time.sleep","terminate"):
                stack.enter_context(patch("unified."+name,return_value=0))
            stack.enter_context(patch("unified.spawn",spawn))
            stack.enter_context(patch("unified.verify_smoke",return_value="ok"))
            stack.enter_context(patch("unified.restore",side_effect=lambda b,j,a:[1] if (j["model"],"study") in calls else []))
            stack.enter_context(patch("builtins.input",side_effect=AssertionError))
            if failure:
                with self.assertRaises(ValueError):u.schedule(base,p,"pin")
            else:u.schedule(base,p,"pin")
            return calls

    def test_transitions(self):
        self.assertEqual(self.simulate([1]),[(G,"smoke"),(G,"study"),(C,"smoke"),(C,"study")])
        self.assertEqual(self.simulate([0,1])[:2],[(G,"smoke"),(C,"smoke")])
        self.assertEqual(self.simulate([1],stop=True),[(G,"smoke")])
        self.assertEqual(self.simulate([1],1),[(G,"smoke")])
        self.assertEqual(self.simulate([1],42),[(G,"smoke"),(C,"smoke"),(C,"study")])

    def test_full_plan_and_one_approval(self):
        from contextlib import ExitStack
        states={f"{t}/{i}":digest([t,i]) for t in range(10) for i in range(10)}
        ref=dict(pins={k:digest(k) for k in ("checkpoint","normalization","sampling")})
        with ExitStack() as stack:
            base=Path(stack.enter_context(tempfile.TemporaryDirectory()))
            output(base/"states.json",states)
            for name,value in [("clean",lambda:"test"),("profile",lambda *a:ref),("verify_profile",lambda *a:None),
                               ("initial_states",lambda:states),("gpu",lambda *a,**kw:None)]:
                stack.enter_context(patch("unified."+name,value))
            stack.enter_context(patch("unified.hw.discover",lambda i,uid:dict(index=i,uuid=uid,pci=u.GPU[i][1])))
            stack.enter_context(patch("builtins.print"))
            answer=stack.enter_context(patch("builtins.input",side_effect=["yes"]))
            launch=stack.enter_context(patch("unified.schedule"))
            args=SimpleNamespace(deadline="2099-01-01T00:00:00+09:00",bytes=50000000,reserve=0,
                                 quarantine=False,groot_profile=None,parts="gain-h16-p50-d25",smoke_only=False)
            u.plan(base,args,[C,G],[1,0])
            p,pin=u.load(base)
            self.assertEqual(p["max_cells"],800)
            u.run(base,p,pin,False)
            u.run(base,p,pin,True)
            answer.assert_called_once()
            self.assertEqual(launch.call_count,2)
            p["jobs"][C]["rows"][0]["conditions"]["H"]=12
            with self.assertRaises(ValueError):u.validate(base,p)

    def test_gpu_conflict(self):
        with patch("unified.gpu",side_effect=ValueError("foreign GPU process")),self.assertRaises(ValueError):
            u.free_device(dict(index=1,uuid=u.GPU[1][0]))
