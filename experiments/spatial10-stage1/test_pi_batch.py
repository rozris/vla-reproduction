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


class Batch(unittest.TestCase):
    def test_dag(self):
        states={f"{t}/{i}":digest([t,i]) for t in range(10) for i in range(10)}
        pins={k:digest(k) for k in ("checkpoint","normalization","sampling")}
        done=set()
        for part,n in (("h10",400),("h12",300),("future",1500)):
            rows=selected(part,states,pins)
            self.assertEqual(len(rows),n)
            for r in rows:
                self.assertTrue(set(r["requires"])<=done)
                self.assertEqual(r["conditions"]["K"],8)
                if r["conditions"]["policy"]=="align12":self.assertEqual(len(r["requires"]),1)
                done.add(r["cell_id"])
        self.assertEqual(len(done),2200)

    def test_guard(self):
        with patch.dict("os.environ",{"CUDA_VISIBLE_DEVICES":"1"}),self.assertRaises(ValueError):worker(None,0)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch("builtins.input",return_value="no"),self.assertRaises(ValueError):approval(root/"approval.json",{})
            self.assertFalse((root/"approval.json").exists())

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"ledger").mkdir()
            p=dict(part="h10",cells=[dict(cell_id="a",requires=[])])
            output(root/"plan.json",p)
            output(root/"smoke.json",{})
            output(root/"study.json",study_scope(root))
            proof=root/"a"
            f=str(root/"plan.json")
            output(proof,dict(plan=sha(root/"plan.json"),cell="a",episode="x",metrics={},pins={f:sha(f)},signatures={f:signature(f)},dependencies={}))
            output(root/"ledger/a.json",dict(episode="x",metrics={},receipt=str(proof),sha256=sha(proof)))
            with patch("pi_batch.approved",return_value=(p,{})):
                self.assertEqual(list(restore(root)),["a"])
                p["cells"][0]["requires"]=["missing"]
                with self.assertRaises(KeyError):restore(root)
                proof.write_text("{}")
                with self.assertRaises(ValueError):restore(root)

    def test_partial(self):
        row=dict(model="pi05",policy="fifo",H=10,K=8,p=0,delta_pct=0,task=0,trial=0,
                 success=True,success_physics_s=.5)
        data=stats([row])
        self.assertEqual(len(data),44)
        r,=[r for r in data if r["n"]]
        self.assertEqual((r["status"],r["success_rate"]),("provisional",1))
        with self.assertRaises(ValueError):stats([row,row])
        with self.assertRaises(ValueError):stats([dict(row,K=10)])
        with tempfile.TemporaryDirectory() as d:
            plots(Path(d),data,[])
            self.assertEqual(len(list(Path(d).glob("*.svg"))),11)

    def test_receiver_to_shadow(self):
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
                c=cfg["conditions"];spec=MODELS["pi05"]
                context=dict(cell_id=cfg["cell_id"],attempt_id=cfg["attempt_id"])
                recorder=Recorder(ep/"model","pi05",cfg["H"],dict(context,server_instance="server",
                    group=c["sampling"]["group_sha256"]),lambda:"rng")
                output(ep/"handshake.json",dict(context,instance="server",phase="study",initial_rng="rng",
                    model="pi05",group=c["sampling"]["group_sha256"],seed=c["sampling"]["seed"],
                    upstream=spec.revision,horizon=c["H"],denoising_steps=spec.denoising_steps,
                    runtime_assets_digest=digest({}),runtime_env={},contracts={k:sha(v) for k,v in cfg["contracts"].items()}))
                return dict(initial_rng="rng")
            if command=="verify":
                output(ep/"audit.json",verify_episode(ep,cfg["conditions"],"study"))
                return {}
            i=recorder.count+1
            with np.load(ep/f"sent-{i:05}.npz") as z:obs=dict(z)
            a=np.arange(cfg["H"]*7).reshape(-1,7)*.001+.01
            a[:,-1]=-1.0080502659049033
            pred=recorder.call(obs,"test",lambda o,l:reference_inputs("pi05",o,l),lambda _:dict(actions=a),lambda d:d["actions"])
            return dict(instance="server",sequence=i,canonical=pred.tolist())
        recorder=cfg=ep=None
        with tempfile.TemporaryDirectory() as d,patch.dict(sys.modules,{"libero.libero":SimpleNamespace(benchmark=benchmark),
            "beyond_eval.environment":SimpleNamespace(create_libero_env=lambda *a,**k:(World().env,"test"))}),patch(
            "episode.rpc",rpc),patch("physics.Physics",lambda env:World()),patch("physics.stabilize",lambda *a:World().capture()),patch(
            "pi_alignment.worlds",lambda *a:(World(),World())),patch("engine.synchronize",sync),patch(
            "engine.state",lambda w:w.capture()),patch("local_runtime.validate"):
            root=Path(d)
            output(root/"contract",{})
            contracts={k:str(root/"contract") for k in ("checkpoint","sampling","normalization")}
            for name,h,p,policy,delta in (("sync",10,0,"fifo",0),("fifo",12,50,"fifo",0),
                    ("align",12,50,"align12",0),("oracle",10,50,"oracle",0),("gain",10,50,"gain_mismatch",25)):
                config=dict(model="pi05",alignment_k8=True,generation_horizon=h,contracts=contracts)
                episode(root/name,None,"server",config,0,p,"study",policy=policy,delta_pct=delta)
                self.assertEqual(read(root/name/"audit.json")["status"],"PASS")
            compare(root/"align",root/"fifo",False)
            compare(root/"oracle",root/"sync",True)
            ninth=[e for e in events(root/"align") if e["kind"]=="action_begin"][8]
            self.assertEqual((ninth["generated_index"],ninth["error_ms"]),(4,0))
            self.assertEqual(ninth["action"][-1],-1.0080502659049033)
            self.assertGreater(read(root/"gain/audit.json")["shadow"]["observation_mae"][0]["metrics"]["eef_l2_mm"],0)

    def test_cli_study_requires_smoke_review_then_resumes(self):
        import pi_batch as b
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            root=base/"h10"
            root.mkdir()
            output(root/"plan.json",{})
            device=dict(index=1,uuid="GPU-1")
            args=SimpleNamespace(device=device,retune_h10=False,parts="h10",seconds=3600,bytes=1000000,reserve=0,report=False)
            calls=[]
            def launch(cmd,env,*unused,**kwargs):
                calls.append(env["MEASUREMENT_PHASE"])
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"],device["uuid"])
                self.assertEqual(kwargs["device"],device)
                if len(calls)==1:
                    self.assertFalse((root/"study.json").exists())
                    pin=sha(root/"plan.json")
                    output(root/"smoke.json",dict(cases=14,plan=pin,restart=True,artifacts={str(root/"plan.json"):pin}))
                else:
                    self.assertEqual(read(root/"study.json"),study_scope(root))
                    output(root/"finished.json",{})
            with patch.object(b,"RUNS",base),patch.object(b,"egl_gate"),patch.object(b,"probe"),patch.object(b,"media"),patch.object(b,"inspect"),patch.object(b,"validate_pi"),patch.object(
                b,"validate",return_value=(dict(allocation=device,part="h10",states={},cells=[{}]),dict(sim_python=sys.executable,models={"pi05":{}}))),patch.object(
                b,"initial_states",return_value={}),patch.object(b,"supervise",side_effect=launch),patch.object(
                b,"restore",return_value={"a":1}),patch("builtins.input",return_value="yes"),patch("signal.signal"),patch("builtins.print"):
                b.run(base,args)
                b.run(base,args)
                self.assertEqual(calls,["h10 Smoke","h10 Study"])
                self.assertEqual(len(list(base.glob("lease-*"))),2)
                self.assertEqual(read(base/"lease-000001.json")["prior"],sha(base/"lease-000000.json"))

    def test_media_missing(self):
        import pi_batch as b
        with tempfile.TemporaryDirectory() as d,patch.object(b,"BASE",Path(d)),patch(
             "shutil.which",return_value=None),patch.dict(sys.modules,{"imageio_ffmpeg":None}):
            with self.assertRaisesRegex(RuntimeError,"ffmpeg unavailable"):b.media(Path(d))

    def test_cross_commit_reject_wrong_tree(self):
        from pi_import_oft import import_sources
        with patch("subprocess.check_output",return_value="different"):
            with self.assertRaisesRegex(ValueError,"unverified"):import_sources(Path("."),None,None)
