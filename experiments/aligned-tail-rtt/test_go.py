"""Offline GO contract tests. No real allocation, model, checkpoint or GPU."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import calibrate
import go_sweep as go
from go_assets import OFT,PI,oft_id,ready_binding,select_stats,validate_binding
from go_report import tables
from tail_audit import audit,done,trial_seed,replay
from tail_spec import (GO,SUITES,CAL,CAL50,FIXED,K,go_condition,go_trials,make_plan,
                       digest,publish,read,sha)
from test_tail import fake_apply,timed,simulate


def profiles(scope):
    result = {}
    for key,(s,m) in go.GROUPS.items():
        ids = go_trials(scope)
        tasks = {i.split("/")[0]:dict(language="move",language_sha=digest("move")) for i in ids}
        asset = dict(model_id=oft_id(s) if m==OFT else "pi05_libero",revision="a"*40,checkpoint="abc",
                     unnorm_key=s,statistics_sha="stats",upstream="215abfb217dbac7d5f1273282331b9b1866c0479",
                     tuning="4dd3416e000c12adbe460e039ade55030d309c19e52c82a83fbe5b95cf713ca1")
        result[key] = dict(experiment=GO,model=m,K=K[m],suite=s,budget=SUITES[s],scope=scope,seed=7,env_seed=0,
                  resolution=256,warmups=2,stabilize=10,reset_after_warmup=True,tick_ns=2000000,
                  precision="bf16",initial={i:digest([s,i]) for i in ids},tasks=tasks,revision="mock",
                  device={"index":0},assets_sha="test",load="idle",server_sha="mock",transport="local",
                  asset=asset,pins=dict(checkpoint="abc",sampling="test",normalization="stats"))
    return result


def proof_for(pr):
    m,s = pr["model"],pr["suite"]
    proof = dict(model=m,suite=s,asset=pr["asset"],profile=digest(pr),
                 cuda=dict(device=pr["device"],logical=0,driver_api=12060,jax_id=0))
    if m==PI:
        proof.update(dtype="bfloat16",steps=10,chunk_size=10,statistics_sha="stats",
                     runtime=dict(jax_enable_compilation_cache=False))
    else:
        proof.update(prompt_ids={digest("move"):[[1]]},metadata=dict(model=OFT,suite=s,precision="bf16",chunk_size=8,
                  unnorm_key=pr["asset"]["unnorm_key"],checkpoint_manifest_sha256="abc",
                  statistics_sha=pr["asset"]["statistics_sha"],model_id=oft_id(s),
                  checkpoint_revision=pr["asset"]["revision"],compilation="disabled",load_in_4bit=False,component_dtypes={"vla":"torch.bfloat16"}))
    return proof


def mock_launch(a):
    import run
    from tail_wire import service
    from websockets.sync.server import serve
    from verify import reference_inputs
    pr,root = a.go_profile,a.out
    plan = make_plan(pr,a.scope,a.mode,a.period_mode,a.overlap_pct,a.calibration)
    if not a.resume:
        root.mkdir(parents=True)
        for name in ("attempts","ledger"):(root/name).mkdir()
        publish(root/"plan.json",plan)
    else:
        assert read(root/"plan.json")==plan
    completed = done(root,plan)
    proof = proof_for(pr)
    if "allocation_sha" in pr and pr["model"]==OFT:
        proof["cuda"].update(torch_id=0,torch_count=1)
    token = digest(proof)
    k,m = pr["K"],pr["model"]
    load = dict(identity=token)
    if "energy" in pr and set(plan["trials"])-completed.keys():
        import time
        from board_energy import record,save_load
        session = root/"sessions"/"mock"
        session.mkdir(parents=True)
        with record(pr) as trace:
            begin = time.perf_counter_ns()
            time.sleep(.001)
            end = time.perf_counter_ns()
        save_load(session,pr,trace,begin,end,load)

    def predict(obs,task):
        # Give all Step 2 mock requests the same compute cost. Otherwise loopback
        # jitter alone can exceed the calibrated virtual budget on shared CI hosts.
        if pr.get("experiment","").startswith("libero4_step2_queue_"):
            from time import sleep
            sleep(0.10)
        raw = np.full((k,7),-1.00805)
        if m==PI:return reference_inputs(m,obs,task),{},raw,raw
        canonical = raw.copy()
        canonical[:,-1] = 1
        return (dict(input_ids=[[1]],pixel_values=[1],proprio=[0]),
                dict(unnorm_key=pr["asset"]["unnorm_key"],do_sample=False),raw,canonical)

    class World:
        n = 0
        def capture(self):
            im = np.full((4,4,3),self.n,np.uint8)
            return dict(agentview_image=im,robot0_eye_in_hand_image=im,robot0_eef_pos=np.zeros(3),
                        robot0_eef_quat=np.array([0.,0.,0.,1.]),robot0_gripper_qpos=np.zeros(2))
        def apply(self,x,q):
            self.n += 1
            success,record=fake_apply(self.n,q,k+1)
            if "allocation_sha" in pr:
                record.update(env_done=success,task_success=success,core_done=False,horizon=1000,
                              timestep=self.n+10,two_pad_contacts=[])
            return success,record

    def handle(ws):
        service(ws,m,token,lambda seed:lambda:"state",predict,pr)

    for uid in plan["trials"]:
        if uid in completed:continue
        folder = root/"attempts"/uid[0]
        if "allocation_sha" in pr:
            import uuid
            folder = root/"attempts"/uuid.uuid4().hex
        folder.mkdir()
        with serve(handle,"127.0.0.1",0,compression=None) as server:
            worker = Thread(target=server.serve_forever,daemon=True)
            worker.start()
            try:
                ready = dict(port=server.socket.getsockname()[1],proof=proof,**load)
                renderer=dict(current=True,cuda=proof["cuda"])
                if "allocation_sha" in pr:
                    renderer.update(egl_index=4,uuid=pr["device"]["uuid"],pci=pr["device"]["pci"])
                run.open_trial(folder,plan,uid,ready,World(),"move",renderer,{})
            finally:
                server.shutdown()
                worker.join(4)
        publish(folder/"end-load.json",{})
        audit(folder,plan,uid,create=True)
        publish(root/"ledger"/(uid.replace("/","-")+".json"),
                dict(id=uid,attempt=folder.name,audit_sha=sha(folder/"audit.json"),
                     **({"seed":pr["trial_seeds"][uid]} if pr.get("seed_rule")=="object-go-legacy-seed-v1" else {})))


def dispatch_mock(path,phase,stop=False):
    out = Path(path)
    pr = go.check_header(out,"smoke")
    def launch(a):
        mock_launch(a)
        if stop:(out/"STOP").touch()
    with patch("run.launch",launch):
        go.dispatch(SimpleNamespace(phase=phase,scope="smoke",resume=True,bytes=10**9),out,pr)


def maxima(pr,scope="pilot"):
    return [dict(id=i,status="PASS",files={"requests.csv":"log"},warmup_ns=10**12,
                 summary=dict(success=n!=0,issued=1,max_rtt_ns=(100 if n else 150)*10**6))
            for n,i in enumerate(go_trials(scope))]


class GOTests(unittest.TestCase):
    def test_schedule(self):
        for scope,n in (("smoke",24),("pilot",600)):
            ids = [(k,p,i) for k,p in go.jobs() for i in go_trials(scope)]
            self.assertEqual(len(ids),n)
            self.assertEqual(len(set(ids)),n)
            self.assertEqual(sum(not p for _,p,_ in ids),n//3)
        for mode,period,p in (("aligned_tail",CAL50,25),("aligned_tail",CAL,10),
                              ("aligned_tail",FIXED,50),("sync",CAL50,0)):
            with self.assertRaises(ValueError):go_condition("libero_goal",OFT,mode,period,p,preview=True)
        with self.assertRaises(ValueError):go_condition("libero_spatial",OFT,"sync",FIXED,0)
        with self.assertRaises(ValueError):go_condition("libero_goal",OFT,"sync",FIXED,0,dict(R_ns=[1,1]))

    def test_calibration(self):
        for key,pr in profiles("pilot").items():
            items = maxima(pr)
            cal = calibrate.calculate(pr,"pilot",items)
            self.assertEqual(cal["R_ns"],[5050000000,50])
            self.assertEqual(go.row(key,10,cal)["control_period_ns"],152000000)
            self.assertEqual(go.row(key,50,cal)["control_period_ns"],38000000 if pr["model"]==OFT else 32000000)
            for wrong in (items[:-1],items+[items[0]],items[1:]+[dict(items[0],summary=dict(issued=0,max_rtt_ns=1))]):
                with self.assertRaises(ValueError):calibrate.calculate(pr,"pilot",wrong)
        for delta,expected in ((0,30),(1,32)):
            c = go.row("libero_goal__pi05",50,dict(R_ns=[100000000+delta,1]))
            self.assertEqual(c["control_period_ns"],expected*1000000)

    def test_endpoints(self):
        for key,p in go.jobs():
            c = go.row(key,p,dict(R_ns=[101000000,1]) if p else None)
            n = c["budget"]
            for stop in (n,n+1):
                s,r,actions = timed(c,stop,120,200)
                self.assertEqual((s["N"],s["success"],s["P_ns"]),(n,stop==n,n*50000000))
                self.assertTrue(s["budget_hit"])
                self.assertEqual(s["issued"],(n+c["D"]-1)//c["D"])
                if p==50:
                    self.assertEqual(s["issued"],{(300,8):75,(300,10):60,(280,8):70,(280,10):56}[n,c["K"]])
                self.assertEqual(s["generated"],n+s["skipped"]+s["unused"])
            if p:
                for delay in (10,999):
                    s,r,a = timed(c,c["K"]+1,120,delay)
                    self.assertEqual((r[1]["capture_n"],a[-1]["index"]),(c["D"],c["L"]))
                s,r,a = timed(c,c["K"],100,500)
                self.assertEqual((s["unused"],s["installed"],s["wait_ns"]),(c["K"],1,100000000))
            with self.assertRaises(ValueError):replay(dict(c,budget=220),simulate(c,2))

    def test_manifest_digest(self):
        from go_assets import inspect_oft
        with TemporaryDirectory() as d:
            suite = "libero_goal"
            root = Path(d)/("a"*40)
            root.mkdir()
            files = []
            for name in ("dataset_statistics.json","config.json","weights.safetensors",
                         "action_head--1_checkpoint.pt","proprio_projector--1_checkpoint.pt"):
                file = root/name
                publish(file,{suite:dict(action={"q01":[1]},proprio={"q01":[1]})})
                size = file.stat().st_size
                item = dict(path=name,size=size)
                if name.endswith(".json"):
                    item["blob_id"] = hashlib.sha1(f"blob {size}\0".encode()+file.read_bytes()).hexdigest()
                else:
                    item["lfs"] = {"sha256":sha(file)}
                files.append(item)
            path = Path(d)/"manifest.json"
            publish(path,dict(model_id=oft_id(suite),resolved_revision=root.name,snapshot=str(root),files=files))
            self.assertEqual(inspect_oft(suite,path)["unnorm_key"],suite)
            with self.assertRaises(ValueError):inspect_oft("libero_object",path)
            file.write_bytes(b"x"*size)
            with self.assertRaisesRegex(ValueError,"LFS digest"):inspect_oft(suite,path)

    def test_binding(self):
        from tail_wire import service
        from unittest.mock import Mock
        from beyond_eval.serving.protocol import encode_request
        stats = dict(action={"q01":[1]},proprio={"q01":[1]})
        for pr in profiles("smoke").values():
            proof = proof_for(pr)
            ready_binding(pr,proof)
            suite = pr["suite"]
            if pr["model"]==OFT:
                self.assertEqual(select_stats(suite,{suite:stats,suite+"_no_noops":stats})[0],suite)
                self.assertEqual(select_stats(suite,{suite+"_no_noops":stats})[0],suite+"_no_noops")
                with self.assertRaises(ValueError):select_stats(suite,{"libero_spatial":stats})
                proof["metadata"]["unnorm_key"]="libero_spatial"
                with self.assertRaises(ValueError):ready_binding(pr,proof)
            with self.assertRaises(ValueError):validate_binding(dict(pr,asset=dict(pr["asset"],model_id="libero_spatial")))
            for wrong_suite,lang in (("libero_spatial","move"),(suite,"other")):
                ws = Mock()
                ws.recv.return_value = json.dumps(dict(identity="t",uid="0/0",language=lang,session="mock",
                                          suite=wrong_suite,seed=trial_seed(pr,"0/0")))
                with self.assertRaises(ValueError):service(ws,pr["model"],"t",None,None,pr)
            im = np.zeros((4,4,3),np.uint8)
            obs = dict(agentview_image=im,robot0_eye_in_hand_image=im,robot0_eef_pos=np.zeros(3),
                       robot0_eef_quat=np.array([0.,0.,0.,1.]),robot0_gripper_qpos=np.zeros(2))
            ws.recv.return_value = json.dumps(dict(identity="t",uid="0/0",language="move",session="mock",
                                                  suite=suite,seed=trial_seed(pr,"0/0")))
            ws.__iter__ = Mock(return_value=iter([encode_request(obs,"move","libero_spatial",-1)]))
            with self.assertRaises(ValueError):service(ws,pr["model"],"t",lambda _:lambda:"rng",None,pr)
            from tail_wire import Client
            from beyond_eval.serving.protocol import pack
            init = json.loads(ws.recv.return_value)
            ws.recv.side_effect = [json.dumps(init),pack(rid=-1,suite="libero_spatial")]
            with TemporaryDirectory() as d:
                client = Client(ws,Path(d),pr["model"],init)
                with self.assertRaisesRegex(ValueError,"response suite"):client(-1,obs)

    def test_pilot_report(self):
        ps = profiles("pilot")
        results,cals = {},{}
        for key,p in go.jobs():
            pr = ps[key]
            cals[key] = (dict(calibrate.calculate(pr,"pilot",maxima(pr)),source="x",source_sha="y"),"pin")
            group = results[key,p] = {}
            for i,uid in enumerate(go_trials("pilot")):
                success = i>=4 or (p==10 and i<3) or (p==50 and i==3)
                summary = dict(success=success,budget_hit=not success,N=5,V_ns=100,P_ns=50,W_ns=20,
                               generated=8,issued=1,mean_age_p_ns=4,mean_age_v_ns=5,max_rtt_ns=1)
                group[uid] = dict(seed=trial_seed(pr,uid),initial=pr["initial"][uid],summary=summary,attempt="a",loads={})
        data,cov = tables("pilot",ps,results,cals,{})
        self.assertTrue(cov["complete"])
        self.assertEqual([len(data[k]) for k in ("summary","tasks","trials","paired","comparisons","calibrations")],
                          [12,120,600,200,4,4])
        self.assertTrue(all(x["drop_pp"]==4 for x in data["comparisons"]))
        results[key,p].pop("0/0")
        data,cov = tables("pilot",ps,results,cals,{})
        self.assertFalse(cov["complete"])
        self.assertEqual((cov["triples"],cov["valid"]),(199,599))
        results[key,p]["0/1"]["seed"] += 1
        with self.assertRaises(ValueError):tables("pilot",ps,results,cals,{})

    def test_restart_and_source_audit(self):
        from go_report import report
        with TemporaryDirectory() as d:
            base = Path(d)
            out = base/"runs"
            out.mkdir()
            ps = profiles("smoke")
            publish(out/"sweep.json",go.header("smoke",ps))
            with self.assertRaises((FileNotFoundError,ValueError)):dispatch_mock(out,"b")
            with self.assertRaisesRegex(ValueError,"STOP"):dispatch_mock(out,"sync",True)
            (out/"STOP").rename(out/"previous-stop")
            dispatch_mock(out,"sync")
            report(out,"smoke",base/"partial")
            coverage = read(base/"partial/coverage.json")
            self.assertTrue(coverage["sync_complete"])
            self.assertFalse(coverage["complete"])
            paths = {k:out/k/"calibration.json" for k in go.GROUPS}
            saved = {k:(sha(f),f.stat().st_mtime_ns) for k,f in paths.items()}
            subprocess.run([sys.executable,"-c","from test_go import dispatch_mock;import sys;dispatch_mock(sys.argv[1],'b')",
                            str(out)],check=True,cwd=Path(__file__).parent)
            dispatch_mock(out,"b")
            report(out,"smoke",base/"complete")
            self.assertTrue(read(base/"complete/coverage.json")["complete"])
            self.assertEqual(saved,{k:(sha(f),f.stat().st_mtime_ns) for k,f in paths.items()})
            key = next(iter(paths))
            path = paths[key]
            for other in ps:
                if other!=key:
                    with self.assertRaises(ValueError):calibrate.verified(path,ps[other],"smoke")
            for k,v in dict(seed=42,initial={},assets_sha="other",device={},load="other").items():
                with self.assertRaises(ValueError):calibrate.verified(path,dict(ps[key],**{k:v}),"smoke")
            with self.assertRaises(ValueError):calibrate.verified(path,ps[key],"pilot")
            old = path.read_bytes()
            path.write_bytes(paths[list(paths)[1]].read_bytes())
            with self.assertRaises(ValueError):dispatch_mock(out,"b")
            path.write_bytes(old)
            (out/key/"sync/attempts/0/requests.csv").write_text("corrupt")
            with self.assertRaises(ValueError):dispatch_mock(out,"b")
