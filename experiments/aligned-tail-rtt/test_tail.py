import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter_ns as now
import unittest
from unittest.mock import patch
import numpy as np
from tail_spec import CAL, CAL50, CALIBRATED, FIXED, K, TICK, matrix, condition, make_plan, publish, sha, digest, read
from timeline import evaluate
from tail_audit import audit, replay, done
import calibrate

OFT = "openvla_oft"
PI = "pi05"
CAL_DATA = {"R_ns":[260_000_000,2]}


def fake_apply(n,q,stop):
    return n==stop,dict(ticks=q,goals=1,commands=1,delta_ns=q*TICK,elapsed_ns=n*q*TICK,
                     state={"qpos":[float(n)],"qvel":[0.],"gripper":[0.,0.],"eef":[float(n),0.,0.],
                            "eef_rotation":[0.]*9,"object/test/pos":[0.]*3,"object/test/quat":[0.]*4})


def simulate(c,stop,modify=lambda r:r):
    n = 0
    events = []
    buf = np.zeros(1)

    def rpc(rid,obs):
        assert not obs["x"].flags.writeable and obs["x"][0]==(rid-1)*c["D"]
        send = now()
        actions = np.repeat(np.arange(c["K"],dtype=float)[:,None],7,axis=1)+rid*100
        recv = now()
        return modify(dict(send=send,received=recv,rid=rid,actions=actions,
                           evidence=dict(entered=send,server_begin=send,server_end=recv,raw_sha="a",canonical_sha="b",trace_received=recv,saved=recv)))

    def apply(a,q):
        nonlocal n
        origin = n if n<c["K"] else (n-c["K"])%c["D"]+c["L"]
        assert a[0]==100*(1+(n-origin)//c["D"])+origin
        n += 1
        buf[0] = n
        return fake_apply(n,q,stop)

    evaluate(c,lambda:dict(x=buf),rpc,apply,events.append)
    return events


class Queue(unittest.TestCase):
    def test_all_4400_and_budget(self):
        expected = {(OFT,10):(32,32,31,5),(OFT,25):(37,37,72,4),(OFT,50):(55,54,212,8),
                    (PI,10):(25,25,24,6),(PI,25):(32,31,90,10),(PI,50):(44,43,210,10)}
        self.assertEqual(set(matrix()),{(m,"aligned_tail",b,p) for m,p in expected for b in (CAL,CAL50,FIXED)}
                         |{(m,"sync",FIXED,0) for m in K})
        self.assertEqual(len(matrix()),20)
        for m,mode,b,p in matrix():
            c = condition(m,mode,b,p,CAL_DATA if b in CALIBRATED else None)
            for stop in range(1,222):
                s,r,a = replay(c,simulate(c,stop))
                self.assertEqual((s["N"],s["success"]),(min(stop,220),stop<=220))
                if p and stop>=220:
                    self.assertEqual(tuple(s[x] for x in ("issued","installed","skipped","unused")),expected[m,p])

    def test_delays(self):
        c = condition(OFT,"aligned_tail",FIXED,25)
        for ms in (80,100,135):
            clock = iter(range(0,10**12,200_000_000))
            with patch("timeline.now",lambda:next(clock)):
                def adjust(r):
                    r["send"] = next(clock)
                    r["received"] = r["send"]+ms*10**6
                    r["evidence"].update(entered=r["send"],server_begin=r["send"],server_end=r["received"],trace_received=next(clock),saved=next(clock))
                    return r
                s,r,a = replay(c,simulate(c,9,adjust))
                self.assertEqual(r[1]["wait_ns"],max(0,ms-100)*10**6)
                self.assertEqual((a[8]["index"],a[8]["age_v_ns"]),(2,max(ms,100)*10**6))
                self.assertEqual(s["wait_ns"],ms*10**6+r[1]["wait_ns"])

    def test_matrix_and_cli(self):
        import subprocess,sys
        import sweep
        with TemporaryDirectory() as temp:
            folder = Path(temp)/"study"
            for scope,total in (("smoke",40),("study",2000)):
                lines = subprocess.check_output([sys.executable,Path(sweep.__file__),"--out",folder,
                         "--scope",scope,"--dry-run"],text=True).splitlines()
                rows = list(map(json.loads,lines))
                self.assertEqual(sum(r["trials"] for r in rows),total)
                self.assertEqual(len({r["out"] for r in rows}),20)
                self.assertEqual(sum(r["ticks"] is None for r in rows),6)
                self.assertEqual(sum(r["control_period_ns"] is None for r in rows),12)
                for row in rows:
                    if row["period_mode"]==CAL50:
                        self.assertEqual((row["physics_period_ns"],row["physics_ticks"]),(50_000_000,25))
                        self.assertIsNone(row["control_period_ns"])
            with patch("sweep.matrix",return_value=matrix()[:-1]),self.assertRaises(ValueError):
                list(sweep.jobs())
            for extra in ([],["--gpu-authorized"]):
                proc = subprocess.run([sys.executable,Path(sweep.__file__),"--out",folder,*extra],capture_output=True)
                self.assertNotEqual(proc.returncode,0)
                self.assertFalse(folder.exists())

    def test_faults(self):
        c = condition(OFT,"aligned_tail",FIXED,50)
        for change in (dict(rid=4),dict(actions=np.zeros((10,7))),
                       dict(actions=np.full((8,7),np.nan)),dict(actions=np.full((8,7),np.inf))):
            with self.assertRaises(ValueError):simulate(c,9,lambda r:dict(r,**change))
        for kind,key in (("action","ticks"),("install","wait_ns"),("submit","capture_n"),
                         ("action","index"),("terminal","n"),("drain","skip")):
            events = simulate(c,9)
            next(e for e in events if e["event"]==kind)[key] += 1
            with self.assertRaises(ValueError):replay(c,events)
        with self.assertRaises(ValueError):replay(c,simulate(c,8)+[dict(event="submit")])
        with self.assertRaises(TimeoutError):simulate(c,5,lambda r:(_ for _ in ()).throw(TimeoutError()))

    def test_calibration(self):
        for m,qs in [(OFT,[98,49,25]),(PI,[98,33,20])]:
            self.assertEqual([condition(m,"aligned_tail",CAL,p,CAL_DATA)["ticks"] for p in (10,25,50)],qs)
        for p in (0,.1,1,40,100,True):
            with self.assertRaises(ValueError):condition(PI,"aligned_tail",FIXED,p)
        for cal in (None,{"R_ns":[0,2]},{"R_ns":[5,-1]}):
            with self.assertRaises(ValueError):condition(PI,"aligned_tail",CAL,10,cal)
        with self.assertRaises(ValueError):condition(OFT,"sync",CAL,0,CAL_DATA)
        rows = [dict(id=i,status="PASS",files={"requests.csv":"x"},
                     summary=dict(max_rtt_ns=v*10**6,issued=2)) for i,v in (("0/0",120),("6/0",140))]
        self.assertEqual(calibrate.calculate({},"smoke",rows)["R_ns"],CAL_DATA["R_ns"])
        for bad in (rows[:1],rows+rows[:1],[rows[0],dict(rows[1],status="invalid")]):
            with self.assertRaises(ValueError):calibrate.calculate({},"smoke",bad)


def loopback(root,model,p,cal=None,period=None):
    from run import open_trial
    from verify import reference_inputs
    from tail_wire import service
    from websockets.sync.server import serve
    k = K[model]
    profile = dict(model=model,K=k,revision="test",pins=dict(checkpoint="a",sampling="b"),initial={"0/0":"x","6/0":"y"},device={})
    plan = make_plan(profile,"smoke","aligned_tail" if p else "sync",period or (CAL if cal else FIXED),p,cal)
    publish(root/"plan.json",plan)
    (root/"attempts").mkdir()
    (root/"ledger").mkdir()
    proof = dict(profile=digest(profile),cuda=dict(device={},logical=0,driver_api=12060,jax_id=0))
    if model==PI:proof.update(dtype="bfloat16",steps=10,runtime=dict(jax_enable_compilation_cache=False))
    else:proof.update(metadata=dict(model=OFT,precision="bf16",chunk_size=8,load_in_4bit=False,
                                    compilation="disabled",checkpoint_manifest_sha256="a"))
    ready = dict(identity=digest(proof),proof=proof)
    renderer = dict(current=True,cuda=proof["cuda"])
    for uid in plan["trials"]:
        folder = root/"attempts"/uid[0]
        folder.mkdir()
        seen,release = Event(),Event()
        calls = []
        class World:
            n = 0
            def capture(self):
                im = np.full((8,8,3),self.n,np.uint8)
                return dict(agentview_image=im,robot0_eye_in_hand_image=im,robot0_eef_pos=np.zeros(3),
                            robot0_eef_quat=np.array([0.,0.,0.,1.]),robot0_gripper_qpos=np.zeros(2))
            def apply(self,a,q):
                if p and self.n==plan["condition"]["D"]:assert seen.wait(4)
                self.n += 1
                if self.n==k:release.set()
                return fake_apply(self.n,q,k+1)
        def predict(obs,task):
            calls.append(int(obs["agentview_image"][0,0,0]))
            if p and len(calls)==4:
                seen.set()
                assert release.wait(4)
            raw = np.full((k,7),-1.0080502659049033)
            if model==PI:return reference_inputs(model,obs,task),{},raw,raw
            canon = raw.copy()
            canon[:,-1] = 1
            return dict(input_ids=[1],proprio=[0],pixel_values=[0]),{},raw,canon
        def handle(ws):
            service(ws,model,ready["identity"],lambda seed:lambda:"state",predict)
        with serve(handle,"127.0.0.1",0,compression=None) as server:
            ready["port"] = server.socket.getsockname()[1]
            thread = Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:open_trial(folder,plan,uid,ready,World(),"hello",renderer,{})
            finally:
                server.shutdown()
                thread.join(5)
        assert calls==[0,0,0,plan["condition"]["D"]]+([k] if p==50 else [])
        publish(folder/"end-load.json",{})
        result = audit(folder,plan,uid,create=True)
        if p:assert result["summary"]["wall_overlap_ns"]>0
        publish(root/"ledger"/(uid.replace("/","-")+".json"),
                dict(id=uid,attempt=folder.name,audit_sha=sha(folder/"audit.json")))
    assert len(done(root,plan))==2
    return plan


class Transport(unittest.TestCase):
    def test_hold_until_old_chunk_end(self):
        for model in K:
            with TemporaryDirectory() as d:
                root = Path(d)
                plan = loopback(root,model,50)
                (root/"attempts/0/wire-2.npz").write_bytes(b"bad")
                with self.assertRaises(ValueError):done(root,plan)

    def test_full_mock_sweep(self):
        import csv,io,sweep
        from contextlib import redirect_stdout
        with TemporaryDirectory() as d:
            root = Path(d)
            for (model,mode,b,p),rel in sweep.jobs():
                out = root/rel
                out.mkdir(parents=True)
                cal = out.parent/"calibration.json"
                loopback(out,model,p,cal if b in CALIBRATED else None,b)
                if mode=="sync":publish(cal,calibrate.build(out))
            with redirect_stdout(io.StringIO()) as buf:
                sweep.collect(root,"smoke",root/"report")
            paired = read(root/"report/fixed_vs_b.json")
            self.assertTrue(paired["complete"])
            self.assertEqual(len(paired["pairs"]),12)
            self.assertTrue(all(pair["equal"] for pair in paired["pairs"]))
            self.assertEqual(paired["mismatches"],0)
            with (root/"report/comparisons.csv").open() as file:
                comparisons = list(csv.DictReader(file))
            self.assertEqual(len(comparisons),12)
            import subprocess,sys
            lines = subprocess.check_output([sys.executable,Path(sweep.__file__),"--out",root,
                                             "--scope","smoke","--dry-run"],text=True)
            resolved = list(map(json.loads,lines.splitlines()))
            self.assertTrue(all(c["period_status"]=="known" for c in resolved))
            for model in K:
                calibrated = [c for c in resolved if c["model"]==model and c["calibration_sha"]]
                self.assertEqual(len(calibrated),6)
                self.assertEqual({c["calibration_sha"] for c in calibrated},{sha(root/model/"calibration.json")})
                for p in (10,25,50):
                    self.assertEqual(len({c["control_period_ns"] for c in calibrated if c["p"]==p}),1)
            self.assertTrue(all(float(item["delta_success_pp"])==0 for item in comparisons))
            rows = list(csv.DictReader(io.StringIO(buf.getvalue())))
            self.assertEqual(len(rows),20)
            self.assertTrue(all(x["valid"]=="2" and x["provisional"]=="False" for x in rows))

    def test_sync_to_calibrated(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            plan = loopback(root,PI,0)
            f = root/"cal.json"
            publish(f,calibrate.build(root))
            for profile,scope in ((dict(plan["profile"],load="other"),"smoke"),(plan["profile"],"study")):
                with self.assertRaises(ValueError):calibrate.verified(f,profile,scope)
            c = make_plan(plan["profile"],"smoke","aligned_tail",CAL,50,f)
            self.assertEqual(c["calibration_sha"],sha(f))
            with self.assertRaises(FileExistsError):publish(f,{})
            from tail_spec import load_plan
            from tail_audit import calibration_binding
            calibration_binding(c)
            with self.assertRaises(ValueError):calibration_binding(dict(c,calibration_sha="0"*64))
            changed = dict(c,condition=dict(c["condition"],target_ns=[999,1]))
            with self.assertRaises(ValueError):calibration_binding(changed)
            legacy = root/"old"
            legacy.mkdir()
            publish(legacy/"plan.json",dict(plan,schema="aligned-tail-rtt-v2"))
            with self.assertRaises(ValueError):load_plan(legacy)
            (root/"attempts/0/requests.csv").write_text("altered")
            with self.assertRaises(ValueError):calibrate.verified(f,plan["profile"],"smoke")


def timed(c,count,initial,later):
    clock = iter(range(0,10**14,10**9))
    def stamp(r):
        r["send"] = next(clock)
        r["received"] = r["send"]+(initial if r["rid"]==1 else later)*1_000_000
        r["evidence"].update(entered=r["send"],server_begin=r["send"],server_end=r["received"],
                             trace_received=next(clock),saved=next(clock))
        return r
    with patch("timeline.now",lambda:next(clock)):
        return replay(c,simulate(c,count,stamp))


class IndependentClocks(unittest.TestCase):
    def test_kit_reference(self):
        import csv
        with Path(__file__).with_name("expected_smoke_clocks.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),20)
        for row in rows:
            m,mode,b = (row[key] for key in ("model","mode","period_mode"))
            cal = dict(R_ns=[{PI:100187900,OFT:123206500}[m],1]) if b in CALIBRATED else None
            c = condition(m,mode,b,int(row["p"]),cal)
            s,_,_ = timed(c,220,120,100)
            self.assertEqual([int(x) for x in list(row.values())[4:]],
                    [c["K"],c["L"],c["D"],c["control_period_ns"],c["physics_period_ns"],c["physics_ticks"],
                     c["L"]*c["control_period_ns"],c["L"]*c["physics_period_ns"],s["P_ns"],s["V_ns"]-s["wait_ns"],
                     s["issued"],s["installed"],s["skipped"],s["unused"]])

    def test_boundaries(self):
        c = condition(OFT,"aligned_tail",CAL50,25,CAL_DATA)
        self.assertEqual((c["control_period_ns"],c["physics_ticks"]),(98_000_000,25))
        for delay,wait in [(195,0),(196,0),(197,1)]:
            s,r,a = timed(c,9,120,delay)
            self.assertEqual((r[1]["wait_ns"],a[8]["index"]),(wait*10**6,2))
            self.assertEqual((s["P_ns"],s["V_ns"],s["wait_ns"]),
                             (450_000_000,(1002+wait)*10**6,(120+wait)*10**6))
        c = condition(PI,"aligned_tail",CAL50,50,dict(R_ns=[100187900,1]))
        s,r,a = timed(c,11,100,100)
        self.assertEqual((s["P_ns"],s["V_ns"],s["wait_ns"]),(550000000,452000000,100000000))
        self.assertEqual((a[10]["age_p_ns"],a[10]["age_v_ns"]),(250000000,160000000))
        for n,expected in [(8,(2,1,0,8)),(9,(3,2,4,11))]:
            s,_,_ = timed(condition(OFT,"aligned_tail",CAL50,50,CAL_DATA),n,120,197)
            self.assertEqual(tuple(s[k] for k in ("issued","installed","skipped","unused")),expected)

    def test_clock_separation(self):
        for model in (PI,OFT):
            for p in (10,25,50):
                fixed = condition(model,"aligned_tail",FIXED,p)
                for data in (CAL_DATA,dict(R_ns=[100000000*fixed["L"],3])):
                    cases = [fixed]+[condition(model,"aligned_tail",b,p,data) for b in CALIBRATED]
                    records = [timed(c,220,120,197) for c in cases]
                    for field in ("wait_ns","V_ns","later_wait_ns"):
                        self.assertEqual(records[1][0][field],records[2][0][field])
                        if cases[1]["control_period_ns"]==50_000_000:
                            self.assertEqual(records[0][0][field],records[1][0][field])
                    for x,y,z in zip(*(r[2] for r in records)):
                        self.assertEqual(x["action"],y["action"])
                        self.assertEqual(y["action"],z["action"])
                        self.assertEqual(x["state"],z["state"])
                        self.assertEqual(x["elapsed_ns"],z["elapsed_ns"])
                        self.assertEqual(y["v_ns"],z["v_ns"])

    def test_injected_divergence(self):
        c = condition(OFT,"aligned_tail",CAL50,25,CAL_DATA)
        for field in ("control_period_ns","physics_period_ns","physics_ticks","ticks","period_ns"):
            with self.assertRaises(ValueError):replay(dict(c,**{field:c[field]+1}),simulate(c,9))
        for kind,key in [("submit","capture_p"),("terminal","wait_ns"),("action","elapsed_ns"),
                         ("action","delta_ns"),("action","commands"),("action","age_p_ns"),
                         ("action","error_v_ns"),("action","p_ns"),("action","v_ns")]:
            events = simulate(c,9)
            next(x for x in events if x["event"]==kind)[key] += 201
            with self.assertRaises(ValueError):replay(c,events)
        events = simulate(c,9)
        i = next(i for i,e in enumerate(events) if e["event"]=="action")
        events.insert(i,events[i])
        with self.assertRaises(ValueError):replay(c,events)
        with self.assertRaises(ValueError):condition(PI,"aligned_tail",CAL50,25)

    def test_mismatch_and_paired_analysis(self):
        from comparison import first_difference,paired,arrays_diff
        with TemporaryDirectory() as d:
            paths = [Path(d)/str(i) for i in (1,2)]
            for i,path in enumerate(paths):
                path.mkdir()
                action = dict(event="action",n=0,rid=1,action=[0.]*7,index=0,state={"qpos":[float(i)]},success=True)
                (path/"events.jsonl").write_text(json.dumps(action))
            with patch("comparison.packet",return_value=[]):
                diff = first_difference(*paths)
                self.assertEqual((diff["rid"],diff["n"],diff["array"],diff["max_abs"]),(1,1,"qpos",1))
        self.assertIsNotNone(arrays_diff({"a":np.ones(2,np.float32)},{"a":np.ones(2)}))
        win,loss = dict(success=True),dict(success=False)
        row = paired({"a":win,"b":loss,"c":loss},{"a":loss,"b":loss})
        self.assertEqual((row["paired"],row["delta_success_pp"],row["both_failed"]),(2,50,1))
        self.assertIsNone(row["both_success_delta_P_ns"])

    def test_missing_calibration_blocks_launch(self):
        import run
        with patch("sys.argv",["run.py","--model",OFT,"--mode","aligned_tail","--period-mode",CAL50,
                              "--overlap-pct","25","--out","ignored"]),patch("run.launch") as launch:
            with self.assertRaisesRegex(ValueError,"missing calibration"):
                run.main()
            launch.assert_not_called()

    def test_rpc_disconnect_and_timeout(self):
        from websockets.sync.server import serve
        from websockets.sync.client import connect
        from websockets.exceptions import ConnectionClosed
        from tail_wire import Client
        for timeout in (True,False):
            finish = Event()
            def handler(ws):
                ws.recv()
                if timeout:finish.wait(3)
            with TemporaryDirectory() as tmp,serve(handler,"127.0.0.1",0) as server:
                thread = Thread(target=server.serve_forever,daemon=True)
                thread.start()
                try:
                    with connect(f"ws://127.0.0.1:{server.socket.getsockname()[1]}") as ws:
                        with patch("tail_wire.TIMEOUT",.1),self.assertRaises(TimeoutError if timeout else ConnectionClosed):
                            Client(ws,Path(tmp),PI,{})
                finally:
                    finish.set()
                    server.shutdown()
                    thread.join(4)
