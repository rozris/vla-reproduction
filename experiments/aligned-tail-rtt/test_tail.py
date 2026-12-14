import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter_ns as now
import unittest
from unittest.mock import patch
import numpy as np
from tail_spec import CAL, FIXED, K, TICK, matrix, condition, make_plan, publish, sha, digest, read
from timeline import evaluate
from tail_audit import audit, replay, done
import calibrate

OFT = "openvla_oft"
PI = "pi05"
CAL_DATA = {"R_ns":[260_000_000,2]}


def fake_apply(n,q,stop):
    return n==stop,dict(ticks=q,goals=1,commands=1,delta_ns=q*TICK,elapsed_ns=n*q*TICK)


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
    def test_all_3080_and_budget(self):
        expected = {(OFT,10):(32,32,31,5),(OFT,25):(37,37,72,4),(OFT,50):(55,54,212,8),
                    (PI,10):(25,25,24,6),(PI,25):(32,31,90,10),(PI,50):(44,43,210,10)}
        self.assertEqual(set(matrix()),{(m,"aligned_tail",b,p) for m,p in expected for b in (CAL,FIXED)}
                         |{(m,"sync",FIXED,0) for m in K})
        self.assertEqual(len(matrix()),14)
        for m,mode,b,p in matrix():
            c = condition(m,mode,b,p,CAL_DATA if b==CAL else None)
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
            for scope,total in (("smoke",28),("study",1400)):
                lines = subprocess.check_output([sys.executable,Path(sweep.__file__),"--out",folder,
                         "--scope",scope,"--dry-run"],text=True).splitlines()
                rows = list(map(json.loads,lines))
                self.assertEqual(sum(r["trials"] for r in rows),total)
                self.assertEqual(len({r["out"] for r in rows}),14)
                self.assertEqual(sum(r["ticks"] is None for r in rows),6)
                self.assertFalse(folder.exists())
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


def loopback(root,model,p,cal=None):
    from run import open_trial
    from verify import reference_inputs
    from tail_wire import service
    from websockets.sync.server import serve
    k = K[model]
    profile = dict(model=model,K=k,revision="test",pins=dict(checkpoint="a",sampling="b"),initial={"0/0":"x","6/0":"y"},device={})
    plan = make_plan(profile,"smoke","aligned_tail" if p else "sync",CAL if cal else FIXED,p,cal)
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
                loopback(out,model,p,cal if b==CAL else None)
                if mode=="sync":publish(cal,calibrate.build(out))
            with redirect_stdout(io.StringIO()) as buf:
                sweep.collect(root,"smoke")
            rows = list(csv.DictReader(io.StringIO(buf.getvalue())))
            self.assertEqual(len(rows),14)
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
            (root/"attempts/0/requests.csv").write_text("altered")
            with self.assertRaises(ValueError):calibrate.verified(f,plan["profile"],"smoke")
