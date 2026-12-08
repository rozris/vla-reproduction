import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from batch import *
from design import coordinates,sampling
from evidence import wire,ninth,canonical,identical,compare_trials
from fifo import evaluate
from sampling import validate_trace


class World:
    def __init__(self,success=None):
        self.n=0;self.success=success;self.last_ticks=25
    def capture(self):return np.array([self.n])
    def elapsed(self):return self.n*.05
    def telemetry(self):return {"n":self.n}
    def step(self,action):
        self.n+=1
        return self.n==self.success


class Tests(unittest.TestCase):
    def test_design(self):
        for tail,counts in [(False,(3400,520,2880)),(True,(3500,540,2960))]:
            d=design(tail)
            self.assertEqual((d["total"],d["expected_reuse"],d["expected_new"]),counts)
            seen=set()
            for r in d["cells"]:
                self.assertNotIn(r["provisional_id"],seen)
                self.assertTrue(set(r["requires"])<=seen)
                seen.add(r["provisional_id"])
            self.assertEqual(smoke(tail)["counts"]["fifo-smoke"],24)

    def test_fifo(self):
        for k in (8,10,16):
            for p in PS:
                lead=(k*p+99)//100
                for end in (1,k-lead or 1,k,k+1,2*k+1,220):
                    events=[]
                    pred=lambda obs,r:np.tile(np.arange(k)[:,None]+r,(1,7)).astype(float)
                    r=evaluate(World(end),pred,lambda kind,x:events.append((kind,x)),k=k,p=p)
                    self.assertEqual(r["n"],end)
                    expected=[0]+list(range(k-lead,end,k))
                    self.assertEqual([x["n"] for e,x in events if e=="request"],expected)
                    for x in (x for e,x in events if e=="action_begin"):
                        self.assertEqual((x["rid"],x["index"]),(x["n"]//k+1,x["n"]%k))
                        self.assertEqual(x["error_ms"],0 if x["rid"]==1 else lead*50)
                        np.testing.assert_array_equal(x["action"],np.full(7,x["rid"]+x["index"]))
        with self.assertRaises(ValueError):evaluate(World(),lambda *_:np.zeros((8,7)),lambda *_:None,k=10,p=50)

    def test_ninth(self):
        chunk=np.zeros((12,7));end={"reason":"success","applied":9}
        a=[dict(success=False) for _ in range(8)]
        a.append(dict(start_n=8,end_n=9,index=4,rid=2,action=chunk[4].copy()))
        self.assertEqual(ninth(a,chunk,"align12",end),"PASS")
        with self.assertRaises(ValueError):ninth(a,chunk,"fifo",end)
        a[-1]["action"][0]=1
        with self.assertRaises(ValueError):ninth(a,chunk,"align12",end)
        end["applied"]=8
        with self.assertRaises(ValueError):ninth(a[:8],chunk,"align12",end)
        a[7]["success"]=True
        self.assertEqual(ninth(a[:8],chunk,"align12",end),"N/A")

    def test_wire(self):
        data={k:np.ones((1,2),dtype=np.int64) for k in ("input_ids","attention_mask","proprio")}
        data["pixel_values"]=np.ones((1,3),np.uint16)
        sig={k:dict(shape=list(v.shape),dtype="torch.bfloat16" if k=="pixel_values" else v.dtype.name) for k,v in data.items()}
        sig.update(unnorm_key="libero_spatial",do_sample=False,use_film=False,action_head="L1",
                   proprio_projector="projector",noisy_action_projector=None)
        data.update(raw=np.zeros((8,7)),canonical=np.zeros((8,7)))
        def compare(right,schema="oft-h8-normalized"):
            wire(data,right,schema_a="oft-h8",schema_b=schema,signature_a=sig,signature_b=sig)
        right=dict(data,normalized=data["raw"].astype(np.float32));compare(right)
        for fault in ("missing","shape","dtype","bit","schema"):
            d=copy.deepcopy(right)
            if fault=="missing":del d["attention_mask"]
            if fault=="shape":d["input_ids"]=d["input_ids"].T
            if fault=="dtype":d["canonical"]=d["canonical"].astype(np.float32)
            if fault=="bit":d["pixel_values"][0,0]^=1
            with self.assertRaises(ValueError):compare(d,"other" if fault=="schema" else "oft-h8-normalized")

    def test_native(self):
        native={"action."+s:np.full((1,16,1),i/8) for i,s in enumerate(("x","y","z","roll","pitch","yaw","gripper"))}
        a=canonical("gr00t_n16",native,16)
        self.assertTrue(np.all(a[:,-1]==-1))
        for bad in (a[:,[1,0,2,3,4,5,6]],a*np.array([1,1,1,1,1,1,-1])):
            with self.assertRaises(ValueError): identical(a,bad,"native conversion")

    def test_resume_rng(self):
        c=next(coordinates());args=("a"*64,"b"*64,"c"*64)
        def episode(condition):
            contract=sampling(condition,*args);gen=np.random.default_rng(contract["seed"])
            records=[];trajectory=[]
            for i in range(6):
                before=digest(gen.bit_generator.state);val=gen.random();after=digest(gen.bit_generator.state)
                records.append(dict(before=before,after=after,group=contract["group_sha256"],
                                    role="warmup" if i<2 else "policy",ordinal=i+1 if i<2 else i-1))
                trajectory.append(val)
            return contract,records,trajectory
        base,log,trajectory=episode(c)
        for p in PS:
            episode(dict(c,task=9))
            self.assertEqual((base,log,trajectory),episode(dict(c,p=p,L=(p*10+99)//100)))
        validate_trace(log,base,log[0]["before"])
        for corrupt in (log[1:],log[:1]+log,log[:2]+log[3:],list(reversed(log))):
            with self.assertRaises(ValueError):validate_trace(corrupt,base,log[0]["before"])

    def test_pins_approval_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);artifact=root/"evidence";artifact.write_text("fixture")
            pin={str(artifact):sha(artifact)}
            review=dict(schema="technical-review-v3",code=code(),models={m:{k:pin for k in
                        ("immutable_checkpoint","sampling","normalization","environment_lock")} for m in MODELS},
                        initial_states={f"{t}/{i}":"a"*64 for t in range(10) for i in range(10)},
                        adopted={},estimates=dict(required_bytes=10,available_personal_bytes=20,estimated_seconds=30),gates={k:dict(status="PASS",artifacts=pin) for k in gates(False)})
            tech=root/"review";output(tech,review)
            plan=dict(finalized(design(),review),review_sha256=sha(tech))
            path=root/"plan";output(path,plan);approval=root/"approval"
            with self.assertRaises(FileNotFoundError):preflight(path,tech,approval)
            a=dict(subject="fixture",utc="2026-12-08T00:00:00+00:00",schema="spatial10-user-approval-v3",scope=3400,plan_sha256=sha(path),review_sha256=sha(tech))
            output(approval,a)
            preflight(path,tech,approval)
            cid=plan["cells"][0]["cell_id"]
            entry=dict(cell_id=cid,valid=True,artifacts=pin,dependencies={})
            self.assertEqual(len(resume_rows(plan,[entry])),3399)
            with self.assertRaises(ValueError):resume_rows(plan,[entry,entry])
            dependent=next(c for c in plan["cells"] if c["requires"])
            with self.assertRaisesRegex(ValueError,"missing prerequisite"):
                resume_rows(plan,[dict(entry,cell_id=dependent["cell_id"])])
            with path.open("ab") as f:f.write(b" ")
            with self.assertRaises(ValueError):preflight(path,tech,approval)
            artifact.unlink()
            with self.assertRaises((ValueError,OSError)):resume_rows(plan,[entry])

if __name__=="__main__":unittest.main()
