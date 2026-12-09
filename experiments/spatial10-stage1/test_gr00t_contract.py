import copy
import subprocess
import sys
from pathlib import Path
import unittest
import paths
from gr00t_contract import KEYS,configuration
from evidence import canonical
import numpy as np


class Contract(unittest.TestCase):
    def test_generation_and_decode(self):
        mods={}
        for k,keys in (("video",["image","wrist_image"]),("state",KEYS),("action",KEYS),
                       ("language",["annotation.human.action.task_description"])):
            mods[k]=dict(modality_keys=keys,delta_indices=list(range(16)) if k=="action" else [0])
        cfg=dict(model_type="Gr00tN1d6",action_horizon=50)
        proc=dict(processor_kwargs=dict(modality_configs=dict(libero_panda=mods)))
        configuration(cfg,proc)
        for fault in ("generation","decode","embodiment","camera"):
            c,p=copy.deepcopy(cfg),copy.deepcopy(proc)
            m=p["processor_kwargs"]["modality_configs"]
            if fault=="generation":c["action_horizon"]=16
            if fault=="decode":m["libero_panda"]["action"]["delta_indices"]=list(range(50))
            if fault=="embodiment":m.clear()
            if fault=="camera":m["libero_panda"]["video"]["delta_indices"]=[-1,0]
            with self.subTest(fault=fault),self.assertRaises(ValueError):configuration(c,p)

    def test_official_gripper_boundary(self):
        values={f"action.{k}":np.zeros((1,16,1),np.float32) for k in KEYS}
        values["action.gripper"][0,:3,0]=[0.499,0.5,0.501]
        np.testing.assert_array_equal(canonical("gr00t_n16",values,16)[:3,-1],[1.,0.,-1.])

    def test_offline_worker_rejects_remote(self):
        proc=subprocess.run([sys.executable,"-c","from local_runtime import offline_worker; import socket; offline_worker(); socket.socket().connect(('192.0.2.1',443))"],
                            cwd=Path(__file__).parent,capture_output=True,text=True)
        self.assertNotEqual(proc.returncode,0)
        self.assertIn("worker requires local assets",proc.stderr)

    def test_missing_provenance_and_assets(self):
        from unittest.mock import patch
        from local_runtime import validate
        with self.assertRaises(KeyError):validate(dict(model="gr00t_n16"))
        with patch("gr00t_contract.provenance"),self.assertRaises(ValueError):
            validate(dict(model="gr00t_n16",runtime_assets={}))

    def test_candidate_and_sampling_pins(self):
        from gr00t_contract import HORIZONS,CANDIDATE,candidate,sampling_contract
        from inventory import read
        info=read(Path(__file__).with_name("gr00t-candidates.json"))[CANDIDATE]
        candidate(info)
        for k in ("files","revision","license"):
            with self.subTest(k=k),self.assertRaises(ValueError):candidate(dict(info,**{k:None}))
        sample=dict(HORIZONS,H=16,K=16,steps=4)
        sampling_contract(sample)
        for k in HORIZONS:
            with self.subTest(k=k),self.assertRaises(ValueError):sampling_contract(dict(sample,**{k:8}))

    def test_decode_boundaries_and_faults(self):
        from gr00t_contract import descriptor,audit_boundary
        from types import SimpleNamespace as NS
        from gr00t_contract import instrument
        import importlib.util
        if not importlib.util.find_spec("torch"):self.skipTest("requires CPU torch")
        import torch
        denoiser=torch.nn.Identity()
        inputs=torch.arange(1*50*9).reshape(1,50,9).to(torch.bfloat16)
        tag=NS(value="libero_panda")
        def infer(inputs):
            action=inputs
            for _ in range(4):action=denoiser(action)
            return {"action_pred":action}
        net=NS(config=NS(model_type="Gr00tN1d6",action_horizon=50),
               parameters=lambda:[inputs],action_head=NS(num_inference_timesteps=4,model=denoiser),get_action=infer)
        def unapply(groups,embodiment,state):
            return {k:group*0.25+3 for k,group in groups.items()}
        processor=NS(state_action_processor=NS(unapply_action=unapply))
        def decode(action,tag,state):
            groups={k:action[:,:16,i:i+1] for i,k in enumerate(KEYS)}
            return processor.state_action_processor.unapply_action(groups,tag.value,state=state)
        processor.decode_action=decode
        record,arrays=instrument(NS(policy=NS(policy=NS(processor=processor,model=net,embodiment_tag=tag))))
        action=net.get_action(inputs=inputs)["action_pred"]
        states={k:np.zeros((1,1,2 if k=="gripper" else 1),np.float32) for k in KEYS}
        outputs=processor.decode_action(action.float().numpy(),tag,states)
        native={"action."+k:v for k,v in outputs.items()}
        trace={"native/"+k:v for k,v in native.items()}
        trace.update({"input/state."+k:v for k,v in states.items()})
        trace["canonical"]=canonical("gr00t_n16",native,16)
        record.update(sequence=1,arrays={k:descriptor(v) for k,v in arrays.items()})
        audit_boundary(record,arrays,trace,1)
        for key,value in (("processor_input",arrays["processor_input"][:,:16]),
                          ("normalized/x",arrays["processor_input"][:,1:17,:1]),
                          ("decoded/x",arrays["normalized/x"])):
            changed=dict(arrays,**{key:value})
            meta=dict(record,arrays={k:descriptor(v) for k,v in changed.items()})
            with self.subTest(key=key),self.assertRaises(ValueError):audit_boundary(meta,changed,trace,1)
        for meta in (dict(record,steps=3),dict(record,sequence=2)):
            with self.assertRaises(ValueError):audit_boundary(meta,arrays,trace,1)
