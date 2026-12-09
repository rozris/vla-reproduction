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
        cfg=dict(model_type="Gr00tN1d6",action_horizon=16)
        proc=dict(processor_kwargs=dict(modality_configs=dict(libero_panda=mods)))
        configuration(cfg,proc)
        for fault in ("generation","decode","embodiment","camera"):
            c,p=copy.deepcopy(cfg),copy.deepcopy(proc)
            m=p["processor_kwargs"]["modality_configs"]
            if fault=="generation":c["action_horizon"]=50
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
