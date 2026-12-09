import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import paths
from inventory import sha,read
from batch import output,resume_rows,check_adopted_controls
from native_trace import Recorder,save
from policy_boundary import boundaries
from types import SimpleNamespace
from verify import request
from runtime import schedule
from smoke import gpu


class Smoke(unittest.TestCase):
    def test_input_boundary_and_receiver_faults(self):
        obs=dict(agentview_image=np.arange(48,dtype=np.uint8).reshape(4,4,3),
                 robot0_eye_in_hand_image=np.zeros((4,4,3),np.uint8),
                 robot0_eef_pos=np.arange(3.),robot0_eef_quat=np.array([0.,0,0,1.]),robot0_gripper_qpos=np.zeros(2))
        native={"action."+k:np.zeros((1,16,1)) for k in ("x","y","z","roll","pitch","yaw","gripper")}
        backend=SimpleNamespace(policy=SimpleNamespace(get_action=lambda data:(native,None)))
        with tempfile.TemporaryDirectory() as directory:
            ep=Path(directory)
            ctx=dict(cell_id="cell",attempt_id="attempt",server_instance="server")
            model="gr00t_n16"
            rec=Recorder(ep/"model",model,16,ctx,lambda:"state")
            cmd=rec.call(obs,"test",*boundaries(model,backend))
            cfg=dict(**ctx,model=model,language="test",H=16)
            meta=dict(**ctx,model=model,language="test",role="warmup",ordinal=1,sequence=1,
                      gripper=dict(minimum=1.,maximum=1.,outside_unit_range=0),receiver_sha256=save(ep/"00001.npz",dict(**obs,canonical=cmd)))
            save(ep/"sent-00001.npz",obs)
            receiver=ep/"00001.json"
            output(receiver,meta)
            request(ep,1,cfg)
            for key in ("cell_id","attempt_id","server_instance","ordinal"):
                receiver.write_text(json.dumps(dict(meta,**{key:"wrong"})))
                with self.assertRaises(ValueError):request(ep,1,cfg)
            receiver.write_text(json.dumps(dict(meta,gripper=dict(meta["gripper"],minimum=-2.))))
            with self.assertRaisesRegex(ValueError,"gripper diagnostics"):request(ep,1,cfg)
            receiver.write_text(json.dumps(meta))
            path=ep/"model/00001.npz"
            with np.load(path) as f: data=dict(f)
            data["input/video.image"]=data["input/video.image"].copy()
            data["input/video.image"].flat[0]^=1
            np.savez(path,**data)
            record=path.with_suffix(".json")
            record.write_text(json.dumps(dict(read(record),payload_sha256=sha(path))))
            with self.assertRaises(ValueError):request(ep,1,cfg)

    def test_ledger_and_gpu(self):
        with self.assertRaisesRegex(ValueError,"missing-sync"):
            check_adopted_controls([dict(cell_id="oracle",adopted={"status":"PASS"},requires=["missing-sync"])],{"oracle"})
        plan=dict(cells=[dict(cell_id="id",adopted=None,requires=[],conditions={})])
        with self.assertRaises((KeyError,ValueError)):
            resume_rows(plan,[dict(cell_id="id",valid=True,dependencies={},artifacts={"arbitrary":"hash"})])
        with patch("smoke.query",side_effect=["uuid","999"]),patch("os.getpgid",return_value=44):
            with self.assertRaises(ValueError):gpu("uuid",100)
        self.assertEqual(sum(phase=="fifo-smoke" for _,_,phase in schedule())*3,24)
