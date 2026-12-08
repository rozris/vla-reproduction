import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from evidence import compare_trials,OBS
from native_trace import Recorder,audit
from policy_boundary import boundaries
from inventory import read
from sampling import validate_trace


class BoundaryTests(unittest.TestCase):
    def test_replay_required_fields(self):
        sig=dict(unnorm_key="spatial",do_sample=False,use_film=False,action_head="L1",proprio_projector="P",noisy_action_projector=None)
        payload={}
        for k in ("input_ids","attention_mask","pixel_values","proprio"):
            payload[k]=np.ones(2,dtype=np.int64)
            sig[k]=dict(shape=[2],dtype="torch.int64")
        payload.update(raw=np.zeros((8,7)),canonical=np.zeros((8,7)))
        r=dict(rid=1,target=0,obs={k:np.ones(1) for k in OBS},payload=payload,signature=sig)
        action=dict(start_n=0,rid=1,index=0,canonical=np.zeros(7),before={"x":0},after={"x":1},ticks=25,success=True)
        base=dict(task=1,trial=0,language="fixture",initial="i",start="s",model_contract={},clock={},outcome=["success",1],
                  wire_schema="oft-h8",requests=[r],actions=[action])
        for fault in ("none","extra","missing","order","task","trial","command","signature","state"):
            other=copy.deepcopy(base)
            other["wire_schema"]="oft-h8-normalized"
            other["requests"][0]["payload"]["normalized"]=np.zeros((8,7),np.float32)
            if fault=="extra":other["requests"].append(r)
            if fault=="missing":other["requests"].clear()
            if fault=="order":other["requests"][0]["rid"]=2
            if fault in ("task","trial"):other[fault]+=1
            if fault=="command":other["actions"][0]["canonical"][0]=1
            if fault=="signature":other["requests"][0]["signature"]["do_sample"]=True
            if fault=="state":other["actions"][0]["after"]["x"]=2
            if fault=="none":compare_trials(base,other)
            else:
                with self.subTest(fault=fault),self.assertRaises(ValueError):compare_trials(base,other)

    def test_native_recording(self):
        image=np.arange(48,dtype=np.uint8).reshape(4,4,3)
        obs=dict(agentview_image=image,robot0_eye_in_hand_image=image.copy(),robot0_eef_pos=np.zeros(3),
                 robot0_eef_quat=np.array([0.,0,0,1]),robot0_gripper_qpos=np.zeros(2))
        native={"action."+k:np.full((1,16,1),i/6) for i,k in enumerate(("x","y","z","roll","pitch","yaw","gripper"))}
        backend=SimpleNamespace(policy=SimpleNamespace(get_action=lambda _: (native,None)))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"trace"
            rec=Recorder(root,"gr00t_n16",16,dict(cell_id="cell",attempt_id="attempt",server_instance="fixture",group="g"),lambda:"mock-state")
            for i in range(3):cmd=rec.call(obs,"task",*boundaries("gr00t_n16",backend))
            logs=[read(p) for p in sorted(root.glob("*.json"))]
            validate_trace(logs,dict(group_sha256="g",group={"model":"gr00t_n16"}),"mock-state")
            path=root/"00003.json"
            audit(path,obs,cmd)
            for wrong in (cmd[:,[0,2,1,3,4,5,6]],cmd*np.array([1,1,1,1,1,1,-1])):
                with self.assertRaises(ValueError):audit(path,obs,wrong)
