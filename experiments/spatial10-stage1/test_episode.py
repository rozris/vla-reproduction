"""Exercise the model IPC, simulator FIFO, independent disk audit and terminal failure cases."""
import json
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import paths
import model
from batch import output
from inventory import read,sha
from episode import episode
from verify import verify_episode


class MockWorld:
    def __init__(self,env):
        self.n=0
        self.last_ticks=25

    def telemetry(self):return dict(n=self.n)
    def capture(self):
        return dict(agentview_image=np.full((8,8,3),self.n,np.uint8),
                    robot0_eye_in_hand_image=np.zeros((8,8,3),np.uint8),robot0_eef_pos=np.arange(3.),
                    robot0_eef_quat=np.array([0.,0.,0.,1.]),robot0_gripper_qpos=np.zeros(2))
    def elapsed(self):return self.n*.05
    def step(self,a):
        self.n+=1
        return self.n==19


class Episode(unittest.TestCase):
    def test_real_protocol_and_auditor(self):
        import physics
        from libero.libero import benchmark
        import beyond_eval.environment
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            pin=root/"manifest";pin.write_text("fixture")
            contracts={k:str(pin) for k in ("sampling","checkpoint","environment_lock","normalization")}
            c=dict(model="cosmos_policy",checkpoint_dir=str(root),upstream=str(root),contracts=contracts,
                   contract_sha256={k:sha(pin) for k in contracts},upstream_sha=model.MODELS["cosmos_policy"].revision)
            fake=SimpleNamespace(cfg=SimpleNamespace(num_denoising_steps_action=5),model=None,stats=None,
                                 utils=SimpleNamespace(get_action=lambda *_,**kw:{"actions":np.zeros((16,7))}))
            ep=root/"ep";a,b=socket.socketpair()
            errors=[]
            def worker():
                try:model.run(c,b.detach())
                except BaseException as e:errors.append(e)
            suite=SimpleNamespace(get_task=lambda _:None,get_task_init_states=lambda _:[np.ones(3)])
            with patch.dict(sys.modules,{"cosmos_policy.experiments.robot.cosmos_utils":SimpleNamespace(__file__=str(root/"module.py"))}), patch.object(model,"create_backend",return_value=fake), patch("physics.Physics",MockWorld),                  patch("physics.stabilize",return_value=MockWorld(None).capture()),                  patch("beyond_eval.environment.create_libero_env",return_value=(SimpleNamespace(close=lambda:None),"test")),                  patch("libero.libero.benchmark.get_benchmark_dict",return_value={"libero_spatial":lambda:suite}):
                t=threading.Thread(target=worker)
                t.start()
                try:
                    with a,a.makefile("rwb") as ch:
                        instance=json.loads(ch.readline())["instance"]
                        r=episode(ep,ch,instance,c,6,50,"fifo-smoke")
                finally:
                    t.join(timeout=10)
                self.assertFalse(errors)
            self.assertEqual(r["n"],19)
            cfg=read(ep/"configuration.json")
            verify_episode(ep,cfg["conditions"],"fifo-smoke")
            with self.assertRaises(ValueError):verify_episode(ep,cfg["conditions"],"study")
            end=read(ep/"terminal.json");end["success"]=False
            (ep/"terminal.json").write_text(json.dumps(end))
            with self.assertRaises(ValueError):verify_episode(ep,cfg["conditions"],"fifo-smoke")
