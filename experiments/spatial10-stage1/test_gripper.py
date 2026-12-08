import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import paths
from episode import episode, received_actions
from test_episode import MockWorld
from evidence import canonical
from policy_boundary import boundaries


VALUE = -1.0080502659049033


class Gripper(unittest.TestCase):
    def test_pi05_receiver_and_fifo(self):
        raw = np.zeros((10, 7), dtype=np.float64)
        raw[:, -1] = VALUE
        raw[-1, -1] = -0.9995735542548895
        backend = SimpleNamespace(policy=SimpleNamespace(infer=lambda inputs: {"actions": raw}))
        # Only the image helper import is stubbed; use the operational output adapter.
        with patch.dict(sys.modules, {"openpi_client": SimpleNamespace(image_tools=None)}):
            _, invoke, convert = boundaries("pi05", backend)
        native = invoke({})
        chunk = convert(native)
        self.assertEqual(chunk.tobytes(), canonical("pi05", native, 10).tobytes())
        applied = []

        class World(MockWorld):
            def step(self, action):
                applied.append(action.copy())
                return super().step(action)

        sequence = 0
        def rpc(ch, command, **kwargs):
            nonlocal sequence
            if command == "predict":
                sequence += 1
                return json.loads(json.dumps(dict(instance="server", sequence=sequence,
                                                  canonical=chunk.tolist())))
            return {}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pin = root / "manifest"
            pin.write_text("fixture")
            cfg = dict(model="pi05", contracts=dict.fromkeys(("sampling","checkpoint","normalization"), str(pin)))
            suite = SimpleNamespace(get_task=lambda _: None, get_task_init_states=lambda _: [np.ones(3)])
            ep = root / "episode"
            with (patch("episode.rpc", rpc), patch("physics.Physics", World),
                  patch("physics.stabilize", return_value=World(None).capture()),
                  patch("libero.libero.benchmark.get_benchmark_dict", return_value={"libero_spatial":lambda:suite}),
                  patch("beyond_eval.environment.create_libero_env", return_value=(SimpleNamespace(close=lambda:None),"test"))):
                episode(ep,None,"server",cfg,0,50,"fifo-smoke")
            for seq in range(1,sequence+1):
                with np.load(ep/f"{seq:05d}.npz") as z:
                    self.assertEqual(z["canonical"].tobytes(),raw.tobytes())
                receipt=json.loads((ep/f"{seq:05d}.json").read_text())
                self.assertEqual(receipt["gripper"],dict(outside_unit_range=9,minimum=VALUE,maximum=raw[-1,-1]))
            self.assertEqual(np.stack(applied).tobytes(),np.tile(raw,(2,1))[:19].tobytes())

    def test_validation_by_model(self):
        for model,h in (("pi05",10),("cosmos_policy",16),("gr00t_n16",16)):
            a=np.zeros((h,7))
            for invalid in (a[:-1], a[:,:6], np.full_like(a,np.nan), np.full_like(a,np.inf)):
                with self.assertRaises(ValueError):
                    received_actions(model,invalid,h)
            a[0,-1]=2.5
            if model=="gr00t_n16":
                with self.assertRaises(ValueError):received_actions(model,a,h)
            else:self.assertEqual(received_actions(model,a,h).tobytes(),a.tobytes())

    def test_actual_panda_format_action(self):
        from robosuite.models.grippers.panda_gripper import PandaGripper
        panda=PandaGripper()
        for start in ([0.,0.],[.995,-.995]):
            def control(value):
                panda.current_action=np.array(start)
                return panda.format_action(np.array([value])).copy()
            np.testing.assert_array_equal(control(VALUE),control(-1.0))
