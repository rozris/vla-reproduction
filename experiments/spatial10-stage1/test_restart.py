"""Real process teardown/restart with a CPU Cosmos double on the production RPC path."""
import tempfile
import textwrap
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from test_episode import MockWorld
from runtime import server,equivalent
from episode import episode,InterruptedAttempt
from inventory import sha
from batch import output
import paths
import numpy as np


class Restart(unittest.TestCase):
    def test_worker_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            python=root/"fixture-python"
            python.write_text("#!"+sys.executable+"\n"+textwrap.dedent(f"""
                import sys
                from pathlib import Path
                from types import SimpleNamespace
                sys.path.insert(0,{str(paths.HERE)!r})
                import model
                from inventory import read
                import numpy as np
                sys.modules["cosmos_policy.experiments.robot.cosmos_utils"]=SimpleNamespace(__file__={str(root/'lib.py')!r})
                model.create_backend=lambda args:SimpleNamespace(cfg=SimpleNamespace(num_denoising_steps_action=5),
                    model=None,stats=None,utils=SimpleNamespace(get_action=lambda *a,**kw:dict(actions=np.zeros((16,7)))))
                model.run(read(sys.argv[2]),int(sys.argv[3]))
            """))
            python.chmod(0o700)
            pin=root/"contract";pin.write_text("fixture")
            contracts={k:str(pin) for k in ("checkpoint","sampling","environment_lock","normalization")}
            from beyond_eval.serving.registry import MODELS
            c=dict(model="cosmos_policy",python=str(python),checkpoint_dir=str(root),upstream=str(root),
                   upstream_sha=MODELS["cosmos_policy"].revision,contracts=contracts,
                   contract_sha256={k:sha(pin) for k in contracts},timeout_s=20)
            profile=root/"profile.json";output(profile,c)
            suite=SimpleNamespace(get_task=lambda _:None,get_task_init_states=lambda _:[np.ones(3)])
            with (patch("physics.Physics",MockWorld),patch("physics.stabilize",return_value=MockWorld(None).capture()),
                  patch("beyond_eval.environment.create_libero_env",return_value=(SimpleNamespace(close=lambda:None),"task")),
                  patch("libero.libero.benchmark.get_benchmark_dict",return_value={"libero_spatial":lambda:suite})):
                with server(profile,root) as (ch,first):
                    episode(root/"a",ch,first,c,0,0,"fifo-smoke")
                    episode(root/"c",ch,first,c,6,50,"fifo-smoke")
                    with self.assertRaises(InterruptedAttempt):
                        episode(root/"interrupted",ch,first,c,6,50,"fifo-smoke",interrupt=True)
                with server(profile,root) as (ch,second):
                    self.assertNotEqual(first,second)
                    episode(root/"direct",ch,second,c,6,50,"fifo-smoke")
                    episode(root/"other",ch,second,c,0,25,"fifo-smoke")
                    episode(root/"retry",ch,second,c,6,50,"fifo-smoke")
                equivalent(root/"c",root/"direct")
                equivalent(root/"c",root/"retry")
