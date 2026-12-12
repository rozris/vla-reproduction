from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from pi_future import rollout
from test_future import World


class PiFuture(unittest.TestCase):
    def test_oracle_and_perturbation(self):
        def sync(a,b):b.x,b.n=a.x,a.n
        for mode,delta in (("oracle",0.),("gain_mismatch",.25)):
            with TemporaryDirectory() as folder:
                main,shadow=World(),World()
                def infer(obs):
                    action=np.ones((10,7))*0.25
                    action[:,6]=-1.008
                    action[8:,:]=20
                    return action,action.copy(),0.,"scripted"
                with patch("engine.synchronize",sync),patch("engine.state",lambda w:w.capture()):
                    result=rollout(main,shadow,infer,Path(folder),predictor=mode,p=50,delta=delta,budget=17)
                self.assertEqual(result["applied"],17)
                self.assertEqual(main.x,17*.25)
                self.assertEqual(len(list((Path(folder)/"generated-h10").glob("*.npy"))),result["issued"])
