import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import importlib.util
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plan_policy_env as planner


class ReadinessTests(unittest.TestCase):
    def test_all_models_plan_without_creating_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plans = [planner.plan_model(m, root / 'sources', '560.35.03') for m in planner.MODELS]
            self.assertEqual(list(root.iterdir()), [])
            self.assertTrue(all(not p['automatic_execution'] and not p['weights_downloaded'] for p in plans))

    def test_cuda128_driver560_is_not_reported_as_verified(self):
        for model in ('gr00t_n16', 'cosmos_policy'):
            self.assertIn('review_required', planner.driver_review(model, '560.35.03'))
        self.assertIn('require_runtime_validation', planner.driver_review('pi05', '560.35.03'))

    def test_existing_venv_is_preserved_without_install_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'gr00t_n16'; source.mkdir()
            (source / 'uv.lock').write_text('fixture')
            (source / '.venv').mkdir()
            rev = planner.MODELS['gr00t_n16'].revision
            with patch.object(planner, 'command_output', side_effect=[{'returncode': 0, 'stdout': rev}, {'returncode': 0, 'stdout': ''}]):
                plan = planner.plan_model('gr00t_n16', root, '560.35.03')
            self.assertIn('existing_venv_preserved', plan['source_status'])
            self.assertNotIn('review_only_install_command', plan)

    def test_remote_probe_plan_never_connects_or_creates_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'out.json'
            result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'probe_remote.py'),
                '--model', 'pi05', '--policy-url', 'ws://127.0.0.1:1', '--output', str(output)], capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(output.exists())

    @unittest.skipUnless(importlib.util.find_spec('numpy') and importlib.util.find_spec('websockets'), 'CPU WS dependencies required')
    def test_remote_probe_uses_production_protocol_for_handshake_and_one_prediction(self):
        import threading
        import numpy as np
        from types import SimpleNamespace
        from websockets.sync.server import serve
        from beyond_eval.serving.server import make_handler
        from beyond_eval.serving.protocol import ACTION_SPACE, VERSION
        from probe_remote import probe
        obs = dict(agentview_image=np.zeros((4, 4, 3), dtype=np.uint8),
            robot0_eye_in_hand_image=np.zeros((4, 4, 3), dtype=np.uint8), robot0_eef_pos=np.zeros(3),
            robot0_eef_quat=np.array([0., 0., 0., 1.]), robot0_gripper_qpos=np.zeros(2))
        metadata = dict(protocol_version=VERSION, action_space=ACTION_SPACE, model='pi05',
            suite='libero_spatial', checkpoint='CPU scripted fixture, no VLA', chunk_size=10)
        backend = SimpleNamespace(predict=lambda obs, task: np.tile([0., 0., 0., 0., 0., 0., -1.], (10, 1)))
        with serve(make_handler(backend, metadata), '127.0.0.1', 0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            try:
                url = f'ws://127.0.0.1:{server.socket.getsockname()[1]}'
                handshake = probe(url, 'pi05', 'libero_spatial')
                self.assertIsNone(handshake['prediction'])
                result = probe(url, 'pi05', 'libero_spatial', obs, 'fixture task')
                self.assertEqual(result['prediction']['shape'], [10, 7])
                self.assertGreaterEqual(result['prediction']['client_pipeline_ms'], 0)
            finally: server.shutdown(); thread.join(5)

if __name__ == '__main__': unittest.main()
