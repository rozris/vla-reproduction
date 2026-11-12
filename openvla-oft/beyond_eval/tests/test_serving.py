import io
import json
import threading
import time
import unittest
from unittest.mock import patch
import numpy as np
from beyond_eval.serving.protocol import (ACTION_SPACE, VERSION, decode_request, encode_request,
    pack, unpack, validate_actions, validate_observation)
from beyond_eval.serving.registry import MODELS, default_checkpoint
from beyond_eval.serving.transforms import cosmos_observation, groot_observation, rlds_gripper_to_env, state8


def observation():
    image = np.arange(6*8*3, dtype=np.uint8).reshape(6,8,3)
    return dict(agentview_image=image, robot0_eye_in_hand_image=image+1,
        robot0_eef_pos=np.array([1.,2.,3.]), robot0_eef_quat=np.array([0.,0.,0.,1.]),
        robot0_gripper_qpos=np.array([.02,.03]))


def metadata(model='pi05'):
    return dict(protocol_version=VERSION, action_space=ACTION_SPACE, model=model,
        suite='libero_spatial', chunk_size=MODELS[model].chunk_size,
        checkpoint='fixture', contract_sha256='fixture', device='fixture', load_in_4bit=False)


class ProtocolTests(unittest.TestCase):
    def test_lossless_native_observation_and_utf8_round_trip(self):
        obs = observation()
        copy, meta = decode_request(encode_request(obs, 'ボウルを持つ', 'libero_spatial', 7))
        for k in obs: np.testing.assert_array_equal(copy[k], obs[k])
        self.assertEqual(meta['task'], 'ボウルを持つ')
        self.assertEqual(meta['request_id'], 7)

    def test_rejects_bad_images_quaternion_actions_and_pickle(self):
        obs=observation();obs['agentview_image']=obs['agentview_image'].astype(float)
        with self.assertRaises(ValueError): validate_observation(obs)
        obs=observation();obs['robot0_eef_quat']*=2
        with self.assertRaises(ValueError): validate_observation(obs)
        for a in (np.zeros((8,7)), np.full((10,7),np.nan), np.full((10,7),2)):
            with self.assertRaises(ValueError): validate_actions(a,10)
        with self.assertRaises(ValueError): unpack(pack(x=np.array([{}],dtype=object)))

    def test_model_specific_image_and_state_conventions(self):
        obs=observation();groot=groot_observation(obs,'task')
        np.testing.assert_array_equal(groot['video.image'][0,0], obs['agentview_image'][::-1,::-1])
        self.assertEqual(groot['state.gripper'].shape,(1,1,2))
        cosmos=cosmos_observation(obs)
        np.testing.assert_array_equal(cosmos['primary_image'],obs['agentview_image'][::-1])
        np.testing.assert_array_equal(cosmos['proprio'],[.02,.03,1,2,3,0,0,0,1])
        np.testing.assert_array_equal(state8(obs),np.array([1,2,3,0,0,0,.02,.03],dtype=np.float32))
        a=np.zeros((2,7));a[:,-1]=[0,1]
        np.testing.assert_array_equal(rlds_gripper_to_env(a)[:,-1],[1,-1])
        np.testing.assert_array_equal(a[:,-1],[0,1])

    def test_chunk_registry_and_no_groot_base_fallback(self):
        self.assertEqual([v.chunk_size for v in MODELS.values()],[8,16,10,16])
        with self.assertRaisesRegex(ValueError,'LIBERO-finetuned'): default_checkpoint('gr00t_n16','libero_spatial')
        self.assertTrue(default_checkpoint('openvla_oft','libero_goal').endswith('libero-goal'))

    def test_cli_is_model_independent_and_uses_native_chunk_for_eq5(self):
        from beyond_eval.run_benchmark import options
        for model, spec in MODELS.items():
            args=options(['--model',model,'--policy-url','ws://127.0.0.1:8000','--mode','async','--rtt-max-ms','100'])
            self.assertEqual(args.chunk_size,spec.chunk_size)
            self.assertAlmostEqual(args.control_period_ms,150/np.ceil(spec.chunk_size*.1))
        with self.assertRaises(SystemExit), patch('sys.stderr',io.StringIO()): options(['--model','pi05'])


class WebSocketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try: import websockets.sync.server
        except ImportError: raise unittest.SkipTest('Install websockets>=15,<16 for real socket tests')

    def start_server(self, model='pi05', wrong_id=False):
        from websockets.sync.server import serve
        m=metadata(model);seen=[]
        def handle(c):
            c.send(json.dumps(m))
            for packet in c:
                obs, req=decode_request(packet);seen.append(obs)
                actions=np.zeros((m['chunk_size'],7));actions[:,-1]=-1
                c.send(pack(actions=actions, request_id=np.array(req['request_id']+int(wrong_id)),server_inference_ms=np.array(1.25)))
        server=serve(handle,'127.0.0.1',0,compression=None)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(lambda: thread.join(timeout=2));self.addCleanup(server.shutdown)
        return f'ws://127.0.0.1:{server.socket.getsockname()[1]}',seen

    def test_real_socket_all_models_copy_and_latency_boundaries(self):
        from beyond_eval.serving.client import RemoteInferenceWorker
        for model in MODELS:
            with self.subTest(model=model):
                url,seen=self.start_server(model);worker=RemoteInferenceWorker(url,model,'libero_spatial')
                obs=observation();expected=obs['robot0_eef_pos'].copy()
                f=worker.submit(obs,'task',time.perf_counter());obs['robot0_eef_pos'][:]=999
                pred=f.result(timeout=3);worker.close()
                np.testing.assert_array_equal(seen[0]['robot0_eef_pos'],expected)
                self.assertEqual(pred.actions.shape,(MODELS[model].chunk_size,7))
                self.assertEqual(pred.inference_ms,1.25)
                self.assertGreater(pred.finished_at,pred.requested_at)

    def test_reject_model_mismatch_and_wrong_response_id(self):
        from beyond_eval.serving.client import RemoteInferenceWorker
        url,_=self.start_server()
        with self.assertRaisesRegex(ValueError,'handshake'): RemoteInferenceWorker(url,'cosmos_policy','libero_spatial')
        url,_=self.start_server(wrong_id=True);worker=RemoteInferenceWorker(url,'pi05','libero_spatial')
        try:
            with self.assertRaisesRegex(ValueError,'request ID'):
                worker.submit(observation(),'task',time.perf_counter()).result(timeout=3)
        finally: worker.close()

    def test_production_handler_and_remote_controller_all_chunk_lengths(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from websockets.sync.server import serve
        from beyond_eval.serving.server import make_handler
        from beyond_eval.serving.client import RemoteInferenceWorker
        from beyond_eval.virtual_controller import run_episode_virtual
        from beyond_eval.verify_virtual_timing import check
        class Env:
            control_timestep=.05
            model_timestep=.002
            def __init__(self): self.env=self;self.t=0
            def reset(self): self.t=0
            def set_init_state(self, _): return observation()
            def step(self,a): self.t+=1;return observation(),0,False,{}
        for model in MODELS:
            with self.subTest(model=model):
                m=metadata(model);n=m['chunk_size']
                backend=SimpleNamespace(predict=lambda obs,task: np.tile([.1,0,0,0,0,0,-1],(n,1)))
                with serve(make_handler(backend,m),'127.0.0.1',0,compression=None) as server:
                    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
                    worker=RemoteInferenceWorker(f'ws://127.0.0.1:{server.socket.getsockname()[1]}',model,'libero_spatial')
                    settings=SimpleNamespace(observation_mode='all_ticks',save_video=False,
                        step_budget='control',warmup_inferences=0,stabilize_steps=0,max_action_steps=n*3,
                        period_ms=100.,mode='async',overlap=.25,chunk_size=n,hold_between='zero_delta',
                        hold_stall='zero_delta',sensor_latency_ms=2.,extra_transport_ms=0.,
                        env_horizon_policy='extend',prefetch_timing='boundary_before_dispatch')
                    try:
                        result,req,trace=run_episode_virtual(Env(),np.zeros(1),'task',
                            SimpleNamespace(model_family='remote_libero'),worker,256,settings,Path('/unused.mp4'))
                        self.assertGreater(result['policy_actions'],n)
                        self.assertGreaterEqual(len(req),2)
                        for action in trace:
                            if action['source']=='policy': self.assertEqual(action['applied_action'][-1],-1)
                        self.assertTrue(all(r['inference_ms']>=0 for r in req))
                    finally:
                        worker.close();server.shutdown();thread.join(timeout=3)

    def test_production_server_errors_are_not_successful_predictions(self):
        from types import SimpleNamespace
        from websockets.sync.server import serve
        from beyond_eval.serving.server import make_handler
        from beyond_eval.serving.client import RemoteInferenceWorker
        m=metadata()
        backend=SimpleNamespace(predict=lambda obs,task: np.zeros((3,7)))
        with serve(make_handler(backend,m),'127.0.0.1',0) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            worker=RemoteInferenceWorker(f'ws://127.0.0.1:{server.socket.getsockname()[1]}','pi05','libero_spatial')
            try:
                with self.assertRaisesRegex(RuntimeError,'server error'):
                    worker.submit(observation(),'task',time.perf_counter()).result(timeout=3)
            finally:
                worker.close();server.shutdown();thread.join(timeout=3)

class SweepModelTests(unittest.TestCase):
    def test_pi05_calibration_uses_ten_not_eight_actions(self):
        import contextlib
        import tempfile
        import sys
        from pathlib import Path
        from beyond_eval.tests.test_virtual_sweep import SweepVirtualTests
        import overlap_sweep
        helper=SweepVirtualTests()
        with tempfile.TemporaryDirectory() as tmp:
            root=helper._calibration_dir(Path(tmp))
            cfg=json.loads((root/'configuration.json').read_text())
            cfg.update(model='pi05',chunk_size=10,checkpoint='fixture',policy_url='ws://localhost:1',
                       policy_metadata=dict(checkpoint='fixture',contract_sha256='fixture'))
            (root/'configuration.json').write_text(json.dumps(cfg))
            argv=helper._argv(root,'--model','pi05','--policy-url','ws://localhost:1')
            output=io.StringIO()
            with patch.object(sys,'argv',argv),contextlib.redirect_stdout(output): overlap_sweep.main()
            text=output.getvalue()
            self.assertIn('300.0',text)
            self.assertIn('100.0',text)
            self.assertIn('60.0',text)
            self.assertNotIn('75.0',text)
