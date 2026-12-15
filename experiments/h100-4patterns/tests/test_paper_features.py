"""CPU integration/regression tests; no real model, CUDA context or NVML access."""
from contextlib import contextmanager, redirect_stdout, nullcontext
from dataclasses import asdict
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

FEATURES = Path(__file__).resolve().parents[1]
REPO = FEATURES.parents[1]
sys.path[:0] = [str(FEATURES), str(REPO/'openvla-oft')]
import compile_wrapper as cw
import nvml_energy as ne
import run_paper_features as runner
import numpy as np
from beyond_eval.serving.protocol import ACTION_SPACE, VERSION


def metadata():
    return dict(protocol_version=VERSION, action_space=ACTION_SPACE, model='openvla_oft',
                suite='libero_spatial', chunk_size=8, checkpoint='fixture', load_in_4bit=False,
                contract_sha256='old', seed=7)


class EnergyTests(unittest.TestCase):
    def test_trapezoids_use_wall_seconds(self):
        result = ne.integrate_energy([ne.EnergySample(10, 100), ne.EnergySample(11, 200),
                                      ne.EnergySample(13, 300)])
        self.assertEqual(result, (3, 650, 650/3, 300, 100))

    def test_missing_and_bad_samples_are_not_zero(self):
        for samples in ([], [ne.EnergySample(0, 0)], [ne.EnergySample(0, 1)]*2,
                        [ne.EnergySample(0, 1), ne.EnergySample(1, math.nan)]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                ne.integrate_energy(samples)

    def test_off_never_queries_hardware(self):
        with patch.object(ne, 'gpu_identity', side_effect=AssertionError('GPU query')):
            with ne.GpuEnergyMonitor(enabled=False, reader=Mock(side_effect=AssertionError)) as mon:
                pass
        self.assertFalse(mon.summary.valid)
        self.assertFalse(mon.summary.enabled)
        self.assertIsNone(mon.summary.energy_j)

    def test_constant_reader_records_valid_energy(self):
        with ne.GpuEnergyMonitor(reader=lambda: 100., interval_ms=5) as mon:
            time.sleep(.05)
        self.assertTrue(mon.summary.valid, mon.summary.errors)
        self.assertAlmostEqual(mon.summary.energy_j, 100*mon.summary.duration_s)
        self.assertEqual(mon.summary.mean_power_w, 100.)
        self.assertIs(mon.stop(), mon.summary)

    def test_all_reads_fail_report_null_and_errors(self):
        with ne.GpuEnergyMonitor(reader=Mock(side_effect=RuntimeError('lost sensor')), interval_ms=5) as mon:
            time.sleep(.02)
        self.assertFalse(mon.summary.valid)
        self.assertIsNone(mon.summary.energy_j)
        self.assertIsNone(mon.summary.mean_power_w)
        self.assertGreater(mon.summary.read_errors, 0)
        self.assertIn('lost sensor', str(mon.summary.errors))
        self.assertEqual(mon.summary.samples, 0)

    def test_partial_failure_is_invalid(self):
        read = Mock(side_effect=[100., RuntimeError('missing'), *([100.]*100)])
        with ne.GpuEnergyMonitor(reader=read, interval_ms=5) as mon:
            time.sleep(.03)
        self.assertGreaterEqual(mon.summary.samples, 2)
        self.assertFalse(mon.summary.valid)
        self.assertIsNone(mon.summary.energy_j)

    def test_gap_is_invalid(self):
        mon = ne.GpuEnergyMonitor(reader=lambda: 100., interval_ms=5)
        mon._started, mon._start_time = True, 0.
        mon.samples = [ne.EnergySample(0, 100), ne.EnergySample(1, 100)]
        with patch.object(ne.time, 'perf_counter', return_value=1.):
            summary = mon.stop()
        self.assertFalse(summary.valid)
        self.assertIsNone(summary.energy_j)

    def test_save_off_and_reject_old_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            with ne.GpuEnergyMonitor(enabled=False) as mon:
                pass
            mon.save(tmp)
            old = {p.name: p.read_bytes() for p in Path(tmp).iterdir()}
            self.assertIsNone(json.loads((Path(tmp)/'gpu_energy_summary.json').read_text())['energy_j'])
            with self.assertRaises(FileExistsError):
                mon.save(tmp)
            self.assertEqual(old, {p.name: p.read_bytes() for p in Path(tmp).iterdir()})

    def test_invalid_poll_interval_rejected(self):
        for value in (0., -1., float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ne.GpuEnergyMonitor(interval_ms=value)

    def test_smi_uuid_and_timeout(self):
        identity = dict(gpu_index=1, gpu_uuid='GPU-physical')
        real_import = __import__
        def no_nvml(name, *args, **kw):
            if name == 'pynvml':
                raise ImportError()
            return real_import(name, *args, **kw)
        with patch('builtins.__import__', side_effect=no_nvml), \
             patch.object(ne.subprocess, 'run', return_value=SimpleNamespace(stdout='123.5\n')) as read:
            mon = ne.GpuEnergyMonitor(1, identity=identity)
            mon._resolve_reader()
            self.assertEqual(mon._reader(), 123.5)
        self.assertIn('GPU-physical', read.call_args.args[0])
        self.assertEqual(read.call_args.kwargs['timeout'], 2)

    def test_nvml_uses_uuid_not_logical_index(self):
        fake = SimpleNamespace(nvmlInit=Mock(), nvmlShutdown=Mock(),
            nvmlDeviceGetHandleByUUID=Mock(return_value='handle'),
            nvmlDeviceGetUUID=Mock(return_value='GPU-physical'),
            nvmlDeviceGetPowerUsage=Mock(return_value=150000))
        with patch.dict(sys.modules, pynvml=fake):
            mon = ne.GpuEnergyMonitor(1, identity=dict(gpu_index=1, gpu_uuid='GPU-physical'))
            mon._resolve_reader()
            self.assertEqual(mon._reader(), 150.)
            mon._close()
        fake.nvmlDeviceGetHandleByUUID.assert_called_once_with(b'GPU-physical')
        fake.nvmlShutdown.assert_called_once()


class RoutingTests(unittest.TestCase):
    def config(self, root):
        return dict(repo=str(REPO), base_directory=str(root/'base'), output_dir=str(root), gpu=1,
                    gpu_identity=dict(gpu_index=1, gpu_uuid='GPU-selected'),
                    compile_mode='max-autotune', prewarm_suite='libero_spatial')

    def test_actual_launch_and_restart_routed_off_and_on(self):
        import run_sweep
        import paired_study
        for mode in ('off', 'max-autotune'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config = self.config(root)
                config.update(compile_mode=mode, prewarm_suite='none' if mode == 'off' else 'libero_spatial')
                original = [sys.executable, str(REPO/'tools/h100/serve_oft.py'),
                            '--precision', 'bf16', '--output-dir', str(root/'server')]
                original_env = {'CUDA_VISIBLE_DEVICES': '1', 'KEEP': 'yes'}
                with patch.object(subprocess, 'Popen') as real, patch.object(run_sweep, 'stop_all') as stop:
                    with runner.study_hooks(run_sweep, paired_study, config):
                        # Exercise the same Popen API the unmodified Sweep.start uses,
                        # twice, as happens after a server restart.
                        run_sweep.subprocess.Popen(original, env=original_env)
                        run_sweep.subprocess.Popen(original, env=original_env)
                        run_sweep.subprocess.Popen(['python', '-m', 'beyond_eval.run_benchmark'], env=original_env)
                        run_sweep.subprocess.Popen(['python', str(FEATURES/'verify_controller_contract.py')])
                        self.assertEqual(run_sweep.RUNS, root/'study')
                    stop.assert_called_once()
                first, restart, sim, contract = real.call_args_list
                self.assertEqual(first.args[0], restart.args[0])
                self.assertEqual(first.args[0][1], str(FEATURES/'compile_wrapper.py'))
                self.assertIn(mode, first.args[0])
                self.assertEqual(first.kwargs['env']['CUDA_VISIBLE_DEVICES'], 'GPU-selected')
                self.assertEqual(original_env['CUDA_VISIBLE_DEVICES'], '1')
                self.assertEqual(sim.args[0], ['python', '-m', 'beyond_eval.run_benchmark'])
                self.assertEqual(contract.args[0][1], str(root/'verify_controller_contract.py'))
                self.assertIn(str(REPO), (root/'verify_controller_contract.py').read_text())

    def test_dry_run_reports_real_route_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'never-created'
            args = ['--repo', str(REPO), '--base-directory', tmp, '--output-dir', str(out),
                    '--gpu', '1', '--compile-mode', 'max-autotune', '--dry-run', '--', '--phase', 'eq5']
            with patch.object(runner, 'gpu_identity', side_effect=AssertionError('hardware')), \
                 redirect_stdout(io.StringIO()) as output:
                self.assertEqual(runner.main(args), 0)
            config = json.loads(output.getvalue())
            self.assertIn('max-autotune', config['actual_server_command_template'])
            self.assertIn('eq5', config['paired_args'])
            self.assertFalse(out.exists())

    def test_unmodified_sweep_start_uses_wrapper_on_every_start(self):
        import run_sweep
        import paired_study
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.config(root)
            batch = root/'batch'; batch.mkdir()
            def spawn(command, **kwargs):
                target = Path(command[command.index('--output-dir')+1])
                target.mkdir()
                (target/'policy_metadata.json').write_text(json.dumps(dict(precision='bf16', load_in_4bit=False)))
                return SimpleNamespace(pid=123, poll=lambda:None)
            with patch.object(subprocess, 'Popen', side_effect=spawn) as popen, \
                 patch.object(run_sweep, 'stop_all'), \
                 patch.object(run_sweep, 'port_open', side_effect=[False, True, False, True]), \
                 redirect_stdout(io.StringIO()):
                with runner.study_hooks(run_sweep, paired_study, config):
                    sweep = run_sweep.Sweep(batch, SimpleNamespace(trials=1))
                    sweep.start()
                    sweep.start()
            self.assertEqual(popen.call_count, 2)
            for call in popen.call_args_list:
                self.assertEqual(call.args[0][1], str(FEATURES/'compile_wrapper.py'))
                self.assertEqual(call.kwargs['env']['CUDA_VISIBLE_DEVICES'], 'GPU-selected')

    def test_cancel_worker_allows_cleanup(self):
        child = Mock()
        child.__enter__ = Mock(return_value=child)
        child.__exit__ = Mock(return_value=False)
        child.wait.side_effect = [KeyboardInterrupt(), 0]
        child.poll.return_value = None
        with patch.object(subprocess, 'Popen', return_value=child), self.assertRaises(KeyboardInterrupt):
            runner.run_worker(['fixture'], {})
        child.send_signal.assert_called_once()
        child.kill.assert_not_called()

    def test_child_failure_never_reads_latest_pointer_or_changes_old_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, repo, old, out = root/'base', root/'repo', root/'old', root/'new'
            for p in (base/'.venv-oft-h100/bin/python', base/'.venv-libero-h100/bin/python',
                      base/'h100-state/spatial-checkpoint-01.json', repo/'tools/h100/serve_oft.py'):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
            old.mkdir()
            (old/'batch_gpu_energy_summary.json').write_text('ORIGINAL')
            (root/'latest-h100-paired.txt').write_text(str(old))
            before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
            args = ['--repo', str(repo), '--base-directory', str(base), '--output-dir', str(out),
                    '--gpu', '1', '--gpu-authorized', '--trials', '1']
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='1', RUNS=str(root)), \
                 patch.object(runner, 'gpu_identity', return_value=dict(gpu_index=1, gpu_uuid='GPU-test')), \
                 patch.object(subprocess, 'check_output', side_effect=[runner.PIN+'\n', '']), \
                 patch.object(runner, 'run_worker', return_value=17):
                self.assertEqual(runner.main(args), 17)
            self.assertEqual(before, {p: p.read_bytes() for p in before})
            result = json.loads((out/'result.json').read_text())
            self.assertEqual(result['study_returncode'], 17)
            self.assertFalse(result['completed'])
            energy = json.loads((out/'batch_gpu_energy_summary.json').read_text())
            self.assertIsNone(energy['energy_j'])
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='1'), self.assertRaises(FileExistsError):
                runner.main(args)

    def test_successful_study_with_failed_sensor_returns_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, repo, out = root/'base', root/'repo', root/'out'
            for p in (base/'.venv-oft-h100/bin/python', base/'.venv-libero-h100/bin/python',
                      base/'h100-state/spatial-checkpoint-01.json', repo/'tools/h100/serve_oft.py'):
                p.parent.mkdir(parents=True, exist_ok=True); p.touch()
            real_monitor = ne.GpuEnergyMonitor
            def failed_monitor(gpu, **kw):
                return real_monitor(gpu, **kw, reader=Mock(side_effect=RuntimeError('unavailable')))
            args = ['--repo', str(repo), '--base-directory', str(base), '--output-dir', str(out),
                    '--gpu', '1', '--gpu-authorized', '--nvml-energy', 'on']
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='1'), \
                 patch.object(runner, 'gpu_identity', return_value=dict(gpu_index=1, gpu_uuid='GPU-test')), \
                 patch.object(subprocess, 'check_output', side_effect=[runner.PIN+'\n', '']), \
                 patch.object(runner, 'GpuEnergyMonitor', side_effect=failed_monitor), \
                 patch.object(runner, 'run_worker', return_value=0):
                self.assertEqual(runner.main(args), 2)
            result = json.loads((out/'result.json').read_text())
            self.assertFalse(result['completed'])
            self.assertFalse(result['energy_valid'])
            self.assertIsNone(json.loads((out/'batch_gpu_energy_summary.json').read_text())['energy_j'])


class CompileTests(unittest.TestCase):
    def test_off_does_not_touch_backend_or_import_torch(self):
        self.assertEqual(cw.apply_torch_compile(None, 'off')['compiled_targets'], [])

    def test_missing_prompts_or_sync_rejected(self):
        with self.assertRaises(ValueError):
            cw.apply_torch_compile(None, 'default')
        with self.assertRaises(ValueError):
            cw.apply_torch_compile(None, 'default', prewarm_prompts=['task'])

    def test_on_rejects_4bit_and_no_prewarm_cli(self):
        common = ['--repo', '/unused', '--manifest', '/unused', '--output-dir', '/unused-new',
                  '--compile-mode', 'max-autotune']
        for extra in (['--precision', '4bit'], ['--prewarm-suite', 'none']):
            with redirect_stdout(io.StringIO()), patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit):
                cw.parse_args(common+extra)

    def test_metadata_hash_and_original_contract_fields(self):
        m = metadata()
        cw.augment_metadata(m, dict(compilation='disabled'))
        self.assertEqual(m['protocol_version'], VERSION)
        self.assertEqual(m['action_space'], ACTION_SPACE)
        expected = hashlib.sha256(json.dumps({k:v for k,v in m.items() if k != 'contract_sha256'}, sort_keys=True).encode()).hexdigest()
        self.assertEqual(m['contract_sha256'], expected)

    def test_compiled_paths_reached_by_predict_action_with_real_cpu_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Optional CPU torch needed for real Dynamo dispatch check')
        compiled_graphs = []
        class Backbone(torch.nn.Module):
            def forward(self, x):
                return x+1
        class VLA(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.vision_backbone, self.language_model = Backbone(), Backbone()
            def predict_action(self, size):
                return self.language_model(self.vision_backbone(torch.zeros(size)))
        model = VLA()
        def predict(obs, task):
            model.predict_action(len(task))
            return np.zeros((8, 7))
        backend = SimpleNamespace(parts=(model, object()), predict=predict, synchronize=Mock())
        real_compile = torch.compile
        def graph(gm, example):
            compiled_graphs.append(gm)
            return gm.forward
        compiler = SimpleNamespace(compile=lambda fn, **kw: real_compile(fn, backend=graph, fullgraph=False))
        info = cw.apply_torch_compile(backend, 'max-autotune', prewarm_prompts=['short', 'a longer prompt'],
                                     dummy_obs={}, torch_module=compiler)
        self.assertGreaterEqual(len(compiled_graphs), 2)
        self.assertEqual(info['prewarm_prompt_count'], 2)
        self.assertEqual(backend.synchronize.call_count, 2)
        self.assertEqual(info['action_head_compilation'], 'eager')
        self.assertEqual(len(info['compiled_targets']), 2)

    def test_prewarm_failure_propagates(self):
        module = Mock()
        module.forward = lambda x:x
        backend = SimpleNamespace(parts=[SimpleNamespace(vision_backbone=module, language_model=module)],
                                  synchronize=Mock(), predict=Mock(side_effect=RuntimeError('prewarm failed')))
        with self.assertRaisesRegex(RuntimeError, 'prewarm failed'):
            cw.apply_torch_compile(backend, 'default', prewarm_prompts=['task'], dummy_obs={},
                                   torch_module=SimpleNamespace(compile=lambda f, **kw:f))

    def test_rng_restore_including_cpu_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Optional CPU torch')
        random.seed(7); np.random.seed(7); torch.manual_seed(7)
        expected = (random.random(), np.random.random(), torch.rand(1))
        random.seed(7); np.random.seed(7); torch.manual_seed(7)
        real_fork = torch.random.fork_rng
        with patch.object(torch.random, 'fork_rng', side_effect=lambda devices: real_fork(devices=[])):
            with cw.preserved_rng(torch):
                random.random(); np.random.random(); torch.rand(8)
        self.assertEqual(random.random(), expected[0])
        self.assertEqual(np.random.random(), expected[1])
        self.assertTrue(torch.equal(torch.rand(1), expected[2]))

    def test_original_launcher_snapshot_contract_and_real_websocket(self):
        """Execute real serve_oft.main with ML/hardware fixtures, not its reimplementation."""
        from beyond_eval.serving import backends
        from beyond_eval.serving.server import make_handler
        from beyond_eval.serving.client import RemoteInferenceWorker
        from websockets.sync.server import serve
        backend = SimpleNamespace(
            cfg=SimpleNamespace(unnorm_key='libero_spatial_no_noops')
        )
        seed_calls = []
        param = SimpleNamespace(dtype='fixture')
        part = SimpleNamespace(parameters=lambda:iter([param]))
        model = SimpleNamespace(is_loaded_in_4bit=False, config=SimpleNamespace(quantization_config=None),
                                parameters=lambda:iter([param]), vision_backbone=Mock(), language_model=Mock())
        def load(config):
            checkpoint = Path(config.checkpoint)
            # Simulate the official loader mutating runtime config/code.
            (checkpoint/'config.json').write_text('{"runtime":true}')
            backend.parts = (model, part, part, None, None)
            backend.predict = lambda obs, task: np.zeros((8, 7))
            return backend
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None,
            max_memory_allocated=lambda:0), backends=SimpleNamespace(
            cudnn=SimpleNamespace(deterministic=True, benchmark=False, allow_tf32=False),
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False))),
            are_deterministic_algorithms_enabled=lambda:False,
            compile=Mock(side_effect=lambda fn, **kw:fn),
            random=SimpleNamespace(fork_rng=lambda devices:nullcontext()))
        fake_tf = SimpleNamespace(config=SimpleNamespace(set_visible_devices=Mock()))
        forks = dict(transformers='bc339d9ad707454c0c115970db43c260067c61ab',
                     dlimp='040105d256bd28866cc6620621a3d5f7b6b91b46')
        real_spec = importlib.util.spec_from_file_location
        def fixture_spec(name, path):
            spec = real_spec(name, path)
            real_exec = spec.loader.exec_module
            def execute(module):
                real_exec(module)
                module.inventory = lambda:dict(vcs_commits=forks, git_commit=dict(stdout='fixture'))
                module.torch_inventory = lambda t:dict(bf16_supported=True, gpu_name='CPU fixture')
            spec.loader.exec_module = execute
            return spec
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root/'immutable'; snapshot.mkdir()
            (snapshot/'config.json').write_text('{}')
            (snapshot/'weights.safetensors').write_bytes(b'fixture')
            manifest = root/'manifest.json'
            manifest.write_text(json.dumps(dict(snapshot=str(snapshot), model_id='fixture/model',
                resolved_revision='a'*40, files=[dict(path=p.name,size=p.stat().st_size) for p in snapshot.iterdir()])))
            out = root/'new'
            args = ['--repo', str(REPO), '--manifest', str(manifest), '--output-dir', str(out),
                    '--compile-mode', 'off', '--load-only', '--gpu-authorized']
            stubs = {'tensorflow':fake_tf, 'torch':fake_torch,
                     'experiments.robot.robot_utils':SimpleNamespace(set_seed_everywhere=seed_calls.append),
                     'prismatic.vla.constants':SimpleNamespace(NUM_ACTIONS_CHUNK=8)}
            with patch.dict(sys.modules, stubs), patch.dict(os.environ, CUDA_VISIBLE_DEVICES='GPU-fixture'), \
                 patch.object(backends, 'OpenVLA', side_effect=load), \
                 patch.object(cw.importlib.util, 'spec_from_file_location', side_effect=fixture_spec), \
                 patch.object(cw, 'collect_libero_prompts', return_value=['short', 'a longer task']), \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(cw.main(args), 0)
                on_args = args[:]
                on_args[on_args.index('--compile-mode')+1] = 'max-autotune'
                on_args[on_args.index('--output-dir')+1] = str(root/'on')
                self.assertEqual(cw.main(on_args), 0)
            self.assertEqual(seed_calls, [7, 7])
            self.assertEqual(fake_tf.config.set_visible_devices.call_count, 2)
            compiled = json.loads((root/'on/policy_metadata.json').read_text())
            self.assertEqual(compiled['compile_mode'], 'max-autotune')
            self.assertEqual(compiled['unnorm_key'], 'libero_spatial_no_noops')
            self.assertEqual(compiled['prewarm_prompt_count'], 2)
            self.assertEqual(compiled['protocol_version'], VERSION)
            self.assertEqual(fake_torch.compile.call_count, 2)
            self.assertEqual((snapshot/'config.json').read_text(), '{}')
            self.assertFalse((out/'checkpoint-view/config.json').is_symlink())
            self.assertTrue((out/'checkpoint-view/weights.safetensors').is_symlink())
            m = json.loads((out/'policy_metadata.json').read_text())
            self.assertEqual(m['checkpoint_revision'], 'a'*40)
            self.assertEqual(m['compilation'], 'disabled')
            self.assertEqual(m['unnorm_key'], 'libero_spatial_no_noops')
            self.assertIn('numeric_settings', m)
            with serve(make_handler(backend, m), '127.0.0.1', 0, compression=None) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
                worker = RemoteInferenceWorker(f'ws://127.0.0.1:{server.socket.getsockname()[1]}', 'openvla_oft', 'libero_spatial')
                try:
                    result = worker.submit(cw.make_dummy_observation(8), 'task', time.perf_counter()).result(timeout=3)
                    self.assertEqual(result.actions.shape, (8, 7))
                    self.assertEqual(worker.metadata['contract_sha256'], m['contract_sha256'])
                finally:
                    worker.close(); server.shutdown(); thread.join(timeout=3)
            before = (out/'policy_metadata.json').read_bytes()
            with self.assertRaises(FileExistsError):
                cw.main(args)
            self.assertEqual((out/'policy_metadata.json').read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
