import contextlib
import io
import json
import os
import hashlib
import subprocess
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap
import common
from prepare_checkpoint import inference_files, runtime_view
from run_one_task import benchmark_command
from compare_runs import compare, recorded_conditions


class EnvironmentProtection(unittest.TestCase):
    def test_plan_creates_nothing(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            base = Path(tmp)
            bootstrap.main(['--model-venv', str(base / 'venv'), '--state-root', str(base / 'state')])
            self.assertEqual(list(base.iterdir()), [])

    def test_explicit_dry_run_creates_nothing(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            bootstrap.main(['--model-venv', tmp + '/model', '--state-root', tmp + '/state', '--dry-run'])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_dry_run_and_apply_cannot_be_combined(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bootstrap.main(['--model-venv', '/tmp/no-create', '--state-root', '/tmp/no-state', '--dry-run', '--apply'])

    def test_populated_existing_environment_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with patch.object(bootstrap, 'inspect_environment', return_value={'version': [3, 10, 12], 'packages': {'pip': '22', 'torch': '2.2'}}):
                with self.assertRaisesRegex(ValueError, 'preserved'): bootstrap.plan_role('model', path)
            self.assertEqual(list(path.iterdir()), [])

    def test_existing_empty_environment_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(bootstrap, 'inspect_environment', return_value={'version': [3, 10, 12], 'packages': {'pip': '22'}}):
                self.assertEqual(bootstrap.plan_role('model', Path(tmp))['action'], 'install_into_existing_empty_venv')

    def test_wrong_managed_lock_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / '.h100-managed.json').write_text('{}')
            with patch.object(bootstrap, 'inspect_environment', return_value={'version': [3, 10, 12]}):
                with self.assertRaisesRegex(ValueError, 'another lock'): bootstrap.plan_role('model', Path(tmp))

    def test_matching_managed_environment_resumes_without_recreation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            info = {'version': [3, 10, 12], 'packages': {'pip': '24.0'}}
            with patch.object(bootstrap, 'inspect_environment', return_value=info):
                plan = bootstrap.plan_role('model', path)
                (path / '.h100-managed.json').write_text(json.dumps(plan['state']))
                (path / '.h100-install-complete.json').write_text(json.dumps(plan['state']))
                plan = bootstrap.plan_role('model', path)
                self.assertEqual(plan['action'], 'resume_or_verify_managed')
                before = {p.name: p.read_bytes() for p in path.iterdir()}
                with patch.object(bootstrap.subprocess, 'run') as command, patch.object(bootstrap, 'verify_lock') as verify:
                    bootstrap.install_role(plan, 'must-not-be-used', path.parent / 'state')
                self.assertEqual(command.call_count, 1)
                self.assertIn('check', command.call_args.args[0])
                verify.assert_called_once()
                self.assertEqual(before, {p.name: p.read_bytes() for p in path.iterdir()})

    def test_all_targets_validated_before_any_install(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp); (path / 'populated').mkdir()
            with patch.object(bootstrap, 'inspect_environment', return_value={'version': [3, 10, 12], 'packages': {'numpy': '1.26.4'}}):
                with self.assertRaises(ValueError):
                    bootstrap.main(['--model-venv', str(path / 'new'), '--simulator-venv', str(path / 'populated'),
                                    '--state-root', str(path / 'state'), '--apply'])
            self.assertEqual([p.name for p in path.iterdir()], ['populated'])

    def test_nested_environments_refused_before_creation(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                bootstrap.main(['--model-venv', tmp + '/a', '--simulator-venv', tmp + '/a/b', '--state-root', tmp + '/state'])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_state_cannot_live_inside_environment(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                bootstrap.main(['--model-venv', tmp + '/a', '--state-root', tmp + '/a/state'])

    def test_system_python_cannot_be_treated_as_venv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp); (path / 'bin').mkdir(); (path / 'bin/python').touch()
            with patch.object(bootstrap, 'run_json', return_value={'prefix': str(path), 'base_prefix': str(path)}):
                with self.assertRaisesRegex(ValueError, 'non-venv'): bootstrap.inspect_environment(path)

    def test_wrong_python_minor_version_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp); (path / 'bin').mkdir(); (path / 'bin/python').touch()
            info = {'prefix': str(path), 'base_prefix': '/base', 'version': [3, 12, 1]}
            with patch.object(bootstrap, 'run_json', return_value=info):
                with self.assertRaisesRegex(ValueError, '3.10'): bootstrap.inspect_environment(path)


class IsolatedBuilds(unittest.TestCase):
    def test_both_runtime_locks_keep_the_exact_e0e97ee_hashes(self):
        expected = {'model': '6c3046f3aeb5ec62c2b4e5d36cc72a13a643c96cd142f9f5790c9e8af2a7196c',
                    'simulator': 'c5f4ee00f39ea41fa9693cfd87875113929899d2f9c0665f18493759d35a3775'}
        for role, digest in expected.items():
            lock = bootstrap.REPO / f'deploy/h100/requirements/{role}.lock'
            self.assertEqual(hashlib.sha256(lock.read_bytes()).hexdigest(), digest)
            self.assertIn('evdev==1.9.3', lock.read_text())
            self.assertEqual(bootstrap.runtime_build_tools(lock), ['setuptools==70.0.0', 'wheel==0.43.0'])

    def test_legacy_partial_stamp_resumes_with_separate_build_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            legacy = dict(role='model', schema=1, source_root=str(bootstrap.REPO),
                lock_sha256='6c3046f3aeb5ec62c2b4e5d36cc72a13a643c96cd142f9f5790c9e8af2a7196c')
            stamp = path / '.h100-managed.json'; stamp.write_text(json.dumps(legacy))
            before = stamp.read_bytes()
            info = {'version': [3, 10, 12], 'packages': {'pip': '24.0', 'setuptools': '70.0.0', 'numpy': '1.26.4'}}
            with patch.object(bootstrap, 'inspect_environment', return_value=info):
                plan = bootstrap.plan_role('model', path)
            self.assertEqual(plan['state'], legacy)
            self.assertEqual(plan['action'], 'resume_or_verify_managed')
            self.assertTrue(plan['build']['isolation'])
            self.assertEqual(plan['build']['pip_version'], '25.3')
            self.assertEqual(before, stamp.read_bytes())

    def test_failed_isolated_install_keeps_stamp_and_writes_attempt_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); venv = root / 'venv'; venv.mkdir(); state = root / 'state'; state.mkdir()
            info = {'version': [3, 10, 12], 'packages': {'pip': '24.0'}}
            with patch.object(bootstrap, 'inspect_environment', return_value=info):
                plan = bootstrap.plan_role('model', venv)
                stamp = venv / '.h100-managed.json'; stamp.write_text(json.dumps(plan['state']))
                before = stamp.read_bytes()
                failure = subprocess.CalledProcessError(1, ['fixture'])
                with patch.object(bootstrap.subprocess, 'run') as install, \
                     patch.object(bootstrap, 'run_logged', side_effect=failure) as build, \
                     patch.dict(os.environ, {'PIP_NO_BUILD_ISOLATION': '1', 'PIP_CONSTRAINT': '/unwanted'}):
                    with self.assertRaises(subprocess.CalledProcessError):
                        bootstrap.install_role(plan, 'must-not-recreate', state)
                command = build.call_args.args[0]
                self.assertIn('--build-constraint', command)
                self.assertNotIn('--no-build-isolation', command)
                self.assertNotIn('PIP_NO_BUILD_ISOLATION', build.call_args.args[2])
                self.assertNotIn('PIP_CONSTRAINT', build.call_args.args[2])
                self.assertIn('pip==25.3', install.call_args.args[0])
                self.assertEqual(stamp.read_bytes(), before)
                self.assertFalse((venv / '.h100-install-complete.json').exists())
                metadata = list(state.glob('model-*/build-profile.json'))
                self.assertEqual(len(metadata), 1)
                self.assertEqual(json.loads(metadata[0].read_text())['runtime'], plan['state'])


class AllocationAndArtifacts(unittest.TestCase):
    def test_flag_required_even_with_device_set(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}):
            with self.assertRaisesRegex(ValueError, 'allocation'): common.require_gpu_authorization(False)

    def test_single_explicit_device_required(self):
        for value in ('', '0,1', '-1', ' 0', 'all'):
            with self.subTest(value=value), patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': value}):
                with self.assertRaises(ValueError): common.require_gpu_authorization(True)

    def test_one_allocated_device_accepted(self):
        for value in ('1', 'GPU-allocated-uuid'):
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': value}):
                self.assertEqual(common.require_gpu_authorization(True), value)

    def test_cuda_visibility_alone_does_not_select_egl(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '1', 'MUJOCO_EGL_DEVICE_ID': '0'}):
            with self.assertRaisesRegex(ValueError, 'EGL'): common.require_egl_authorization(True)

    def test_json_outputs_never_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'out.json'
            common.write_new(path, {'value': 1})
            with self.assertRaises(FileExistsError): common.write_new(path, {'value': 2})
            self.assertEqual(json.loads(path.read_text())['value'], 1)

    def test_mutable_config_does_not_change_cached_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); source = base / 'snapshot'; source.mkdir()
            (source / 'config.json').write_text('{}')
            (source / 'weights.safetensors').write_bytes(b'weights')
            manifest = {'snapshot': str(source), 'resolved_revision': 'a' * 40,
                        'files': [{'path': p.name, 'size': p.stat().st_size} for p in source.iterdir()]}
            view = runtime_view(manifest, base / 'view')
            (view / 'config.json').write_text('{"changed":true}')
            self.assertEqual((source / 'config.json').read_text(), '{}')
            self.assertTrue((view / 'weights.safetensors').is_symlink())
            with self.assertRaises(FileExistsError): runtime_view(manifest, base / 'view')

    def test_view_refuses_traversal_and_unresolved_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            manifest = {'snapshot': str(base / 'source'), 'resolved_revision': 'main', 'files': []}
            with self.assertRaisesRegex(ValueError, 'revision'): runtime_view(manifest, base / 'view')
            manifest.update(resolved_revision='a' * 40, files=[{'path': '../escape', 'size': 1}])
            with self.assertRaisesRegex(ValueError, 'Unsafe'): runtime_view(manifest, base / 'view')
            self.assertFalse((base / 'view').exists())

    def test_download_plan_requires_known_sizes_and_both_auxiliary_heads(self):
        files = [SimpleNamespace(rfilename=n, size=1) for n in
                 ('weights.safetensors', 'action_head--1_checkpoint.pt', 'proprio_projector--1_checkpoint.pt')]
        self.assertEqual(len(inference_files(files)), 3)
        files[0].size = None
        with self.assertRaisesRegex(ValueError, 'sizes'): inference_files(files)
        with self.assertRaisesRegex(ValueError, 'action_head'): inference_files([files[-1], SimpleNamespace(rfilename='x.safetensors', size=1)])


class EvaluationPlans(unittest.TestCase):
    def args(self, profile):
        return SimpleNamespace(profile=profile, virtual_budget_sec=150., policy_url='ws://127.0.0.1:8000',
            task_id=0, seed=7, mode='async', overlap=.1, output_dir=Path('/tmp/new-result'))

    def test_v2_plan_uses_fixed50_and_fine_ticks(self):
        cmd = benchmark_command(self.args('v2_virtual50'))
        for flag, value in (('--env-step-ms', '2.0'), ('--control-period-ms', '50'),
                            ('--max-steps', '75000'), ('--hold-stall', 'hold_target'),
                            ('--chunk-size', '8'), ('--trials', '1')):
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertNotIn('--rtt-max-ms', cmd)

    def test_legacy_profile_is_explicit_and_has_equal_physical_budget(self):
        cmd = benchmark_command(self.args('legacy_virtual50'))
        self.assertEqual(cmd[cmd.index('--max-steps') + 1], '3000')
        self.assertEqual(cmd[cmd.index('--hold-stall') + 1], 'zero_delta')
        self.assertIn('legacy_after_step', cmd)

    def test_invalid_time_budget_refused(self):
        for budget in (-1., float('nan'), float('inf')):
            args = self.args('v2_virtual50'); args.virtual_budget_sec = budget
            with self.assertRaises(ValueError): benchmark_command(args)

    def test_missing_old_precision_and_revision_remain_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'configuration.json').write_text(json.dumps({'gpu_name': 'recorded GPU', 'model_load_in_4bit': True}))
            record = recorded_conditions(path)
            self.assertIsNone(record['conditions']['precision'])
            self.assertIsNone(record['conditions']['checkpoint_revision'])
            report = compare(record, record)
            self.assertIn('precision', report['unknown_conditions'])
            self.assertFalse(report['recorded_conditions_complete_and_equal'])

    def test_changed_timebase_is_reported(self):
        a = {'conditions': {'timeline': 'virtual_event', 'checkpoint_revision': None}}
        b = {'conditions': {'timeline': 'wall_continuous', 'checkpoint_revision': None}}
        report = compare(a, b)
        self.assertIn('timeline', report['different_conditions'])
        self.assertIn('checkpoint_revision', report['unknown_conditions'])


if __name__ == '__main__': unittest.main()
