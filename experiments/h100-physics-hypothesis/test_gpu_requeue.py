"""CPU regressions for interruption recovery without weakening GPU PID checks."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from gpu_requeue import describe_process, gpu_process_logging, run_with_gpu_requeue


class TestGpuRequeue(unittest.TestCase):
    def fixture(self, root, states):
        core = SimpleNamespace(RUNNING=[], event=Mock(), log=Mock(),
                               gpu_state=Mock(side_effect=states), stop=Mock())
        run = SimpleNamespace(overlay=root, simenv={}, server=SimpleNamespace(pid=200),
                              ensure=Mock(), release=Mock())
        return core, run

    def test_foreign_pid_requeues_and_keeps_partial_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'comparison/native50_p10/task_00'
            first = Mock(pid=100, returncode=-15)
            first.poll.return_value = None
            second = Mock(pid=101, returncode=0)
            second.poll.return_value = 0
            core, run = self.fixture(root, [(0, {100, 200, 999})])

            def launch(*args, **kwargs):
                self.assertTrue(kwargs['start_new_session'])
                if not folder.exists():
                    folder.mkdir(parents=True)
                    (folder/'episodes.csv').write_text('partial episode')
                    return first
                self.fail('Interrupted output was reused')

            launches = iter([first, second])
            def simulate(*args, **kwargs):
                process = next(launches)
                if process is first:
                    return launch(*args, **kwargs)
                self.assertFalse(folder.exists())
                folder.mkdir(parents=True)
                (folder/'episodes.csv').write_text('complete condition')
                return second

            with patch('gpu_requeue.subprocess.Popen', side_effect=simulate), \
                 patch('gpu_requeue.time.sleep'), \
                 patch('gpu_requeue.describe_process', return_value={'pid': 999, 'user': 'fixture'}):
                run_with_gpu_requeue(core, run, root, 'comparison/native50_p10/task_00',
                                     ['simulator'], folder, root/'job.log')
            self.assertEqual(run.ensure.call_count, 2)
            run.release.assert_called_once()
            self.assertEqual(core.RUNNING, [])
            self.assertEqual([call.args[0] for call in core.stop.call_args_list], [first, second])
            saved = root/'interrupted/comparison/native50_p10/task_00/attempt_001/episodes.csv'
            self.assertEqual(saved.read_text(), 'partial episode')
            self.assertEqual((folder/'episodes.csv').read_text(), 'complete condition')
            collision = next(call.kwargs for call in core.event.call_args_list if call.args[1]=='gpu_collision')
            self.assertEqual(collision['pids'], [999])
            self.assertEqual(collision['processes'][0]['user'], 'fixture')

    def test_monitor_failure_requeues(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core, run = self.fixture(root, [RuntimeError('nvidia-smi failed')])
            first = Mock(pid=100, returncode=-15)
            first.poll.return_value = None
            second = Mock(pid=101, returncode=0)
            second.poll.return_value = 0
            with patch('gpu_requeue.subprocess.Popen', side_effect=[first, second]), \
                 patch('gpu_requeue.time.sleep'):
                run_with_gpu_requeue(core, run, root, 'test', ['simulator'], root/'output', root/'job.log')
            run.release.assert_called_once()
            self.assertEqual(run.ensure.call_count, 2)
            self.assertTrue(any(call.args[1]=='job_interrupted' for call in core.event.call_args_list))

    def test_evaluation_errors_are_reported_and_cleaned_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core, run = self.fixture(root, [])
            child = Mock(pid=100, returncode=1)
            child.poll.return_value = 1
            with patch('gpu_requeue.subprocess.Popen', return_value=child):
                with self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
                    run_with_gpu_requeue(core, run, root, 'test', ['simulator'], root/'output', root/'job.log')
            core.stop.assert_called_once_with(child)
            self.assertEqual(core.RUNNING, [])
            run.ensure.assert_called_once()

    def test_owned_pids_are_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core, run = self.fixture(root, [(80, {100, 200})])
            child = Mock(pid=100, returncode=0)
            child.poll.side_effect = [None, 0]
            with patch('gpu_requeue.subprocess.Popen', return_value=child), \
                 patch('gpu_requeue.time.sleep'):
                run_with_gpu_requeue(core, run, root, 'test', ['simulator'], root/'output', root/'job.log')
            run.release.assert_not_called()
            run.ensure.assert_called_once()
            core.stop.assert_called_once_with(child)

    def test_interrupt_cleans_up_and_propagates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core, run = self.fixture(root, [])
            child = Mock(pid=100, returncode=None)
            child.poll.return_value = None
            with patch('gpu_requeue.subprocess.Popen', return_value=child), \
                 patch('gpu_requeue.time.sleep', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    run_with_gpu_requeue(core, run, root, 'test', ['simulator'], root/'output', root/'job.log')
            core.stop.assert_called_once_with(child)
            self.assertEqual(core.RUNNING, [])

    def test_snapshot_logs_changes_and_restores_the_query(self):
        core = SimpleNamespace(gpu_state=Mock(side_effect=[(0,set()),(1,{42}),(2,{42}),(0,set())]), event=Mock())
        original = core.gpu_state
        with patch('gpu_requeue.describe_process', return_value={'pid':42,'user':'fixture'}):
            with gpu_process_logging(core, Path('batch')):
                self.assertEqual([core.gpu_state()[0] for _ in range(4)], [0,1,2,0])
        self.assertIs(core.gpu_state, original)
        self.assertEqual(core.event.call_count, 3)
        self.assertEqual(core.event.call_args_list[1].kwargs['processes'], [{'pid':42,'user':'fixture'}])

    def test_process_identity_and_missing_pid(self):
        record = describe_process(os.getpid())
        self.assertEqual(record['uid'], os.getuid())
        self.assertEqual(record['ppid'], os.getppid())
        self.assertEqual(record['pgid'], os.getpgrp())
        self.assertNotIn('snapshot_error', record)
        self.assertIn('snapshot_error', describe_process(2147483647))


if __name__ == '__main__':
    unittest.main(verbosity=2)
