import contextlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import mujoco

HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE))
import common
import cpu_physics as cpu
import run_stage_f as runner
from audit_logs import audit_episode,audit_tree
from instrumentation import instrument_source,instrument_overlay
from telemetry import PhysicsProbe
from analyze_logs import summarize,compare_trials,plots,main as analyze_main


def config(mode,period,rtt,overlap=.25,stall='advance'):
    return dict(physics_mode=mode,control_period_ms=period,fixed_rtt_ms=rtt,overlap=overlap,
                env_step_ms=50 if mode=='native50' else 2,stall_physics=stall,suite='libero_spatial')


class RealPhysicsTests(unittest.TestCase):
    def test_fall_and_constant_speed_all_modes_periods_and_frozen_stalls(self):
        with tempfile.TemporaryDirectory() as d:
            rows=cpu.free_motion(d,slots=8)
        self.assertEqual(len(rows),3*6*3*8)
        for r in rows:
            self.assertLessEqual(r['fall_abs_error'],r['euler_error_bound'])
            self.assertAlmostEqual(r['mover_x'],.125*r['mujoco_end_s'],places=10)
            self.assertAlmostEqual(r['physical_advance_s'],r['actual_internal_integrations']*.002,places=9)
            if r['scenario']=='stalls_freeze' and r['source']=='hold':self.assertEqual(r['actual_internal_integrations'],0)

    def test_actual_internal_counter_distinguishes_native_env_calls(self):
        for mode in ('fixed2_50','native50'):
            result,requests,slots=cpu.replay_case(mode,100.,132.1207054872064,.25,steps=8)
            for s in slots:
                self.assertEqual(s['actual_internal_integrations'],25)
                self.assertEqual(s['actual_env_steps'],1 if mode=='native50' else 25)
            self.assertEqual(result['actual_internal_integrations'],sum(s['actual_internal_integrations'] for s in slots))

    def test_telemetry_preserves_original_physical_trajectory(self):
        for mode in ('continuous2','fixed2_50','native50'):
            for stall in ('advance','freeze'):
                a,ar,aa=cpu.replay_case(mode,99.0905291154048,132.1207054872064,.25,stall,steps=16,instrument=False)
                b,br,bb=cpu.replay_case(mode,99.0905291154048,132.1207054872064,.25,stall,steps=16,instrument=True)
                for field in ('simulation_sec','virtual_episode_sec','policy_actions','stalled_control_opportunities','first_action_chunk_sha256'):
                    self.assertEqual(a[field],b[field])
                self.assertEqual([r['qpos_after'] for r in aa],[r['qpos_after'] for r in bb])
                self.assertEqual([r['qvel_after'] for r in aa],[r['qvel_after'] for r in bb])

    def test_fixed_physics_action_index_invariance_and_advance_counterexample(self):
        def trajectory(rtt,period,stall):
            _,_,slots=cpu.replay_case('fixed2_50',period,rtt,.1,stall,steps=16)
            return np.array([json.loads(s['eef_before'])[0] for s in slots if s['source']=='policy'])
        # Eq5-normalized RTT: same stall pattern, same actions and physical durations.
        np.testing.assert_array_equal(trajectory(148.7,223.,'advance'),trajectory(528.2,792.2,'advance'))
        # Same scheduler period, different RTT => additional advancing stalls differ.
        self.assertGreater(np.max(np.abs(trajectory(148.7,50.,'advance')-trajectory(528.2,50.,'advance'))),1e-6)
        np.testing.assert_array_equal(trajectory(148.7,50.,'freeze'),trajectory(528.2,50.,'freeze'))

    def test_real50_reuses_continuous2_exactly(self):
        for rtt in (148.7,306.8,528.2):
            a,_,aa=cpu.replay_case('continuous2',50.,rtt,.25,steps=16)
            b,_,bb=cpu.replay_case('fixed2_50',50.,rtt,.25,steps=16)
            self.assertEqual([s['qpos_after'] for s in aa],[s['qpos_after'] for s in bb])
            self.assertAlmostEqual(a['simulation_sec'],a['virtual_episode_sec'],places=9)

    def test_freeze_preserves_full_mujoco_integration_state(self):
        _,_,slots=cpu.replay_case('continuous2',50.,528.2,.1,'freeze',steps=8)
        frozen=[s for s in slots if s['source']!='policy']
        self.assertTrue(frozen)
        for s in frozen:
            self.assertEqual(s['actual_internal_integrations'],0)
            self.assertEqual(s['mujoco_time_start_s'],s['mujoco_time_end_s'])
            self.assertEqual(json.loads(s['physical_state_before_json'])['state_sha256'],json.loads(s['physical_state_after_json'])['state_sha256'])

    def test_separate_kinematics_read_does_not_mutate_running_data(self):
        env=cpu.ProbeEnv(.002);probe=PhysicsProbe(env)
        try:
            before=env.initial_state().copy();t=env.sim.data.time;ctrl=env.sim.data.ctrl.copy()
            state=probe.snapshot(env.observation())
            np.testing.assert_array_equal(env.initial_state(),before)
            np.testing.assert_array_equal(env.sim.data.ctrl,ctrl)
            self.assertEqual(env.sim.data.time,t);self.assertIn('fall',state['objects'])
        finally:probe.close()


class AuditTests(unittest.TestCase):
    def data(self):
        result,req,slots=cpu.replay_case('fixed2_50',99.0905291154048,132.1207054872064,.25,steps=16)
        return result,req,slots,config('fixed2_50',99.0905291154048,132.1207054872064)
    def test_independent_audit_passes_actual_mujoco_logs(self):
        e,r,a,c=self.data();report,slots,requests=audit_episode(e,a,r,c)
        self.assertTrue(report['pass_'],report['issues'])
        self.assertTrue(requests)
        for q in requests:
            if q['ready_physical_mapping']=='unknown_interior_or_outside_window':self.assertIsNone(q['inference_ready_physical_s'])
        self.assertTrue(any(q['inference_ready_physical_s'] is None for q in requests))

    def test_corrupted_clock_or_integration_counter_detected(self):
        for field in ('physics_end_s','actual_internal_integrations','staleness_ms'):
            e,r,a,c=self.data();i=next(i for i,s in enumerate(a) if s['source']=='policy')
            a[i][field]=float(a[i][field])+1
            report,_,_=audit_episode(e,a,r,c)
            self.assertFalse(report['pass_'],field)

    def test_terminal_partial_preserves_full_slot_accounting(self):
        controller=common.load_controller(True)
        env=cpu.ProbeEnv(.002);initial=env.initial_state()
        original=env.step
        def terminal_step(action):
            obs,reward,done,info=original(action)
            return obs,reward,env.sim.data.time>=.624,info
        env.step=terminal_step
        e,r,a=controller.run_episode(env,initial,'terminal fixture',cpu.SimpleNamespace(model_family='remote_libero'),
            cpu.FixedChunks(),8,cpu.settings('fixed2_50',100.,132.,steps=8),Path('/unused'))
        report,slots,_=audit_episode(e,a,r,config('fixed2_50',100.,132.))
        self.assertTrue(report['pass_'],report['issues'])
        self.assertTrue(slots[-1]['partial_terminal_slot'])
        self.assertLess(slots[-1]['actual_env_steps'],25)
        self.assertAlmostEqual(report['nonterminal_physical_scheduler_ratio'],.5,places=8)

    def test_legacy_missing_internal_calls_stay_unknown(self):
        e,r,a,c=self.data()
        for row in a:
            for k in ('actual_internal_integrations','mujoco_time_start_s','mujoco_time_end_s'):row.pop(k)
        report,slots,_=audit_episode(e,a,r,c)
        self.assertTrue(report['pass_'],report['issues']);self.assertIsNone(report['actual_internal_integrations'])
        self.assertTrue(all(s['actual_internal_integrations'] is None for s in slots))

    def test_read_only_tree_audit_and_overwrite_rejection(self):
        e,r,a,c=self.data()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'source';folder=root/'condition';folder.mkdir(parents=True)
            common.write_json(folder/'configuration.json',c)
            common.write_csv(folder/'episodes.csv',[dict(task_id=0,trial=0,**e)])
            common.write_csv(folder/'action_trace.csv',[dict(task_id=0,trial=0,**s) for s in a])
            common.write_csv(folder/'inference_requests.csv',[dict(task_id=0,trial=0,**s) for s in r])
            before={p:common.digest(p) for p in folder.iterdir()}
            report=audit_tree(root,Path(d)/'audit');self.assertTrue(all(s['pass_'] for s in report))
            self.assertEqual(before,{p:common.digest(p) for p in folder.iterdir()})
            with self.assertRaises(FileExistsError):audit_tree(root,Path(d)/'audit')


class PlanTests(unittest.TestCase):
    def args(self,stage,*extra):
        return runner.parser().parse_args(['--stage',stage,'--repo','/no-evaluator','--feature-dir','/no-feature','--output-dir','/never-write',*extra])
    def test_f3_exact_archived_mean_and_periods(self):
        b=runner.baseline();p=runner.make_plan(self.args('F3'))
        self.assertAlmostEqual(statistics.mean(b['calibration']['per_episode_maxima_ms']),132.1207054872064,places=10)
        self.assertEqual(p['total_episodes'],60)
        c=p['conditions'][0];self.assertEqual(c['virtual_rtt_ms'],132.1207054872064)
        self.assertEqual(c['modes'],['continuous2','fixed2_50']);self.assertEqual(c['stall_physics'],'freeze')
        self.assertEqual(c['synchronous_calibration_episodes'],0);self.assertNotEqual(c['virtual_rtt_ms'],104.28802193887532)

    def test_f4_270_f5_90_and_explicit_policy_budget_180(self):
        self.assertEqual(runner.make_plan(self.args('F4'))['total_episodes'],270)
        self.assertEqual(runner.make_plan(self.args('F5'))['total_episodes'],90)
        p=runner.make_plan(self.args('F5','--budget','both'));self.assertEqual(p['total_episodes'],180)
        self.assertTrue(all(set(c['periods_ms'].values())=={50.} for c in p['conditions']))

    def test_printed_eq5_and_table7_are_distinct(self):
        p=runner.make_plan(self.args('F4'));c=next(c for c in p['conditions'] if c['platform']=='thor')
        self.assertEqual(c['periods_ms'][10],460.1);self.assertAlmostEqual(c['eq5_from_printed_rtt_ms'][10],460.2)

    def test_measured_real50_has_no_fabricated_fixed_rtt(self):
        plan=runner.make_plan(self.args('F5','--latency','measured'))
        self.assertEqual(plan['total_episodes'],30)
        self.assertIsNone(plan['conditions'][0]['virtual_rtt_ms'])
        self.assertIsNone(plan['conditions'][0]['eq5_from_printed_rtt_ms'])

    def test_dry_run_no_gpu_query_no_output_no_execute(self):
        with patch.object(runner,'execute',side_effect=AssertionError('GPU execution')),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(['--stage','F4','--repo','/no-evaluator','--feature-dir','/no-feature','--output-dir','/never-write','--dry-run']),0)
        self.assertFalse(Path('/never-write').exists())

    def test_execute_requires_explicit_allocation_and_gpu1_rejected(self):
        args=self.args('F4','--execute')
        with self.assertRaisesRegex(ValueError,'gpu-authorized'):runner.execute(args,runner.make_plan(args))
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):self.args('F4','--gpu','1')

    def test_f3_mismatched_compile_budget_rejected(self):
        for extra in (('--compile-mode','max-autotune'),('--budget','policy'),('--latency','measured'),('--nvml-energy','on')):
            with self.subTest(extra=extra),self.assertRaises(ValueError):runner.make_plan(self.args('F3',*extra))

    def test_instrumentation_refuses_unknown_source(self):
        with self.assertRaises(ValueError):instrument_source('unreviewed controller')

    def test_disposable_real_overlay_with_and_without_episode_energy(self):
        module=runner.load_runner({10:223.,25:111.5,50:55.8})
        before={p:common.digest(p) for p in common.STAGE_E.glob('*.py')}
        for energy in (False,True):
            with tempfile.TemporaryDirectory() as d:
                overlay=Path(d)/'overlay';module.build(common.ROOT,overlay,energy)
                src=(overlay/'beyond_eval/physics_hypothesis_controller.py').read_text()
                self.assertIn('actual_internal_integrations',src)
                self.assertEqual('energy_wall_start_s' in src,energy)
                compile(src,'disposable-controller','exec')
                manifest=json.loads((overlay/'physics_overlay_manifest.json').read_text())
                self.assertEqual(manifest['stage_f']['original_controller_sha256'],common.CONTROLLER_SHA)
                self.assertEqual(manifest['sha256']['physics_hypothesis_controller.py'],common.digest(overlay/'beyond_eval/physics_hypothesis_controller.py'))
        self.assertEqual(before,{p:common.digest(p) for p in common.STAGE_E.glob('*.py')})


class AnalysisTests(unittest.TestCase):
    def test_analysis_cli_exports_from_explicit_unit_fixture(self):
        e,r,a=cpu.replay_case('fixed2_50',100.,132.,.25,steps=8)
        # This fixture checks I/O and plotting only, and is never a study result.
        e.pop('not_closed_loop_success_rate');e['inference_source']='unit_test_fixture'
        c=config('fixed2_50',100.,132.);c.update(mode='async',seed=7)
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'fixture';folder=source/'condition';folder.mkdir(parents=True)
            common.write_json(folder/'configuration.json',c)
            common.write_csv(folder/'episodes.csv',[dict(task_id=0,trial=0,**e)])
            common.write_csv(folder/'action_trace.csv',[dict(task_id=0,trial=0,**s) for s in a])
            common.write_csv(folder/'inference_requests.csv',[dict(task_id=0,trial=0,**s) for s in r])
            analyze_main([str(source),'--output-dir',str(Path(d)/'analysis')])
            self.assertTrue((Path(d)/'analysis/summary.json').is_file())
            self.assertTrue((Path(d)/'analysis/object_trajectories.csv').is_file())
            self.assertGreater(len(list((Path(d)/'analysis').glob('*.svg'))),10)

    def test_task_equal_success_and_success_only_clock_averages(self):
        rows=[]
        for task,count,success in ((0,3,True),(1,1,False)):
            for trial in range(count):
                rows.append(dict(task_id=task,trial=trial,suite='fixture',success=success,
                    virtual_task_sec=10. if success else '',simulation_sec=5.,host_wall_sec=2.,
                    policy_actions=8,stalled_control_opportunities=2,control_opportunities=10,
                    physics_mode='fixed2_50',platform='fixture',overlap=.25,fixed_rtt_ms=132.,
                    control_period_ms=100.,physics_budget='control',stall_physics='freeze',compile_mode='off',seed=7,
                    recomputed_physical_scheduler_ratio=.5,recomputed_stall_physical_advance_s=0.))
        summary=summarize(rows)[0]
        self.assertEqual(summary['success_rate_pct'],50.)
        self.assertEqual(summary['task_equal_success_virtual_task_sec'],10.)
        self.assertEqual(summary['virtual_task_sec_covered_tasks'],1)
        self.assertEqual(summary['total_tasks'],2)

    def test_replay_has_no_success_rate(self):
        with self.assertRaisesRegex(ValueError,'not a closed-loop'):
            summarize([dict(not_closed_loop_success_rate=True)])

    def test_pairing_rejects_ambiguous_reference(self):
        with self.assertRaisesRegex(ValueError,'Ambiguous'):
            compare_trials([], [dict(task_id=0),dict(task_id=0)])


if __name__=='__main__':unittest.main()
