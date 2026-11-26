#!/usr/bin/env python3
"""Plan F3/F4/F5; GPU0 execution requires BOTH --execute and --gpu-authorized.
Uses the unchanged Stage E runner with exact, disposable source instrumentation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import types
from unittest.mock import patch
from common import (HERE,ROOT,STAGE_E,STAGE_E_COMMIT,RUNNER_SHA,PLATFORMS,CONTROLLER_SHA,
                    FEATURE_COMMIT,EVALUATOR_COMMIT,digest,new_output,write_json,provenance)
from instrumentation import instrument_overlay


def baseline():
    b=json.loads((HERE/'baseline_f3.json').read_text())
    c=b['calibration'];rtt=c['shared_rtt_max_ms']
    if not math.isclose(statistics.mean(c['per_episode_maxima_ms']),rtt,abs_tol=1e-10):
        raise ValueError('Baseline RTT is not mean of per-episode maxima')
    for p,period in c['periods_ms'].items():
        if not math.isclose(period,1.5*rtt/math.ceil(8*int(p)/100),abs_tol=1e-12):raise ValueError('Baseline Eq5 mismatch')
    return b


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('F3','F4','F5'),required=True)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--feature-dir',type=Path,required=True)
    p.add_argument('--base-directory',type=Path,default=Path.home()/'vla-reproduction')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--gpu',type=int,choices=(0,),default=0,help='GPU1 is unavailable; GPU0 only after the current study finishes')
    p.add_argument('--trials',type=int,choices=range(1,31),default=10)
    p.add_argument('--period-source',choices=('table7','eq5'))
    p.add_argument('--budget',choices=('control','policy','both'))
    p.add_argument('--latency',choices=('fixed','measured'),default='fixed')
    p.add_argument('--compile-mode',choices=('off','default','reduce-overhead','max-autotune'),default='off')
    p.add_argument('--nvml-energy',choices=('off','on'),default='off')
    p.add_argument('--episode-energy',choices=('off','on'),default='off')
    p.add_argument('--execute',action='store_true');p.add_argument('--gpu-authorized',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    return p


def make_plan(args):
    b=baseline()
    if args.episode_energy=='on' and args.nvml_energy!='on':raise ValueError('episode energy requires NVML on')
    if args.execute and args.dry_run:raise ValueError('dry-run and execute are mutually exclusive')
    if args.stage=='F3':
        if args.latency!='fixed' or args.compile_mode!='off' or args.nvml_energy!='off' or args.budget not in (None,'control') or args.period_source not in (None,'eq5'):
            raise ValueError('F3 must preserve the exact archived fixed/eager/control/energy-off conditions')
        profiles=[('archived_h100',b['calibration']['shared_rtt_max_ms'],{int(k):v for k,v in b['calibration']['periods_ms'].items()})]
        modes=['continuous2','fixed2_50'];stall='freeze';budgets=['control'];source='archived_eq5'
    else:
        modes=['continuous2','fixed2_50','native50'] if args.stage=='F4' else ['continuous2']
        stall='advance';source=(args.period_source or 'table7') if args.stage=='F4' else 'fixed50'
        budgets=['control','policy'] if args.budget=='both' else [args.budget or 'control']
        profiles=[]
        for name,c in PLATFORMS.items():
            periods=({p:50. for p in (10,25,50)} if args.stage=='F5' else
                c['periods_ms'] if source=='table7' else {p:1.5*c['rtt_ms']/math.ceil(8*p/100) for p in (10,25,50)})
            profiles.append((name,c['rtt_ms'],periods))
        if args.latency=='measured':
            if args.stage!='F5':raise ValueError('F4 isolates fixed platform-equivalent RTT; measured mode is F5 only')
            profiles=[('h100_measured',b['calibration']['shared_rtt_max_ms'],{p:50. for p in (10,25,50)})]
    conditions=[]
    for name,rtt,periods in profiles:
      for budget in budgets:
        conditions.append(dict(id=f'{args.stage.lower()}_{name}_{budget}',platform=name,
           virtual_rtt_ms=rtt if args.latency=='fixed' else None,
           pinned_runner_prior_rtt_ms=rtt,
           prior_rtt_use='fixed virtual delay' if args.latency=='fixed' else 'unused prior supplied only to skip pinned runner calibration; actual delay measured per request',
           latency=args.latency,periods_ms=periods,period_source=source,modes=modes,stall_physics=stall,budget=budget,
           method_alias='real50' if args.stage=='F5' else None,
           real50_equivalence='continuous2 with 50ms scheduler and advance stalls' if args.stage=='F5' else None,
           wall_clock_realtime_enforced=False,
           terminal_accounting='full scheduler slot; actual physics may truncate at success/horizon',
           eq5_from_printed_rtt_ms={p:1.5*rtt/math.ceil(8*p/100) for p in (10,25,50)} if name in PLATFORMS else None,
           table7_displayed_periods_ms=PLATFORMS[name]['periods_ms'] if name in PLATFORMS else None,
           trials=args.trials,tasks=1,task_id=0,seed=7,chunk_size=8,max_steps=220,max_control_slots=880,
           hold_between='hold_target',hold_stall='zero_delta',sensor_latency_ms=2.,extra_transport_ms=0.,
           compile_mode=args.compile_mode,nvml_energy=args.nvml_energy,
           episodes=len(modes)*3*args.trials,synchronous_calibration_episodes=0))
    return dict(stage=args.stage,conditions=conditions,total_episodes=sum(c['episodes'] for c in conditions),
        execution='explicit GPU0 only' if args.execute else 'DRY RUN; no GPU queries or output writes',
        baseline_reference=b if args.stage=='F3' else None,
        historical_advance_match_requires_saved_initial_state_and_first_chunk_hashes=True,
        warning='fixed RTT is a virtual latency substitution, not a hardware performance measurement',
        expected_execution_hardware='H100 NVL GPU0; actual identity must be read from saved policy metadata',
        energy_scope='actual executing GPU board host-wall energy, never emulated RTX/Jetson energy',
        current_running_gpu0_measurement_identity='unknown; do not interrupt',
        repo=str(args.repo.resolve()),feature_dir=str(args.feature_dir.resolve()),base_directory=str(args.base_directory.resolve()),
        output_dir=str(args.output_dir.resolve()),provenance=provenance())


def load_runner(periods,period_source='stage_f_explicit'):
    path=STAGE_E/'run_physics_study.py'
    if digest(path)!=RUNNER_SHA:raise ValueError('Pinned Stage E runner changed')
    source=path.read_text()
    anchor="periods={p:1.5*rtt/math.ceil(8*p/100) for p in PCTS} if args.period_source=='eq5' else {10:223.,25:111.5,50:55.8}"
    if source.count(anchor)!=1:raise ValueError('Unknown Stage E period adapter anchor')
    source=source.replace(anchor,'periods='+repr(periods),1)
    plan_anchor="plan={'evaluator_commit':PIN"
    origin_anchor="'period_source':args.period_source"
    if source.count(plan_anchor)!=1 or source.count(origin_anchor)!=1:
        raise ValueError('Unknown Stage E plan provenance adapter anchor')
    source=source.replace(plan_anchor,"plan={'stage_f_runtime_runner_sha256':STAGE_F_SOURCE_SHA, 'stage_f_explicit_periods_ms':STAGE_F_PERIODS, 'evaluator_commit':PIN",1)
    source=source.replace(origin_anchor,"'period_source':STAGE_F_PERIOD_SOURCE",1)
    calibration="{'shared_rtt_max_ms':rtt,'per_episode_maxima_ms':peaks,'source':'measured_sync50' if peaks else 'explicit_prior_override'"
    if source.count(calibration)!=1:raise ValueError('Unknown calibration provenance anchor')
    source=source.replace(calibration,
        "{'shared_rtt_max_ms':rtt if args.latency=='fixed' else None,'runner_prior_reference_rtt_ms':rtt,"
        "'per_episode_maxima_ms':peaks,'source':('measured_per_request_no_sync_calibration' if args.latency=='measured' "
        "else 'stage_f_'+STAGE_F_PERIOD_SOURCE+'_explicit_prior')",1)
    sys.path.insert(0,str(STAGE_E))
    module=types.ModuleType('_stage_f_stage_e_runner');module.__file__=str(path)
    module.STAGE_F_SOURCE_SHA=hashlib.sha256(source.encode()).hexdigest()
    module.STAGE_F_PERIOD_SOURCE=period_source;module.STAGE_F_PERIODS=periods
    exec(compile(source,str(path)+'[StageF-periods]','exec'),module.__dict__)
    old_build=module.build
    module.original_stage_e_build=old_build
    def build(repo,overlay,episode_energy=False):
        old_build(repo,overlay,episode_energy)
        instrument_overlay(overlay)
    module.build=build
    return module


def check_f3_environment(args):
    b=baseline();expected=b['model']
    manifest=args.base_directory/'h100-state/spatial-checkpoint-01.json'
    if digest(manifest)!=expected['checkpoint_manifest_sha256']:raise ValueError('F3 checkpoint manifest differs from archive')
    data=json.loads(manifest.read_text())
    if data.get('model_id')!=expected['model_id'] or data.get('resolved_revision')!=expected['checkpoint_revision']:
        raise ValueError('F3 checkpoint identity/revision differs from archive')
    for venv,packages in (('.venv-oft-h100',{'torch':expected['torch_version']}),
                           ('.venv-libero-h100',{'mujoco':expected['mujoco_version'],'robosuite':expected['robosuite_version']})):
        command=[str(args.base_directory/venv/'bin/python'),'-c',
          'import importlib.metadata as m,json; print(json.dumps({p:m.version(p) for p in '+repr(list(packages))+'}))']
        actual=json.loads(subprocess.check_output(command,text=True))
        if actual!=packages:raise ValueError(f'F3 versions differ from archive: {actual} != {packages}')


def execute(args,plan):
    if not args.gpu_authorized:raise ValueError('--execute also requires explicit --gpu-authorized after GPU0 allocation')
    destination=args.output_dir.resolve()
    protected=(args.repo.resolve(),args.feature_dir.resolve(),STAGE_E,
               args.base_directory/'.venv-oft-h100',args.base_directory/'.venv-libero-h100')
    if any(destination==p or destination.is_relative_to(p) for p in protected):
        raise ValueError('Output must be outside protected worktrees and existing venvs')
    if args.stage=='F3':check_f3_environment(args)
    root=new_output(args.output_dir);write_json(root/'stage_f_plan.json',plan)
    try:
      for c in plan['conditions']:
        module=load_runner(c['periods_ms'],c['period_source'])
        out=root/c['id']
        command=[str(STAGE_E/'run_physics_study.py'),'--repo',str(args.repo.resolve()),'--feature-dir',str(args.feature_dir.resolve()),
          '--base-directory',str(args.base_directory.resolve()),'--output-dir',str(out),'--gpu','0','--gpu-authorized',
          '--tasks','1','--trials',str(args.trials),'--modes',','.join(c['modes']),'--rtt-ms',repr(c['pinned_runner_prior_rtt_ms']),
          '--period-source','eq5','--latency',args.latency,'--compile-mode',args.compile_mode,
          '--nvml-energy',args.nvml_energy,'--episode-energy',args.episode_energy,
          '--hold-stall','zero_delta','--stall-physics',c['stall_physics'],'--budget',c['budget'],
          '--max-steps','220','--max-control-slots','880']
        # Original clean-commit/authorization/idle/PID/port guards and requeue are preserved.
        with patch.object(sys,'argv',command):module.main()
      from audit_logs import audit_tree
      audit_tree(root,root/'stage_f_audit')
      write_json(root/'stage_f_result.json',{'complete':True,'gpu_execution':True})
    except BaseException as exc:
      write_json(root/'stage_f_result.json',{'complete':False,'error':f'{type(exc).__name__}: {exc}'})
      raise


def main(argv=None):
    args=parser().parse_args(argv);args.base_directory=args.base_directory.resolve()
    plan=make_plan(args)
    print(json.dumps(plan,indent=2),flush=True)
    if not args.execute:return 0
    execute(args,plan);return 0

if __name__=='__main__':raise SystemExit(main())
