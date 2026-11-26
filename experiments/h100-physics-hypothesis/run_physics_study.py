#!/usr/bin/env python3
"""Run isolated H100 physics-time ablations using the reviewed Codex launcher.
Never edits the evaluator or feature checkout. Preflight and dry-run use no GPU.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from gpu_requeue import gpu_process_logging, run_with_gpu_requeue

HERE = Path(__file__).resolve().parent
PIN = 'd1a5db35551d73de2f4b147588d287c25998fe11'
FEATURE = 'f2736064dc7266d1e805b8567661f8ec932073aa'
PCTS = (10,25,50)
MODES = ('continuous2','fixed2_50','native50')


def edit(path, old, new):
    s=path.read_text(encoding='utf-8')
    if s.count(old)!=1:
        raise RuntimeError(f'overlay anchor mismatch: {path}: {old[:70]!r}')
    path.write_text(s.replace(old,new,1),encoding='utf-8')


def instrument(overlay, episode_energy=False):
    d=Path(overlay)/'beyond_eval'
    p=d/'run_benchmark.py'
    shutil.copy2(HERE/'physics_controller.py',d/'physics_hypothesis_controller.py')
    edit(p,'from .mujoco_controller import EpisodeSettings, run_episode',
           'from .mujoco_controller import EpisodeSettings\nfrom .physics_hypothesis_controller import run_episode')
    edit(p,'    parser.add_argument("--hold-between", choices=',
           '    parser.add_argument("--physics-mode", choices=("continuous2","fixed2_50","native50"), required=True)\n'
           '    parser.add_argument("--fixed-rtt-ms", type=float, default=None)\n'
           '    parser.add_argument("--stall-physics", choices=("advance","freeze"), default="advance")\n'
           '    parser.add_argument("--physics-budget", choices=("control","policy"), default="control")\n'
           '    parser.add_argument("--max-control-slots", type=int, default=880)\n'
           '    parser.add_argument("--hold-between", choices=')
    edit(p,'if args.timeline == "virtual_event" and args.control_period_ms < args.env_step_ms:',
           'if args.timeline == "virtual_event" and args.control_period_ms < 2.0:')
    edit(p,'                    result, requests, actions = run_episode(',
           '                    settings.physics_mode = args.physics_mode\n'
           '                    settings.fixed_rtt_ms = args.fixed_rtt_ms\n'
           '                    settings.stall_physics = args.stall_physics\n'
           '                    settings.physics_budget = args.physics_budget\n'
           '                    settings.max_control_slots = args.max_control_slots\n'
           '                    result, requests, actions = run_episode(')
    edit(p,'"implementation_stage": "closed_loop_semantics_v2"',
           '"implementation_stage": "physics_hypothesis_v1_two_clocks"')
    edit(p,'"reproduction_note": "Stage6: virtual robot-time; measured GPU latency replayed; simulation host time excluded; paper timebase unspecified"',
           '"reproduction_note": "Physics hypothesis study: scheduler and actual MuJoCo clocks independent; fixed or measured RTT; not host concurrency"')
    if episode_energy:
        controller = d/'physics_hypothesis_controller.py'
        edit(controller, '        host = perf_counter()-host_start',
             '        host_end = perf_counter()\n        host = host_end-host_start')
        edit(controller, "        result = {'success': success, 'termination_reason': reason,",
             "        result = {'energy_wall_start_s': host_start, 'energy_wall_end_s': host_end,\n"
             "            'success': success, 'termination_reason': reason,")
    for file in (p,d/'physics_hypothesis_controller.py'):
        compile(file.read_text(),str(file),'exec')


def build(repo, overlay, episode_energy=False):
    source=Path(repo)/'openvla-oft'/'beyond_eval'
    shutil.copytree(source,Path(overlay)/'beyond_eval',ignore=shutil.ignore_patterns('__pycache__','*.pyc','.pytest_cache','results'))
    instrument(overlay, episode_energy)
    hashes={name:hashlib.sha256((Path(overlay)/'beyond_eval'/name).read_bytes()).hexdigest()
            for name in ('run_benchmark.py','physics_hypothesis_controller.py','action_queue.py','actuation.py','virtual_timebase.py')}
    write_json(Path(overlay)/'physics_overlay_manifest.json',{'source_commit':PIN,'episode_energy':episode_energy,'sha256':hashes})


def git_head(path):
    return subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()


def require_clean(path,expected):
    if git_head(path)!=expected:
        raise RuntimeError(f'{path}: expected {expected}, got {git_head(path)}')
    dirty=subprocess.check_output(['git','-C',str(path),'status','--porcelain','--untracked-files=no'],text=True)
    if dirty.strip(): raise RuntimeError(f'{path}: tracked changes exist; use a separate clean worktree')


def write_json(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8');temp.replace(path)


def rows(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def csv_out(path,data):
    if not data:return
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)


def truth(v):return str(v).lower() in ('true','1','yes')
def close(a,b,tol=1e-5):return math.isclose(float(a),float(b),abs_tol=tol,rel_tol=0)
def avg(rs,k):
    vals=[float(r[k]) for r in rs if r.get(k,'') not in ('',None)]
    return statistics.mean(vals) if vals else None

def audit(folder, expected):
    """Check actual physical advance, timing, FIFO, shape, staleness and budget.
    Does not claim equivalence to paper or validate task trajectory quality.
    """
    cfg=json.loads((folder/'configuration.json').read_text()); eps=rows(folder/'episodes.csv')
    req=rows(folder/'inference_requests.csv'); trace=rows(folder/'action_trace.csv')
    issues=[]
    def require(test,msg):
        if not test:issues.append(msg)
    mode=expected['physics_mode']; p=expected['period_ms']; env_dt=50 if mode=='native50' else 2
    require(cfg.get('implementation_stage')=='physics_hypothesis_v1_two_clocks','wrong controller')
    for k,v in [('physics_mode',mode),('mode',expected['mode']),('hold_between','hold_target'),('hold_stall',expected['hold_stall']),('stall_physics',expected['stall_physics']),('physics_budget',expected['budget']),('chunk_size',8),('env_step_ms',env_dt),('seed',7),('task_id',expected['task']),('warmup_inferences',2),('sensor_latency_ms',2),('extra_transport_ms',0),('stabilize_steps',round(500/env_dt))]:
        require(cfg.get(k)==v,f'configuration mismatch {k}: {cfg.get(k)} != {v}')
    require(close(cfg['control_period_ms'],p),'scheduler period mismatch')
    require(cfg.get('fixed_rtt_ms')==expected['fixed_rtt_ms'],'fixed RTT mismatch')
    require(close(cfg.get('overlap', -1),expected['overlap']),'overlap mismatch')
    require(cfg.get('max_steps',expected['max_steps'])==expected['max_steps'],'budget mismatch')
    md=cfg.get('policy_metadata') or {}
    require(md.get('precision')=='bf16' and md.get('load_in_4bit') is False,'not BF16')
    require(md.get('compile_mode')==expected['compile_mode'],'compile mode mismatch')
    if expected['compile_mode'] != 'off':
        require(md.get('compile_execution_thread')=='single_persistent_worker','compile worker mismatch')
    require(len(eps)==expected['trials'],'wrong episode count')
    require({(e['task_id'],e['trial']) for e in eps}=={(str(expected['task']),str(i)) for i in range(expected['trials'])},'unexpected episode IDs')
    for e in eps:
        key=(e['task_id'],e['trial']);tag='/'.join(key)
        a=[r for r in trace if (r['task_id'],r['trial'])==key]
        q=[r for r in req if (r['task_id'],r['trial'])==key]
        d={r['request_id']:r for r in q};require(len(d)==len(q),tag+' duplicate request')
        require(len(a)==int(e['control_opportunities']),tag+' slot count')
        require(len(q)==int(e['inference_calls']),tag+' request count')
        require(close(e['physics_step_ms'],env_dt),tag+' env dt')
        require(close(e['model_timestep_ms'],2),tag+' MuJoCo model dt')
        groups=[]; last=None; count_policy=0; total_ticks=0; prior_phys=0.; prior_end=0.
        for idx,r in enumerate(a):
            t=float(r['virtual_action_apply_s']); end=float(r['scheduler_slot_end_s']); duration=(end-t)*1000
            physical_start=float(r['physics_start_s']); physical_end=float(r['physics_end_s'])
            ticks=int(r['actual_env_steps']); planned=int(r['planned_env_steps']);is_policy=r['source']=='policy'
            require(r['source'] in ('policy','hold'),tag+' unknown action source')
            require(int(r['slot_index'])==idx and close(t,prior_end),tag+' slot order')
            require(close(t,math.ceil(idx*p/2-1e-9)*.002),tag+' deadline grid')
            require(close(end,math.ceil((idx+1)*p/2-1e-9)*.002),tag+' slot end')
            require(close(physical_start,prior_phys,2e-6),tag+' discontinuous physical clock')
            require(close((physical_end-physical_start)*1000,ticks*env_dt,.002),tag+' actual MuJoCo time/step mismatch')
            target=0 if (not is_policy and expected['stall_physics']=='freeze') else round((duration if mode=='continuous2' else 50)/env_dt)
            require(planned==target,tag+' physical duration plan mismatch')
            partial=(truth(r['terminal_success']) or truth(r['terminal_horizon'])) and idx==len(a)-1
            require((0<=ticks<=target if partial else ticks==target),tag+' physical slot duration mismatch')
            require(int(r['policy_actions_before'])==count_policy,tag+' policy counter mismatch')
            if is_policy:
                rid=r['request_id']; pred=d.get(rid)
                if pred is None:issues.append(tag+' unknown request');continue
                if rid!=last:
                    if any(g[0]==rid for g in groups):issues.append(tag+' interleaved chunk')
                    groups.append([rid,[]]);last=rid
                groups[-1][1].append(r)
                require(t+1e-7>=float(pred['virtual_ready_sim_s']),tag+' future action')
                require(close(r['staleness_ms'],(t-float(pred['virtual_captured_at_s']))*1000,.001),tag+' scheduler staleness')
                require(close(r['physical_staleness_ms'],(physical_start-float(pred['physics_capture_boundary_s']))*1000,.002),tag+' physical staleness')
                require(int(r['policy_step_staleness'])==count_policy-int(pred['policy_actions_at_capture']),tag+' policy step staleness')
                values=json.loads(r['applied_action']);require(len(values)==7 and all(math.isfinite(float(v)) for v in values),tag+' invalid action')
                count_policy+=1
            prior_phys=physical_end;prior_end=end;total_ticks+=ticks
        for i,(rid,g) in enumerate(groups):
            require(1<=len(g)<=8 and (i==len(groups)-1 or len(g)==8),tag+' incomplete nonterminal chunk')
            require(all(int(y['slot_index'])==int(x['slot_index'])+1 for x,y in zip(g,g[1:])),tag+' stall inside chunk')
            require(close(d[rid]['virtual_first_action_sim_s'],g[0]['virtual_action_apply_s']),tag+' first action mismatch')
        # Each noninitial request must occur at the prescribed remaining count, or
        # when the queue is already empty. All requests are causal.
        for j,r in enumerate(q):
            n=int(r['queued_actions_at_request']);rtt=float(r['virtual_observation_to_ready_ms']);
            require(n==(0 if expected['mode']=='sync' or j==0 else math.ceil(8*expected['overlap'])),tag+' prefetch count')
            sample=float(r['virtual_captured_at_s']);requested=float(r['virtual_request_sim_s']);available=float(r['virtual_sensor_available_s']);ready=float(r['virtual_ready_sim_s'])
            require(sample<=requested+1e-8 and requested<=available+1e-8 and available<=ready+1e-8,tag+' noncausal inference')
            require(close(rtt,(ready-sample)*1000,.001),tag+' RTT discrepancy')
            fixed=expected['fixed_rtt_ms']
            require(close(rtt,fixed if fixed is not None else r['measured_observation_to_ready_ms'],.001),tag+' RTT replay mismatch')
            if r['virtual_received_sim_s']!='':
                received=float(r['virtual_received_sim_s']);complete=float(r['queue_complete_at_boundary_s'])
                require(-1e-7<=received-ready<=.002001 and complete+1e-7>=received,tag+' receipt timing')
        require(total_ticks==int(e['physics_steps']),tag+' physics count mismatch')
        require(count_policy==int(e['policy_actions']),tag+' policy count mismatch')
        require(len(a)-count_policy==int(e['stalled_control_opportunities']),tag+' stall count mismatch')
        require(close(prior_phys,e['simulation_sec'],2e-6),tag+' total physical duration mismatch')
        require(close(prior_end,e['virtual_episode_sec']),tag+' total scheduler duration mismatch')
        require(truth(e['success'])==(e['termination_reason']=='task_success'),tag+' termination/success mismatch')
        if e['termination_reason']=='control_budget':require(len(a)==expected['max_steps'],tag+' control budget mismatch')
        if e['termination_reason']=='policy_budget':require(count_policy==expected['max_steps'],tag+' policy budget mismatch')
        if truth(e['success']):require(close(e['virtual_task_sec'],prior_end),tag+' successful time mismatch')
        else:require(e['virtual_task_sec']=='',tag+' failed episode has success time')
    report={'pass':not issues,'episodes':len(eps),'actions':len(trace),'requests':len(req),'expected':expected,'issues':issues[:100],'issue_count':len(issues),'scope':'two-clock causal, physical-step and FIFO audit; not paper equivalence'}
    write_json(folder/'physics_timing_audit.json',report)
    if issues:raise RuntimeError(f'audit failed {folder}: {issues[:5]}')
    return eps,req


def summarize(batch, completed):
    summary=[]; paired=[]; starts=defaultdict(dict)
    for record,eps in completed:
        success=[r for r in eps if truth(r['success'])]
        summary.append({**record,'episodes':len(eps),'successes':len(success),'success_rate_pct':100*len(success)/len(eps),
            'mean_success_virtual_sec':avg(success,'virtual_task_sec'),'mean_success_physics_sec':avg(success,'simulation_sec'),
            'mean_all_virtual_sec':avg(eps,'virtual_episode_sec'),'mean_policy_actions':avg(eps,'policy_actions'),
            'mean_stalls':avg(eps,'stalled_control_opportunities'),'mean_measured_rtt_ms':avg(eps,'mean_measured_rtt_ms'),
            'mean_staleness_ms':avg(eps,'mean_staleness_ms'),'mean_physical_staleness_ms':avg(eps,'mean_physical_staleness_ms'),
            'mean_policy_step_staleness':avg(eps,'mean_policy_step_staleness'),'mean_physical_advance_per_policy_ms':avg(eps,'mean_physical_advance_per_policy_ms')})
        for e in eps:
            paired.append({**record,**e})
            if record['mode']=='async':starts[(record['task'],e['trial'],record['overlap'])][record['physics_mode']]=e
    csv_out(batch/'summary.csv',summary);csv_out(batch/'paired_episodes.csv',paired)
    comparisons=[]
    for (task,trial,p),modes in starts.items():
        a=modes.get('continuous2')
        if not a:continue
        for mode,b in modes.items():
            if mode=='continuous2':continue
            def maxdiff(k):
                x=json.loads(a[k]);y=json.loads(b[k]);return max((abs(u-v) for u,v in zip(x,y)),default=0.) if len(x)==len(y) else None
            same=a['initial_state_sha256']==b['initial_state_sha256']
            if not same:raise RuntimeError('raw LIBERO initial state mismatch')
            comparisons.append({'task':task,'trial':trial,'overlap':p,'comparison':mode,
                'same_initial_state':same,'same_start_image':a['start_image_sha256']==b['start_image_sha256'],
                'same_start_observations':a['start_observation_hashes']==b['start_observation_hashes'],
                'same_first_action_chunk':a['first_action_chunk_sha256']==b['first_action_chunk_sha256'],
                'max_start_qpos_diff':maxdiff('start_qpos'),'max_start_qvel_diff':maxdiff('start_qvel'),
                'max_start_eef_component_diff_m':maxdiff('start_eef_pos'),
                'continuous_success':truth(a['success']),'comparison_success':truth(b['success']),
                'success_difference':int(truth(b['success']))-int(truth(a['success'])),
                'continuous_scheduler_s':a['virtual_episode_sec'],'comparison_scheduler_s':b['virtual_episode_sec'],
                'continuous_physics_s':a['simulation_sec'],'comparison_physics_s':b['simulation_sec']})
    csv_out(batch/'paired_comparisons.csv',comparisons)


def wait_for_gpu_snapshot(core):
    """Use the usual idle conditions without requiring a continuous idle window."""
    notice = -math.inf
    while True:
        try:
            usage, pids = core.gpu_state()
        except Exception as exc:
            message = f"GPU poll failed, fail-closed: {exc}"
        else:
            if usage <= 10 and not pids:
                core.log(f"GPU{core.GPU} idle snapshot confirmed; 10s window skipped")
                return
            message = f"Waiting GPU{core.GPU}: util={usage}%, compute PIDs={sorted(pids)}"
        now = time.monotonic()
        if now - notice >= 60:
            core.log(message)
            notice = now
        time.sleep(1)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--feature-dir',type=Path,required=True,help='clean Codex feature worktree root')
    p.add_argument('--repo',type=Path,required=True,help='clean pinned evaluator worktree root')
    p.add_argument('--base-directory',type=Path,default=Path.home()/'vla-reproduction')
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--gpu',type=int,choices=(0,1),default=0)
    p.add_argument('--gpu-authorized',action='store_true')
    p.add_argument('--skip-gpu-idle-window', action='store_true',
                   help='start after one idle GPU snapshot instead of 10 continuous seconds')
    p.add_argument('--trials',type=int,choices=range(1,31),default=1)
    p.add_argument('--tasks',type=int,choices=range(1,11),default=1)
    p.add_argument('--calibration-trials',type=int,choices=range(1,31),default=None)
    p.add_argument('--modes',default='continuous2,fixed2_50,native50')
    p.add_argument('--period-source',choices=('eq5','paper4090'),default='eq5')
    p.add_argument('--rtt-ms',type=float,help='explicit shared prior calibration; skip recalibration')
    p.add_argument('--latency',choices=('fixed','measured'),default='fixed')
    p.add_argument('--compile-mode',choices=('off','default','reduce-overhead','max-autotune'),default='off')
    p.add_argument('--nvml-energy',choices=('off','on'),default='off')
    p.add_argument('--episode-energy', choices=('off','on'), default='off',
                   help='integrate NVML samples over each active episode host-wall interval')
    p.add_argument('--hold-stall',choices=('zero_delta','hold_target'),default='zero_delta')
    p.add_argument('--stall-physics',choices=('advance','freeze'),default='advance')
    p.add_argument('--budget',choices=('control','policy'),default='control')
    p.add_argument('--max-steps',type=int,default=220)
    p.add_argument('--max-control-slots',type=int,default=880)
    p.add_argument('--dry-run',action='store_true');p.add_argument('--preflight',action='store_true')
    return p


def main():
    args=parser().parse_args()
    if args.episode_energy == 'on' and args.nvml_energy != 'on':
        raise ValueError('--episode-energy on requires --nvml-energy on')
    modes=args.modes.split(',')
    if not modes or len(set(modes))!=len(modes) or not all(m in MODES for m in modes):raise ValueError('invalid modes')
    if args.max_steps<8 or args.max_control_slots<args.max_steps:raise ValueError('invalid budget')
    if args.rtt_ms is not None and (not math.isfinite(args.rtt_ms) or args.rtt_ms<=4):raise ValueError('invalid RTT')
    repo=args.repo.resolve();feature=args.feature_dir.resolve();base=args.base_directory.resolve()
    tools=feature/'experiments/h100-4patterns'
    require_clean(repo,PIN);require_clean(feature,FEATURE)
    if args.preflight:
        with tempfile.TemporaryDirectory(prefix='h100-physics-preflight-') as d:
            overlay=Path(d)/'overlay';build(repo,overlay,args.episode_energy=='on')
            env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join(map(str,(overlay,repo/'openvla-oft',tools)))
            env['CUDA_VISIBLE_DEVICES']='-1'
            subprocess.run([str(base/'.venv-libero-h100/bin/python'),'-m','unittest','discover',
                            '-s',str(HERE),'-p','test_*.py','-v'],env=env,check=True)
        print('PREFLIGHT PASS: actual pinned source overlay + CPU mock/audit tests');return
    cal_trials=args.calibration_trials or args.trials
    plan={'evaluator_commit':PIN,'codex_feature_commit':FEATURE,'modes':modes,'overlaps_pct':list(PCTS),'tasks':args.tasks,'trials':args.trials,
          'skip_gpu_idle_window':args.skip_gpu_idle_window,
          'calibration_episodes':0 if args.rtt_ms else args.tasks*cal_trials,'comparison_episodes':len(modes)*3*args.tasks*args.trials,
          'period_source':args.period_source,'rtt_ms_override':args.rtt_ms,'latency':args.latency,'compile_mode':args.compile_mode,'nvml_energy':args.nvml_energy,'episode_energy':args.episode_energy,
          'hold_stall':args.hold_stall,'stall_physics':args.stall_physics,'budget':args.budget,'max_steps':args.max_steps,'max_control_slots':args.max_control_slots,
          'code_sha256':{f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ('physics_controller.py','run_physics_study.py','test_physics_study.py','episode_energy.py','gpu_requeue.py','compile_thread_adapter.py','test_compile_thread_adapter.py')},
          'codex_source_sha256':{f:hashlib.sha256((tools/f).read_bytes()).hexdigest() for f in ('compile_wrapper.py','nvml_energy.py','run_paper_features.py','run_sweep.py','paired_study.py')}}
    print(json.dumps(plan,indent=2),flush=True)
    if args.dry_run:return
    if not (args.gpu_authorized or os.environ.get('H100_GPU_AUTHORIZED')=='YES'):raise RuntimeError('Confirm formal GPU allocation first')
    if args.output_dir is None:raise ValueError('--output-dir required; must be new')
    output=args.output_dir.resolve()
    if output.exists():raise FileExistsError(output)
    for p in [base/'.venv-libero-h100/bin/python',base/'.venv-oft-h100/bin/python',base/'h100-state/spatial-checkpoint-01.json']:
        if not p.is_file():raise FileNotFoundError(p)
    sys.path.insert(0,str(tools))
    import run_paper_features as features
    import paired_study as paired
    from nvml_energy import gpu_identity,GpuEnergyMonitor
    core=paired.core
    original_server_command=features.build_server_command

    def compile_thread_command(command, repo, compile_mode, prewarm_suite=None):
        result=original_server_command(command, repo, compile_mode, prewarm_suite)
        if result is not command and compile_mode != 'off':
            if Path(result[1]).resolve() != tools/'compile_wrapper.py':
                raise RuntimeError('Unexpected compile wrapper path')
            return [result[0], str(HERE/'compile_thread_adapter.py'), result[1], *result[2:]]
        return result

    identity=gpu_identity(args.gpu)
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in (str(args.gpu),identity['gpu_uuid']):raise ValueError('Set CUDA_VISIBLE_DEVICES to authorized physical index/UUID')
    if core.port_open():raise RuntimeError('Port 8000 busy. Do not stop someone else\'s server.')
    output.mkdir(parents=True,exist_ok=False)
    config={'repo':str(repo),'base_directory':str(base),'output_dir':str(output),'gpu':args.gpu,'gpu_identity':identity,
            'compile_mode':args.compile_mode,'prewarm_suite':'none' if args.compile_mode=='off' else 'libero_spatial'}
    write_json(output/'plan.json',{**plan,**config})
    completed=[]; monitor=GpuEnergyMonitor(args.gpu,enabled=args.nvml_energy=='on',identity=identity)
    succeeded=False
    episode_count = 0
    episode_energy_valid = None
    try:
        idle_check = (patch.object(core, 'idle', lambda: wait_for_gpu_snapshot(core))
                      if args.skip_gpu_idle_window else nullcontext())
        with monitor, patch.object(features, 'build_server_command', compile_thread_command), \
             features.study_hooks(core,paired,config), idle_check, \
             gpu_process_logging(core, output/'study'):
            if args.episode_energy == 'on' and monitor._backend != 'pynvml':
                raise RuntimeError('Episode NVML measurement requires the pinned nvidia-ml-py binding in the runner Python')
            batch=core.RUNS
            run=core.Sweep(batch,SimpleNamespace(tasks=args.tasks,trials=args.trials,gpu=args.gpu))
            build(repo,run.overlay,args.episode_energy=='on')
            os.environ['H100_GPU_AUTHORIZED']='YES'
            run.modelenv['H100_GPU_AUTHORIZED']='YES'
            # Explicit authorization is also passed by the existing Codex launcher.
            def job(label,mode,p,period,task,trials,fixed_rtt=None,sync=False):
                name=f'{label}/{mode}_p{p:02d}/task_{task:02d}'
                folder=batch/name
                log=batch/'logs'/(name.replace('/','_')+'.log');log.parent.mkdir(parents=True,exist_ok=True)
                expected={'physics_mode':mode,'mode':'sync' if sync else 'async','overlap':p/100,'period_ms':period,
                          'task':task,'trials':trials,'fixed_rtt_ms':fixed_rtt,'compile_mode':args.compile_mode,
                          'hold_stall':args.hold_stall,'stall_physics':args.stall_physics,'budget':args.budget,'max_steps':args.max_steps}
                env_ms=50 if mode=='native50' else 2
                cmd=[str(run.simpy),'-m','beyond_eval.run_benchmark','--model','openvla_oft','--policy-url','ws://127.0.0.1:8000',
                     '--suite','libero_spatial','--task-id',str(task),'--trials',str(trials),'--seed','7','--chunk-size','8',
                     '--timeline','virtual_event','--mode',expected['mode'],'--overlap',str(p/100),'--control-period-ms',str(period),
                     '--env-step-ms',str(env_ms),'--stabilize-steps',str(round(500/env_ms)),
                     '--hold-between','hold_target','--hold-stall',args.hold_stall,'--prefetch-timing','boundary_before_dispatch',
                     '--observation-mode','native_on_request','--warmup-inferences','2','--sensor-latency-ms','2','--extra-transport-ms','0',
                     '--env-horizon-policy','extend','--step-budget','control','--max-steps',str(args.max_steps),'--no-save-video',
                     '--physics-mode',mode,'--stall-physics',args.stall_physics,'--physics-budget',args.budget,
                     '--max-control-slots',str(args.max_control_slots),'--output-dir',str(folder)]
                if fixed_rtt is not None:cmd+=['--fixed-rtt-ms',str(fixed_rtt)]
                run_with_gpu_requeue(core,run,batch,name,cmd,folder,log)
                eps,requests=audit(folder,expected)
                if args.episode_energy == 'on':
                    for episode in eps:
                        start = float(episode['energy_wall_start_s'])
                        end = float(episode['energy_wall_end_s'])
                        if not (math.isfinite(start) and math.isfinite(end) and end>start
                                and close(end-start,episode['host_wall_sec'])):
                            raise RuntimeError(f'invalid episode power boundaries: {folder}')
                core.event(batch,'job_completed',job=name,successes=sum(truth(e['success']) for e in eps),episodes=len(eps))
                core.log(f'DONE {name}: {sum(truth(e["success"]) for e in eps)}/{len(eps)}')
                completed.append((expected,eps));summarize(batch,completed)
                return eps,requests
            try:
                peaks=[]
                if args.rtt_ms is None:
                    for task in range(args.tasks):
                        _,rr=job('calibration','continuous2',10,50.,task,cal_trials,sync=True)
                        groups=defaultdict(list)
                        for r in rr:groups[r['trial']].append(float(r['measured_observation_to_ready_ms']))
                        if len(groups)!=cal_trials:raise RuntimeError('calibration request coverage mismatch')
                        peaks.extend(max(v) for v in groups.values())
                    rtt=statistics.mean(peaks)
                else:rtt=args.rtt_ms
                if not math.isfinite(rtt) or rtt<=4:raise RuntimeError('invalid measured RTT')
                periods={p:1.5*rtt/math.ceil(8*p/100) for p in PCTS} if args.period_source=='eq5' else {10:223.,25:111.5,50:55.8}
                write_json(batch/'calibration.json',{'shared_rtt_max_ms':rtt,'per_episode_maxima_ms':peaks,'source':'measured_sync50' if peaks else 'explicit_prior_override','periods_ms':periods,'latency':args.latency})
                # Alternate mode order at successive overlaps/tasks to reduce order effects.
                for task in range(args.tasks):
                    for i,p in enumerate(PCTS):
                        offset=(i+task)%len(modes)
                        for mode in modes[offset:]+modes[:offset]:
                            job('comparison',mode,p,periods[p],task,args.trials,rtt if args.latency=='fixed' else None)
                core.event(batch,'all_complete');succeeded=True
            finally:
                run.release()
    finally:
        if monitor._started and hasattr(monitor,'_start_time'):monitor.save(output,prefix='batch_gpu_energy')
        energy_valid=bool(monitor.summary and monitor.summary.valid)
        if args.episode_energy == 'on' and monitor.summary is not None:
            from episode_energy import save_episode_energy
            episode_count, episode_energy_valid = save_episode_energy(output, monitor, completed)
            expected_episodes = plan['calibration_episodes'] + plan['comparison_episodes']
            episode_energy_valid = episode_energy_valid and episode_count == expected_episodes
        write_json(output/'result.json',{'study_complete':succeeded,'energy_valid':energy_valid,
            'episode_energy_enabled':args.episode_energy=='on','episode_energy_valid':episode_energy_valid,
            'episode_energy_count':episode_count,
            'completed':succeeded and (args.nvml_energy=='off' or energy_valid)
                        and (args.episode_energy=='off' or episode_energy_valid),
            'error':str(sys.exc_info()[1]) if sys.exc_info()[1] else None,
            'energy_scope':'batch_gpu_energy includes whole-board load, idle, calibration and compile; episode_gpu_energy integrates each active host-wall control loop'})
    if args.episode_energy == 'on' and not episode_energy_valid:
        raise SystemExit(2)
    if args.nvml_energy=='on' and not energy_valid:raise SystemExit(2)
    print('ALL COMPLETE: '+str(output),flush=True)

if __name__=='__main__':main()
