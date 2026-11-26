#!/usr/bin/env python3
"""Read-only independent audit of logged scheduler and actual MuJoCo boundaries.
No interpolation of inference-ready physical time, no legacy-log modifications.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from common import read_csv,write_csv,write_json,new_output,digest


def number(v):
    if v in ('',None):return None
    x=float(v)
    if not math.isfinite(x):raise ValueError('non-finite log value')
    return x

def truth(v):return str(v).lower() in ('true','1','yes')

def close(a,b,tol=2e-6):return a is not None and b is not None and abs(a-b)<=tol


def audit_episode(episode,slots,requests,config):
    issues=[];warnings=[];normalized=[];request_map={str(r['request_id']):r for r in requests}
    if len(request_map)!=len(requests):issues.append('duplicate request id')
    previous_scheduler=previous_physical=0.;policy=stall=0;stall_advance=0.;internal=0
    previous_state=None
    if episode.get('start_qpos') and episode.get('start_qvel'):
        previous_state=(json.loads(episode['start_qpos']),json.loads(episode['start_qvel']))
    period=number(episode.get('control_period_requested_ms',config.get('control_period_ms')))
    env_dt=number(episode.get('physics_step_ms',config.get('env_step_ms')))
    model_dt=number(episode.get('model_timestep_ms',2))
    mode=episode.get('physics_mode',config.get('physics_mode'))
    stall_physics=episode.get('stall_physics',config.get('stall_physics'))
    boundaries={}
    for i,row in enumerate(slots):
        t=number(row['virtual_action_apply_s']);end=number(row['scheduler_slot_end_s'])
        p0=number(row['physics_start_s']);p1=number(row['physics_end_s']);duration=end-t;advance=p1-p0
        if duration<=0 or advance < -2e-6:issues.append(f'slot {i}: invalid time direction')
        if not close(t,previous_scheduler) or not close(p0,previous_physical):issues.append(f'slot {i}: discontinuous clock')
        if int(row['slot_index'])!=i:issues.append(f'slot {i}: wrong index')
        if period is not None:
            expected=math.ceil(i*period/2-1e-9)*.002
            expected_end=math.ceil((i+1)*period/2-1e-9)*.002
            if not close(t,expected) or not close(end,expected_end):issues.append(f'slot {i}: deadline grid mismatch')
        policy_slot=row['source']=='policy'
        partial=(truth(row.get('terminal_success')) or truth(row.get('terminal_horizon'))) and i==len(slots)-1
        target=(0. if not policy_slot and stall_physics=='freeze' else duration if mode=='continuous2' else .05)
        if (advance>target+2e-6 if partial else not close(advance,target)):
            issues.append(f'slot {i}: actual physical duration mismatch')
        actual_env=number(row.get('actual_env_steps'))
        if actual_env is not None and env_dt is not None and not close(advance,actual_env*env_dt/1000):
            issues.append(f'slot {i}: env.step count/time mismatch')
        integrals=number(row.get('actual_internal_integrations'))
        if integrals is not None:
            internal+=int(integrals)
            if not close(advance,integrals*model_dt/1000):issues.append(f'slot {i}: measured integration count/time mismatch')
        else:warnings.append('actual integration calls absent in legacy trace; time-derived counts are explicitly inferred')
        raw0=number(row.get('mujoco_time_start_s'));raw1=number(row.get('mujoco_time_end_s'))
        if raw0 is not None and raw1 is not None and not close(raw1-raw0,advance):issues.append(f'slot {i}: raw MuJoCo clock mismatch')
        scheduler_age=physical_age=policy_age=None
        if policy_slot:
            r=request_map.get(str(row['request_id']))
            if r is None:issues.append(f'slot {i}: unknown request')
            else:
                scheduler_age=(t-number(r['virtual_captured_at_s']))*1000
                physical_age=(p0-number(r['physics_capture_boundary_s']))*1000
                policy_age=policy-int(r['policy_actions_at_capture'])
                if t+1e-8<number(r['virtual_ready_sim_s']):issues.append(f'slot {i}: future action')
                for measured,expected,name in ((number(row.get('staleness_ms')),scheduler_age,'scheduler staleness'),
                    (number(row.get('physical_staleness_ms')),physical_age,'physical staleness'),
                    (number(row.get('policy_step_staleness')),policy_age,'policy staleness')):
                    if not close(measured,expected,.002):issues.append(f'slot {i}: {name} mismatch')
            policy+=1
        else:
            stall+=1;stall_advance+=advance
        snapshot0=json.loads(row['physical_state_before_json']) if row.get('physical_state_before_json') else None
        snapshot1=json.loads(row['physical_state_after_json']) if row.get('physical_state_after_json') else None
        after_state=(json.loads(row['qpos_after']),json.loads(row['qvel_after'])) if row.get('qpos_after') and row.get('qvel_after') else None
        if not policy_slot and stall_physics=='freeze':
            if not close(advance,0):issues.append(f'slot {i}: frozen physics advanced')
            if snapshot0 and snapshot1:
                if snapshot0['state_sha256']!=snapshot1['state_sha256']:issues.append(f'slot {i}: frozen state changed')
            elif previous_state is not None and after_state is not None:
                if previous_state!=after_state:issues.append(f'slot {i}: frozen legacy state changed')
            else:warnings.append('frozen mechanical state cannot be checked from this legacy row')
        boundaries[t]=p0;boundaries[end]=p1
        previous_scheduler,previous_physical=end,p1
        previous_state=after_state
        normalized.append({**row,'recomputed_scheduler_duration_s':duration,'recomputed_physical_advance_s':advance,
            'partial_terminal_slot':partial,
            'recomputed_physical_scheduler_ratio':advance/duration if duration>0 else None,
            'recomputed_scheduler_staleness_ms':scheduler_age,'recomputed_physical_staleness_ms':physical_age,
            'recomputed_policy_step_staleness':policy_age,'actual_internal_integrations':integrals,
            'inferred_integrations_from_logged_time':round(advance/(model_dt/1000)),
            'physical_time_evidence':'raw_and_relative_sim_time' if raw0 is not None else 'legacy_logged_relative_sim_data_time'})
    if not close(previous_scheduler,number(episode.get('virtual_episode_sec'))):issues.append('total scheduler mismatch')
    if not close(previous_physical,number(episode.get('simulation_sec'))):issues.append('total physical mismatch')
    if policy!=int(episode['policy_actions']) or stall!=int(episode['stalled_control_opportunities']):issues.append('policy/stall count mismatch')
    normalized_requests=[]
    for r in requests:
        requested=number(r['virtual_request_sim_s']);ready=number(r['virtual_ready_sim_s'])
        capture=number(r['virtual_captured_at_s']);available=number(r['virtual_sensor_available_s'])
        if not capture<=requested+1e-8<=available+1e-8<=ready+1e-8:issues.append('request causal order mismatch')
        # Exact boundary lookup only. Interior-ready physical timestamps are unknown.
        exact=next((p for t,p in boundaries.items() if abs(t-ready)<=1e-9),None)
        lower=max((t for t in boundaries if t<=ready),default=None)
        upper=min((t for t in boundaries if t>=ready),default=None)
        normalized_requests.append({**r,'inference_ready_physical_s':exact,
            'ready_physical_mapping':'exact_logged_boundary' if exact is not None else 'unknown_interior_or_outside_window',
            'ready_physical_lower_boundary_s':boundaries.get(lower),'ready_physical_upper_boundary_s':boundaries.get(upper)})
    full_slots=[r for r in normalized if not r['partial_terminal_slot']]
    full_scheduler=sum(r['recomputed_scheduler_duration_s'] for r in full_slots)
    full_physical=sum(r['recomputed_physical_advance_s'] for r in full_slots)
    return dict(pass_=not issues,issues=issues,warnings=sorted(set(warnings)),policy_actions=policy,stall_count=stall,
                scheduler_s=previous_scheduler,physical_s=previous_physical,
                physical_scheduler_ratio=previous_physical/previous_scheduler if previous_scheduler>0 else None,
                nonterminal_physical_scheduler_ratio=full_physical/full_scheduler if full_scheduler>0 else None,
                stall_physical_advance_s=stall_advance,actual_internal_integrations=internal if not any(r['actual_internal_integrations'] is None for r in normalized) else None),normalized,normalized_requests


def audit_tree(source,output):
    source=Path(source).resolve();output=Path(output).resolve()
    folders=sorted(p.parent for p in source.rglob('episodes.csv') if 'interrupted' not in p.relative_to(source).parts)
    if not folders:raise FileNotFoundError('No Stage E/F episodes.csv found; raw logs are required')
    out=new_output(output);reports=[];all_slots=[];all_requests=[];all_episodes=[];before={}
    for folder in folders:
        paths=[folder/name for name in ('configuration.json','episodes.csv','action_trace.csv','inference_requests.csv')]
        for p in paths:before[str(p)]=digest(p)
        config=json.loads(paths[0].read_text());episodes=read_csv(paths[1]);slots=read_csv(paths[2]);requests=read_csv(paths[3])
        for e in episodes:
            identity=(e['task_id'],e['trial']);tag={'source_folder':str(folder),'task_id':identity[0],'trial':identity[1]}
            ss=[r for r in slots if (r['task_id'],r['trial'])==identity]
            rr=[r for r in requests if (r['task_id'],r['trial'])==identity]
            report,ns,nr=audit_episode(e,ss,rr,config)
            reports.append({**tag,**report});all_slots.extend({**tag,**r} for r in ns);all_requests.extend({**tag,**r} for r in nr)
            all_episodes.append({**tag,**e,'independent_audit_pass':report['pass_'],
                'recomputed_physical_scheduler_ratio':report['physical_scheduler_ratio'],
                'recomputed_stall_physical_advance_s':report['stall_physical_advance_s'],
                'model_id':(config.get('policy_metadata') or {}).get('model_id'),
                'checkpoint_revision':(config.get('policy_metadata') or {}).get('checkpoint_revision'),
                'compile_mode':(config.get('policy_metadata') or {}).get('compile_mode'),
                'configuration_sha256':digest(paths[0])})
    after={p:digest(p) for p in before}
    if before!=after:raise RuntimeError('Source logs changed during read-only audit; use an immutable archive')
    passed=all(r['pass_'] for r in reports)
    write_csv(out/'audited_slots.csv',all_slots);write_csv(out/'audited_requests.csv',all_requests);write_csv(out/'audited_episodes.csv',all_episodes)
    write_json(out/'audit_report.json',{'pass':passed,'episodes':reports,'source_sha256':before,
       'scope':'independent consistency of logged actual MuJoCo and scheduler boundaries; no inferred interior clock mapping; not paper equivalence'})
    if not passed:raise ValueError('Stage F independent audit failed; see '+str(out/'audit_report.json'))
    return reports


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args(argv);audit_tree(args.source,args.output_dir)

if __name__=='__main__':main()
