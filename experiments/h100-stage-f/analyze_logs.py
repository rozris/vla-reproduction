#!/usr/bin/env python3
"""Task-equal closed-loop aggregation, paired flips, trajectory/clock figures.
Run on archived Stage E or future Stage F logs. Never edits source logs.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import read_csv,write_csv,write_json,new_output,digest
from audit_logs import audit_tree,truth,number

CONDITION_FIELDS=('max_steps','max_control_slots','warmup_inferences','stabilize_steps','sensor_latency_ms','extra_transport_ms',
                  'observation_mode','prefetch_timing','env_horizon_policy','hold_between','hold_stall','env_step_ms','chunk_size')
GROUP=('platform','mode','physics_mode','method_alias','overlap','fixed_rtt_ms','control_period_ms','physics_budget','stall_physics','compile_mode','model_id','checkpoint_revision','seed',*CONDITION_FIELDS)


def mean(rows,key):
    values=[number(r.get(key)) for r in rows if r.get(key) not in ('',None)]
    return statistics.mean(values) if values else None


def task_equal(rows,key,successful=False):
    groups=defaultdict(list)
    for r in rows:groups[(r.get('suite'),r['task_id'])].append(r)
    values=[]
    for rs in groups.values():
        selected=[r for r in rs if truth(r['success'])] if successful else rs
        value=mean(selected,key)
        if value is not None:values.append(value)
    return (statistics.mean(values) if values else None,len(values),len(groups))


def label(r):
    return '/'.join(str(r.get(k)) for k in ('platform','mode','physics_mode','physics_budget','stall_physics'))


def enrich(episode,source):
    r=dict(episode);folder=Path(r['source_folder']);cfg=json.loads((folder/'configuration.json').read_text())
    r.update({k:cfg.get(k) for k in ('suite','mode','overlap','control_period_ms','seed')})
    r.update({k:cfg.get(k) for k in CONDITION_FIELDS})
    r['platform']='unidentified_hardware';r['method_alias']=None
    for parent in (folder,*folder.parents):
        if parent==source.parent:break
        plan=parent/'stage_f_plan.json'
        if plan.is_file():
            p=json.loads(plan.read_text());relative=folder.relative_to(parent).parts
            matches=[c for c in p['conditions'] if c['id'] in relative]
            if len(matches)==1:r.update(platform=matches[0]['platform'],method_alias=matches[0].get('method_alias'))
            break
    # action budget and virtual RTT are recorded values, never inferred from the platform name.
    r['physics_budget']=r.get('physics_budget',cfg.get('physics_budget'))
    return r


def summarize(episodes):
    if any(truth(r.get('not_closed_loop_success_rate')) or r.get('inference_source')=='fixed_action_replay' for r in episodes):
        raise ValueError('Fixed Action replay is not a closed-loop success-rate evaluation; use plot_cpu.py')
    groups=defaultdict(list)
    for r in episodes:groups[tuple(r.get(k) for k in GROUP)].append(r)
    summary=[]
    for key,rs in groups.items():
        value={**dict(zip(GROUP,key)),'episodes':len(rs),'successful_episodes':sum(truth(r['success']) for r in rs)}
        task_groups=defaultdict(list)
        for r in rs:task_groups[(r.get('suite'),r['task_id'])].append(r)
        value['success_rate_pct']=100*statistics.mean(sum(truth(r['success']) for r in task)/len(task) for task in task_groups.values())
        for field,success in (('virtual_task_sec',True),('simulation_sec',True),('host_wall_sec',True),
          ('policy_actions',False),('stalled_control_opportunities',False),('recomputed_stall_physical_advance_s',False),
          ('mean_staleness_ms',False),('mean_physical_staleness_ms',False),('mean_policy_step_staleness',False),
          ('recomputed_physical_scheduler_ratio',False)):
            avg,covered,total=task_equal(rs,field,success)
            value[('task_equal_success_' if success else 'task_equal_')+field]=avg
            value[field+'_covered_tasks']=covered;value['total_tasks']=total
        value['stall_fraction']=sum(float(r['stalled_control_opportunities']) for r in rs)/sum(float(r['control_opportunities']) for r in rs)
        summary.append(value)
    return summary


def compare_trials(current,reference):
    # Explicitly match metadata/configuration rather than pairing merely by row order.
    keys=('suite','task_id','trial','mode','physics_mode','overlap','control_period_ms','fixed_rtt_ms','physics_budget','compile_mode','model_id','checkpoint_revision','seed',*CONDITION_FIELDS)
    index={tuple(r.get(k) for k in keys):r for r in reference}
    if len(index)!=len(reference):raise ValueError('Ambiguous reference episode identities')
    rows=[]
    for b in current:
        a=index.get(tuple(b.get(k) for k in keys))
        if a is None:continue
        r={k:b.get(k) for k in keys}
        for field in ('initial_state_sha256','start_image_sha256','start_observation_hashes','first_action_chunk_sha256'):
            r['same_'+field]=a.get(field)==b.get(field)
        for field in ('start_qpos','start_qvel','start_eef_pos'):
            x=json.loads(a[field]);y=json.loads(b[field])
            r[field+'_max_abs_diff']=max((abs(u-v) for u,v in zip(x,y)),default=0.) if len(x)==len(y) else None
        r.update(reference_success=truth(a['success']),current_success=truth(b['success']),
                 success_flip=int(truth(b['success']))-int(truth(a['success'])),
                 reference_stall_physics=a['stall_physics'],current_stall_physics=b['stall_physics'],
                 reference_source=a['source_folder'],current_source=b['source_folder'])
        rows.append(r)
    return rows


def plots(summary,episodes,slots,requests,out):
    made=[]
    def save(fig,name):
        for ax in fig.axes:
            if not ax.lines:ax.text(.5,.5,'No eligible measurements',ha='center',va='center',transform=ax.transAxes)
        fig.tight_layout();fig.savefig(out/(name+'.svg'));fig.savefig(out/(name+'.png'),dpi=160);plt.close(fig);made.append(name)
    # Clock and trajectory panels use one recorded representative per condition.
    grouped=defaultdict(list)
    for r in slots:grouped[(r['source_folder'],r['task_id'],r['trial'])].append(r)
    # Use the first saved trial of EVERY condition/task, rather than an arbitrary
    # prefix of folders (which could omit an entire platform or hypothesis).
    representatives={}
    meta={(r['source_folder'],r['task_id'],r['trial']):r for r in episodes}
    for key,rs in sorted(grouped.items(),key=lambda item:(item[0][0],int(item[0][1]),int(item[0][2]))):
        representatives.setdefault(key[:2],(key,rs))
    selected=list(representatives.values())
    write_csv(out/'trajectory_selection.csv',[dict(source_folder=k[0],task_id=k[1],trial=k[2],selection='first saved trial per condition/task') for k,rs in selected])
    def trace_label(key):
        m=meta[key];return label(m)+'/p'+str(m.get('overlap'))
    fig,ax=plt.subplots(figsize=(8,5))
    for key,rs in selected:
        ax.plot([float(r['virtual_action_apply_s']) for r in rs],[float(r['physics_start_s']) for r in rs],label=trace_label(key))
    ax.set(xlabel='scheduler time (s)',ylabel='actual MuJoCo time since stabilization (s)');ax.legend(fontsize=6);save(fig,'scheduler_vs_physical')
    # Same recorded boundary states on three different abscissas. Interior clock
    # positions are intentionally not interpolated or inferred.
    for axis,name in (('virtual_action_apply_s','trajectory_scheduler_time'),('physics_start_s','trajectory_physical_time'),('action_index','trajectory_policy_index')):
        fig,ax=plt.subplots(figsize=(8,5))
        for key,rs in selected:
            policy_rows=[r for r in rs if r['source']=='policy']
            xx=list(range(len(policy_rows))) if axis=='action_index' else [float(r[axis]) for r in policy_rows]
            yy=[json.loads(r['eef_before'])[0] for r in policy_rows]
            ax.plot(xx,yy,label=trace_label(key))
        ax.set(xlabel=axis,ylabel='EEF x (m), recorded boundaries');ax.legend(fontsize=6);save(fig,name)
    object_rows=[]
    for key,rs in selected:
        for r in rs:
            if not r.get('physical_state_before_json'):continue
            state=json.loads(r['physical_state_before_json'])
            for name,obj in state.get('objects',{}).items():
                object_rows.append(dict(source_folder=key[0],task_id=key[1],trial=key[2],object=name,
                    scheduler_s=float(r['virtual_action_apply_s']),physical_s=float(r['physics_start_s']),
                    slot_index=r['slot_index'],x=obj['position'][0],y=obj['position'][1],z=obj['position'][2],
                    quaternion_wxyz=json.dumps(obj['quaternion_wxyz']),linear_velocity_world=json.dumps(obj['linear_velocity_world'])))
    write_csv(out/'object_trajectories.csv',object_rows)
    for object_index,name in enumerate(sorted({r['object'] for r in object_rows})):
        fig,axs=plt.subplots(1,2,figsize=(11,4))
        for key,rs in selected:
            rows=[r for r in object_rows if r['object']==name and (r['source_folder'],r['task_id'],r['trial'])==key]
            for ax,axis in zip(axs,('scheduler_s','physical_s')):
                ax.plot([r[axis] for r in rows],[r['z'] for r in rows],label=trace_label(key))
                ax.set(xlabel=axis,ylabel='object z (m)',title=name);ax.legend(fontsize=5)
        save(fig,f'object_{object_index:03d}_trajectory')
    for metric,name in (('success_rate_pct','platform_success_rate'),('task_equal_policy_actions','platform_action_count'),
                        ('task_equal_success_virtual_task_sec','platform_success_episode_time')):
        fig,ax=plt.subplots(figsize=(8,5));by=defaultdict(list)
        for r in summary:
            if r.get(metric) is not None:by[(r['physics_mode'],r['overlap'],r['physics_budget'],r['stall_physics'])].append(r)
        for key,rs in by.items():
            rs=sorted(rs,key=lambda r:str(r['platform']))
            ax.plot([r['platform'] for r in rs],[float(r[metric]) for r in rs],'.-',label='/'.join(map(str,key)))
        ax.set(xlabel='explicitly recorded virtual platform condition',ylabel=metric);ax.legend(fontsize=6);save(fig,name)
    fig,ax=plt.subplots(figsize=(8,5));by=defaultdict(list)
    for r in summary:
        if r.get('fixed_rtt_ms') not in ('',None):by[(r['physics_mode'],r['overlap'],r['physics_budget'],r['stall_physics'])].append(r)
    for key,rs in by.items():
        rs=sorted(rs,key=lambda r:float(r['fixed_rtt_ms']))
        ax.plot([float(r['fixed_rtt_ms']) for r in rs],[float(r['task_equal_recomputed_physical_scheduler_ratio']) for r in rs],'.-',label='/'.join(map(str,key)))
    ax.set(xlabel='recorded virtual RTT (ms)',ylabel='physical / scheduler time');ax.legend(fontsize=6);save(fig,'rtt_time_ratio')
    for metric,name in (('success_rate_pct','overlap_success_rate'),('task_equal_mean_staleness_ms','overlap_scheduler_staleness'),
      ('task_equal_mean_physical_staleness_ms','overlap_physical_staleness'),('task_equal_mean_policy_step_staleness','overlap_policy_staleness'),
      ('task_equal_policy_actions','platform_policy_actions'),('task_equal_success_virtual_task_sec','platform_success_scheduler_time'),
      ('task_equal_success_simulation_sec','platform_success_physical_time'),('task_equal_recomputed_physical_scheduler_ratio','rtt_physical_scheduler_ratio'),
      ('task_equal_recomputed_stall_physical_advance_s','stall_physical_advance'),('stall_fraction','stall_fraction')):
        fig,ax=plt.subplots(figsize=(8,5));by=defaultdict(list)
        for r in summary:
            if r.get(metric) is not None:by[label(r)].append(r)
        for group,rs in by.items():
            rs=sorted(rs,key=lambda r:float(r['overlap']))
            ax.plot([100*float(r['overlap']) for r in rs],[float(r[metric]) for r in rs],'.-',label=group)
        ax.set(xlabel='overlap (%)',ylabel=metric);ax.legend(fontsize=6);save(fig,name)
    return made


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--reference',type=Path,help='Archived advance run for F3 paired flips')
    a=p.parse_args(argv);source=a.source.resolve();out=new_output(a.output_dir)
    audit_tree(source,out/'independent_audit')
    episodes=[enrich(r,source) for r in read_csv(out/'independent_audit/audited_episodes.csv')]
    summary=summarize(episodes);write_csv(out/'summary.csv',summary);write_json(out/'summary.json',summary)
    pairing_valid=None
    if a.reference:
        audit_tree(a.reference,out/'reference_audit')
        ref=[enrich(r,a.reference.resolve()) for r in read_csv(out/'reference_audit/audited_episodes.csv')]
        pairs=compare_trials(episodes,ref);write_csv(out/'paired_flips.csv',pairs)
        pairing_valid=(len(pairs)==len(episodes) and all(all(r[k] for k in ('same_initial_state_sha256','same_start_image_sha256',
            'same_start_observation_hashes','same_first_action_chunk_sha256')) and all(r[k]==0. for k in
            ('start_qpos_max_abs_diff','start_qvel_max_abs_diff','start_eef_pos_max_abs_diff')) for r in pairs))
        write_json(out/'pair_coverage.json',{'matched':len(pairs),'current_episodes':len(episodes),
           'all_current_matched':len(pairs)==len(episodes),'causal_pairing_valid':pairing_valid,
           'initial_pair_mismatches':sum(not r['same_initial_state_sha256'] for r in pairs)})
    made=plots(summary,episodes,read_csv(out/'independent_audit/audited_slots.csv'),read_csv(out/'independent_audit/audited_requests.csv'),out)
    write_json(out/'analysis_manifest.json',{'figures':made,'task_equal':True,'successful_metrics_exclude_failed_episodes':True,
       'physical_ready_interior_mapping':'unknown; never interpolated','paper_figure12_comparison':'qualitative only; no digitized values',
       'causal_pairing_valid':pairing_valid,
       'scope':'Task 0 cannot be equated to the 30-task paper Short group'})
    if pairing_valid is False:raise SystemExit('Pairing incomplete or initial state/chunk differs; causal F3 conclusion not validated')

if __name__=='__main__':main()
