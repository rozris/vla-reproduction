#!/usr/bin/env python3
"""Summarize Stage 7.1 overlap sweeps without survivor-bias confusion.

Run: python summarize_stage7_overlap.py path/to/{full_eq5,full_fixed50}
Requires only stdlib. Writes task-level, overall and common-success summaries.
"""
from __future__ import annotations
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from beyond_eval.metrics import summarize_episodes


def load_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def num(row, key):
    val=row.get(key)
    if val in (None, '', 'nan', 'None'):
        return None
    try:
        n=float(val)
        return n if math.isfinite(n) else None
    except ValueError:
        return None


def is_success(row):
    return row.get('success','').strip().lower() in ('true','1','yes')


def wilson95(success, total):
    if total == 0:
        return (None,None)
    z=1.959963984540054
    p=success/total
    denom=1+z*z/total
    mid=(p+z*z/(2*total))/denom
    span=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denom
    return (100*(mid-span),100*(mid+span))


def average(seq):
    vals=[v for v in seq if v is not None]
    return fmean(vals) if vals else None


def as_text(n, nd=2):
    return '—' if n is None else f'{n:.{nd}f}'


def summarize(root: Path):
    groups=[]
    task_ids={}
    episodes_by_overlap={}
    task_summary=[]
    action_summary=[]
    for d in sorted(root.glob('overlap_*')):
        if not d.is_dir(): continue
        ep_path=d/'episodes.csv'
        trace_path=d/'action_trace.csv'
        if not ep_path.exists() or not trace_path.exists():
            continue
        episodes=load_csv(ep_path)
        trace=load_csv(trace_path)
        if not episodes: continue
        overlap = num(episodes[0], 'overlap')
        if overlap is None: raise ValueError(f'No overlap field: {ep_path}')
        keys=[(str(r['task_id']),str(r['trial'])) for r in episodes]
        if len(keys)!=len(set(keys)):
            raise ValueError(f'Duplicate (task_id,trial) in {ep_path}')
        if any(num(r, 'overlap')!=overlap for r in episodes):
            raise ValueError(f'Mixed overlap in {ep_path}')
        groups.append(overlap)
        episodes_by_overlap[overlap]={k:r for k,r in zip(keys,episodes)}
        ids=set(k[0] for k in keys)
        task_ids[overlap]=ids
        success=[r for r in episodes if is_success(r)]
        low, high=wilson95(len(success),len(episodes))
        policy=[r for r in trace if r.get('source')=='policy']
        stalls=sum(int(float(r.get('stalled_control_opportunities') or 0)) for r in episodes)
        opp=sum(int(float(r.get('control_opportunities') or 0)) for r in episodes)
        action_summary.append({'overlap':overlap,'n':len(episodes),'success':len(success),
            'success_rate_pct':summarize_episodes(episodes)['success_rate_task_equal_pct'],
            'mean_virtual_task_success_s_task_equal':summarize_episodes(episodes)['successful_robot_sec_task_equal'],
            'successful_task_count':summarize_episodes(episodes)['successful_task_count'],
            'sr_wilson95_low_pct':low,'sr_wilson95_high_pct':high,
            'mean_virtual_task_success_s_raw':average(num(r,'virtual_task_sec') for r in success),
            'mean_staleness_policy_ms':average(num(r,'staleness_ms') for r in policy),
            'mean_deadline_lateness_ms':average(num(r,'mean_action_deadline_lateness_ms') for r in episodes),
            'stall_rate_pct':100*stalls/opp if opp else None,
            'mean_robot_virtual_episode_s':average(num(r,'virtual_episode_sec') for r in episodes),
            'mean_host_wall_episode_s':average(num(r,'host_wall_sec') for r in episodes),
            'mean_action_period_requested_ms':average(num(r,'control_period_requested_ms') for r in episodes),
            'episodes_terminated_by_horizon':sum(r.get('termination_reason')=='environment_horizon' for r in episodes)})
        for tid in sorted(ids,key=lambda x:int(x)):
            erows=[r for r in episodes if str(r['task_id'])==tid]
            succ=[r for r in erows if is_success(r)]
            task_summary.append({'overlap':overlap,'task_id':tid,'n':len(erows),'success':len(succ),
                'success_rate_pct':100*len(succ)/len(erows),
                'mean_virtual_success_time_s':average(num(r,'virtual_task_sec') for r in succ)})
    if len(groups)<2:
        raise ValueError(f'Need >=2 complete overlap directories under {root}')
    groups=sorted(groups)
    common_keys=set.intersection(*(set(episodes_by_overlap[p]) for p in groups))
    all_success_keys=[k for k in common_keys if all(is_success(episodes_by_overlap[p][k]) for p in groups)]
    paired=[]
    for key in sorted(all_success_keys, key=lambda x:(int(x[0]),int(x[1]))):
        row={'task_id':key[0],'trial':key[1]}
        for p in groups:
            row[f'virtual_time_s_overlap_{p:g}']=num(episodes_by_overlap[p][key],'virtual_task_sec')
        paired.append(row)
    # Task-equal means on tasks that have at least one successful episode at EACH overlap.
    means_per_task={p:{} for p in groups}
    for p in groups:
        for t in task_summary:
            if t['overlap']==p and t['mean_virtual_success_time_s'] is not None:
                means_per_task[p][t['task_id']]=t['mean_virtual_success_time_s']
    common_success_tasks=set.intersection(*(set(means_per_task[p]) for p in groups))
    for a in action_summary:
        p=a['overlap']
        a['task_equal_success_time_s_common_tasks']=average(means_per_task[p][t] for t in common_success_tasks)
        a['n_common_success_tasks']=len(common_success_tasks)
        a['paired_success_time_s_common_trials']=average(num(episodes_by_overlap[p][k],'virtual_task_sec') for k in all_success_keys)
        a['n_paired_success_trials']=len(all_success_keys)
    write_csv(root/'analysis_overall_fair.csv', action_summary)
    write_csv(root/'analysis_task_success.csv', task_summary)
    write_csv(root/'analysis_paired_success.csv', paired)
    lines=[f'# Overlap analysis: {root}', '',
        'Same control settings and initial states across overlap conditions are assumed; verify configurations.',
        'Success-only means are subject to survivorship bias. Task-equal common-task and same-trial paired means are supplementary.',
        '', '|Overlap|Success/n|SR (Wilson 95%)|Mean staleness ms|Stall %|Virtual task s (task equal)|Virtual task s (task-equal common)|Virtual task s (paired successful)|',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in action_summary:
        lines.append('|{overlap:.0%}|{success}/{n}|{success_rate_pct:.1f}% ({lo}–{hi}%)|{stale}|{stall}|{raw}|{equal}|{paired}|'.format(
            **a,lo=as_text(a['sr_wilson95_low_pct'],1),hi=as_text(a['sr_wilson95_high_pct'],1),
            stale=as_text(a['mean_staleness_policy_ms']),stall=as_text(a['stall_rate_pct']),
            raw=as_text(a['mean_virtual_task_success_s_task_equal']),
            equal=as_text(a['task_equal_success_time_s_common_tasks']),
            paired=as_text(a['paired_success_time_s_common_trials'])))
    lines+=['',f'Common successful tasks in all overlaps: {len(common_success_tasks)}',
            f'Identical (task_id, trial) successful in all overlaps: {len(all_success_keys)}',
            '', 'The fixed-50ms protocol isolates prefetch overlap; the Eq.5 protocol also changes action cadence.',
            'The virtual_event protocol replays measured inference latency on simulation time, not simultaneous GPU/physics hardware load.']
    (root/'analysis_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
    return action_summary, task_summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    summarize(args.root)
