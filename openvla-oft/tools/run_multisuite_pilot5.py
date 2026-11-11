#!/usr/bin/env python3
"""Run 5-trial all-suite pilot, reusing first 5 episodes from audited 30-trial batches."""
import argparse
import csv
import json
import os
from pathlib import Path

import statistics
import sys
import time

# Direct script execution starts sys.path at tools/, not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beyond_eval.metrics import successful_task_mean, summarize_episodes

from run_multisuite_night import (SUITES, OVERLAPS, say, done, requirement,
                                  evaluate, wait_for_idle, csv_rows, overlap_name,
                                  save_csv, read_json)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-root',type=Path,default=Path('beyond_eval/results/multisuite_paper_scale'))
    p.add_argument('--root',type=Path,default=Path('beyond_eval/results/multisuite_pilot5'))
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--trials',type=int,default=5)
    p.add_argument('--sensor-latency-ms',type=float,default=2.)
    p.add_argument('--short-max-steps',type=int,default=3000)
    p.add_argument('--long-max-steps',type=int,default=5200)
    p.add_argument('--wait-idle',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.trials!=5: p.error('This script intentionally supports 5-trial pilot only')
    cwd=Path.cwd().resolve()
    src=(cwd/a.source_root).resolve()
    root=(cwd/a.root).resolve()
    if src==root: p.error('Source and destination must differ')
    if not (cwd/'beyond_eval/run_benchmark.py').exists(): p.error('Run in openvla-oft root')
    os.environ.setdefault('HF_HOME',str(Path.home()/'vla-reproduction/hf-cache'))
    os.environ.setdefault('MUJOCO_GL','osmesa')
    periods={}
    for suite in SUITES:
        meta=src/'calibration'/suite/'calibration_summary.json'
        if not meta.exists(): p.error(f'Missing calibrated RTT: {meta}')
        data=read_json(meta)
        periods[suite]={float(k):float(v) for k,v in data['periods_ms'].items()}
        for overlap in OVERLAPS:
            if overlap not in periods[suite]: p.error(f'Missing overlap {overlap} in {meta}')
    say(f'PLAN 4 suites x 10 tasks x 3 overlaps x 5 trials = 600; source={src}; destination={root}')
    if a.dry_run:
        for suite in SUITES:
            for overlap in OVERLAPS:
                print(f' {suite} overlap={overlap:.2f} period={periods[suite][overlap]:.3f}ms')
        return
    wait_for_idle(a.wait_idle)
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/'pilot_manifest.json'
    expected={'source_root':str(src),'seed':a.seed,'trials':a.trials,
              'short_max_steps':a.short_max_steps,'long_max_steps':a.long_max_steps,
              'sensor_latency_ms':a.sensor_latency_ms,'periods':{s:{str(k):v for k,v in periods[s].items()} for s in SUITES}}
    if manifest.exists() and read_json(manifest)!=expected:
        raise RuntimeError('Existing pilot manifest differs; use a new --root')
    manifest.write_text(json.dumps(expected,indent=2),encoding='utf8')
    rows=[]
    for task in range(10):
        for suite in SUITES:
            limit=a.long_max_steps if suite=='libero_10' else a.short_max_steps
            for overlap in OVERLAPS:
                old=src/'overlaps'/suite/overlap_name(overlap)/f'task_{task:02d}'
                new=root/'overlaps'/suite/overlap_name(overlap)/f'task_{task:02d}'
                old_req=requirement(suite,a,'async',overlap,periods[suite][overlap],limit,30,task)
                new_req=requirement(suite,a,'async',overlap,periods[suite][overlap],limit,5,task)
                if old.exists() and done(old,30,old_req):
                    # Deterministic subset: trials 0..4, no copying or modifying old traces.
                    source=old
                    records=[r for r in csv_rows(old/'episodes.csv') if int(r['trial'])<5]
                    if len(records)!=5: raise RuntimeError(f'Bad trial IDs in {old}')
                    say(f'REUSE audited 30-trial batch: {suite} p={overlap} task={task}, first 5 trials')
                else:
                    evaluate(new,suite,a,limit,'async',overlap,periods[suite][overlap],5,cwd,task_id=task)
                    source=new
                    records=csv_rows(new/'episodes.csv')
                    if len(records)!=5: raise RuntimeError(f'Incomplete pilot batch {new}')
                for r in records:
                    rows.append({'suite':suite,'task_id':task,'overlap':overlap,
                                 'trial':int(r['trial']),'success':r['success'],
                                 'virtual_task_sec':r.get('virtual_task_sec',''),
                                 'mean_staleness_ms':r.get('mean_staleness_ms',''),
                                 'stalled_control_opportunities':r.get('stalled_control_opportunities',''),
                                 'control_opportunities':r.get('control_opportunities',''),
                                 'host_wall_sec':r.get('host_wall_sec',''),
                                 'source':'reuse_30' if source==old else 'pilot_5',
                                 'source_dir':str(source)})
                save_csv(root/'pilot_episodes_index.csv',rows)
                say(f'PROGRESS {len(rows)}/600 episodes indexed')
    summary=[]
    for suite in SUITES:
        for overlap in OVERLAPS:
            subset=[r for r in rows if r['suite']==suite and r['overlap']==overlap]
            success=[r for r in subset if str(r['success']).lower() in ('true','1')]
            summary.append({'suite':suite,'overlap':overlap,'episodes':len(subset),
                            'successes':len(success),'success_rate_pct':summarize_episodes(subset)["success_rate_task_equal_pct"],
                            'avg_virtual_success_sec':successful_task_mean(subset, "virtual_task_sec"),
                            'reused_episodes':sum(r['source']=='reuse_30' for r in subset)})
    save_csv(root/'pilot_summary.csv',summary)
    say('ALL DONE: '+str(root/'pilot_summary.csv'))

if __name__=='__main__':
    main()
