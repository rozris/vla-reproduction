"""Read-only analysis. Never turns a missing UID into a successful or failed action."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean, pstdev
import tarfile
import tempfile

from .base import (ALL_SUITES, check, csvlist, decimal, dec, digest, ids, new_root, publish, read)
from .ledger import jobs_for, location, routed, scan
from .observation import settings, phase_ms
from .plan import load
from .timing import levels

TIMES = ('P_ns','V_ns','W_ns','first_wait_ns','later_wait_ns','G_over_V_per_s','G_over_W_per_s','Q','energy_j',
         'mean_age_p_ns','mean_effective_age_p_ns','mean_phase_adjusted_age_p_ns')


def avg(rows, key):
    values = [float(Fraction(x[key])) for x in rows if x.get(key) is not None]
    return mean(values) if values else None


def wilson(wins, valid):
    if not valid:
        return None
    z = 1.959963984540054
    p = wins/valid
    x = p+z*z/(2*valid)
    w = z*math.sqrt((p*(1-p)+z*z/(4*valid))/valid)
    d = 1+z*z/valid
    return [max(0,(x-w)/d),min(1,(x+w)/d)]


def denominator(rows):
    planned = len(rows)
    complete = [x for x in rows if x['valid']]
    valid = len(complete)
    wins = sum(x['success'] for x in complete)
    retries = [x for x in complete if x['attempts_before_valid']]
    originally_failed = [x for x in retries if x['prior_failure']]
    missing = planned-valid
    rejected = sum(bool(x['attempts_before_valid']) and not x['valid'] for x in rows)
    return dict(planned=planned,valid=valid,successes=wins,failures=valid-wins,missing=missing,
                unattempted_or_no_record=missing-rejected,unresolved_attempted=rejected,
                invalid_attempts=sum(x['invalid_attempts'] for x in rows),
                interrupted_or_running=sum(x['uncommitted'] for x in rows),
                retried_uids=len(retries),retry_successes=sum(x['success'] for x in retries),
                retry_after_observed_failure=len(originally_failed),
                failure_to_success=sum(x['success'] for x in originally_failed),
                strict_wait_rejections=sum(x['strict_wait_rejections'] for x in rows),
                complete=not missing,valid_sr=wins/valid if valid else None,
                sr=wins/planned if not missing else None,valid_wilson95=wilson(wins,valid),
                sr_planned_lower=wins/planned,sr_planned_upper=(wins+missing)/planned,
                sr_first_pass_floor=(wins-sum(x['success'] for x in retries))/planned)


def metrics(rows):
    wins = [x for x in rows if x['success']]
    return dict(denominator(rows), **{k:avg(wins,k) for k in TIMES},
                successful_energy_samples=sum(x.get('energy_j') is not None for x in wins),
                later_wait_episodes=sum(bool(x.get("later_wait_flag")) for x in rows))


def balanced(rows):
    valid_rates = [r['sr'] for r in rows if r['sr'] is not None]
    return dict(sr=mean(valid_rates) if valid_rates and len(valid_rates)==len(rows) else None,
                tasks=len(rows),zero_success_tasks=sum(not t["successes"] and t["complete"] for t in rows),
                incomplete_tasks=sum(not t['complete'] for t in rows),
                task_sr_std=pstdev(valid_rates) if valid_rates else None,
                **{k:avg(rows,k) for k in TIMES})


def summarize(rows):
    per_task = defaultdict(list)
    per_condition = defaultdict(list)
    for r in rows:
        per_task[(r['condition'],r['task'])].append(r)
        per_condition[r['condition']].append(r)
    by_condition = defaultdict(list)
    tasks, summary = [], []
    def key(row):
        return {k:row[k] for k in ('condition','suite','model','policy','requested_pct','L','C_ns','F_ns',
                'obs_source','obs_delay_actions','native_sensor_phase_ms','exploratory')}
    for (cid,t), items in per_task.items():
        task = dict(key(items[0]),task=t,**metrics(items))
        tasks.append(task)
        by_condition[cid].append(task)
    for cid,items in per_condition.items():
        summary.append({**key(items[0]),**denominator(items),**balanced(by_condition[cid])})
    return tasks,summary


def comparisons(rows, conditions, compare, pair_by):
    # Suite/model/initial state always remain part of the key, including for custom pairings.
    fields = csvlist(pair_by)
    check(set(fields)=={'task','trial','seed'} and len(fields)==3, 'pair-by requires task,trial,seed')
    by = defaultdict(lambda:defaultdict(dict))
    for r in rows:
        key = tuple(r[k] for k in fields)+(r['initial'],)
        cell = by[(r['suite'],r['model'])][r['condition']]
        check(key not in cell,'repeated sample')
        cell[key] = r
    pairs, deltas = [], []
    for (s,m),cells in by.items():
        for a,b in combinations(cells,2):
            ca,cb = conditions[a],conditions[b]
            same_method = (ca['recipe']==cb['recipe'] and ca['physics_ms']==cb['physics_ms']
                           and settings(ca)==settings(cb))
            if compare:
                if ca['policy']==compare[1] and cb['policy']==compare[0]:
                    a,b,ca,cb = b,a,cb,ca
                if [ca['policy'],cb['policy']]!=compare:
                    continue
            elif (not ca['L']) or (same_method and ca['L']>cb['L'] and cb['L']):
                a,b,ca,cb = b,a,cb,ca
            if ca['L'] and cb['L'] and ca['L']!=cb['L'] and not same_method:
                continue
            if not compare and ca['L']==cb['L'] and ca['policy']==cb['policy'] and len(cells)>32:
                continue
            match = cells[a].keys() & cells[b].keys()
            valid = [(cells[a][i],cells[b][i]) for i in sorted(match)
                     if cells[a][i]['valid'] and cells[b][i]['valid']]
            both = [(x,y) for x,y in valid if x["success"] and y["success"]]
            left = sum(x["success"] and not y["success"] for x,y in valid)
            right = sum(y["success"] and not x["success"] for x,y in valid)
            left_source,left_delay = settings(ca)
            right_source,right_delay = settings(cb)
            info = dict(suite=s,model=m,left=a,right=b,left_policy=ca['policy'],right_policy=cb['policy'],
                        left_p=ca["requested_pct"],right_p=cb["requested_pct"],same_method=same_method,
                        left_obs_source=left_source,right_obs_source=right_source,
                        left_obs_delay_actions=left_delay,right_obs_delay_actions=right_delay)
            for x,y in valid:
                pairs.append(dict(info, task=x['task'],trial=x['trial'],seed=x['seed'],initial=x['initial'],
                                  left_success=x['success'],right_success=y['success'],
                                  **{k:float(Fraction(x[k])-Fraction(y[k])) if x['success'] and y['success']
                                     else None for k in ('P_ns','V_ns','W_ns')}))
            diff = 100*(left-right)/len(valid) if valid else None
            complete = len(valid)==len(match)==len(cells[a])==len(cells[b])
            deltas.append(dict(info,planned=len(match),paired=len(valid),both_success=len(both),only_left=left,
                               only_right=right,neither=len(valid)-len(both)-left-right,complete=complete,
                               provisional_left_minus_right_pp=diff,left_minus_right_pp=diff if complete else None,
                               p10_minus_p50_pp=diff if complete and same_method and '10' in ca["requested_pct"]
                               and '50' in cb["requested_pct"] else None,
                               versus_sync_pp=diff if complete and not cb['L'] else None,
                               **{'both_delta_'+k:mean(float(Fraction(x[k])-Fraction(y[k])) for x,y in both)
                                  if both else None for k in ('P_ns','V_ns','W_ns')}))
    return pairs,deltas


def intervals(rows):
    by_round = defaultdict(list)
    for row in rows:
        if row['valid']:
            by_round[row['round_id']].append(row)
    for values in by_round.values():
        for row in values:
            a,b = row['start_ns'],row['end_ns']
            dur = sum(max(0,min(b,r['end_ns'])-max(a,r['start_ns']))
                      for r in values if r['gpu_index']!=row['gpu_index'])
            check(dur<=b-a, 'overlapping trials on one worker')
            row.update(peer_overlap_ns=dur,peer_fraction=dur/(b-a))


def document(root, options, *, brief=False):
    plan = load(root)
    topo = routed(plan, options)
    smoke = options.get('smoke',False)
    records,cal,rt,bad = scan(root,plan,topo,smoke,with_ages=not brief)
    conditions = cal['conditions'] if cal else plan['conditions']
    history = defaultdict(list)
    for event in sorted(bad,key=lambda x:x['started_ns']):
        history[event['uid']].append(event)
    rows, missing, invalid = [], [], []
    filters = {k:csvlist(options[k]) for k in ('suite','model','policy') if k in options}
    selected = {'task':ids(options['tasks'],9) if 'tasks' in options else range(10),
                'trial':ids(options['trials'],49) if 'trials' in options else range(50)}
    for j in jobs_for(plan,smoke):
        uid = j["uid"]
        c = conditions[j["condition"]]
        if any(j[k] not in v for k,v in selected.items()) or any(
                not set(c['aliases']).intersection(v) if k=='policy' else c[k] not in v
                for k,v in filters.items()):
            continue
        if 'overlap_pct' in options and not set(c['requested_pct']).intersection(
                decimal(dec(p,True)) for p in csvlist(options['overlap_pct'])):
            continue
        rec = records.get(uid)
        events = history[uid]
        uncommitted = sum(e['category']=='uncommitted' for e in events)
        source,delay = settings(c)
        row = dict(j,obs_source=source,obs_delay_actions=delay,native_sensor_phase_ms=phase_ms(source),
                   exploratory=c['exploratory'],policy=c['policy'],
                   requested_pct=c['requested_pct'],effective_pct=c['effective_pct'],
                   mean_age_p_ns=None,mean_effective_age_p_ns=None,mean_phase_adjusted_age_p_ns=None,
                   K=c['K'],L=c['L'],T=c['T'],C_ns=c['C_ns'],F_ns=c['F_ns'],R_ns=c.get('R_ns'),
                   valid=bool(rec),success=None,attempts_before_valid=len(events),
                   prior_failure=any(e.get('terminal_success') is False for e in events),
                   invalid_attempts=len(events)-uncommitted,uncommitted=uncommitted,
                   strict_wait_rejections=sum('strict:' in e['reason'] for e in events),
                   wait_policy=c['wait_policy'],energy_j=None)
        if rec:
            d = rec['device']
            row.update(rec['result'])
            if not brief:
                row.update(rec['ages'])
            row.update(gpu_uuid=d['uuid'],gpu_index=d['index'],worker_id=d['worker_id'],round_id=d['round_id'],
                       gpu_topology=topo['gpu_topology'],load=topo['load'],attempt=rec['attempt'])
            if rec.get('energy'):
                energy = rec['energy']
                row.update(energy_j=energy['energy_j'],counter_j=energy['counter_j'],
                           energy_error=energy['evaluation']['error'],energy_samples=energy['samples'])
        else:
            missing.append(j)
        invalid.extend(dict(e,final_success=row['success'],recovered=bool(rec)) for e in events)
        rows.append(row)
    check(rows, 'empty filter')
    coverage = dict(denominator(rows),topology=topo,smoke=smoke,calibrated=bool(cal),
                    runtime=rt['site']['runtime'] if rt else None,plan_sha=plan['sha256'])
    if brief:
        return coverage
    intervals(rows)
    task_rows,summary = summarize(rows)
    compare = csvlist(options['compare']) if 'compare' in options else None
    check(not compare or len(compare)==2, 'compare needs two methods')
    pairs,deltas = comparisons(rows,conditions,compare,options.get("pair_by","task,trial,seed"))
    grouped = defaultdict(list)
    for row in task_rows:
        c = conditions[row['condition']]
        category = 'Long' if c['suite']=='libero_10' else 'Short'
        key = (category,c['model'],c['policy'],c['L'],digest(c['recipe']),c['physics_ms'],c['fixed_ms'],
               c['multiplier'],c['quantize'],c['wait_policy'],*settings(c))
        grouped[key].append(row)
    groups = []
    for key, items in grouped.items():
        suites = sorted({x['suite'] for x in items})
        name = key[0] if key[0]=='Long' or len(suites)==3 else 'Short partial: '+','.join(suites)
        groups.append(dict(group=name,model=key[1],policy=key[2],L=key[3],suites=suites,
                           obs_source=key[-2],obs_delay_actions=key[-1],native_sensor_phase_ms=phase_ms(key[-2]),
                           exploratory=any(x['exploratory'] for x in items),
                           conditions=sorted({x['condition'] for x in items}),**balanced(items)))
    return dict(coverage=coverage,summary=summary,tasks=task_rows,groups=groups,trials=rows,missing=missing,
                invalid=invalid,pairs=pairs,comparisons=deltas,calibrations=cal['calibrations'] if cal else {},
                interpretation=dict(platform=('H100 NVL only' if rt['site']['runtime']=='H100' else
                                                rt['site']['runtime']) if rt else 'unmeasured',
                  axes='P physical, V virtual, W elapsed; ns. G: received by terminal, post-terminal separate.',
                  observation='Action means: age_p_ns=(n-submit.n)*F; effective_age_p_ns='
                              '(n-max(0,submit.n-delay))*F. Phase-adjusted estimate only: subtract '
                              'native_sensor_phase_ms (-2 ms for robosuite 1.4.1 native, 0 for scratch). '
                              'Nondefault observations are exploratory. Per-boundary sampling affects W.',
                  speed='G/V and G/W per second; Q=G*C/V dimensionless',
                  rates='sr only when complete; valid_sr provisional; Wilson interval for pooled valid trials',
                  times='success only; mean within task then task-equal, zero-success tasks excluded and counted',
                  energy='physical board J, first capture to terminal only; no Fig. 13 parity claim',
                  limitations='descriptive, not proof of author implementation or Figure 12/13 reproduction'))


def write(data, directory):
    publish(directory/'report.json',data)
    for name,rows in data.items():
        if not isinstance(rows,list):
            publish(directory/(name+'.json'),rows)
            continue
        with (directory/(name+'.csv')).open("x",newline='',encoding='utf-8') as f:
            headers = list(dict.fromkeys(k for r in rows for k in r))
            if headers:
                writer = csv.DictWriter(f,fieldnames=headers)
                writer.writeheader()
                for r in rows:
                    writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v
                                     for k,v in r.items()})


def export(root, data, output, archive=False):
    out = Path(output).expanduser().resolve()
    check(not out.is_relative_to(root.resolve()), 'report/export requires a separate output')
    if archive:
        check(not out.exists() and not out.is_symlink(),'output already exists')
        from .base import ROOT
        check(not out.is_relative_to(ROOT) and not any((p/'plan.json').exists() for p in out.parents),
              'output must be outside campaigns and source')
        with tempfile.TemporaryDirectory() as td:
            write(data,Path(td))
            with tarfile.open(out,'x:gz') as tf:
                for f in sorted(Path(td).iterdir()):
                    tf.add(f,arcname='vla2/'+f.name)
    else:
        write(data,new_root(out))
    return dict(coverage=data['coverage'],out=str(out))
