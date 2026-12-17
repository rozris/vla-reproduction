"""Write-once campaigns, independent readback, calibration barriers and extensions."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import re

from .audit import replay
from . import observation
from .base import (GPU, VERSION, check, checked, compact, digest, locked, publish, read, sha)
from .dispatch import topology
from .plan import load, make, merge, save
from .timing import calibration, resolve


def routed(plan, options):
    cfg = plan['topology']
    override = options.get('gpus')
    slots = override if override is not None else cfg['gpus']
    changed = str(slots) != str(cfg['gpus'])
    return topology(list(cfg["model_map"]), slots, options.get('gpu_map',None if changed else
                    plan["config"].get("gpu_map")), options.get("load",None if changed else cfg["load"]),
                    options.get("dispatch_unit",cfg["dispatch_unit"]))


def location(root, plan, topo, smoke=False):
    if not smoke and topo == plan["topology"]:
        return root
    return root/("smoke" if smoke else "topologies")/digest(topo)


def jobs_for(plan, smoke):
    if not smoke:
        return plan["jobs"]
    # Same condition inventory; smallest matched set, never mixed with evaluation.
    selected = defaultdict(list)
    for j in plan["jobs"]:
        selected[j['condition']].append(j)
    small = []
    for rows in selected.values():
        first = min(x["trial"] for x in rows)
        per_task = {j['task']:j for j in rows if j["trial"]==first}
        keys = sorted(per_task,key=lambda t:(t not in (0,6),t))
        small.extend(per_task[t] for t in keys[:2])
    return small


def choose(plan, stage, smoke=False):
    jobs = jobs_for(plan,smoke)
    if smoke:
        check(stage is None, 'Smoke covers all conditions independently')
        return jobs
    if plan['config']['preset']=='long-pilot':
        check(stage in ('B','C','D'), 'specify --stage B, C or D')
        return [j for j in jobs if j['stage']<=stage]
    check(stage is None, '--stage is only valid for long-pilot')
    return jobs


def resolved(plan, topo, smoke, records, runtime):
    cals = dict(plan["calibration_inputs"])
    if plan.get('inherited') and not smoke:
        check(topo == plan['topology'], 'fixed parent R requires identical topology')
        cals = dict(plan['inherited']['calibrations'])
    for g, ref in list(cals.items()):
        if ref['topology'] != topo:
            # An explicit R is a requested control, not a newly measured R.
            # An imported file can be replayed only for the serial Smoke comparison
            # on the SAME physical allocation, never to calibrate a different run.
            reference = (smoke and ref['source'] in ('csv','file') and
                         dict(ref['topology'],load=topo['load'])==topo)
            check(reference or ref['source'] in ('rtt_ms','rtt_table'),
                  'cannot reuse calibration across topologies')
            cals[g] = locked(dict({k:v for k,v in ref.items() if k not in ('topology','sha256')},
                                  topology=topo,explicit_reference=True,source_topology=ref['topology']))
    by_group = defaultdict(dict)
    for j in jobs_for(plan,smoke):
        c = plan["conditions"][j['condition']]
        g = c['group']
        if not c["L"] and g in plan['auto_groups'] and g not in cals:
            check(j['uid'] in records, 'synchronous phase incomplete: '+g)
            by_group[g][j["uid"]] = records[j["uid"]]["result"]["max_rtt_ns"]
    for g, values in by_group.items():
        cals[g] = calibration(values, g, topo, "auto", scope="smoke" if smoke else "study")
    check(set(plan['auto_groups']) <= set(cals), 'missing synchronous calibration group')
    conditions = {}
    for cid,c in plan["conditions"].items():
        conditions[cid] = resolve(c,cals.get(c['group']) if c['fixed_ms'] is None else None)
        check(conditions[cid]['status']=='resolved','pending condition')
    return locked(dict(plan_sha=plan['sha256'],runtime_sha=runtime["sha256"],smoke=smoke,
                       gpu_topology=topo['gpu_topology'],gpu_uuids=topo['gpu_uuids'],topology=topo,
                       calibrations=cals,conditions=conditions))


def scope(root, plan, topo, smoke, site):
    area = location(root, plan, topo, smoke)
    check(not area.is_symlink() and area.resolve().is_relative_to(root.resolve()), 'unsafe scope')
    area.mkdir(parents=True,exist_ok=True)
    state = locked(dict(plan_sha=plan['sha256'],smoke=smoke,topology=topo,site=site))
    marker = area/'runtime.json'
    if not marker.exists():
        publish(marker,state)
    check(checked(marker)==state, 'runtime changed; refusing resume')
    for name in ('ledger','attempts','rounds'):
        check(not (area/name).is_symlink(),"linked output folder")
        (area/name).mkdir(exist_ok=True)
    return area,state


def seal(area, plan, topo, smoke, records, runtime):
    value = resolved(plan,topo,smoke,records,runtime)
    path = area/'resolved.json'
    if not path.exists():
        publish(path,value)
    check(checked(path)==value,'calibration seal mismatch')
    return value


def energy_summary(proof, events, rt, idx):
    if not proof:
        return None
    from board_energy import verify_trace, window
    trace = proof["trace"]
    device = rt['site']['devices'][str(idx)]
    check(trace['device']==device, 'bad energy device')
    verify_trace(dict(device=device, energy=trace["config"]), trace)
    check(proof["other_processes"] is False and trace['config']['mode']=='on', 'foreign GPU process or off')
    start = events[0]["wall"]
    end, = [x["wall"] for x in events if x["event"]=='terminal']
    closed = events[-1]["wall"]
    evaluation = window(trace,start,end)
    return dict(energy_j=evaluation['energy_j'], counter_j=evaluation['counter_j'], unit='J',
                method=trace['config']['method'], samples=len(trace['samples']),
                missing_samples=sum(x['power_w'] is None for x in trace['samples']),
                other_processes=proof['other_processes'], gpu_uuid=device['uuid'],
                evaluation=evaluation, drain=window(trace,end,closed) if closed>end else None)


def commit_record(area, rt, job, condition, events, who, attempt, *, energy=None):
    result = replay(condition,events)
    power = energy_summary(energy,events,rt,who['index'])
    payload = locked(dict(job=job, condition_sha=digest(condition), runtime_sha=rt["sha256"],
                          device=who, events=events, result=result, attempt=attempt, energy_proof=energy,
                          energy=power))
    publish(area/'ledger'/(job['uid']+'.json'),payload)
    return payload


def verify_record(area, plan, rt, record, job, condition):
    dev = record['device']
    i = dev['index']
    topo = rt['topology']
    check(record['job']==job and job['uid']==record['job']['uid']
          and record['runtime_sha']==rt['sha256'] and record['condition_sha']==digest(condition),
          'trial identity/condition drift')
    check(i in topo['model_map'][job['model']] and dev['uuid']==GPU[i][0] and
          dev['logical_cuda']==0 and dev['worker_id'] and dev['topology']==topo, 'wrong worker')
    check(record["result"]==replay(condition,record["events"]), "result diverges from independent audit")
    check(bool(record['energy_proof'])==('energy' in plan['config']['metrics']), 'unexpected energy mode')
    check(record['energy']==energy_summary(record['energy_proof'], record['events'],rt,i), 'energy mismatch')
    if rt['site']['runtime']=='H100':
        check(re.fullmatch('[0-9a-f]{32}',record['attempt']), 'attempt identity')
        trial = area/'attempts'/record['attempt']
        proof = checked(trial/'evidence.json')
        check(proof['sha256']==dev['evidence_sha'] and proof['uid']==job['uid']
              and proof['renderer']['uuid']==dev['uuid'] and proof['renderer']['current']
              and proof['session']==dev['worker_id'], 'missing simulation proof')
        check(re.fullmatch(r'[0-9a-f]{32}',dev['round_id']) and
              re.fullmatch(r'g[01]-(?:openvla_oft|pi05)-[0-9a-f]{32}',dev['worker_id']),
              'bad round/worker identity')
        stage = area/'rounds'/dev['round_id']
        session = stage/dev['worker_id']
        rd = checked(stage/'round.json')
        worker = rd['workers'][dev['worker_id']]
        check(rd['runtime_sha']==rt['sha256'] and rd['plan_sha']==plan['sha256'] and
              worker['index']==i and worker['model']==job['model'] and rd['suite']==job['suite']
              and any(job['uid'] in block for block in rd['blocks'][job['model']]), 'wrong round')
        profile = read(session/'profile.json')
        ready = read(session/'ready.json')
        check(digest(profile)==proof['profile']==ready['proof']['profile'] and
              digest(ready)==proof['ready']==checked(session/'loaded.json')['ready'] and
              profile['device']==rt['site']['devices'][str(i)] and
              profile['trial_seeds'][f"{job['task']}/{job['trial']}"]==job['seed'] and
              ready['identity']==digest(ready['proof']), 'model or server evidence drift')
        from go_assets import ready_binding
        ready_binding(profile,ready['proof'])
        verify_trial_files(trial, proof, condition, record['events'])


def verify_trial_files(trial, proof, condition, events):
    source, delay = observation.settings(condition)
    diagnostic = (source, delay) != observation.DEFAULT
    sidecar = trial/'observation.json'
    check((sidecar.name in proof['files']) == diagnostic and
          sidecar.is_file() == diagnostic and not sidecar.is_symlink(),
          'missing, linked or unexpected observation evidence')
    for name, expected in proof['files'].items():
        check(Path(name).name==name and sha(trial/name)==expected, 'trial file drift: '+name)
    if diagnostic:
        observation.verify_log(read(sidecar), source, delay, events)
    check(all(x['evidence']['sha256']==proof['wire'][str(x['rid'])]
              for x in events if x['event'] in ('install','drain')), 'wire receipt mismatch')


def scan(root, plan, topo, smoke=False, *, seen=(), with_ages=False):
    """Recompute the synchronous seal before trusting any asynchronous UID."""
    root = root.resolve()
    check(root not in seen, 'cyclic parent chain')
    area = location(root,plan,topo,smoke)
    check(not area.is_symlink() and area.resolve().is_relative_to(root), 'linked scope')
    marker = area/'runtime.json'
    rt = checked(marker) if marker.exists() else None
    if rt:
        check(rt['topology']==topo and rt['plan_sha']==plan['sha256'] and rt['smoke']==smoke,
              'runtime identity mismatch')
    records = {}
    ref = plan.get("inherited")
    if ref and not smoke:
        check(topo==plan['topology'], 'cannot switch topology with retained calibration')
        parent = Path(ref['root'])
        other = load(parent)
        check(other['sha256']==ref['plan_sha'], 'parent changed')
        saved,cal,prt,parent_invalid = scan(parent,other,topo,seen=(*seen,root),
                                           with_ages=with_ages)
        check(cal and cal['sha256']==ref['resolved_sha'] and (not rt or rt['site']==prt['site']),
              'parent calibration or host changed')
        for uid,pin in ref['receipts'].items():
            check(uid in saved and saved[uid]['sha256']==pin,'parent receipt changed')
            records[uid] = saved[uid]
    jobs = {j['uid']:j for j in jobs_for(plan,smoke)}
    paths = {f.stem:f for f in (area/"ledger").glob("*.json")}
    check(set(paths)<=set(jobs) and not set(paths).intersection(records), 'foreign or repeated trial')
    check(rt or not paths, 'missing runtime marker')
    for async_only in (False,True):
        if async_only:
            path = area/'resolved.json'
            cal = checked(path) if path.exists() else None
            if cal:
                check(rt and cal==resolved(plan,topo,smoke,records,rt),'calibration or synchronous evidence changed')
        for uid,path in paths.items():
            j = jobs[uid]
            c = plan['conditions'][j['condition']]
            if bool(c['L']) != async_only:
                continue
            if async_only:
                check(cal, 'completed asynchronous trial without resolution seal')
                c = cal['conditions'][j['condition']]
            rec = checked(path)
            verify_record(area,plan,rt,rec,j,c)
            records[uid] = {k:v for k,v in rec.items() if k not in ('events','energy_proof')}
            if with_ages:
                # Read-only projection, not part of the signed result or replay contract.
                records[uid]['ages'] = observation.age_summary(c, rec['events'])
    invalid = []
    committed = {r["attempt"] for r in records.values()}
    for f in sorted((area/'attempts').glob('*/attempt.json')):
        attempt = checked(f)
        check(attempt['attempt']==f.parent.name and attempt['uid'] in jobs, "unknown attempt")
        bad = f.parent/'invalid.json'
        if bad.exists():
            row = checked(bad)
            check(all(row[k]==attempt[k] for k in ('attempt','uid','started_ns')), 'changed invalid attempt')
            invalid.append(row)
        elif f.parent.name not in committed:
            invalid.append(dict(attempt, category='uncommitted',
                                reason='in progress, interrupted or no receipt',terminal_success=None))
    if ref and not smoke:
        invalid.extend(x for x in parent_invalid if x['uid'] in ref['receipts'])
    return records,cal,rt,invalid


def extend(parent, out, overrides, keep=False):
    parent = parent.resolve()
    source = load(parent,live=True)
    cfg = merge(source['config'], overrides)
    if {'overlap_pct','lead_actions','all_leads'}.intersection(overrides):
        if source['config']['preset']=='long-pilot':
            cfg['preset']='custom'
        if 'overlap_pct' in overrides and not {'lead_actions','all_leads'}.intersection(source['config']):
            from .base import csvlist
            cfg['overlap_pct'] = list(dict.fromkeys(
                csvlist(source['config'].get('overlap_pct','10,25,50'))+csvlist(overrides['overlap_pct'])))
    child = make(cfg,recipes=source['recipes'],frozen_sources=source['calibration_inputs'])
    check(child['pins']==source['pins'] and child['ledger']==source['ledger'], 'different assets')
    info = dict(root=str(parent),plan_sha=source["sha256"])
    child.pop('sha256')
    child['parent'] = dict(info,calibration='keep' if keep else 'recompute')
    n = 0
    if keep:
        check(child['topology']==source['topology'], 'topology changed')
        rows, cal, _, _ = scan(parent,source,source['topology'])
        check(cal, 'no sealed parent calibration')
        receipts = {}
        for j in child["jobs"]:
            row = rows.get(j['uid'])
            if row:
                check(row['job']==j or all(row['job'][k]==j[k] for k in j if k!='stage'),
                      'different seed or initial state')
                receipts[j['uid']] = row['sha256']
        n = len(receipts)
        child['inherited'] = dict(info,calibrations=cal['calibrations'],
                                  resolved_sha=cal['sha256'],receipts=receipts)
    return dict(save(locked(child),out),reused=n,remaining=len(child["jobs"])-n)
