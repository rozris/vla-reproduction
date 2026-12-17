"""Campaign coordinator. No implicit transition from preview or Smoke to study."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import fcntl
import os
from pathlib import Path
import sys
import time
import uuid

from .base import HERE, ROOT, check, checked, digest, locked, publish, read, sha
from .dispatch import units
from .hardware import authorize, exclusive, guard, preflight
from .ledger import choose, jobs_for, location, routed, scan, scope, seal
from .plan import load


def allocation_round(root, area, rt, plan, cal, suite, jobs, participants, asynchronous, allocation):
    import pi_device as hw
    from smoke import supervise
    if rt['site']['runtime']=='H100':
        from go_assets import inspect_group
        from tail_spec import FOUR_PLAN
        ledger = rt['site']['ledger']
        check(sha(ledger['path'])==ledger['sha'], 'model ledger changed before launch')
        groups = read(ledger['path'])['groups']
        for model in sorted({m for i,m in participants}):
            entry = groups[suite+'__'+model]
            check(inspect_group(suite,model,entry,FOUR_PLAN)==entry, 'model changed after preflight')
    stage = area/'rounds'/uuid.uuid4().hex
    stage.mkdir()
    (stage/'claims').mkdir()
    workers = {f'g{i}-{m}-{stage.name}':dict(index=i,model=m) for i,m in participants}
    blocks = {m:[[j['uid'] for j in b] for b in units([j for j in jobs if j['model']==m],
               rt['topology']['dispatch_unit'])] for i,m in participants}
    check(sorted(j['uid'] for j in jobs)==sorted(u for b in blocks.values() for a in b for u in a),
          'round omitted work')
    info = locked(dict(root=str(root),plan_sha=plan['sha256'],parent_pid=os.getpid(),runtime_sha=rt['sha256'],
                       seal_sha=cal['sha256'] if asynchronous else None,async_phase=asynchronous,
                       suite=suite,blocks=blocks,workers=workers,allocation=allocation))
    publish(stage/'round.json',info)

    def launch(name):
        p = stage/name
        p.mkdir()
        dev = rt['site']['devices'][str(workers[name]['index'])]
        env = dict(os.environ,**hw.environment(dev,p),MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',
                   PYTHONDONTWRITEBYTECODE='1',MEASUREMENT_PHASE=f'v2/{suite}/{name}')
        env.pop('MUJOCO_EGL_DEVICE_ID',None)
        env['PYTHONPATH'] = os.pathsep.join(map(str,(HERE,ROOT/'openvla-oft',ROOT/'LIBERO')))
        supervise([sys.executable,'-B','-m','vla2.worker',str(p)],env,dev['uuid'],root,
                  allocation['reserve'],allocation['end']-time.time()-45,allocation['cap'],device=dev)
    guard(root,allocation)
    success = False
    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        pending = {n:pool.submit(launch,n) for n in workers}
        try:
            start = time.perf_counter_ns()
            released = False
            last = 0
            while not all(f.done() for f in pending.values()):
                for f in pending.values():
                    if f.done():
                        f.result()
                if time.monotonic()-last>=2:
                    guard(root,allocation)
                    check(checked(stage/'round.json')==info and checked(root/'plan.json')==plan and
                          checked(area/'runtime.json')==rt,'campaign changed while active')
                    if asynchronous:
                        check(checked(area/'resolved.json')==cal,'resolution changed while active')
                    last = time.monotonic()
                if not released and all((stage/n/'loaded.json').exists() for n in pending):
                    for n in pending:
                        check(checked(stage/n/'loaded.json')['model']==workers[n]['model'], 'model barrier')
                    publish(stage/'evaluate',dict(wall=time.perf_counter_ns()))
                    released = True
                time.sleep(.15)
            completed = []
            for n,f in pending.items():
                f.result()
                completed.extend(checked(stage/n/'completed.json')['uids'])
            check(released and sorted(completed)==sorted(j['uid'] for j in jobs), 'incomplete worker round')
            success = True
        finally:
            if not success:
                (stage/'abort').touch()
            publish(stage/'end.json',locked(dict(success=success,start=start,end=time.perf_counter_ns(),
                                                round_sha=info['sha256'])))
    guard(root,allocation)


def batches(topo, jobs):
    """Serial executes on each assigned physical device, never parallel on a single GPU."""
    for s in dict.fromkeys(j["suite"] for j in jobs):
        rows = [j for j in jobs if j['suite']==s]
        if topo['load']=='dual':
            yield s,rows,[(i,m) for m,devices in topo['model_map'].items() for i in devices]
        else:
            for m,devices in topo['model_map'].items():
                blocks = units([j for j in rows if j['model']==m],topo['dispatch_unit'])
                for off,i in enumerate(devices):
                    subset = [j for block in blocks[off::len(devices)] for j in block]
                    if subset:
                        yield s,subset,[(i,m)]


def validate_rounds(area, records):
    paths = sorted((area/'rounds').glob('*/round.json'))
    check(paths, 'missing Smoke rounds')
    all_seen = set()
    for path in paths:
        rd = checked(path)
        end = checked(path.parent/'end.json')
        check(end['success'] and end['round_sha']==rd['sha256'], 'failed or changed Smoke round')
        seen = []
        for worker in rd['workers']:
            seen.extend(checked(path.parent/worker/'completed.json')['uids'])
        check(len(set(seen))==len(seen) and set(seen)<=records.keys() and
              sorted(seen)==sorted(u for b in rd['blocks'].values() for a in b for u in a),
              'bad completed worker set')
        check(all_seen.isdisjoint(seen), 'duplicate Smoke uid across rounds')
        all_seen.update(seen)
    check(all_seen == records.keys(), 'unmatched Smoke round uids')


def smoke_gate(root,plan,topo,site):
    """Re-open and re-audit raw evidence; a sentinel file is never sufficient."""
    review = {}
    for mode in (['serial','dual'] if topo['load']=='dual' else ['serial']):
        target = dict(topo,load=mode)
        area = location(root,plan,target,True)
        records,cal,rt,invalid = scan(root,plan,target,True)
        check(cal and rt['site']==site and not invalid and len(records)==len(jobs_for(plan,True)),
              'missing or invalid '+mode+' Smoke; run smoke for the same allocation')
        validate_rounds(area,records)
        if mode=='dual':
            for suite in {r['job']['suite'] for r in records.values()}:
                peers = [r for r in records.values() if r['job']['suite']==suite]
                check(any(a['device']['index']!=b['device']['index'] and
                          a['device']['round_id']==b['device']['round_id'] and
                          max(a['result']['start_ns'],b['result']['start_ns']) <
                          min(a['result']['end_ns'],b['result']['end_ns']) for a in peers for b in peers),
                      'no actual cross-GPU evaluation overlap in Smoke: '+suite)
        review[mode] = dict(valid=len(records),calibration={k:v['R_ns'] for k,v in cal['calibrations'].items()},
                            seal=cal['sha256'])
    return review


def perform(root, plan, topo, *, smoke, stage, dry_run):
    jobs = choose(plan,stage,smoke)
    records,cal,rt,invalid = scan(root,plan,topo,smoke)
    pending = [j for j in jobs if j['uid'] not in records]
    unmet = [j for j in pending if stage and j['stage']<stage]
    action = 'smoke-'+topo["load"] if smoke else 'run-'+(stage or 'all')
    details = dict(action=action,topology=topo,scope=len(jobs),pending=len(pending),
                   previous_stage_missing=len(unmet),invalid_attempts=len(invalid),dry_run=dry_run,
                   automatic_resume=True,calibration_sealed=bool(cal),allocation_checked=False,
                   requires_smoke=[] if smoke else (['serial','dual'] if topo['load']=='dual' else ['serial']))
    if dry_run:
        return details
    check(not unmet, 'finish earlier stages before advancing')
    if not pending and cal:
        return dict(details,valid=len(jobs))
    with exclusive(root,topo):
        site = preflight(plan,topo,root)
        details['review'] = {} if smoke else smoke_gate(root,plan,topo,site)
        print(details, file=sys.stderr)
        allocation = authorize(plan,topo,root,action,len(pending))
        guard(root,allocation)
        area, rt = scope(root,plan,topo,smoke,site)
        for asynchronous in [False,True]:
            work = [j for j in pending if bool(plan['conditions'][j['condition']]['L'])==asynchronous]
            for suite, batch, participants in batches(topo,work):
                allocation_round(root,area,rt,plan,cal,suite,batch,participants,asynchronous,allocation)
            records,_,_,invalid = scan(root,plan,topo,smoke)
            check(all(j['uid'] in records for j in work),'uncommitted jobs')
            if not asynchronous:
                cal = seal(area,plan,topo,smoke,records,rt)
                print('R_ns:',{g:x['R_ns'] for g,x in cal['calibrations'].items()},file=sys.stderr)
        guard(root,allocation)
        return dict(details,allocation_checked=True,pending=0,valid=len(jobs),invalid_attempts=len(invalid),
                    calibration_sealed=True)


def run(root, options, smoke=False):
    root = root.resolve()
    dry = options.get("dry_run",False)
    plan = load(root,live=not dry)
    modes = options['load'].split(',') if 'load' in options else [plan['topology']['load']]
    if 'load' not in options and options.get('gpus') in ('0','1'):
        modes = ['serial']
    check(len(set(modes))==len(modes) and (smoke or len(modes)==1),'use multiple loads only with smoke')
    result = []
    path = root/'v2-run.lock'
    check(not path.is_symlink(),'linked lock')
    from contextlib import nullcontext
    with (nullcontext(None) if dry else path.open('a')) as lock:
        if lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            check(load(root,live=True)==plan,'changed plan')
        with redirect_stdout(sys.stderr):
            for mode in modes:
                topo = routed(plan,dict(options,load=mode))
                result.append(perform(root,plan,topo,smoke=smoke,stage=options.get('stage'),dry_run=dry))
    return result
