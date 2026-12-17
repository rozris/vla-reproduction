"""Supervised GPU child. Never a standalone entry point.

The sealed site allocation and process group come from the v2 coordinator.
Uses the existing fully pinned FOUR_PLAN model **adapter** only; episode
semantics, clocks, queue, storage and replay are v2, not a legacy sweep.
"""
from contextlib import nullcontext
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from time import perf_counter_ns as now
import uuid

from .base import (ROOT, check, checked, digest, locked, publish, read, sha)
from .engine import evaluate
from .hardware import guard
from .ledger import commit_record
from . import observation
from .plan import load
from tail_spec import FOUR_PLAN, task_identity


def profile_for(plan, rt, suite, model, index):
    from go_assets import profile
    from board_energy import settings
    ledger = rt["site"]["ledger"]
    check(sha(ledger['path'])==ledger['sha'],'ledger changed')
    entry = read(ledger['path'])['groups'][suite+'__'+model]
    check(digest(entry)==ledger['profiles'][suite+'__'+model], 'changed asset group')
    device = rt["site"]["devices"][str(index)]
    jobs = [j for j in plan['jobs'] if j['model']==model and j['suite']==suite]
    states = {f"{j['task']}/{j['trial']}":j['initial'] for j in jobs}
    info = dict(tasks=rt['site']['tasks'][suite], initial=states)
    p = profile(entry,"trials5",device,plan['revision'],rt['topology']['load'],ledger['sha'],info,FOUR_PLAN)
    # FOUR_PLAN's transport checks its own independent seed formula; run it on
    # the exact v2 UID set, not a fixed "trials5" list.
    p.update(scope="v2",seed=plan['config']['seed'],
             trial_seeds={f"{j['task']}/{j['trial']}":j['seed'] for j in jobs})
    if 'energy' in plan['config']['metrics']:
        p['energy'] = settings("on",int(plan['config'].get("energy_interval_ms",20)))
    check(sha(p['profile_file'])==p['profile_sha'], "profile drift")
    return p


def sample_device(device):
    from smoke import gpu, query
    idx = device["index"]
    gpu(device["uuid"],os.getpgrp(),index=idx)
    return dict(wall=now(),pids=query('--query-compute-apps=pid',index=idx).splitlines(),
                clocks_sm_mem_gpu_util_mem_mib=query(
                    '--query-gpu=clocks.sm,clocks.mem,utilization.gpu,memory.used',index=idx),
                host_load=list(os.getloadavg()))


def connect_trial(folder, ready, job, c, world, language, profile, trace_mode):
    from importlib.metadata import version
    from websockets.sync.client import connect
    from board_energy import record
    from tail_wire import Client, TIMEOUT, MAX_BYTES
    init = dict(identity=ready["identity"],seed=job["seed"],session=folder.name,language=language,
                suite=job['suite'],uid=f"{job['task']}/{job['trial']}")
    options = {"proxy":None} if int(version("websockets").split(".")[0])>=15 else {}
    with connect("ws://127.0.0.1:"+str(ready["port"]),open_timeout=15,close_timeout=5,
                 max_size=MAX_BYTES,compression=None,**options) as ws:
        # The existing transport saves full NPZ packets. For smaller trace
        # levels keep only their digests after verifying the packets in flight.
        with (nullcontext(folder) if trace_mode=='full' else TemporaryDirectory(dir=folder)) as work:
            client = Client(ws,Path(work),job["model"],init)
            warmup_obs = (world.warmup_capture() if isinstance(world, observation.Observer)
                          else world.capture())
            warm = []
            for rid in (-1,0):
                r = client(rid,warmup_obs)
                r.pop("actions")
                warm.append(r)
            publish(folder/"warmup.json",warm)
            if Path(work)!=folder:
                publish(folder/"handshake.json",read(Path(work)/"handshake.json"))
            with record(profile) as trace:
                events = evaluate(c,world.capture,client,world.apply,trace=trace_mode,timeout=2*TIMEOUT+10)
                if trace:
                    # Bracket the terminal and recovery windows; never extrapolate.
                    time.sleep(2*profile['energy']['interval_ms']/1000)
            for e in events:
                if e["event"] in ("install","drain"):
                    path = Path(work)/f"wire-{e['rid']}.npz"
                    check(sha(path)==e["evidence"]["sha256"],"wire hash")
            power = dict(trace=trace,other_processes=False) if trace else None
            return events,power


def execute(area, rt, plan, session, p, ready, job, condition):
    import pi_device
    import numpy as np
    from libero.libero import benchmark
    from beyond_eval.environment import create_libero_env
    from object_physics import ObjectWorld
    from physics import stabilize, digest as state_hash
    trial = area/"attempts"/uuid.uuid4().hex
    trial.mkdir()
    started = time.time_ns()
    attempt = dict(uid=job['uid'],attempt=trial.name,started_ns=started,worker=session.name)
    publish(trial/"attempt.json",locked(attempt))
    env,events = None,None
    dev = p['device']
    try:
        check(ready["proof"]["profile"]==digest(p) and p['model']==job['model'] and
              p['suite']==job['suite'], 'worker identity')
        name, t, i = job['suite'],job['task'],job['trial']
        suite = benchmark.get_benchmark_dict()[name](task_order_index=0)
        task = suite.get_task(t)
        check(task_identity(task,name)==p["tasks"][str(t)], "task drift")
        initial = suite.get_task_init_states(t)[i]
        check(state_hash(initial)==job['initial']==p["initial"][f"{t}/{i}"],"initial state drift")
        random.seed(job['seed'])
        np.random.seed(job['seed'])
        env,language = create_libero_env(task,resolution=256)
        check(language==p['tasks'][str(t)]['language'], 'instruction drift')
        native0 = stabilize(env,initial)
        world = ObjectWorld(env,condition['physics_ticks'])
        check(world.core.horizon>world.core.timestep+condition["budget"],'insufficient environment horizon')
        renderer = pi_device.active_display.current(world)
        source, delay = observation.settings(condition)
        diagnostic = (source, delay) != observation.DEFAULT
        if diagnostic:
            world = observation.Observer(world, native0, source, delay)
        del native0
        before = sample_device(dev)
        events,energy = connect_trial(trial,ready,job,condition,world,language,p,plan['config']['trace'])
        after = sample_device(dev)
        env.close()
        env = None
        if diagnostic:
            publish(trial/'observation.json', world.evidence(events))
        files = {f.name:sha(f) for f in trial.iterdir() if f.is_file()}
        wire = {str(e['rid']):e['evidence']['sha256'] for e in events if e['event'] in ('drain','install')}
        proof = locked(dict(uid=job['uid'],session=session.name,renderer=renderer,wire=wire,files=files,
                            before=before,after=after,profile=digest(p),ready=digest(ready),
                            round_id=session.parent.name))
        publish(trial/'evidence.json',proof)
        who = dict(index=dev['index'],uuid=dev['uuid'],logical_cuda=0,worker_id=session.name,
                   round_id=session.parent.name,topology=rt['topology'],evidence_sha=proof['sha256'])
        commit_record(area,rt,job,condition,events,who,trial.name,energy=energy)
    except BaseException as exc:
        terminal = next((x for x in events or [] if x['event']=='terminal'),{})
        if events:
            publish(trial/'rejected-events.json',locked(dict(events=events)))
        publish(trial/'invalid.json',locked(dict(attempt,category=type(exc).__name__,reason=str(exc),
                 terminal_success=terminal.get('success'), terminal_n=terminal.get('n'))))
        raise
    finally:
        if env is not None:
            env.close()


def claim(stage, blocks, worker, model):
    """mkdir is atomic across independent GPU supervisors on the shared filesystem."""
    for i,block in enumerate(blocks[model]):
        path = stage/'claims'/f'{model}-{i}'
        try:
            path.mkdir()
        except FileExistsError:
            continue
        publish(path/'owner.json',dict(worker=worker,uids=block))
        yield block


def main(session):
    import pi_device as hw
    from go_assets import ready_binding
    from priority_runner import lease_watch
    from run import start_model
    from slim_assets import binding
    check(os.environ.get("SPATIAL10_SUPERVISED")==str(os.getpid())==str(os.getpgrp()),
          "missing process group supervisor")
    stage = session.parent
    area = stage.parent.parent
    info = checked(stage/'round.json')
    check(info['parent_pid']==os.getppid() and session.name in info['workers'] and
          info['allocation']['approval'].endswith('/'+info['plan_sha'][:12]), 'unauthorized worker')
    end = info['allocation']['end']
    lease_watch(end-10)
    root = Path(info["root"])
    guard(root,info['allocation'])
    binding(full=False,source=True)
    plan = load(root, live=True)
    rt = checked(area/"runtime.json")
    check(plan['sha256']==info['plan_sha']==rt['plan_sha'] and rt["sha256"]==info["runtime_sha"],
          'campaign binding')
    worker = info['workers'][session.name]
    idx,model = worker['index'],worker['model']
    p = profile_for(plan,rt,info['suite'],model,idx)
    check(p['device']['uuid']==os.environ.get('CUDA_VISIBLE_DEVICES') and
          idx in rt['topology']['model_map'][model], 'wrong GPU')
    publish(session/'profile.json',p)
    hw.activate(p["device"])
    jobs = {j['uid']:j for j in plan['jobs']}
    conditions = plan['conditions']
    if info['async_phase']:
        seal = checked(area/'resolved.json')
        check(seal['sha256']==info['seal_sha'], 'resolution drift')
        conditions = seal['conditions']
    proc = None
    try:
        start = now()
        proc = start_model(session,p)
        until = min(end-60,time.time()+1200)
        while not (session/'ready.json').exists():
            check(not (stage/'abort').exists() and proc.poll() is None and time.time()<until,
                  "policy server startup failed")
            time.sleep(.25)
        ready = read(session/"ready.json")
        ready_binding(p,ready["proof"])
        check(ready['identity']==digest(ready['proof']), 'server token')
        publish(session/'loaded.json',locked(dict(model=model,start=start,end=now(),ready=digest(ready))))
        while not (stage/'evaluate').exists():
            check(not (stage/'abort').exists() and proc.poll() is None and time.time()<end-30, 'barrier cancelled')
            time.sleep(.1)
        completed = []
        for ids in claim(stage,info['blocks'],session.name,model):
            for uid in ids:
                check(not (stage/'abort').exists() and not (root/'STOP').exists()
                      and time.time()+120 < end and proc.poll() is None, 'STOP, expired or model down')
                j = jobs[uid]
                c = conditions[j['condition']]
                check(bool(c['L'])==info['async_phase'] and not (area/'ledger'/(uid+'.json')).exists(),
                      'duplicate or out-of-phase UID')
                execute(area,rt,plan,session,p,ready,j,c)
                completed.append(uid)
        publish(session/'completed.json',locked(dict(uids=completed,end=now())))
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
