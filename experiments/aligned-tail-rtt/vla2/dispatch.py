"""One worker per visible physical UUID. Dynamic dispatch uses an atomic task queue."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from threading import Barrier

from .base import GPU, K, check, csvlist, integer


def topology(models, gpus='both', gpu_map=None, load=None, dispatch_unit='task'):
    check(set(models) <= set(K) and models, 'no runnable model')
    gpus = str(gpus)
    check(gpus in ('0','1','both') and dispatch_unit in ('task','condition'), 'invalid GPUs / dispatch unit')
    device_ids = [0,1] if gpus == 'both' else [int(gpus)]
    load = load or ('dual' if len(device_ids) == 2 else 'serial')
    check(load in ('serial','dual') and (len(device_ids) == 2 or load == 'serial'), 'dual needs two GPUs')
    assigned = {}
    if gpu_map is not None:
        for item in csvlist(gpu_map):
            model, idx = item.split('=')
            check(model not in assigned and model in models, 'invalid GPU map key')
            assigned[model] = [integer(idx, 0, 1)]
        check(set(assigned) == set(models) and
              set(x for a in assigned.values() for x in a) == set(device_ids), 'GPU map conflicts with selection')
    elif len(models) == 2 and gpus == 'both':
        assigned = {m:[i] for i,m in enumerate(K)}
    else:
        assigned = {m:device_ids for m in models}
    tag = ('single_gpu'+gpus if len(device_ids) == 1 else
           ('dual_hetero' if len(models) == 2 else 'dual_homo'))
    return dict(gpu_topology=tag, gpus=gpus, model_map=assigned, load=load,
                gpu_uuids=[GPU[i][0] for i in device_ids], dispatch_unit=dispatch_unit,
                devices=[dict(index=i, uuid=GPU[i][0], pci=GPU[i][1], logical_cuda=0) for i in device_ids])


def units(jobs, unit):
    bundles = OrderedDict()
    seen = set()
    for job in jobs:
        check(job['uid'] not in seen, "duplicate job")
        seen.add(job["uid"])
        key = (job['condition'], job['task'] if unit == 'task' else None)
        bundles.setdefault(key, []).append(job)
    return list(bundles.values())


def dispatch(topo, jobs, worker):
    """CPU exerciser. worker receives (physical index, model, immutable task block).
    Production processes use the same units and atomic filesystem claims instead.
    """
    queues = {}
    for model, devices in topo['model_map'].items():
        q = Queue()
        for block in units([j for j in jobs if j['model']==model], topo['dispatch_unit']):
            q.put(block)
        queues[model] = q
    participants = [(i,m) for m,devices in topo['model_map'].items() for i in devices]
    gate = Barrier(len(participants))
    def consume(idx, model):
        if topo['load'] == 'dual':
            gate.wait(timeout=10)
        while True:
            try:
                block = queues[model].get_nowait()
            except Empty:
                return
            worker(idx, model, block)
    if topo['load'] == 'serial':
        for i,m in participants:
            consume(i, m)
    else:
        with ThreadPoolExecutor(max_workers=len(participants)) as pool:
            fs = [pool.submit(consume, i, m) for i,m in participants]
            for f in fs:
                f.result()
