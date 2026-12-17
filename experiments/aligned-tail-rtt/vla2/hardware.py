"""Read-only host inspection and fail-closed laboratory allocation checks."""
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .base import (GPU, ROOT, check, digest, integer, read, sha)
from tail_spec import FOUR_PLAN, go_tasks

BASE = Path.home()/"vla-reproduction"
RUNS = BASE/"h100-runs"
SIM = BASE/".venv-libero-h100/bin/python"
CONFIG = ROOT/".slim-runtime/libero-config"
sys.path.insert(1,str(ROOT/"tools/h100"))


def discover_ledger(explicit=None, required=True):
    from slim import path_ledger
    from slim_assets import ContractError
    try:
        p,h = path_ledger(explicit)
        doc = read(p)
        return dict(path=str(p), sha=h, profiles={k:digest(v) for k,v in doc["groups"].items()})
    except (OSError, ValueError, ContractError):
        if required:
            raise
        return None


def doctor(assets=None, energy=False):
    from slim_assets import binding
    report = {}
    def probe(key, test, fix):
        try:
            report[key] = dict(ok=True, value=test())
        except Exception as e:
            report[key] = dict(ok=False, reason=str(e), fix=fix)

    def runtime():
        check(SIM.is_file() and Path(sys.executable).absolute()==SIM.absolute(), str(SIM))
        check(os.environ.get("LIBERO_CONFIG_PATH")==str(CONFIG)
              and os.environ.get('HF_HUB_OFFLINE')=='1' and sys.dont_write_bytecode,
              "LIBERO_CONFIG_PATH, HF_HUB_OFFLINE, PYTHONDONTWRITEBYTECODE")
        return str(SIM)

    probe('simulator',runtime, 'restore ~/vla-reproduction/.venv-libero-h100; run via vla.sh')
    probe('slim',lambda:binding(source=True),'python3 tools/h100/slim.py bind (dedicated config required)')
    probe('ledger',lambda:discover_ledger(assets),'specify --assets /absolute/approved/assets.json')
    probe('clean',clean,'use a clean checkout of the same commit')
    probe('capacity',lambda:shutil.disk_usage(RUNS).free, 'check ~/vla-reproduction/h100-runs and quota')
    for i in GPU:
        probe('gpu'+str(i),lambda:device(i,energy),'verify UUID, PCI, H100 NVL, nvidia-smi and NVML')
    return dict(ready=all(x["ok"] for x in report.values()), checks=report,
                note='advisory; complete checkpoint/venv rehash and allocation checks repeat before execution')


def device(i, energy=False):
    import pi_device as hw
    from unified_design import GPU as registered
    check(registered == GPU, "site registry changed")
    uid,bus = GPU[i]
    d = hw.discover(i,uid)
    check(d["pci"]==bus, "wrong PCI assignment")
    if energy:
        from board_energy import Board
        board = Board(d)
        try:
            check(board.power()>0,'power samples unavailable')
        finally:
            board.close()
    return d


def clean():
    check(not subprocess.check_output(['git','-C',ROOT,'status','--porcelain']), 'dirty checkout')
    return True


def preflight(plan, topo, root):
    from slim_assets import binding
    from go_assets import check_all
    from .base import STATES
    clean()
    check(root.parent==RUNS.resolve() and root == root.resolve(), 'expected a direct new child of h100-runs')
    check(SIM.is_file() and Path(sys.executable).absolute()==SIM.absolute(), 'use the simulator venv via vla.sh')
    receipt = binding(full=True,source=True)
    ledger = discover_ledger(plan["config"].get('assets'))
    check(plan["ledger"]==ledger, 'missing or changed ledger; prepare a new plan on the enrolled H100')
    entries, errors = check_all(Path(ledger["path"]), None, layout=FOUR_PLAN)
    check(not errors and all(digest(val)==ledger['profiles'][key] for key,val in entries.items()),
          'checkpoint, freeze or model ledger failed: '+str(errors))
    check(sha(ledger['path'])==ledger['sha'], 'ledger changed during audit')
    suites = {j['suite'] for j in plan["jobs"]}
    tasks = {}
    for suite in suites:
        data = go_tasks(suite,"trials5",FOUR_PLAN)
        check(digest(data)==read(ROOT/"repro/assets.lock.json")['task_digests'][suite], 'pinned task mismatch')
        tasks[suite] = data["tasks"]
        from libero.libero import benchmark
        from physics import digest as state_hash
        bench = benchmark.get_benchmark_dict()[suite](task_order_index=0)
        for t in sorted({j['task'] for j in plan['jobs'] if j['suite']==suite}):
            states = [state_hash(x) for x in bench.get_task_init_states(t)]
            check(states == STATES[suite][t], 'initial-state inventory drift')
    devices = {str(d['index']):device(d['index'],'energy' in plan["config"]["metrics"]) for d in topo['devices']}
    return dict(runtime='H100', binding=receipt, ledger=ledger, devices=devices, tasks=tasks)


@contextmanager
def exclusive(root, topology):
    import pi_device as hw
    with ExitStack() as stack:
        for d in topology['devices']:
            i = d['index']
            path = RUNS/f'.pi-k8-{i}.lock'
            check(not path.is_symlink(),'invalid allocation lock')
            lock = stack.enter_context(path.open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            hw.oft_active(RUNS,device(i))
        yield


def authorize(plan, topo, root, action, count):
    """Always require a fresh interactive approval. No command-line bypass."""
    from smoke import disk_bytes
    check(sys.stdin.isatty() and sys.stderr.isatty(), "interactive terminal and laboratory approval required")
    used = disk_bytes(root)
    free = shutil.disk_usage(root).free
    print(f"{action}: {count} trials; {topo}; plan={plan['sha256']}; "
          f"used={used}, free={free} bytes", file=sys.stderr)
    for cmd in (['df','-i',str(root)], ['quota','-s'],
                ['nvidia-smi','--query-gpu=index,uuid,pci.bus_id,memory.free,utilization.gpu,clocks.sm',
                 '--format=csv']):
        if shutil.which(cmd[0]):
            subprocess.run(cmd,check=cmd[0]!='quota',stdout=sys.stderr)
        else:
            print(cmd[0], 'unavailable: confirm site limits manually', file=sys.stderr)
    timezone_jst = timezone(timedelta(hours=9))
    default = (datetime.now(timezone_jst)+timedelta(hours=24)).isoformat(timespec='seconds')
    def ask(prompt):
        print(prompt,end=' > ',flush=True,file=sys.stderr)
        return input().strip()
    end = datetime.fromisoformat(ask(f"承認期限 ISO8601 [空欄={default}]") or default)
    check(end.utcoffset() is not None and end.timestamp()>time.time()+240,'deadline invalid or too soon')
    cap,total,reserve = [int(x) for x in ask('承認済 bytes 3値（今回追加上限 D総上限 予約空き）').split()]
    check(min(cap,total,reserve)>0 and used+cap <= total and free >= reserve+cap, 'insufficient approved storage')
    token = action+'/'+plan['sha256'][:12]
    check(ask('研究室承認・全割当・期限・容量・Smoke範囲の確認後のみ '+token+' を入力')==token,
          'approval did not match')
    return dict(end=end.timestamp(), cap=used+cap, total_bytes=total, reserve=reserve, approval=token)


def guard(root, allocation):
    from smoke import disk_bytes
    check(time.time()+25 < allocation['end'] and not (root/'STOP').exists(), 'STOP or deadline reached')
    used = disk_bytes(root)
    cap = min(allocation['cap'],allocation['total_bytes'])
    check(used < cap and shutil.disk_usage(root).free >= allocation['reserve']+cap-used,
          'capacity approval or free space exhausted')
