"""Stop owned jobs on GPU interference, retain diagnostics and requeue safely."""
from contextlib import contextmanager
import os
from pathlib import Path
import pwd
import subprocess
import time
from unittest.mock import patch


def describe_process(pid):
    record = {'pid': pid}
    try:
        proc = Path('/proc') / str(pid)
        status = dict(line.split(':', 1) for line in (proc / 'status').read_text().splitlines())
        uid = int(status['Uid'].split()[0])
        record.update(uid=uid, ppid=int(status['PPid']), name=status['Name'].strip(),
                      state=status['State'].strip(),
                      command=(proc / 'cmdline').read_bytes()[:4096].replace(b'\0', b' ').decode(errors='replace'),
                      pgid=os.getpgid(pid), sid=os.getsid(pid))
        try:
            record['user'] = pwd.getpwuid(uid).pw_name
        except KeyError:
            record['user'] = str(uid)
    except (OSError, ValueError, KeyError) as exc:
        record['snapshot_error'] = f'{type(exc).__name__}: {exc}'
    return record


@contextmanager
def gpu_process_logging(core, batch):
    """Record process identity while each observed compute PID still exists."""
    query = core.gpu_state
    previous = None

    def snapshot():
        nonlocal previous
        usage, pids = query()
        if pids != previous:
            core.event(batch, 'gpu_process_snapshot', utilization_pct=usage,
                       processes=[describe_process(pid) for pid in sorted(pids)])
            previous = set(pids)
        return usage, pids

    with patch.object(core, 'gpu_state', snapshot):
        yield


def run_with_gpu_requeue(core, run, batch, name, command, folder, log):
    """Retry interrupted conditions using the pinned Sweep's idle/start guards."""
    for attempt in range(1, 101):
        run.ensure()
        core.event(batch, 'job_started', job=name, attempt=attempt, argv=command)
        core.log(f'RUN {name} attempt={attempt}')
        interrupted = None
        with log.open('a') as stream:
            stream.write(f'\n=== attempt {attempt} ===\n')
            stream.flush()
            child = subprocess.Popen(command, cwd=run.overlay, env=run.simenv,
                                     stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            core.RUNNING.append(child)
            try:
                while child.poll() is None:
                    time.sleep(2)
                    try:
                        _, pids = core.gpu_state()
                    except Exception as exc:
                        interrupted = f'GPU monitor failure: {exc}'
                        break
                    other = pids - {child.pid, run.server.pid}
                    if other:
                        core.event(batch, 'gpu_collision', job=name, attempt=attempt,
                                   pids=sorted(other), server_pid=run.server.pid,
                                   simulator_pid=child.pid,
                                   processes=[describe_process(pid) for pid in sorted(other)])
                        interrupted = f'foreign GPU process detected {sorted(other)}'
                        break
                if interrupted is None and child.returncode:
                    raise RuntimeError(f'evaluation failed: {log}')
            finally:
                core.stop(child)
                core.RUNNING.remove(child)
        if interrupted is None:
            return
        # Sweep.ensure() waits for the assigned GPU to be empty before restarting.
        run.release()
        saved = None
        if folder.exists():
            saved = batch / 'interrupted' / name / f'attempt_{attempt:03d}'
            saved.parent.mkdir(parents=True, exist_ok=True)
            if saved.exists():
                raise FileExistsError(saved)
            folder.rename(saved)
        core.event(batch, 'job_interrupted', job=name, attempt=attempt,
                   reason=interrupted, saved_output=str(saved) if saved else None)
        core.log(f'REQUEUE {name}: {interrupted}; waiting for idle GPU')
    raise RuntimeError(f'GPU interruptions exceeded 100 attempts: {name}')
