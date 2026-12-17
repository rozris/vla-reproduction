"""Rebuild with bash h100.sh -m vla2.inventory after an authenticated slim bind."""
from tail_spec import ROOT, ALL_SUITES, FOUR_PLAN, go_tasks, digest, check, read


def inventory():
    from p50_diag import slim_context
    _, lock = slim_context()
    result = {}
    for suite in ALL_SUITES:
        check(digest(go_tasks(suite, 'trials5', FOUR_PLAN)) == lock['task_digests'][suite],
              'different initial states')
        from libero.libero import benchmark
        from physics import digest as state_sha
        b = benchmark.get_benchmark_dict()[suite](task_order_index=0)
        result[suite] = []
        for task in range(10):
            ids = [state_sha(s) for s in b.get_task_init_states(task)]
            check(len(ids) == len(set(ids)), 'duplicate initial states')
            result[suite].append(ids)
    return result


if __name__ == '__main__':
    import json
    from pathlib import Path
    with Path(__file__).with_name('states.json').open('x') as f:
        json.dump(inventory(), f, indent=1, sort_keys=True)
        f.write('\n')
