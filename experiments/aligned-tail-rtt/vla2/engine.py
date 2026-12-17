"""Single-pending closed loop shared by preview, CPU tests and the H100 adapter."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from fractions import Fraction
from itertools import cycle
from time import perf_counter_ns

from .base import TICK, check, compact, digest
from .recipes import select


def evaluate(c, capture, rpc, apply, *, trace="events", clock=perf_counter_ns, timeout=370):
    k, t, r = c['K'], c['T'], c['recipe']
    control, physical = Fraction(c['C_ns']), c['F_ns']
    check(control > 0 and physical == c['physics_ticks']*TICK > 0, "unresolved clocks")
    events = []
    active = deque()
    pending = None
    last_n = -1
    issued = 0
    v = Fraction()
    n = 0
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="vla2-rpc") as pool:
        pool.submit(clock).result(timeout=timeout)
        events.append(dict(event='start', wall=clock()))

        def issue():
            nonlocal last_n, issued
            check(last_n < n, "zero progress re-trigger")
            last_n, issued = n, issued+1
            job = dict(event='submit', rid=issued, n=n, v=compact(v), remaining=len(active), wall=clock())
            obs = capture()
            if isinstance(obs,dict):
                from timeline import freeze
                frozen = freeze(obs)
            else:
                frozen = deepcopy(obs)
            events.append(job)
            return dict(job=job, future=pool.submit(rpc, issued, frozen))

        def receive(request):
            if 'reply' not in request:
                job = request['job']
                reply = request['future'].result(timeout=timeout)
                send, end = reply['send'], reply['received']
                actions = reply['actions']
                check(type(send) is type(end) is int and job['wall'] <= send < end <= clock()
                      and reply['rid'] == job['rid'] and len(actions)==k, 'RPC identity/time/horizon')
                if hasattr(actions,"shape"):
                    import numpy as np
                    check(actions.shape==(k,7) and np.issubdtype(actions.dtype,np.floating)
                          and np.isfinite(actions).all(), "nonfinite or malformed model output")
                request.update(reply=reply, ready=Fraction(job['v'])+end-send,
                               rows=[a.tolist() if hasattr(a, 'tolist') else a for a in actions])
            return request['reply']

        def consume(request, drain=False):
            nonlocal v
            reply = receive(request)
            job, ready = request['job'], request['ready']
            rid = job['rid']
            event = dict(event='drain' if drain else 'install', rid=rid, n=n,
                         send=reply['send'], received=reply['received'], ready=compact(ready),
                         generated=len(request['rows']), row_hashes=[digest(x) for x in request['rows']],
                         evidence=reply.get('evidence',{}))
            if trace == "full":
                event["rows"] = request["rows"]
            if not drain:
                wait = max(0,ready-v)
                check(not (wait and active), "premature install")
                v += wait
                choice = select(r,k,c['L'],rid==1,n-job['n'],reply['received']-reply['send'],control)
                event.update(**choice, wait_ns=compact(wait), replaced=len(active),
                             v=compact(v), elapsed=n-job['n'])
                active.clear()
                for i in choice['indices']:
                    active.append((job,i,reply['actions'][i],event['row_hashes'][i]))
            events.append(event)

        while n < c['budget']:
            if pending and active and r['switch'] == 'arrival':
                # At least one action elapsed since capture, so fetch deterministically, not by Future.done().
                receive(pending)
                if v >= pending['ready'] + r['switch_delay_actions']*control:
                    consume(pending)
                    pending = None
            if not active:
                consume(pending if pending else issue())
                pending = None
            if t and not pending and len(active) <= t and last_n < n:
                pending = issue()
            job, idx, action, action_hash = active.popleft()
            begin = clock()
            success, details = apply(deepcopy(action), c['physics_ticks'])
            end = clock()
            check(type(success) is bool and details['ticks']==c['physics_ticks'] and
                  details['goals']==details['commands']==1 and abs(details['delta_ns']-physical)<=200 and
                  abs(details['elapsed_ns']-(n+1)*physical)<=200, "physical timing violation")
            ev = dict(event='action', rid=job['rid'], index=idx, n=n, p=n*physical, v=compact(v),
                      age_p_ns=(n-job['n'])*physical, age_v_ns=compact(v-Fraction(job['v'])),
                      offset=n-job['n']-idx, success=success, begin=begin,end=end,
                      action_sha=action_hash, ticks=details['ticks'], elapsed_ns=details['elapsed_ns'],
                      delta_ns=details['delta_ns'], commands=details['commands'], goals=details['goals'])
            if trace != 'summary':
                ev.update(action=action.tolist() if hasattr(action,'tolist') else action)
            if trace == 'full':
                ev['physics'] = details
            events.append(ev)
            v += control
            n += 1
            if success or n==c['budget']:
                events.append(dict(event='terminal', success=success, n=n, p=n*physical, v=compact(v),
                                   remaining=len(active), wall=end,
                                   pending=pending['job']['rid'] if pending else None))
                if pending:
                    consume(pending,drain=True)
                events.append(dict(event='closed',wall=clock()))
                return events
    raise ValueError("empty budget")


def mock(c, delays, success_at=None, *, trace='events', post_terminal=False):
    """Deterministic synthetic host clock; no real sleeps and no model dependencies."""
    ticks = [0]
    samples = cycle(delays)

    def clock():
        ticks[0] += 1
        return ticks[0]

    def rpc(rid, obs):
        send = clock()
        ticks[0] += next(samples)
        return dict(send=send, received=ticks[0], rid=rid, actions=[[rid,i] for i in range(c['K'])])

    def apply(action, q):
        ticks[0] += 10
        apply.n += 1
        return apply.n==success_at, dict(ticks=q, commands=1, goals=1,
                                         delta_ns=q*TICK, elapsed_ns=apply.n*q*TICK)
    apply.n = 0
    events = evaluate(c, lambda:None, rpc, apply, trace=trace, clock=clock)
    if post_terminal and events[-2]['event']=='drain':
        e = events[-2]
        e['received'] = events[-3]['wall']+1_000
        job = next(x for x in events if x['event']=='submit' and x['rid']==e['rid'])
        e['ready'] = compact(Fraction(job['v'])+e['received']-e['send'])
        events[-1]['wall'] = e['received']+1
    return events
