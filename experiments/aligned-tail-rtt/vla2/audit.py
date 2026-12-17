"""Independent event replay. Does not import the engine, recipe evaluator or preview."""
from fractions import Fraction
import math
from statistics import mean, median
from .base import TICK, check, compact, digest


def _indices(recipe, k, lead, first, elapsed, rtt, period):
    r = recipe
    bucket = 'first' if first else 'subsequent'
    enabled = r['scope'] in (bucket,'all')
    rule = 'zero' if first and not r['first_skip'] else r['skip']
    if not first and r['scope']=='first':
        rule = r['base_skip']
    if rule=='rtt':
        raw = Fraction(rtt)/period
        q, rem = divmod(raw.numerator, raw.denominator)
        num = q + int((r['round']=='ceil' and rem>0) or (r['round']=='half_up' and 2*rem>=raw.denominator))
    elif rule.startswith('fixed:'):
        raw = num = int(rule[6:])
    else:
        raw = num = {'zero':0,'elapsed':elapsed,'lead':lead}[rule]
    adj = num + (r['skip_offset'] if enabled else 0)
    skip = adj if 0 <= adj < k else (0 if adj < 0 else k-1)
    direct = enabled and r['indices'] is not None
    if direct:
        seq = []
        raw = num = adj = skip = 0
        parts = r['indices'] if isinstance(r['indices'],list) else str(r['indices']).split(',')
        for item in parts:
            pair = list(map(int,str(item).split(':')))
            if len(pair)==1:
                seq.append(range(k)[pair[0]])
            else:
                seq.extend(list(range(k))[slice(*pair)])
    else:
        check(skip == adj or r['bounds']=='clamp', 'out of bounds skip')
        seq = list(range(k))[skip:]
    for op in [r,*r['ops']]:
        if op.get("scope",r["scope"]) not in ('all',bucket):
            continue
        if op.get("take","all") != 'all':
            check(0 < int(op['take']) <= len(seq), 'invalid take')
            seq = seq[:int(op['take'])]
        label, _, rest = op.get('order','identity').partition('(')
        a = list(map(int,rest[:-1].split(','))) if rest else []
        size = len(seq)
        if label=='reverse':
            seq.reverse()
        elif label=='rotate':
            seq = [seq[(i+a[0])%size] for i in range(size)]
        elif label=='perm':
            check(sorted(i % size for i in a)==list(range(size)), 'not a bijection')
            seq = [seq[i] for i in a]
        elif label=='swap':
            x,y = a
            seq[x],seq[y] = seq[y],seq[x]
        elif label=='move':
            x,y = a
            new = seq[x]
            others = [s for s in seq if s != new]
            seq = others[:y%size]+[new]+others[y%size:]
        else:
            check(label=='identity','unrecognized operator')
    check(seq and len(set(seq))==len(seq), 'empty or repeated actions')
    return dict(indices=seq, skip=skip, skip_rounded=num, skip_raw=compact(raw), skip_adjusted=adj,
                clamp=int(adj != skip), selection_drop=k-skip-len(seq))


def replay(c, events, *, enforce=True):
    k, l, r = c["K"], c["L"], c["recipe"]
    t = l+r['trigger_offset']
    q, f = Fraction(c['C_ns']), c['F_ns']
    check(c['T']==t and q>0 and f>0 and f==c['physics_ticks']*TICK, 'clock contract')
    responses = {e['rid']:e for e in events if e['event'] in ('install','drain')}
    stream = iter(events)

    def need(kind, **expected):
        e = next(stream,None)
        check(e and e.get('event')==kind, f"expected {kind}")
        for key,value in expected.items():
            check(e[key]==value and (type(value) != bool or type(e[key]) == bool), f"{kind} {key} mismatch")
        return e

    start = need('start')['wall']
    last_end = start
    requests, intervals, waits, samples, ages, offsets = [], [], [], [], [], []
    prefix = excluded = replaced = clamp = n = 0
    v = Fraction()
    head = None
    active = []
    pending = None
    generation = unused = after = 0

    def request():
        rid = len(requests)+1
        e = need('submit', n=n, v=compact(v), rid=rid, remaining=len(active))
        reply = responses[rid]
        check(not requests or requests[-1]['n'] < n, 'zero progress')
        check(last_end <= e['wall'] <= reply['send'] < reply['received'], 'RPC order')
        check(reply['generated']==k==len(reply['row_hashes']), 'generation length')
        if 'rows' in reply:
            check(list(map(digest,reply['rows']))==reply['row_hashes'],'action provenance')
        if requests:
            intervals.append(n-requests[-1]['n'])
        requests.append(e)
        rtt = reply['received']-reply['send']
        samples.append(rtt)
        check(reply['ready']==compact(v+rtt),'arrival mismatch')
        return (e, reply, v+rtt, rtt)

    while True:
        if not pending and not active:
            pending = request()
        if pending:
            sub, ans, ready, rtt = pending
            arrival = (r["switch"]=='arrival' and v>=ready and
                       (v-ready)//q >= r["switch_delay_actions"])
            if not active or arrival:
                rid = sub['rid']
                d = n-sub['n']
                choice = _indices(r,k,l,rid==1,d,rtt,q)
                delta = max(0,ready-v)
                v += delta
                need('install',rid=rid,n=n,wait_ns=compact(delta),v=compact(v),elapsed=d,
                     replaced=len(active),**choice)
                waits.append(delta)
                generation += k
                replaced += len(active)
                excluded += choice['selection_drop']
                prefix += choice['skip']
                clamp += choice['clamp']
                active = list(choice['indices'])
                head = (sub,ans)
                pending = None
        if t and len(active)<=t and not pending and requests[-1]['n'] < n:
            pending = request()
        sub,ans = head
        i = active.pop(0)
        age = v-Fraction(sub['v'])
        off = n-sub['n']-i
        ev = need('action',rid=sub['rid'],index=i,n=n,p=n*f,v=compact(v),ticks=f//TICK,
                  age_v_ns=compact(age),age_p_ns=(n-sub['n'])*f,offset=off,
                  action_sha=ans['row_hashes'][i])
        check(type(ev['success']) is bool and last_end <= ev['begin'] <= ev['end'] and
              ans['received'] <= ev['begin'] and abs(ev['elapsed_ns']-(n+1)*f)<=200, 'action evidence')
        check(ev['commands']==ev['goals']==1 and abs(ev['delta_ns']-f)<=200,'action physics')
        if 'action' in ev:
            check(digest(ev['action'])==ev['action_sha'],'action values')
        if 'physics' in ev:
            check(all(ev['physics'][x]==ev[x] for x in ('elapsed_ns','ticks','commands','goals','delta_ns')),
                  'physical counters')
        ages.append(age)
        offsets.append(off)
        last_end = ev['end']
        v += q
        n += 1
        if ev['success'] or n==c['budget']:
            break

    need('terminal',success=ev['success'],n=n,p=n*f,v=compact(v),remaining=len(active),
         wall=last_end,pending=pending[0]['rid'] if pending else None)
    if pending:
        reply = need('drain',rid=pending[0]['rid'], n=n)
        if reply['received'] > last_end:
            after = k
        else:
            generation += k
            unused = k
    closed = need('closed')['wall']
    check(next(stream,None) is None and len(requests)==len(responses)
          and last_end>start and closed>=max(last_end, max(e['received'] for e in responses.values())),
          'unconsumed events or invalid host timing')
    check(generation == n+prefix+excluded+replaced+len(active)+unused and
          generation+after == k*len(requests), 'action balance')
    later = sum(waits[1:])
    check(v==q*n+sum(waits), 'virtual balance')
    check(not enforce or not l or c['wait_policy']=='record' or not later,
          f"strict: async later_wait_ns={later} must be zero")
    w = last_end-start
    return dict(success=ev['success'], budget_hit=n==c['budget'], N=n, G=generation,
                generated_total=generation+after, generation_length=k, accepted_horizon=k,
                P_ns=n*f, V_ns=compact(v), W_ns=w, start_ns=start, end_ns=last_end,
                drain_ns=closed-last_end, first_wait_ns=compact(waits[0]), later_wait_ns=compact(later),
                later_wait_flag=bool(l and later), prefix_drop=prefix, selection_drop=excluded,
                replaced_active=replaced, terminal_unused=len(active)+unused, pending_unused=unused,
                after_terminal=after, drop_rate=(prefix+excluded+replaced)/generation, clamp_count=clamp,
                request_remaining=[e['remaining'] for e in requests], request_intervals=intervals,
                mean_request_interval=mean(intervals) if intervals else None,
                mean_age_v_ns=float(mean(ages)), max_age_v_ns=compact(max(ages)),
                offset_min=min(offsets), offset_max=max(offsets), mean_offset=mean(offsets),
                rtt_ns=samples, max_rtt_ns=max(samples), rtt_p50_ns=median(samples),
                rtt_p95_ns=sorted(samples)[math.ceil(.95*len(samples))-1],
                G_over_V_per_s=float(generation*10**9/v), G_over_W_per_s=generation*10**9/w,
                Q=float(generation*q/v), audit="pass")
