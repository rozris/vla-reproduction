"""Calibration evidence and exact virtual/physical clocks."""
from collections import defaultdict
import csv
from fractions import Fraction
import math
from pathlib import Path

from .base import (MS, PAPER, TICK, check, compact, csvlist, dec, decimal, digest,
                   integer, locked, read, sha)


def levels(config, k):
    keys = [a for a in ('overlap_pct', 'lead_actions', 'all_leads') if config.get(a)]
    check(len(keys) <= 1, "overlap, lead-actions and all-leads are exclusive")
    if keys and keys[0] != 'overlap_pct':
        leads = (list(range(1, k//2+1)) if keys[0] == 'all_leads'
                 else [integer(x, 1, k//2) for x in csvlist(config['lead_actions'])])
        return [(decimal(Fraction(100*n, k)), n) for n in leads]
    values = []
    for entry in csvlist(config.get('overlap_pct', '10,25,50')):
        if ':' in entry:
            start, end, step = map(dec, entry.split(':'))
            check(start <= end <= 50 and (end-start)/step <= 10000 and (end-start) % step == 0,
                  "use an inclusive start:end:step grid with at most 10001 levels")
            values.extend(start+i*step for i in range(1+int((end-start)/step)))
        else:
            values.append(dec(entry))
    check(all(x <= 50 for x in values), "async overlap must be in (0,50]")
    return [(decimal(x), math.ceil(k*x/100)) for x in values]


def calibration(maxima, group, topology, source, **extra):
    check(maxima and all(type(n) is int and n > 0 for n in maxima.values()), "empty/missing episode RTT")
    total = sum(maxima.values())
    return locked(dict(group=group, topology=topology, source=source, maxima_ns=maxima,
                       sum_ns=total, episodes=len(maxima), R_ns=compact(Fraction(total, len(maxima))),
                       **extra))


def _file(path, groups, topology):
    pin = sha(path)
    if path.suffix.lower() == '.csv':
        maxima, seen = defaultdict(dict), set()
        with path.open(newline='', encoding='utf-8-sig') as stream:
            rows = csv.DictReader(stream)
            check({'episode_id', 'request_id', 'rtt_ns'} <= set(rows.fieldnames or []), 'missing RTT CSV fields')
            grouped = {'model', 'suite'} <= set(rows.fieldnames)
            check(grouped or (len(groups) == 1 and not {'model','suite'}.intersection(rows.fieldnames)),
                  'multiple groups require model and suite')
            check(len(rows.fieldnames)==len(set(rows.fieldnames)), 'duplicate RTT CSV header')
            for row in rows:
                check(None not in row and None not in row.values(), 'malformed RTT CSV')
                if row.get('phase', '') == 'warmup' or row.get('warmup', '').lower() in ('1', 'true'):
                    continue
                check(row.get('valid', '1').lower() in ('1', 'true'), "invalid request row")
                g = row['suite']+'/'+row['model'] if grouped else groups[0]
                uid, rid = row['episode_id'], row['request_id']
                check(g in groups and uid and rid and (g, uid, rid) not in seen, 'foreign/duplicate request')
                seen.add((g, uid, rid))
                value = row['rtt_ns']
                check(value and value.isdigit() and int(value) > 0, "missing or invalid RTT ns")
                maxima[g][uid] = max(int(value), maxima[g].get(uid, 0))
        result = {g: calibration(maxima[g], g, topology, 'csv', file_sha=pin) for g in groups}
    else:
        data = read(path)
        if 'sha256' in data:
            check(data['sha256']==digest({k:v for k,v in data.items() if k!='sha256'}),
                  'RTT JSON integrity failure')
        rows = data.get('calibrations', {data.get('group', groups[0]): data})
        check(set(groups) == set(rows), 'group mismatch in RTT JSON')
        result = {}
        for g, row in rows.items():
            if 'sha256' in row:
                check(row['sha256'] == digest({k:v for k,v in row.items() if k != 'sha256'}),
                      'calibration SHA mismatch')
            s, m = g.split('/')
            check(row.get('group', g) == g and row.get("suite", s) == s and row.get('model', m) == m,
                  'wrong suite or model')
            top = row.get('topology', row.get('gpu_topology'))
            check(top is None or top in (topology, topology['gpu_topology']), 'foreign GPU topology')
            raw = row['R_ns']
            if isinstance(raw, list):
                check(len(raw) == 2 and all(type(n) is int and n > 0 for n in raw), 'bad R ratio')
                r = Fraction(*raw)
            else:
                check(type(raw) is int or isinstance(raw, str), 'exact RTT expected')
                r = Fraction(raw)
            check(r > 0, "bad R_ns")
            maxima = row.get("maxima_ns")
            if isinstance(row.get('episodes'),dict):  # legacy sync-max-v3
                episodes = row['episodes']
                check(set(row.get('trials',episodes))==set(episodes) and
                      all(type(e['count']) is int and e['count']>0 for e in episodes.values()),
                      'incomplete legacy calibration')
                maxima = {key:e['max_ns'] for key,e in episodes.items()}
            if maxima is not None:
                check(maxima and all(type(v) is int and v > 0 for v in maxima.values()) and
                      sum(maxima.values()) == r*len(maxima) == row.get('sum_ns',sum(maxima.values())),
                      "bad episode maxima")
            if 'gpu_uuids' in row:
                check(row['gpu_uuids']==topology['gpu_uuids'], 'foreign GPU UUIDs')
            result[g] = locked(dict(source='file', file_sha=pin, group=g, topology=topology,
                                    R_ns=compact(r), original=row))
    check(pin == sha(path), "RTT file changed during import")
    return result


def sources(cfg, groups, topology):
    inputs = [k for k in ('rtt_ms','rtt_file','rtt_table','control_ms') if k in cfg]
    check(len(inputs) <= 1 and not (inputs and 'rtt_source' in cfg),
          'provide exactly one R source or a fixed control')
    check(cfg.get("rtt_source", "auto") == "auto", "unknown calibration mode")
    check(('rtt_table' in cfg) == ('platform' in cfg), "Table 7 requires --platform and vice versa")
    if not inputs:
        return {}
    key = inputs[0]
    if key == 'control_ms':
        check('multiplier' not in cfg, 'control-ms disables RTT scaling')
        return {}
    if key == 'rtt_file':
        return _file(Path(cfg[key]).expanduser(), groups, topology)
    refs = {}
    models = {g.split('/')[1] for g in groups}
    if key == 'rtt_ms':
        values = str(cfg[key])
        if '=' in values:
            for pair in csvlist(values):
                model, value = pair.split('=')
                check(model in models and model not in refs, "unknown or duplicate RTT model")
                refs[model] = dec(value)*MS
        else:
            check(len(models) == 1, "specify RTT separately for each model")
            refs[next(iter(models))] = dec(values)*MS
        check(set(refs) == models, 'unspecified model RTT')
    else:
        check(cfg[key] == 'paper' and cfg['platform'] in ('rtx4090','thor','orin'), 'invalid RTT table')
        refs = {m:PAPER['table7'][m][cfg['platform']][0]*PAPER['table7_unit_ns'] for m in models}
    return {g:locked(dict(source=key, R_ns=compact(refs[g.split('/')[1]]),
                          platform=cfg.get('platform'), group=g, topology=topology)) for g in groups}


def resolve(c, cal=None):
    l = c['L']
    check(c['quantize'] in ('ceil', 'exact') and c['physics_ms'] in ('50', 'control')
          and c['physics_round'] in ('error', 'ceil'), 'unsupported period or rounding rule')
    if c['fixed_ms'] is not None:
        target = dec(c['fixed_ms'])*MS
        check(cal is None, "fixed mode does not take R")
    elif cal:
        target = Fraction(cal['R_ns'])*dec(c['multiplier'])/l
    else:
        return dict(c, status='pending', C_ns=None, C_target_ns=None, F_ns=None if
                    c['physics_ms'] == 'control' else 50*MS)
    control = math.ceil(target/TICK)*TICK if c['quantize'] == 'ceil' else target
    physical = control if c['physics_ms'] == 'control' else 50*MS
    if physical % TICK:
        check(c['physics_round'] == 'ceil', "F must be a multiple of 2ms; use --physics-round ceil")
        physical = math.ceil(physical/TICK)*TICK
    result = dict(c, status='resolved', C_ns=compact(control), C_target_ns=compact(target),
                  F_ns=int(physical), physics_ticks=int(physical//TICK), rounding_ns=compact(control-target),
                  C_ms=decimal(Fraction(control, MS)),
                  C_target_ms=decimal(Fraction(target, MS)), F_ms=decimal(Fraction(physical, MS)),
                  calibration_sha=cal['sha256'] if cal else None,
                  R_ns=cal['R_ns'] if cal else None)
    if cal and cal['source'] == 'rtt_table':
        table = PAPER['table7'][c['model']][cal['platform']]
        result['table7_display_delta_ns'] = {
            p:compact(target-table[1+('10','25','50').index(p)]*PAPER['table7_unit_ns'])
            for p in c['requested_pct'] if p in ('10','25','50')}
    return result
