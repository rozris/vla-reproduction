"""Pure planning: freeze recipes and trial identities before loading any model."""
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
import random

from .base import (ALL_SUITES, K, STATES, VERSION, check, checked, csvlist, dec, decimal,
                   digest, ids, independent_seed, integer, locked, new_root, parse_json,
                   pins, publish, revision, sha)
from .dispatch import topology
from .observation import DEFAULT as DEFAULT_OBSERVATION
from .recipes import DEFAULT, RECIPES, expand, read_recipe
from .timing import levels, resolve, sources

COMMON = dict(suite='libero_10', model=','.join(K), tasks='0-9', trials='0-4',
              policy='tail_b', profile='h100-dual', gpus='both', dispatch_unit='task',
              metrics='timing,actions', trace='events', seed='7', order_mode='fixed')
PRESETS = {
    'long-pilot': dict(policy='rtt_drop_fifo,tail_b', overlap_pct='50,10,25'),
    'paper-grid': dict(suite=','.join(ALL_SUITES), policy='tail_b,rtt_drop_fifo', trials='0-29'),
    'custom': {},
    'legacy-tail-ab': dict(suite='libero_spatial', policy='sync_k,tail_fixed,tail_a,tail_b', trials='0-9'),
    'legacy-p50': dict(suite='libero_goal', policy='sync_k,tail_b,fifo_k', overlap_pct='50'),
    'legacy-step2a': dict(suite='libero_goal',policy='sync_k,rtt_drop_fifo,arr_head,arr_align,tail_a,fifo_a',
                          overlap_pct='50'),
}
TOPO_KEYS = ('gpus','gpu_map','load','dispatch_unit')
LEVEL_KEYS = ('overlap_pct','lead_actions','all_leads')
SOURCE_KEYS = ('rtt_ms','rtt_file','rtt_table','rtt_source','control_ms')
CONFIG_KEYS = set(COMMON) | set(DEFAULT) | set(TOPO_KEYS+LEVEL_KEYS+SOURCE_KEYS) | {
    'preset','platform','multiplier','physics_ms','physics_round','quantize','wait_policy',
    'budget','assets','cases','energy_interval_ms','bytes_per_trial','obs_source','obs_delay_actions'}
ROW_KEYS = set(DEFAULT) | set(LEVEL_KEYS) | {'policy','suite','model','physics_ms','physics_round',
             'multiplier','quantize','wait_policy','budget','obs_source','obs_delay_actions'}
LONG = {'50':'B', '10':'C', '25':'D'}


def merge(a, b):
    a = dict(a)
    for family in (LEVEL_KEYS, SOURCE_KEYS):
        if set(family).intersection(b):
            for key in family:
                a.pop(key, None)
            if 'rtt_table' in family:
                a.pop('platform', None)
    a.update(b)
    return a


def normalize(settings):
    config = parse_json(settings['config']) if 'config' in settings else {}
    explicit = {k:v for k,v in settings.items() if k != 'config'}
    check(isinstance(config,dict) and set(config) <= CONFIG_KEYS and set(explicit) <= CONFIG_KEYS,
          'unknown config field')
    preset = explicit.get('preset',config.get('preset','custom'))
    check(preset in PRESETS, "unknown preset")
    cfg = merge(merge({**COMMON, **PRESETS[preset], 'preset':preset}, config), explicit)
    for path in ('assets','rtt_file'):
        if path in cfg:
            cfg[path] = str(Path(cfg[path]).expanduser().resolve())
    if 'cases' in cfg:
        cfg['cases'] = parse_json(cfg['cases'])
        check(isinstance(cfg['cases'], list) and cfg['cases'] and
              all(isinstance(r,dict) and set(r) <= ROW_KEYS for r in cfg['cases']), "invalid cases rows")
    if 'ops' in cfg:
        cfg['ops'] = parse_json(cfg['ops'])
    check(cfg['profile']=='h100-dual', "only the registered h100-dual site profile is executable")
    check(cfg['trace'] in ('summary','events','full'), "unknown trace")
    check(cfg['order_mode'] in ('fixed','shuffle'), "invalid execution order")
    cfg['metrics'] = csvlist(cfg['metrics'])
    check(set(cfg['metrics']) in ({'timing','actions'}, {'timing','actions','energy'}),
          "metrics must include timing and actions; energy is optional")
    if "energy_interval_ms" in cfg:
        integer(cfg["energy_interval_ms"],5,1000)
        check("energy" in cfg["metrics"],"energy interval without energy metric")
    cfg['seed'] = integer(cfg['seed'], 0, 2**32-1)
    if 'all_leads' in cfg:
        check(cfg['all_leads'] is True, 'all_leads must be true or omitted')
    observation_axes(cfg)  # Reject invalid global values even if every case overrides them.
    return cfg, dict(preset=preset, file=config, cli=explicit)


def ids_for(cfg):
    mids, suites = csvlist(cfg['model']), csvlist(cfg['suite'])
    check(set(mids) <= set(K), 'only openvla_oft and pi05 have registered adapters')
    check(set(suites) <= set(ALL_SUITES), "invalid suite")
    return mids, suites


def observation_axes(cfg):
    sources = dict.fromkeys(csvlist(cfg.get('obs_source', 'scratch')))
    check(set(sources) <= {'scratch', 'native'}, 'invalid obs_source')
    delays = dict.fromkeys(integer(x, 0, 10) for x in csvlist(cfg.get('obs_delay_actions', 0)))
    return list(product(sources, delays))


def shape(cfg, model, suite, name, p, l, custom):
    k = K[model]
    budget = integer(cfg.get('budget', ALL_SUITES[suite]), 1)
    sync = not l
    axes = [DEFAULT_OBSERVATION] if sync else observation_axes(cfg)
    modified = (bool(set(cfg).intersection(set(DEFAULT)|{'control_ms','physics_ms','multiplier',
                'physics_round','quantize','budget','lead_actions','all_leads'})) or name not in RECIPES)
    for r, candidates, opts in expand(name, custom, {} if sync else cfg, k, l):
        fixed = '50' if sync else cfg.get('control_ms', r.get('fixed_ms'))
        if fixed is not None:
            fixed = decimal(dec(fixed))
        clock = '50' if sync else str(cfg.get('physics_ms', r.get('physics_ms','50')))
        quantize = cfg.get('quantize', 'ceil')
        multiplier = decimal(dec(cfg.get('multiplier', '1.5')))
        for source, delay in axes:
            diagnostic = (source, delay) != DEFAULT_OBSERVATION
            altered = modified or diagnostic
            wait = cfg.get('wait_policy', 'strict' if cfg['preset'] in ('paper-grid','long-pilot')
                           and not altered and p in ('0','10','25','50') else 'record')
            check(wait in ('record','strict'), 'unknown wait policy')
            scientific = dict(suite=suite, model=model, K=k, L=l, T=l+r["trigger_offset"],
                              budget=budget, recipe=r, wait_policy=wait, fixed_ms=fixed, physics_ms=clock,
                              quantize=quantize, multiplier=multiplier,
                              physics_round=cfg.get('physics_round','error'))
            # Never put defaults in the digest: every prior scratch/0 UID must stay stable.
            if source != 'scratch':
                scientific['obs_source'] = source
            if delay:
                scientific['obs_delay_actions'] = delay
            cid = digest(scientific)[:24]
            record = dict(scientific, condition=cid, group=suite+'/'+model,
                       stage=(LONG.get(p,'B') if cfg['preset']=='long-pilot' else 'all'),
                       requested_pct=[p], effective_pct=decimal(Fraction(100*l,k)), policy=name,
                       aliases=[name], candidate_indices=candidates, modifications=opts,
                       exploratory=bool(altered or p not in ('0','10','25','50') or
                                        any(seq!=sorted(seq) for seq in candidates)))
            if diagnostic:
                record.update(obs_source=source, obs_delay_actions=delay)
            yield record


def make(settings, *, recipes=None, frozen_sources=None, preview=False):
    cfg, origin = normalize(settings)
    rows = [merge(cfg, row) for row in cfg.get('cases',[{}])]
    groups = sorted({s+'/'+m for row in rows for m in ids_for(row)[0] for s in ids_for(row)[1]})
    models = [m for m in K if any(g.endswith('/'+m) for g in groups)]
    topo = topology(models, **{k:cfg[k] for k in TOPO_KEYS if k in cfg})
    refs = sources(cfg, groups, topo) if frozen_sources is None else frozen_sources
    conditions, frozen, sync_required = {}, dict(recipes or {}), {}
    for row in rows:
        mids, suites = ids_for(row)
        for m in mids:
            for s in suites:
                for name in csvlist(row['policy']):
                    if name not in RECIPES and name not in frozen:
                        frozen[name] = read_recipe(name)
                    base = frozen.get(name,{}).get('base',name)
                    if base == 'sync_k':
                        if len(set(csvlist(row["policy"]))) == 1:
                            check(observation_axes(row) == [DEFAULT_OBSERVATION],
                                  'sync_k requires obs_source=scratch and obs_delay_actions=0')
                            check(not set(DEFAULT).intersection(row) and
                                  str(row.get('overlap_pct','0')) == '0' and
                                  not {'all_leads','lead_actions'}.intersection(row),
                                  'sync_k has p=0 and unmodified actions')
                        lv = [('0',0)]
                    else:
                        lv = levels(row, K[m])
                    for pct, lead in lv:
                        for c in shape(row,m,s,name,pct,lead,frozen):
                            if c['fixed_ms'] is None and c['group'] not in refs:
                                sync_required[(m,s)] = True
                            prior = conditions.setdefault(c['condition'], c)
                            for field, val in [('requested_pct',pct),('aliases',name)]:
                                if val not in prior[field]:
                                    prior[field].append(val)
    for m,s in sync_required:
        if not preview:
            sync = next(shape(cfg,m,s,'sync_k','0',0,{}))
            conditions.setdefault(sync['condition'], sync)
    for g in groups:
        group_rows = [c for c in conditions.values() if c['group']==g]
        check(sum(not c['L'] for c in group_rows)<=1, 'ambiguous sync conditions in one calibration group')
    check(conditions, 'empty plan')
    if refs and not preview:
        check(any(c['fixed_ms'] is None for c in conditions.values()), 'unused RTT input')
    if cfg['preset']=='long-pilot':
        check(all(c['suite']=='libero_10' and set(c['requested_pct']) <= set(LONG)|{'0'}
                  for c in conditions.values()), 'use custom for other suites or levels')
    order = sorted(conditions.values(),key=lambda c:(c['stage'], bool(c['L']),c['suite']))
    jobs = []
    tasks = ids(cfg['tasks'], 9)
    for c in order:
        m,s = c['model'], c['suite']
        ci = c['condition']
        conditions[ci] = resolve(c, refs.get(c['group']) if c['fixed_ms'] is None else None)
        for task in tasks:
            states = STATES[s][task]
            for trial in ids(cfg['trials'], len(states)-1):
                initial = states[trial]
                seed = independent_seed(dict(suite=s, model=m, seed=cfg['seed']), f'{task}/{trial}')
                uid = f"{ci}-{task}-{trial}"
                jobs.append(dict(uid=uid, stage=c['stage'], condition=ci, model=m, suite=s, task=task,
                                 trial=trial, seed=seed, initial=initial))
    if cfg['order_mode']=='shuffle':
        random.Random(cfg['seed']).shuffle(jobs)
        jobs.sort(key=lambda x:(x['stage'],bool(conditions[x['condition']]['L'])))
    if cfg['preset']=='long-pilot':
        check(len(jobs) and {c['stage'] for c in order} == {'B','C','D'}, 'Long requires stages B/C/D')
    estimate = None
    if 'bytes_per_trial' in cfg:
        estimate = dict(bytes=integer(cfg['bytes_per_trial'],1)*len(jobs), basis='user bytes_per_trial, excludes Smoke')
    from .hardware import discover_ledger
    ledger = discover_ledger(cfg.get('assets'), required='assets' in cfg) if not preview else None
    data = dict(schema=VERSION, revision=revision(), pins=pins(), ledger=ledger,
                config=cfg, provenance=origin, recipes=frozen, topology=topo, groups=groups,
                calibration_inputs=refs, auto_groups=sorted(s+'/'+m for m,s in sync_required),
                conditions=conditions, jobs=jobs, estimate=estimate,
                site=dict(paper_platform=False, adapter='libero4_b_v1', precision='bf16',
                          compilation={'openvla_oft':'off','pi05':'JAX fixed autotuning / 10 steps'},
                          prewarm=2, clock='observed in worker; not locked', batch_size=1,
                          physical='MuJoCo 2ms tick', stabilization=10, resolution=256,
                          table5_parity=False, environment='ledger and runtime receipts required'))
    return locked(data)


def counts(plan):
    stages, cumulative, n = Counter(j['stage'] for j in plan['jobs']),{},0
    for k in sorted(stages):
        n += stages[k]
        cumulative[k] = n
    return dict(planned=n, stages=dict(stages), cumulative=cumulative, groups=plan['groups'],
                preset=plan['config']['preset'], topology=plan['topology'], conditions=list(plan['conditions'].values()),
                equivalent_levels={k:c["requested_pct"] for k,c in plan["conditions"].items()
                                   if len(c["requested_pct"]) > 1},
                pending=[k for k,c in plan['conditions'].items() if c['status']=='pending'],
                estimate=plan['estimate'], estimate_note='unestimated' if not plan['estimate'] else 'user supplied',
                calibration_mode=plan['auto_groups'] or 'manual / fixed', sha256=plan['sha256'])


def save(plan, out):
    root = new_root(out)
    publish(root/'plan.json',plan)
    return dict(counts(plan), out=str(root))


def load(root, live=False):
    plan = checked(root/'plan.json')
    check(plan['schema']==VERSION, 'not a v2 plan; run list --legacy DIR for old schemas')
    if live:
        check(plan['revision']==revision() and plan['pins']==pins(), 'code or fixed assets changed')
        if plan['ledger']:
            check(sha(plan['ledger']['path'])==plan['ledger']['sha'], 'asset ledger changed')
        if plan['config'].get('rtt_file'):
            check(all(sha(plan['config']['rtt_file']) == c['file_sha']
                      for c in plan['calibration_inputs'].values()), 'RTT file drift')
    return plan
