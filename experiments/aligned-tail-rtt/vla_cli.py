"""H100 closed-loop CLI v2. CPU planning by default; hardware requires live approval."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

from vla2 import legacy, plan, recipes
from vla2.base import (ALL_SUITES, GPU, K, MS, PAPER, check, csvlist, dec, integer, parse_json)
from vla2.dispatch import topology


def add(parser, *keys):
    for key in keys:
        parser.add_argument('--'+key.replace('_','-'), dest=key, default=argparse.SUPPRESS)


def flag(parser, *keys):
    for key in keys:
        parser.add_argument('--'+key.replace('_','-'), action='store_true',default=argparse.SUPPRESS)


def args(argv):
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    flag(p,'json')
    subs = p.add_subparsers(dest='cmd',required=True)
    def sub(name, desc):
        q = subs.add_parser(name,help=desc,description=desc,allow_abbrev=False)
        flag(q,'json')
        return q

    q = sub('doctor','Read-only environment, slim, ledger and registered UUID checks')
    add(q,'profile','assets')
    flag(q,'energy')
    q = sub('list','List models, suites, built-in or stored recipes and legacy readers')
    flag(q,'all','policies')
    add(q,'legacy')
    for cmd,desc in [('preview','Exact periods and original indices (simulated requests only)'),
                     ('plan','Expand a write-once campaign without starting a model')]:
        q = sub(cmd,desc)
        add(q,*sorted(plan.CONFIG_KEYS-{'all_leads'}),'config')
        flag(q,'all_leads')
        if cmd=='preview':
            add(q,'request_ms','show_actions')
        else:
            q.add_argument('--out',type=Path)
            flag(q,'dry_run')
    q = sub('recipe','Manage named, declarative action recipes')
    q.add_argument('action', choices=['save','show','list','export','import'])
    q.add_argument('name',nargs='?')
    add(q,'base','out','source',*recipes.DEFAULT)
    q = sub('extend','Create a separate child; never append new conditions to a sealed plan')
    q.add_argument('--from',dest='parent',type=Path,required=True)
    q.add_argument('--out',type=Path,required=True)
    q.add_argument('--calibration',choices=['keep','recompute'],default='recompute')
    add(q,'tasks','trials','lead_actions','overlap_pct')
    flag(q,'all_leads')
    for cmd in ('run','smoke','status','audit','report','export'):
        q = sub(cmd,{'run':'Resume audited UIDs; Long requires --stage B, C or D',
                    'smoke':'Separate serial and/or dual validation; --load serial,dual',
                    'status':'Read-only coverage and sensitivity bounds','audit':'Recompute evidence from raw events',
                    'report':'Paired analysis and task-equal summaries','export':'External report archive (no raw packets)'}[cmd])
        q.add_argument('--plan',type=Path,required=True)
        add(q,*plan.TOPO_KEYS)
        if cmd in ('smoke','run'):
            flag(q,'dry_run','resume')
            if cmd=='run':
                q.add_argument('--stage',choices=['B','C','D'],default=argparse.SUPPRESS)
        else:
            flag(q,'smoke','require_complete')
            add(q,'suite','model','policy','overlap_pct','tasks','trials')
            if cmd in ('report','export'):
                add(q,'out','compare','pair_by')
    return vars(p.parse_args(argv))


def preview(settings):
    requests = settings.pop('request_ms',None)
    limit = integer(settings.pop('show_actions',20),1,10000)
    from vla2.engine import mock
    from vla2.audit import replay
    campaign = plan.make(settings,preview=True)
    result = []
    if requests:
        delays = [dec(x)*MS for x in csvlist(requests)]
        check(all(x.denominator==1 for x in delays), 'mock requests must be positive whole ns')
    for c in campaign['conditions'].values():
        row = dict(c, obs_source=c.get('obs_source', 'scratch'),
                   obs_delay_actions=c.get('obs_delay_actions', 0))
        if c['status']=='resolved':
            scale = c.get('R_ns') or c['C_ns']
            seq = [int(x) for x in delays] if requests else [max(1,round(Fraction(scale)))]
            events = mock(dict(c,budget=limit),seq)
            audit = replay(dict(c,budget=limit),events,enforce=False)
            row.update(request_source='--request-ms (cycled)' if requests else
                       ('R (synthetic nearest ns)' if c.get('R_ns') else 'C (synthetic nearest ns)'),
                       later_wait_ns=audit["later_wait_ns"],request_remaining=audit["request_remaining"],
                       actions=[[e['rid'],e['index']] for e in events if e['event']=='action'],
                       chunks=[e['indices'] for e in events if e['event']=='install'])
        result.append(row)
    notice = 'Synthetic RTT only; not a success-rate prediction'
    diagnostics = dict.fromkeys((r['obs_source'], r['obs_delay_actions']) for r in result
                                if r['obs_source'] != 'scratch' or r['obs_delay_actions'])
    if diagnostics:
        notice += '; exploratory observation source/delay (actions): ' + ', '.join(
            f'{source}/{delay}' for source,delay in diagnostics)
    return dict(preview=result,notice=notice)


def main(opts):
    cmd = opts.pop('cmd')
    opts.pop('json',None)
    if cmd=='list':
        if 'legacy' in opts:
            return legacy.inspect(opts['legacy'])
        policies = recipes.command('list')
        if opts.get('policies') and not opts.get("all"):
            return policies
        return dict(models=K,unavailable=['gr00t_n16','cosmos_policy'],suites=ALL_SUITES,
                    recipes=policies,presets=plan.PRESETS,legacy=legacy.ENTRIES,devices=GPU,
                    mappings=[topology(list(K)),topology(['openvla_oft']),topology(['pi05'])],
                    paper_total=43200,reference_periods_100us={k:PAPER['table7'][k] for k in K})
    if cmd=='recipe':
        flags = {k:opts.pop(k) for k in recipes.DEFAULT if k in opts}
        if 'ops' in flags:
            flags['ops'] = parse_json(flags['ops'])
        return recipes.command(options=flags,**opts)
    if cmd=='doctor':
        from vla2.hardware import doctor
        check(opts.pop('profile','h100-dual')=='h100-dual','unknown profile')
        return doctor(**opts)
    if cmd=='preview':
        return preview(opts)
    if cmd=='plan':
        out = opts.pop('out')
        dry = opts.pop('dry_run',False)
        check(dry or out,'--out required unless --dry-run')
        doc = plan.make(opts)
        return plan.counts(doc) if dry else plan.save(doc,out)
    if cmd=='extend':
        from vla2.ledger import extend
        return extend(opts.pop('parent'),opts.pop('out'),opts,opts.pop('calibration')=='keep')
    root = opts.pop('plan').expanduser().resolve()
    if cmd in ('run','smoke'):
        from vla2.run import run
        return run(root,opts,smoke=cmd=='smoke')
    from vla2.report import document,export
    data = document(root,opts,brief=cmd in ('status','audit'))
    if opts.get('require_complete'):
        coverage = data.get('coverage',data)
        check(coverage['complete'] and not coverage['invalid_attempts'] and not coverage['interrupted_or_running'],
              'not a clean complete measurement')
    if cmd in ('export','report') and 'out' in opts:
        return export(root,data,opts['out'],archive=cmd=='export')
    return data


def entry(argv):
    machine = '--json' in argv
    try:
        opt = args(argv)
        cmd = opt['cmd']
        result = main(opt)
        if cmd=='report' and not machine and 'summary' in result:
            result = {k:result[k] for k in ('coverage','summary','groups','comparisons','interpretation')}
        print(json.dumps(result,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=None if machine else 2))
        return 2 if cmd=='doctor' and not result['ready'] else 0
    except (ValueError,TypeError,KeyError,OSError,RuntimeError,ImportError,subprocess.SubprocessError,EOFError) as e:
        text = f"{type(e).__name__}: {e}"
        print(json.dumps({"error":text},ensure_ascii=False) if machine else text,file=sys.stderr)
        return 2


if __name__=='__main__':
    sys.exit(entry(sys.argv[1:]))
