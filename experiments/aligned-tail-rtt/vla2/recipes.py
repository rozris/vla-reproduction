"""Declarative index transformations; no Python evaluation or value mutation."""
from fractions import Fraction
from itertools import product
import math
import os
from pathlib import Path
import re

from .base import (K, check, compact, csvlist, integer, locked, checked, parse_json, publish)

DEFAULT = dict(switch="drain", skip="zero", bounds="error", round="half_up",
               trigger_offset=0, skip_offset=0, switch_delay_actions=0,
               scope="subsequent", take="all", order="identity", indices=None, ops=[])
RECIPES = {
    "sync_k": dict(sync=True, fixed_ms="50"),
    "tail_fixed": dict(skip="lead", fixed_ms="50"),
    "tail_b": dict(skip="lead"),
    "tail_a": dict(skip="lead", physics_ms="control"),
    "fifo_k": {},
    "fifo_a": dict(physics_ms="control"),
    "rtt_drop_fifo": dict(skip="rtt", bounds="clamp"),
    "arr_head": dict(switch="arrival"),
    "arr_align": dict(switch="arrival", skip="elapsed", bounds="clamp"),
}
AXES = tuple(x for x in DEFAULT if x not in ('ops', 'indices'))


def split(value):
    if isinstance(value, list):
        return value
    depth, start, result = 0, 0, []
    for i, ch in enumerate(str(value)+','):
        depth += (ch == '(')-(ch == ')')
        check(0 <= depth <= 1, "bad recipe parentheses")
        if not depth and ch == ',':
            part = str(value)[start:i].strip()
            check(part, 'empty option')
            result.append(part)
            start = i+1
    check(not depth, 'unbalanced parentheses')
    return result


def position(s, size):
    return integer(s, -size, size-1) % size


def reorder(values, op):
    n = len(values)
    if op in ("identity", "reverse"):
        return values if op == 'identity' else values[::-1]
    match = re.fullmatch(r"(swap|move|perm|rotate)\(([^()]+)\)", str(op))
    check(match, f"unsupported order: {op}")
    name, args = match.groups()
    args = csvlist(args)
    if name == 'rotate':
        check(len(args) == 1, "rotate(n)")
        i = integer(args[0]) % n
        return values[i:]+values[:i]
    p = [position(x, n) for x in args]
    if name == 'perm':
        check(sorted(p) == list(range(n)), "perm needs every index exactly once")
        return [values[i] for i in p]
    i, j = p
    check(i != j, "duplicate positions")
    new = list(values)
    if name == 'move':
        new.insert(j, new.pop(i))
    else:
        new[i], new[j] = values[j], values[i]
    return new


def direct(spec, k):
    out = []
    for part in csvlist(spec):
        if ':' in part:
            x, y = part.split(':')
            lo = position(x, k)
            hi = integer(y, -k, k)
            hi = k+hi if hi < 0 else hi
            check(lo < hi, "empty indices slice")
            out.extend(range(lo, hi))
        else:
            out.append(position(part, k))
    check(out and len(out) == len(set(out)), "empty or duplicate source indices")
    return out


def transform(seq, op):
    take = op.get("take", "all")
    if take != "all":
        seq = seq[:integer(take, 1, len(seq))]
    return reorder(seq, op.get("order", "identity"))


def select(r, k, lead, first, elapsed, rtt, control):
    """Return original indices, never indices into an already modified chunk."""
    enabled = r["scope"] in ('all', 'first' if first else 'subsequent')
    rule = r["skip"]
    if first and not r["first_skip"]:
        rule = 'zero'
    elif not first and r['scope']=='first':
        rule = r['base_skip']
    raw = {"zero": 0, "lead": lead, "elapsed": elapsed, "rtt": Fraction(rtt)/control}.get(rule)
    if raw is None:
        raw = integer(rule.split(':')[1], 0)
    rounded = int(raw)
    if rule == "rtt":
        rounded = dict(floor=math.floor(raw), half_up=math.floor(raw+Fraction(1, 2)),
                       ceil=math.ceil(raw))[r["round"]]
    adjusted = rounded + (r["skip_offset"] if enabled else 0)
    skip = min(k-1, max(0, adjusted))
    if enabled and r['indices'] is not None:
        seq = direct(r["indices"], k)
        adjusted = rounded = skip = raw = 0
    else:
        check(skip == adjusted or r["bounds"] == 'clamp', f"skip {adjusted}: use --bounds clamp")
        seq = list(range(skip, k))
    if enabled:
        seq = transform(seq, r)
    for op in r["ops"]:
        if op.get("scope", r["scope"]) in ("all", "first" if first else "subsequent"):
            seq = transform(seq, op)
    return dict(indices=seq, skip_raw=compact(raw), skip_rounded=rounded, skip_adjusted=adjusted,
                skip=skip, clamp=int(adjusted != skip), selection_drop=k-skip-len(seq))


def recipe(base, opts):
    check(set(opts) <= set(DEFAULT), f"unknown recipe options: {set(opts)-set(DEFAULT)}")
    check(base in RECIPES, 'unknown base recipe')
    if opts.get('indices') is not None:
        check(not {'skip','skip_offset','round'}.intersection(opts),
              'direct indices cannot be combined with explicit skip options')
    r = {**DEFAULT, **RECIPES[base], **opts}
    r['base_skip'] = RECIPES[base].get('skip','zero')
    r['first_skip'] = 'skip' in opts and r['scope'] in ('all','first')
    r['sync'] = base == 'sync_k'
    check(r["switch"] in ("arrival", "drain") and r["scope"] in ("first", "all", "subsequent")
          and r["bounds"] in ("error", "clamp") and r["round"] in ("floor", "half_up", "ceil"),
          "invalid switch, scope, bounds or rounding")
    check(r["skip"] in ("zero","lead","elapsed","rtt") or re.fullmatch(r"fixed:[0-9]+", r["skip"]),
          "invalid skip")
    check("round" not in opts or r['skip'] == 'rtt', "round is specific to rtt")
    for key in ('skip_offset', 'trigger_offset', 'switch_delay_actions'):
        r[key] = integer(r[key], 0 if key == 'switch_delay_actions' else None)
    check(not r["switch_delay_actions"] or r["switch"] == "arrival", "delay requires arrival")
    check(isinstance(r['ops'], list), "ops must be an array")
    for op in r['ops']:
        check(isinstance(op, dict) and set(op) <= {'order','scope','take'} and
              set(op).intersection({'order','take'}) and
              op.get('scope','all') in ('first', 'all', 'subsequent'), "invalid ops; use order/take/scope")
    return r


def validate(r, k, lead):
    t = lead+r['trigger_offset']
    check((r['sync'] and not lead and not t) or (not r['sync'] and 1 <= t <= k//2),
          f"trigger L+offset={t} outside [1,{k//2}]")
    if r['sync']:
        check(r['switch']=='drain' and r['skip']=='zero' and not r['skip_offset'],
              'sync_k consumes complete chunks')
    variants = set()
    # Enumerate all reachable RTT rounding bins and elapsed counts BEFORE a GPU may start.
    # An arbitrarily long RTT must converge to a legal clamped selection.
    for first in (True, False):
        variable = r['skip'] if not first or r['first_skip'] else 'zero'
        if not first and r['scope']=='first':
            variable = r['base_skip']
        levels = [0]
        if variable == 'rtt':
            check(r['bounds']=='clamp', "unbounded RTT requires --bounds clamp")
            levels = list(range(0, k+2))+[k+abs(r['skip_offset'])+1]
        elif variable == 'elapsed':
            levels = range(1, t+1) if r['switch']=='arrival' or r['take']!='all' or r['ops'] else [t]
        for d in levels:
            try:
                info = select(r, k, lead, first, 0 if first else d, max(1, d*10), 10)
            except ValueError as e:
                raise ValueError(f"candidate length K={k}, L={lead}, bin={d}: {e}; "
                                 "try --order identity --take all --bounds clamp") from e
            variants.add(tuple(info['indices']))
    return sorted(map(list, variants))


def expand(name, custom, cfg, k, lead):
    body = custom.get(name, dict(base=name, options={}))
    check(body['base'] in RECIPES, f'unknown recipe: {name}')
    axes = {a:split(cfg[a]) for a in AXES if a in cfg}
    check(all(axes.values()), 'empty axis')
    for row in product(*axes.values()):
        opts = {**body['options'], **dict(zip(axes, row))}
        for key in ('indices', 'ops'):
            if key in cfg:
                opts[key] = cfg[key]
        r = recipe(body['base'], opts)
        candidates = validate(r, k, lead)
        yield r, candidates, opts


def directory():
    return Path(os.environ.get('VLA_RECIPE_DIR', '~/.config/vla2/recipes')).expanduser()


def path(name):
    check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}",name), 'unsafe recipe name')
    return directory()/(name+'.json')


def read_recipe(name):
    doc = checked(path(name))
    check(doc['name'] == name and doc['base'] in RECIPES, 'wrong recipe identity')
    return {'base':doc['base'], 'options':doc['options']}


def command(action, name=None, base=None, options=None, out=None, source=None):
    if action == 'list':
        result = {k:recipe(k,{}) for k in RECIPES}
        for p in sorted(directory().glob('*.json')):
            doc = read_recipe(p.stem)
            result[p.stem] = dict(doc,expanded=recipe(doc['base'],doc['options']))
        return result
    if action == 'import':
        data = parse_json(source)
        check(data == locked({k:data[k] for k in ('name','base','options')}), 'invalid recipe export')
        name, base, options = name or data['name'], data['base'], data['options']
    check(name, 'recipe name required')
    if action in ('show','export'):
        result = locked(dict(name=name, **(dict(base=name, options={}) if name in RECIPES else read_recipe(name))))
        if action == 'export' and out:
            publish(Path(out), result)
        return result
    check(name not in RECIPES and base in RECIPES, "choose a new name and a built-in --base")
    target = path(name)
    r = recipe(base, options)
    errors = []
    for k in K.values():
        for l in ([0] if r['sync'] else range(1,k//2+1)):
            try:
                validate(r,k,l)
            except ValueError as e:
                errors.append(str(e))
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                data = locked(dict(name=name, base=base, options=options))
                publish(target, data)
                return data
    raise ValueError(errors[0])
