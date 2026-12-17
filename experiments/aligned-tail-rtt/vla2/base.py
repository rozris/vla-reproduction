"""Exact units, pinned inputs and immutable JSON. No simulator imports."""
from decimal import Decimal, localcontext
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import subprocess

from tail_spec import (ALL_SUITES, HERE, K, ROOT, TICK, check, digest, encode,
                       independent_seed, publish, read, sha)

MS = 1_000_000
VERSION = "closed-loop-v2.0"
DATA = Path(__file__).parent
STATES = read(DATA/"states.json")
PAPER = read(HERE/"paper_protocol_v1.json")["paper"]
# Duplicate only the site registry so that pure-Python planning does not import models.
# The live preflight requires this to exactly match unified_design.GPU.
GPU = {0: ("GPU-42b71344-e33b-7098-6a17-316832e40bd3", "0000:98:00.0"),
       1: ("GPU-b0d51d59-4a63-409b-02d3-43791d745be3", "0000:a8:00.0")}


def revision():
    if not (ROOT/".git").exists():
        return "source-export"
    return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()


def pins():
    lock = ROOT/"repro/assets.lock.json"
    return dict(lock=sha(lock), libero=read(lock)["libero"], states=sha(DATA/"states.json"),
                policy_server=sha(HERE/"policy_server.py"), wire=sha(HERE/"tail_wire.py"),
                paper=sha(HERE/"paper_protocol_v1.json"),
                modules=digest({p.name: sha(p) for p in sorted(DATA.glob("*.py"))}))


def require_unique(pairs):
    check(len(dict(pairs)) == len(pairs), "duplicate JSON field")
    return dict(pairs)


def parse_json(value):
    if isinstance(value, (dict, list)):
        return value
    raw = str(value)
    if not raw.lstrip().startswith(("{", "[")):
        raw = Path(raw).expanduser().read_text()
    return json.loads(raw, object_pairs_hook=require_unique, parse_float=str,
                      parse_constant=lambda x: check(False, "nonfinite JSON: "+x))


def locked(body):
    check("sha256" not in body, "reserved hash field")
    return dict(body, sha256=digest(body))


def checked(path):
    path = Path(path)
    check(not path.is_symlink() and path.is_file(), "missing or linked file: "+str(path))
    body = read(path)
    pin = body.pop("sha256")
    check(digest(body) == pin, "digest mismatch: "+str(path))
    return dict(body, sha256=pin)


def dec(x, allow_zero=False):
    s = str(x)
    check(len(s) <= 36 and re.fullmatch(r'(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)', s),
          f"expected unsigned decimal (no units): {s}")
    f = Fraction(s)
    check(f > 0 or allow_zero, "value must be positive")
    return f


def integer(s, minimum=None, maximum=None):
    check(re.fullmatch(r"[+-]?[0-9]{1,12}", str(s)), f"integer required: {s}")
    n = int(s)
    check((minimum is None or n >= minimum) and (maximum is None or n <= maximum),
          f"integer {n} outside {minimum}..{maximum}")
    return n


def compact(x):
    """Encode an exact ns count as an integer or a canonical ratio string."""
    f = Fraction(x)
    return f.numerator if f.denominator == 1 else str(f)


def decimal(x):
    f = Fraction(x)
    with localcontext() as ctx:
        ctx.prec = 48
        value = format(Decimal(f.numerator)/Decimal(f.denominator), 'f')
    return value.rstrip('0').rstrip('.') if '.' in value else value


def csvlist(value):
    if isinstance(value, list):
        values = list(map(str, value))
    else:
        values = str(value).split(',')
    values = [v.strip() for v in values]
    check(values and all(values), "empty option or list member")
    return values


def ids(value, max_id):
    result = []
    for part in csvlist(value):
        ends = part.split('-')
        check(len(ends) <= 2, "expected ID or start-end")
        lower, upper = (integer(e, 0, max_id) for e in [ends[0], ends[-1]])
        check(lower <= upper, "descending ID range")
        result.extend(range(lower, upper+1))
    check(len(result) == len(set(result)), "duplicate IDs are not independent trials")
    return result


def new_root(path):
    path = Path(path).expanduser()
    check(not path.is_symlink() and not path.exists(), f"output must be new: {path}")
    path = path.resolve()
    check(not path.is_relative_to(ROOT), "use an external output directory")
    for parent in path.parents:
        check(not any((parent/n).exists() for n in
                      ("plan.json", "sweep.json", "manifest.json", "step2-manifest.json", "p50.lock")),
              "refusing to write inside an existing campaign")
    path.mkdir(parents=True, mode=0o700)
    return path
