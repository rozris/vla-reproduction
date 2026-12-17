"""Read-only legacy discovery. Never reinterpret a legacy trace as a v2 trace."""
import csv
import json
from pathlib import Path
import tarfile

from .base import check, read, sha
from tail_spec import (SCHEMA, FOUR, GO, ENERGY, OBJECT_SCHEMAS, P50_SCHEMAS, STEP2_SCHEMAS)

ENTRIES = {SCHEMA:'sweep.py',GO:'go_sweep.py',FOUR:'libero4_sweep.py',ENERGY:'energy_sweep.py',
           **{s:'object_diag.py' for s in OBJECT_SCHEMAS},
           **{s:'p50_diag.py' for s in P50_SCHEMAS},
           **{s:'step2_diag.py' for s in STEP2_SCHEMAS}}


def inspect(path):
    p = Path(path)
    if p.is_file() and tarfile.is_tarfile(p):
        return archive(p)
    if p.is_dir():
        p = next((p/k for k in ('sweep.json','plan.json','coverage.json') if (p/k).exists()),None)
    check(p and p.is_file(), "no legacy header")
    data = read(p)
    schemas = ([data['schema']] if 'schema' in data else
               [v.get('schema') for v in data.get('suites',{}).values() if isinstance(v,dict)])
    check(schemas and all(s in ENTRIES for s in schemas), "unknown legacy schema; use its original checkout")
    return dict(entries={s:ENTRIES[s] for s in schemas}, conditions=data.get('conditions',data.get('condition')),
                scope=data.get('scope'),note='read only; run the indicated original entry to replay raw data')


def archive(path):
    results = []
    with tarfile.open(path) as tf:
        def data(name):
            member = tf.getmember(name)
            check(member.isfile() and 0 <= member.size <= 100_000_000, "bad report member")
            return tf.extractfile(member).read().decode()
        for name in tf.getnames():
            if not name.endswith("/coverage.json"):
                continue
            prefix = name.rsplit('/',1)[0]
            cov = json.loads(data(name))
            schemas = list({v.get('schema') for v in cov.get("suites",{}).values() if isinstance(v,dict)})
            item = dict(path=prefix,schemas=schemas,entry=[ENTRIES.get(s,"original checkout") for s in schemas],
                        planned=cov.get('planned'),invalid=cov.get('invalid_attempts'),missing=cov.get('missing'))
            if len(schemas)==1 and schemas[0] in STEP2_SCHEMAS and len(cov['suites'])==1:
                from step2_report import tables, screen, METRICS
                suite, = cov['suites']
                scope = cov['suites'][suite]['scope']
                rows = list(csv.DictReader(data(prefix+'/trials.csv').splitlines()))
                for r in rows:
                    check(r['success'] in ('True','False'),'invalid success flag')
                    r['success'] = r['success']=='True'
                    for key in (*METRICS,'max_late_arrival_steps','late_arrival_count'):
                        r[key] = float(r[key]) if r[key] else None
                xy = tables(rows,[suite],scope)
                summary = xy['summary']
                check(len(xy['missing'])==cov['missing'] and len(rows)+cov['missing']==cov['planned'],
                      'legacy coverage mismatch')
                item.update(valid=len(rows),successes=sum(r['success'] for r in rows),
                            failures=sum(not r['success'] for r in rows),
                            cells=[{k:r[k] for k in ('model','condition_id','valid','successes','sr')}
                                   for r in summary],screen=screen(summary)['status'])
            results.append(item)
    check(results, "no recognized report tables")
    return dict(sha256=sha(path),reports=results,note='CSV re-aggregation only, not raw wire re-audit')
