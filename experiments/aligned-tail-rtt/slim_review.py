"""Read-only phase gate layered on the existing p50 oracle."""
import argparse
import json
from pathlib import Path

from p50_protocol import SPEC, audit, snapshot
from tail_spec import K, check, digest, read, sha

MODES = ("sync_k","tail_b","fifo_k")


def closed_rounds(root, profiles, rows, modes, serial):
    release = ("start","evaluate")
    lists = {mode: [] for mode in modes}
    refs = {}
    for r in rows:
        mode, rnd = r["condition_id"], r["round_id"]
        check(mode in lists and isinstance(rnd, str) and len(rnd)==32 and set(rnd)<=set("0123456789abcdef"),
              "invalid round reference")
        refs.setdefault(rnd,[]).append(r)
    rounds = root/"rounds"
    check(rounds.is_dir() and not rounds.is_symlink(),"missing rounds directory")
    seen = set()
    for d in rounds.iterdir():
        check(d.is_dir() and not d.is_symlink() and d.name in refs,"unaccounted round; investigate before proceeding")
        rec = d/"end.json"
        files = [d/"round.json",rec,*(d/name for name in release)]
        check(all(f.is_file() and not f.is_symlink() and f.stat().st_nlink==1 for f in files), "missing or unsafe round receipt")
        spec, end = read(files[0]), read(rec)
        models, mode = spec["models"], spec["mode"]
        expected = set(K) if not serial else {refs[d.name][0]["model"]}
        check(spec["approval"] is True and mode in modes and set(models)==expected and len(models)==len(expected)
              and spec["sweep"]==sha(root/"sweep.json") and spec["profile"]=={m:digest(profiles[m]) for m in models},
              "bad round identity")
        check(end["status"]=="ok" and end["codes"]==dict.fromkeys(models,0)
              and all(type(x) is int and x==0 for x in end["codes"].values()), "round did not finish cleanly")
        start_ns, end_ns = end["start_ns"], end["end_ns"]
        rstart,reval = map(lambda key:read(d/key)["at_ns"],release)
        check(0 < start_ns <= rstart <= reval < end_ns,"invalid round timing")
        check(all(r["model"] in expected and r["condition_id"]==mode and reval<=r["start_ns"]<r["end_ns"]<=end_ns
                  for r in refs[d.name]), "trial outside referenced round")
        if serial:
            check(all(r["peer_overlap_ns"]==0 for r in refs[d.name]), "unexpected serial overlap")
        else:
            check(all(any(r["model"]==m and r["peer_overlap_ns"]>0 for r in refs[d.name]) for m in models),
                  "no verified peer interval in round")
        lists[mode].extend(models)
        seen.add(d.name)
    check(set(refs)==seen and all(sorted(got)==sorted(K) for got in lists.values()),
          "need exactly one closed round per requested mode/model lane")
    return len(seen)


def review(root, phase):
    before = snapshot(root)
    h, rows, cov = audit(root)
    scope = "pilot" if phase in ("sync","compare") else "smoke"
    schema = SPEC["schemas"][0 if phase=="serial" else 1]
    check(cov["invalid_attempts"]==0, "invalid attempts; investigate before proceeding")
    check(h["scope"]==scope and h["schema"]==schema and root.parent.name==h["suite"], "wrong phase scope")
    if phase == "sync":
        check(cov["valid"]==cov["sync_valid"]==cov["sync_planned"]==100 and len(cov["calibrations"])==2
              and not cov["complete"], "pilot sync is not ready for compare")
    else:
        check(cov["complete"] and cov["valid"]==(12 if scope=="smoke" else 300), "incomplete phase")
    rounds = closed_rounds(root,h["profiles"],rows,("sync_k",) if phase=="sync" else MODES,phase=="serial")
    check(before==snapshot(root),"concurrent evidence update")
    return dict(cov, phase=phase, closed_rounds=rounds, phase_pass=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--phase",choices=("serial","dual","sync","compare"),required=True)
    a=p.parse_args()
    print(json.dumps(review(a.root.resolve(strict=True),a.phase)))
