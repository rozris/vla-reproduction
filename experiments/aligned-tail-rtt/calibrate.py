"""Derive calibration exclusively from complete, independently audited sync trials."""
import argparse
from pathlib import Path
from tail_spec import OBJECT_SCHEMAS,ENERGY,DESIGNS,check,digest,load_plan,read,sha,publish,trials,FIXED


def calculate(profile,scope,items):
    maxima = {}
    for row in items:
        uid = row["id"]
        check(uid not in maxima and row["status"]=="PASS","duplicate or invalid sync trial")
        s = row["summary"]
        check(type(s["max_rtt_ns"]) is int and s["max_rtt_ns"]>0 and s["issued"]>0,"invalid maximum")
        maxima[uid] = dict(max_ns=s["max_rtt_ns"],count=s["issued"],log_sha=row["files"]["requests.csv"])
    layout = DESIGNS.get(profile.get("experiment"))
    ids = layout.trials(scope) if layout else trials(scope)
    check(set(maxima)==set(ids),"incomplete calibration")
    result = dict(schema="sync-max-v3",scope=scope,profile=digest(profile),episodes=maxima,
                R_ns=[sum(v["max_ns"] for v in maxima.values()),len(maxima)],factor=[3,2])
    if layout:
        result.update(schema=layout.schema+".sync-max",suite=profile["suite"],model=profile["model"],trials=ids)
    if profile.get("experiment")==ENERGY:
        result["energy"] = profile["energy"]
    return result


def build(root):
    from tail_audit import done
    raw = read(root/"plan.json")
    check(raw["condition"]["mode"]==("sync_k" if raw["schema"] in OBJECT_SCHEMAS else "sync") and raw["condition"]["period_mode"]==FIXED
          and raw["calibration_path"] is None,"sync required")
    p = load_plan(root)
    result = calculate(p["profile"],p["scope"],done(root,p).values())
    return dict(result,source=str(root.resolve()),source_sha=sha(root/"plan.json"))


def verified(path,profile,scope):
    value = read(path)
    check(value["profile"]==digest(profile) and value["scope"]==scope,"different calibration profile or scope")
    check(value==build(Path(value["source"])),"calibration drift")
    return value


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    result = build(a.input)
    publish(a.out,result)
    print("R_ns (numerator, denominator)",result["R_ns"],"SHA256",sha(a.out))
