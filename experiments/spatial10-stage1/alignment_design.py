"""Formal K=8 schedule. Stage identifiers are never inputs to sampling or cell IDs."""
from collections import Counter
import paths
from design import CLOCK, coordinates, dependencies, digest, expected_source, sampling

OFT = "openvla_oft"
PI = "pi05"


def design_rows():
    for stage, model in ((1,OFT),(2,PI),(3,OFT),(4,PI)):
        for base in coordinates():
            if base["model"] != OFT:
                continue
            future = base["policy"] in ("oracle","gain_mismatch")
            if future != (stage >= 3):
                continue
            c = dict(base, model=model)
            if model == PI and c["H"] == 8:
                c["H"] = 10
            yield stage,c


def stage_rows(stage, states, contracts):
    rows=[]
    def bind(c):
        pins=contracts[c["model"]]
        initial=states[f"{c['task']}/{c['trial']}"]
        return dict(**CLOCK,**c,initial=initial,normalization=pins["normalization"],
                    sampling=sampling(c,initial,pins["checkpoint"],pins["sampling"]))
    ids={}
    for number,c in design_rows():
        if c["model"] not in contracts:continue
        cond=bind(c)
        cid=digest(cond)
        ids[digest(c)]=cid
        if number==stage:
            rows.append(dict(cell_id=cid,conditions=cond,requires=[ids[d] for d in dependencies(c)],
                             priority=1,coordinate=c,source=expected_source(c)))
    return rows


if __name__=="__main__":
    print(dict(Counter(stage for stage,_ in design_rows())))


def import_controls(source, dest, rows, smoke):
    from pathlib import Path
    from priority_plan import load
    from priority_runner import restore, signature
    from priority_evidence import inspect_oft, metrics, audit_new
    from batch import check, output, artifacts
    from inventory import read, sha
    source=source.resolve()
    plan,review,pin=load(source)
    check(review["alignment_stage"]==1 and plan["cells"]==rows[:700],"Stage 1 conditions or revision differ")
    done=restore(source,plan,review,pin)
    check(len(done)==700,"Stage 1 incomplete")
    controls={}
    for row in plan["cells"]:
        cid=row["cell_id"]
        entry=done[cid]
        ep=Path(entry["episode"])
        if cid in review["adopted"]:
            receipt=read(entry["receipt"])
            pins=receipt["artifacts"]
            artifacts(pins)
            inspect_oft(ep,row,smoke,legacy=True)
            measured=metrics(ep,row["conditions"])
            revision=receipt["auditor_revision"]
        else:
            pins,measured=audit_new(ep,row,dict(oft=str(smoke)),{})
            check(pins==read(entry["receipt"])["pins"],"Stage 1 evidence changed")
            revision=plan["code"]["commit"]
        check(measured==entry["metrics"],"Stage 1 measurements changed")
        path=dest/(cid+".control.json")
        output(path,dict(source_plan=pin,source_receipt=entry["sha256"],artifacts=pins,
                         signatures={k:signature(k) for k in pins},auditor_revision=revision))
        controls[cid]=dict(episode=str(ep),receipt=str(path),sha256=sha(path),metrics=measured,
                           auditor_revision=revision,measurement_source="legacy" if cid in review["adopted"] else "new")
    return controls
