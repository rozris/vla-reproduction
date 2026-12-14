"""Serial sync -> calibration -> nine Aligned Tail runs per model."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from tail_spec import CAL, CAL50, CALIBRATED, SCHEMA, FIXED, HERE, K, check, condition, matrix, publish, read, sha, trials


def jobs():
    expected = {(m,"sync",FIXED,0) for m in K}
    expected.update((m,"aligned_tail",mode,p) for m in K for mode in (FIXED,CAL,CAL50) for p in (10,25,50))
    rows = matrix()
    check(len(rows)==len(expected)==20 and set(rows)==expected,"missing/duplicate condition")
    for m in K:
        selected = [r for r in rows if r[0]==m]
        check(selected[0][1]=="sync","calibrate first")
        for row in selected:
            _,mode,b,p = row
            name = "sync" if not p else {CAL:"cal_",CAL50:"cal_phys50_",FIXED:"fixed_"}[b]+str(p)
            yield row,Path(m)/name


def collect(out,scope,analysis=None,selected=None):
    from comparison import collect as audited_report
    return audited_report(out,scope,selected if selected is not None else list(jobs()),analysis)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--scope",choices=("smoke","study"),default="smoke")
    parser.add_argument("--model",choices=K)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--report",action="store_true")
    parser.add_argument("--analysis",type=Path,help="write paired evidence with --report")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--gpu-authorized",action="store_true")
    parser.add_argument("--gpu-index",type=int,choices=[0,1])
    parser.add_argument("--deadline")
    parser.add_argument("--load-tag")
    parser.add_argument("--bytes",type=int)
    parser.add_argument("--reserve",type=int)
    a = parser.parse_args()
    out = a.out.resolve()
    selected = [(row,rel) for row,rel in jobs() if not a.model or row[0]==a.model]
    if a.dry_run:
        verified = {}
        for row,rel in selected:
            src = out/rel.parent/"calibration.json" if row[2] in CALIBRATED else None
            if src and src.exists() and src not in verified:
                import calibrate
                profile = read(src.parent/"sync/plan.json")["profile"]
                check(profile["model"]==row[0] and read(src)["source"]==str(src.parent/"sync")
                      and (a.gpu_index is None or a.gpu_index==profile["device"]["index"])
                      and (not a.load_tag or a.load_tag==profile["load"]),"foreign calibration")
                verified[src] = calibrate.verified(src,profile,a.scope)
            c = condition(*row,verified.get(src),preview=True)
            print(json.dumps(dict(**c,out=str(out/rel),source=str(src) if src else None,scope=a.scope,
                                  trials=len(trials(a.scope)),calibration_sha=sha(src) if src in verified else None,
                                  period_status="known" if c["control_period_ns"] is not None else "pending_sync")))
        return
    check(a.report or a.analysis is None,"--analysis needs --report")
    if a.report:return collect(out,a.scope,a.analysis,selected)
    check(a.gpu_authorized and a.gpu_index is not None and a.deadline and a.load_tag
          and a.bytes and a.bytes>0 and a.reserve is not None and a.reserve>=0,"explicit allocation required")
    from smoke import disk_bytes
    revision = subprocess.check_output(["git","-C",HERE,"rev-parse","HEAD"],text=True).strip()
    spec = dict(schema=SCHEMA,revision=revision,scope=a.scope,model=a.model,folders=[str(rel) for _,rel in selected],
                index=a.gpu_index,load=a.load_tag)
    if not a.resume:
        out.mkdir(parents=True)
        publish(out/"sweep.json",spec)
    check(read(out/"sweep.json")==spec,"resume scope mismatch")
    with (out/"sweep.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pins = {}
        for row,rel in selected:
            check(not (out/"STOP").exists(),"sweep stopped")
            m,mode,b,p = row
            root = out/rel
            cal = root.parent/"calibration.json"
            remaining = a.bytes-disk_bytes(out)+disk_bytes(root)
            cmd = [sys.executable,HERE/"run.py","--model",m,"--mode",mode,"--period-mode",b,
                   "--overlap-pct",str(p),"--scope",a.scope,"--out",root,"--gpu-authorized",
                   "--gpu-index",str(a.gpu_index),"--deadline",a.deadline,"--load-tag",a.load_tag,
                   "--bytes",str(remaining),"--reserve",str(a.reserve)]
            if b in CALIBRATED:
                check(pins[m]==sha(cal),"shared calibration changed")
                cmd.extend(["--calibration",cal])
            if a.resume and (root/"plan.json").exists():cmd.append("--resume")
            subprocess.run(cmd,check=True,stdin=subprocess.DEVNULL)
            check(disk_bytes(out)<a.bytes,"sweep capacity")
            plan = read(root/"plan.json")
            check(plan["schema"]==SCHEMA and plan["profile"]["revision"]==revision and
                  plan["calibration_sha"]==(pins[m] if b in CALIBRATED else None),"sweep binding")
            sync = root.parent/"sync"
            check(read(sync/"plan.json")["profile"]==plan["profile"],"different sync profile")
            if not p:
                import calibrate
                result = calibrate.build(root)
                if not cal.exists():publish(cal,result)
                check(read(cal)==result,"existing calibration differs")
                pins[m] = sha(cal)
                print(m,"R_ns",result["R_ns"],pins[m],flush=True)


if __name__=="__main__":main()
