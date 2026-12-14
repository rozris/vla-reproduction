"""Serial sync -> calibration -> six Aligned Tail runs per model."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from tail_spec import CAL, FIXED, HERE, K, check, condition, matrix, publish, read, sha, trials


def jobs():
    expected = {(m,"sync",FIXED,0) for m in K}
    expected.update((m,"aligned_tail",mode,p) for m in K for mode in (FIXED,CAL) for p in (10,25,50))
    rows = matrix()
    check(len(rows)==len(expected)==14 and set(rows)==expected,"missing/duplicate condition")
    for m in K:
        selected = [r for r in rows if r[0]==m]
        check(selected[0][1]=="sync","calibrate first")
        for row in selected:
            _,mode,b,p = row
            name = "sync" if not p else ("cal_" if b==CAL else "fixed_")+str(p)
            yield row,Path(m)/name


def collect(out,scope):
    from run import report
    profiles = {}
    rows = []
    for row,rel in jobs():
        m,mode,b,p = row
        root = out/rel
        if not (root/"plan.json").exists():continue
        result = report(root)
        plan = read(root/"plan.json")
        c = result.pop("condition")
        check(row==(c["model"],c["mode"],c["period_mode"],c["p"]) and scope==result["scope"] and
              profiles.setdefault(m,plan["profile"])==plan["profile"],"mixed study")
        if b==CAL:
            cal = root.parent/"calibration.json"
            check(sha(cal)==plan["calibration_sha"] and Path(read(cal)["source"])==root.parent/"sync",
                  "foreign calibration")
        rows.append(dict(**c,**result))
    if len(profiles)==2:
        left,right = profiles.values()
        check(left["initial"]==right["initial"] and left["revision"]==right["revision"],"unpaired studies")
    check(rows,"no measurement plans")
    writer = csv.DictWriter(sys.stdout,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--scope",choices=("smoke","study"),default="smoke")
    parser.add_argument("--model",choices=K)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--report",action="store_true")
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
        for row,rel in selected:
            c = condition(*row,preview=True)
            src = str(out/rel.parent/"calibration.json") if row[2]==CAL else None
            print(json.dumps(dict(**c,out=str(out/rel),source=src,scope=a.scope,trials=len(trials(a.scope)),
                                  period_status="known" if not src else "pending_sync")))
        return
    if a.report:return collect(out,a.scope)
    check(a.gpu_authorized and a.gpu_index is not None and a.deadline and a.load_tag
          and a.bytes and a.bytes>0 and a.reserve is not None and a.reserve>=0,"explicit allocation required")
    from smoke import disk_bytes
    spec = dict(scope=a.scope,model=a.model,folders=[str(rel) for _,rel in selected],
                index=a.gpu_index,load=a.load_tag)
    if not a.resume:
        out.mkdir(parents=True)
        publish(out/"sweep.json",spec)
    check(read(out/"sweep.json")==spec,"resume scope mismatch")
    with (out/"sweep.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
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
            if b==CAL:cmd.extend(["--calibration",cal])
            if a.resume and (root/"plan.json").exists():cmd.append("--resume")
            subprocess.run(cmd,check=True,stdin=subprocess.DEVNULL)
            check(disk_bytes(out)<a.bytes,"sweep capacity")
            plan = read(root/"plan.json")
            sync = root.parent/"sync"
            check(read(sync/"plan.json")["profile"]==plan["profile"],"different sync profile")
            if not p:
                import calibrate
                result = calibrate.build(root)
                if not cal.exists():publish(cal,result)
                check(read(cal)==result,"existing calibration differs")
                print(m,"R_ns",result["R_ns"],sha(cal),flush=True)


if __name__=="__main__":main()
