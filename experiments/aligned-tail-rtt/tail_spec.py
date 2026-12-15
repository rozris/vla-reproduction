"""Separate experiment namespace. Durations are integer nanoseconds or exact ratios."""
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE = HERE.parent / "spatial10-stage1"
sys.path.insert(1, str(STAGE))
import paths  # register existing simulation, model and audit modules

K = {"openvla_oft": 8, "pi05": 10}
FIXED, CAL = "fixed_50ms", "rtt_calibrated"
CAL50 = "rtt_calibrated_physics50"
CALIBRATED = (CAL, CAL50)
SCHEMA = "aligned-tail-rtt-v3"
TICK = 2_000_000
SUITE = "libero_spatial"
BUDGET = 220


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def publish(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(encode(value) + b"\n")
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink()


def trials(scope):
    check(scope in ("study", "smoke"), "invalid scope")
    if scope == "smoke":
        return ["0/0", "6/0"]
    return [f"{t}/{i}" for t in range(10) for i in range(10)]


def matrix():
    return [(m, mode, period, p) for m in K for mode, period, levels in
            [("sync", FIXED, [0]), ("aligned_tail", FIXED, [10,25,50]),
             ("aligned_tail", CAL, [10,25,50]), ("aligned_tail", CAL50, [10,25,50])] for p in levels]


def condition(model, mode, period, p, calibration=None, *, preview=False):
    check(type(p) is int and (model,mode,period,p) in matrix(), "unsupported condition")
    k = K[model]
    lead = (k*p+99)//100
    check(not lead or 0 < 2*lead <= k, "single pending slot")
    if period == FIXED:
        check(calibration is None, "fixed mode never takes calibration")
        target = Fraction(50_000_000)
    elif calibration is None:
        check(preview, "calibration required")
        target = None
    else:
        total, n = calibration["R_ns"]
        check(all(type(x) is int and x > 0 for x in (total,n)), "invalid RTT")
        target = Fraction(3*total, 2*n*lead)
    q = -(-target // TICK) if target else None
    control = q*TICK if q else None
    physical = control if period == CAL else 50_000_000
    ticks = physical//TICK if physical else None
    ratio = lambda x: [x.numerator,x.denominator]
    return dict(model=model,mode=mode,period_mode=period,p=p,K=k,L=lead,D=k-lead,
                effective_pct=100*lead/k, target_ns=ratio(target) if target else None,
                control_period_ns=control,physics_period_ns=physical,physics_ticks=ticks,
                ticks=ticks,period_ns=control,
                rounding_ns=ratio(q*TICK-target) if q else None)


def make_plan(profile, scope, mode, period, p, cal_file=None):
    calibration = None
    pin = sha(cal_file) if cal_file else None
    if cal_file:
        from calibrate import verified
        calibration = verified(cal_file,profile,scope)
        check(pin==sha(cal_file),"calibration changed during verification")
    go = profile.get("experiment")==GO
    if go:
        validate_profile(profile,scope)
        c = go_condition(profile["suite"],profile["model"],mode,period,p,calibration)
    else:
        check(profile.get("suite",SUITE)==SUITE and "experiment" not in profile,"foreign profile")
        c = condition(profile["model"],mode,period,p,calibration)
    body = dict(schema=GO if go else SCHEMA,profile=profile,scope=scope,condition=c,
                trials=go_trials(scope) if go else trials(scope),calibration_sha=pin,
                calibration_path=str(cal_file.resolve()) if cal_file else None)
    return dict(body,measurement_id=digest({k:v for k,v in body.items() if k!="calibration_path"}))


def load_plan(root):
    plan = read(root/"plan.json")
    check(plan["schema"] in (SCHEMA,GO),"legacy plan is read-only; use its original revision")
    c = plan["condition"]
    file = plan["calibration_path"]
    check(plan==make_plan(plan["profile"],plan["scope"],c["mode"],c["period_mode"],c["p"],
                          Path(file) if file else None),"plan or calibration changed")
    return plan


GO = "go_b_v1"
SUITES = {"libero_goal":300, "libero_object":280}


def go_trials(scope):
    check(scope in ("smoke","pilot"),"invalid GO scope")
    return trials("smoke") if scope=="smoke" else [f"{t}/{i}" for t in range(10) for i in range(5)]


def go_condition(suite,model,mode,period,p,calibration=None,*,preview=False):
    check(suite in SUITES and ((mode,period,p)==("sync",FIXED,0) or
          (mode=="aligned_tail" and period==CAL50 and p in (10,50))),"unsupported GO condition")
    c = condition(model,mode,period,p,calibration,preview=preview)
    return dict(c,suite=suite,budget=SUITES[suite],experiment=GO)


def budget_for(c):
    if "experiment" not in c:
        check("suite" not in c and "budget" not in c,"unexpected Spatial override")
        return BUDGET
    check(c["experiment"]==GO and c["suite"] in SUITES and c["budget"]==SUITES[c["suite"]]
          and (c["mode"],c["period_mode"],c["p"]) in
          (("sync",FIXED,0),("aligned_tail",CAL50,10),("aligned_tail",CAL50,50)),"GO contract")
    return c["budget"]


def go_tasks(suite,scope):
    from contextlib import redirect_stdout
    from libero.libero import benchmark
    from physics import digest as state_hash
    ids = go_trials(scope)
    check(suite in SUITES,"unexpected benchmark")
    with redirect_stdout(sys.stderr):
        bench = benchmark.get_benchmark_dict()[suite](task_order_index=0)
    tasks,initial = {},{}
    for t in sorted({int(uid.split("/")[0]) for uid in ids}):
        tasks[str(t)] = task_identity(bench.get_task(t),suite)
        states = bench.get_task_init_states(t)
        for uid in ids:
            task,i = map(int,uid.split("/"))
            if task==t:
                check(i<len(states),"missing initial state "+uid)
                initial[uid] = state_hash(states[i])
    return dict(tasks=tasks,initial=initial)


def task_identity(task,suite):
    from libero.libero import get_libero_path
    check(task.problem_folder==suite and task.language and task.name,"task identity")
    bddl = Path(get_libero_path("bddl_files"))/suite/task.bddl_file
    initial = Path(get_libero_path("init_states"))/suite/task.init_states_file
    return dict(name=task.name,language=task.language,language_sha=digest(task.language),
                bddl=task.bddl_file,bddl_sha=sha(bddl),states=task.init_states_file,states_sha=sha(initial))


def validate_profile(profile,scope):
    suite,model = profile["suite"],profile["model"]
    ids = go_trials(scope)
    check(profile["experiment"]==GO and profile["scope"]==scope and profile["budget"]==SUITES[suite]
          and profile["K"]==K[model] and profile["seed"]==7 and profile["env_seed"]==0
          and profile["resolution"]==256 and profile["warmups"]==2 and profile["stabilize"]==10
          and profile["reset_after_warmup"] is True and profile["tick_ns"]==TICK
          and profile["precision"]=="bf16" and set(profile["initial"])==set(ids)
          and set(profile["tasks"])=={uid.split("/")[0] for uid in ids},"GO profile")
    for task in profile["tasks"].values():
        check(task["language_sha"]==digest(task["language"]),"language digest")
    from go_assets import validate_binding
    validate_binding(profile)
