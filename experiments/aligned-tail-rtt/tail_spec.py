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
    schema = profile.get("experiment",SCHEMA)
    go = schema in DESIGNS
    if go:
        validate_profile(profile,scope)
        if schema in OBJECT_SCHEMAS:
            from object_spec import modes
            check(mode in modes(profile["with_head"]), "outside selected plan")
        c = DESIGNS[schema].condition(profile["suite"],profile["model"],mode,period,p,calibration)
    else:
        check(profile.get("suite",SUITE)==SUITE and "experiment" not in profile,"foreign profile")
        c = condition(profile["model"],mode,period,p,calibration)
    if schema in MULTI_SUITE_QUEUE_SCHEMAS:
        c.update(H=c["K"],calibration_group=[profile[k] for k in ("suite","model","scope","allocation_sha")])
    body = dict(schema=schema,profile=profile,scope=scope,condition=c,
                trials=DESIGNS[schema].trials(scope) if go else trials(scope),calibration_sha=pin,
                calibration_path=str(cal_file.resolve()) if cal_file else None)
    if schema==ENERGY:
        body["energy"] = profile["energy"]
    return dict(body,measurement_id=digest({k:v for k,v in body.items() if k!="calibration_path"}))


def load_plan(root):
    plan = read(root/"plan.json")
    check(plan["schema"] in (SCHEMA,*DESIGNS),"legacy plan is read-only; use its original revision")
    c = plan["condition"]
    file = plan["calibration_path"]
    check(plan==make_plan(plan["profile"],plan["scope"],c["mode"],c["period_mode"],c["p"],
                          Path(file) if file else None),"plan or calibration changed")
    return plan


GO = "go_b_v1"
SUITES = {"libero_goal":300, "libero_object":280}


FOUR = "libero4_b_v1"
ENERGY = "libero4_b_energy_v1"
FOUR_SCHEMAS = (FOUR, ENERGY)
ALL_SUITES = {SUITE:220, **SUITES, "libero_10":520}
SEED_RULE = "sha256-json32-v1"


class SuitePlan:
    """An explicit namespace for the sweep, its assets, trials and calibrations."""

    def __init__(self,schema,budgets,levels,counts):
        self.schema = schema
        self.budgets = budgets
        self.levels = levels
        self.counts = counts
        self.groups = {s+"__"+m:(s,m) for s in budgets for m in K}
        self.folders = {0:"sync", **{p:f"cal_phys50_{p}" for p in levels}}

    def trials(self,scope):
        if scope=="smoke":
            return trials("smoke")
        check(scope in self.counts,"invalid scope for "+self.schema)
        return [f"{t}/{i}" for t in range(10) for i in range(self.counts[scope])]

    def condition(self,suite,model,mode,period,p,calibration=None,*,preview=False):
        check(suite in self.budgets and ((mode,period,p)==("sync",FIXED,0) or
              (mode=="aligned_tail" and period==CAL50 and p in self.levels)),"unsupported suite condition")
        c = condition(model,mode,period,p,calibration,preview=preview)
        return dict(c,suite=suite,budget=self.budgets[suite],experiment=self.schema)


class ObjectPlan(SuitePlan):
    def __init__(self, schema):
        super().__init__(schema, ALL_SUITES if schema in MULTI_SUITE_QUEUE_SCHEMAS else {"libero_object": 280}, (50,), {"pilot": 5})

    def condition(self, suite, model, mode, period, p, calibration=None, *, preview=False):
        from object_spec import MODES, treatment
        if self.schema in OBJECT_SCHEMAS:
            check(mode in MODES, "unsupported Object treatment")
        if self.schema in P50_SCHEMAS:
            check(mode in P50_MODES, "unsupported p50 treatment")
        elif self.schema in STEP2_SCHEMAS:
            check(mode in STEP2_MODES, "unsupported step2 treatment")
        check(suite in self.budgets and (period, p) == treatment(mode), "Object treatment")
        base = condition(model, "aligned_tail" if p else "sync", period, p, calibration, preview=preview)
        k = K[model]
        first = k//2 if mode == "sync_d" else k
        stride = None if mode in STEP2_DYNAMIC_MODES else (k if mode in ("sync_k", "fifo_k", "fifo_a") else k//2)
        return dict(base, experiment=self.schema, suite=suite, budget=self.budgets[suite], mode=mode,
                    condition_id=mode, first_take=first, steady_take=stride,
                    reference_D=k//2, calibration_group=model+"/sync_k" if p or mode=="sync_k" else None)


GO_PLAN = SuitePlan(GO,SUITES,(10,50),{"pilot":5})
FOUR_PLAN = SuitePlan(FOUR,ALL_SUITES,(10,25,50),{"trials5":5,"trials10":10,"trials30":30})
ENERGY_PLAN = SuitePlan(ENERGY, ALL_SUITES, FOUR_PLAN.levels, FOUR_PLAN.counts)
DESIGNS = {d.schema:d for d in (GO_PLAN,FOUR_PLAN,ENERGY_PLAN)}
OBJECT_SCHEMAS = ("object_queue_diag_v1", "object_queue_diag_dual_v1")
P50_SCHEMAS = ("libero4_queue_p50_serial_v1","libero4_queue_p50_dual_v1")
P50_MODES = ("sync_k","tail_b","fifo_k")
STEP2_SCHEMAS = ("libero4_step2_queue_serial_v1","libero4_step2_queue_dual_v1")
STEP2_MODES = ("sync_k","rtt_drop_fifo","arr_head","arr_align","tail_a","fifo_a")
STEP2_DYNAMIC_MODES = ("rtt_drop_fifo","arr_head","arr_align")
MULTI_SUITE_QUEUE_SCHEMAS = P50_SCHEMAS + STEP2_SCHEMAS
QUEUE_SCHEMAS = OBJECT_SCHEMAS + MULTI_SUITE_QUEUE_SCHEMAS
STRICT_ASSETS = FOUR_SCHEMAS + MULTI_SUITE_QUEUE_SCHEMAS
DESIGNS.update({s:ObjectPlan(s) for s in QUEUE_SCHEMAS})
go_trials = GO_PLAN.trials
go_condition = GO_PLAN.condition


def independent_seed(profile,uid):
    # Scope, initial-state bytes, overlap and execution history never enter this key.
    task,index = map(int,uid.split("/"))
    return int(digest([SEED_RULE,profile["seed"],profile["suite"],profile["model"],task,index])[:8],16)


def budget_for(c):
    if "experiment" not in c:
        check("suite" not in c and "budget" not in c,"unexpected Spatial override")
        return BUDGET
    if c["experiment"] in QUEUE_SCHEMAS:
        from object_spec import MODES, treatment
        layout = DESIGNS[c["experiment"]]
        check((layout.schema not in OBJECT_SCHEMAS or c["mode"] in MODES)
              and (layout.schema not in P50_SCHEMAS or c["mode"] in P50_MODES)
              and (layout.schema not in STEP2_SCHEMAS or c["mode"] in STEP2_MODES)
              and c["suite"] in layout.budgets and c["budget"]==layout.budgets[c["suite"]] and c["mode"]==c["condition_id"]
              and (c["period_mode"],c["p"])==treatment(c["mode"]), "Object budget/treatment")
        return c["budget"]
    layout = DESIGNS.get(c["experiment"])
    check(layout and c["suite"] in layout.budgets and c["budget"]==layout.budgets[c["suite"]]
          and ((c["mode"],c["period_mode"],c["p"])==("sync",FIXED,0) or
               (c["mode"]=="aligned_tail" and c["period_mode"]==CAL50 and c["p"] in layout.levels)),
          "suite contract")
    return c["budget"]


def go_tasks(suite,scope,layout=GO_PLAN):
    from contextlib import redirect_stdout
    from libero.libero import benchmark
    from physics import digest as state_hash
    ids = layout.trials(scope)
    check(suite in layout.budgets,"unexpected benchmark")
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
    if layout.schema in STRICT_ASSETS:
        check_initial(initial)
    return dict(tasks=tasks,initial=initial)


def check_initial(initial):
    seen = set()
    for uid,value in initial.items():
        key = uid.split("/")[0],value
        check(isinstance(value,str) and len(value)==64 and key not in seen,"missing or duplicate initial state "+uid)
        seen.add(key)


def task_identity(task,suite):
    from libero.libero import get_libero_path
    check(task.problem_folder==suite and task.language and task.name,"task identity")
    bddl = Path(get_libero_path("bddl_files"))/suite/task.bddl_file
    initial = Path(get_libero_path("init_states"))/suite/task.init_states_file
    return dict(name=task.name,language=task.language,language_sha=digest(task.language),
                bddl=task.bddl_file,bddl_sha=sha(bddl),states=task.init_states_file,states_sha=sha(initial))


def validate_profile(profile,scope):
    suite,model = profile["suite"],profile["model"]
    layout = DESIGNS.get(profile["experiment"])
    check(layout and suite in layout.budgets and model in K,"unsupported profile")
    ids = layout.trials(scope)
    check(profile["scope"]==scope and profile["budget"]==layout.budgets[suite]
          and profile["K"]==K[model] and profile["seed"]==7 and profile["env_seed"]==0
          and profile["resolution"]==256 and profile["warmups"]==2 and profile["stabilize"]==10
          and profile["reset_after_warmup"] is True and profile["tick_ns"]==TICK
          and profile["precision"]=="bf16" and set(profile["initial"])==set(ids)
          and set(profile["tasks"])=={uid.split("/")[0] for uid in ids},"GO profile")
    if layout.schema in FOUR_SCHEMAS:
        check_initial(profile["initial"])
        check(profile["seed_rule"]==SEED_RULE and profile["trial_seeds"]==
              {uid:independent_seed(profile,uid) for uid in ids},"trial seed contract")
    if layout.schema in MULTI_SUITE_QUEUE_SCHEMAS:
        from tail_audit import trial_seed
        check_initial(profile["initial"])
        check(profile["with_head"] is False and profile["seed_rule"]=="object-go-legacy-seed-v1"
              and profile["trial_seeds"]=={u:trial_seed(profile,u) for u in ids},"p50 seed contract")
    if layout.schema in QUEUE_SCHEMAS:
        from object_spec import binding
        binding(profile)
    if layout.schema==ENERGY:
        from board_energy import settings
        cfg = profile["energy"]
        check(cfg==settings(cfg["mode"],cfg["interval_ms"]),"invalid energy policy")
    else:
        check("energy" not in profile,"energy requires dedicated schema")
    for task in profile["tasks"].values():
        check(task["language_sha"]==digest(task["language"]),"language digest")
    from go_assets import validate_binding
    validate_binding(profile)
