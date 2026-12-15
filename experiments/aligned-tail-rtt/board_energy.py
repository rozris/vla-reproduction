"""Physical board sampling. The worker and the timeline share perf_counter_ns."""
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
import ctypes as ct
import math
import json
import sys
import threading
from time import perf_counter_ns as now

from tail_spec import HERE, check, digest, publish, read, sha

sys.path.insert(0, str(HERE.parent / "h100-4patterns"))
try:
    from nvml_energy import EnergySample, GpuEnergyMonitor, gpu_identity, integrate_energy
finally:
    sys.path.pop(0)


def settings(mode, interval_ms):
    check(mode in ("on", "off") and type(interval_ms) is int and 5 <= interval_ms <= 1000,
          "energy mode or interval out of range (5..1000 ms)")
    return dict(mode=mode, interval_ms=interval_ms, max_gap_ns=4*interval_ms*1_000_000,
                backend="NVML-by-UUID", clock="perf_counter_ns", method="linear-trapezoid-v1",
                counter="probe-and-interpolate-mJ", scope="whole physical GPU")


def verify_identity(device, observed):
    from pi_device import pci
    check(observed["gpu_index"] == device["index"] and observed["gpu_uuid"] == device["uuid"]
          and pci(observed["pci_bus_id"]) == device["pci"], "power GPU allocation mismatch")


class Board:
    """Use the system NVML library, with no CUDA context or Python wheel requirement."""
    def __init__(self, device):
        self.device = device
        self.identity = gpu_identity(device["index"])
        verify_identity(device, self.identity)
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        check(self.lib.nvmlInit_v2() == 0, "nvmlInit_v2 failed")
        try:
            self.handle = ct.c_void_p()
            rc = self.lib.nvmlDeviceGetHandleByUUID(device["uuid"].encode(), ct.byref(self.handle))
            check(rc == 0 and self.handle.value, "cannot open approved NVML UUID")
            self.verify()
            self.total = getattr(self.lib, "nvmlDeviceGetTotalEnergyConsumption", None)
            self.probe_mj, self.probe_error = self.counter()
        except BaseException:
            self.lib.nvmlShutdown()
            raise

    def verify(self):
        actual = ct.create_string_buffer(128)
        rc = self.lib.nvmlDeviceGetUUID(self.handle, actual, len(actual))
        check(rc == 0 and actual.value.decode() == self.device["uuid"], "NVML handle UUID mismatch")

    def power(self):
        mw = ct.c_uint()
        rc = self.lib.nvmlDeviceGetPowerUsage(self.handle, ct.byref(mw))
        if rc or not mw.value:
            raise RuntimeError(f"NVML power rc={rc} mW={mw.value}")
        return mw.value / 1000

    def counter(self):
        if self.total is None:
            return None, "symbol unavailable"
        mj = ct.c_ulonglong()
        rc = self.total(self.handle, ct.byref(mj))
        return (None, f"NVML rc={rc}") if rc else (mj.value, None)

    def close(self):
        try:
            self.verify()
            verify_identity(self.device, gpu_identity(self.device["index"]))
        finally:
            self.lib.nvmlShutdown()


@contextmanager
def record(profile):
    """Bracket a whole load or trial; no synchronous sampling at Action boundaries."""
    config = profile.get("energy")
    if not config or config["mode"] == "off":
        yield None
        return
    dev = profile["device"]
    board = Board(dev)
    samples = []
    first = threading.Event()
    trace = dict(config=config, device=dev, identity=board.identity, samples=samples,
                 probe_mj=board.probe_mj, probe_error=board.probe_error)

    def sample():
        begin = now()
        try:
            watts, error = board.power(), None
            check(math.isfinite(watts) and watts > 0, "bad power")
        except Exception as exc:
            watts, error = None, repr(exc)
        mid = now()
        if board.probe_error is None:
            try:
                counter, reason = board.counter()
            except Exception as exc:
                counter, reason = None, repr(exc)
        else:
            counter, reason = None, board.probe_error
        end = now()
        samples.append(dict(t_ns=(begin+mid)//2, power_w=watts, error=error,
                            counter_ns=(mid+end)//2, counter_mj=counter, counter_error=reason))
        first.set()
        if error:
            raise RuntimeError(error)
        return watts

    monitor = None
    try:
        monitor = GpuEnergyMonitor(dev["index"], reader=sample, identity=board.identity,
                                   backend_name="NVML-by-UUID", interval_ms=config["interval_ms"])
        with monitor:
            check(first.wait(5), "power monitor never started")
            yield trace
        check(monitor.summary.read_errors == sum(s["error"] is not None for s in samples)
              and not any("did not stop" in s for s in monitor.summary.errors), "monitor failure")
    finally:
        # stop() is bounded. Never tear down NVML under a stuck reader.
        if monitor is None or not any("did not stop" in s for s in getattr(monitor.summary, "errors", ())):
            board.close()


def _series(samples, start, end, limit, counter=False):
    clock, field = ("counter_ns","counter_mj") if counter else ("t_ns","power_w")
    times = [s[clock] for s in samples]
    i, j = bisect_right(times,start)-1, bisect_left(times,end)
    if i < 0 or j >= len(times):
        return [], "unbracketed"
    points = [(x[clock],x[field]) for x in samples[i:j+1]]
    if any(v is None for t,v in points):
        return [], "missing"
    if any(b-a > limit for (a,_),(b,_) in zip(points,points[1:])):
        return [], "gap"
    if counter and any(b < a for (_,a),(_,b) in zip(points,points[1:])):
        return [], "counter reset"
    return points, None


def _linear(a,b,t):
    return a[1]+(b[1]-a[1])*(t-a[0])/(b[0]-a[0])


def window(trace, start, end):
    """Integrate only inside the requested window. Do not extrapolate either edge."""
    check(type(start) is type(end) is int and end > start, "invalid energy boundaries")
    result = dict(start_ns=start, end_ns=end, energy_j=None, counter_j=None,
                  error="off", counter_error="off")
    if trace is None:
        return result
    samples, limit = trace["samples"], trace["config"]["max_gap_ns"]
    points, result["error"] = _series(samples,start,end,limit)
    if points:
        clipped = [EnergySample(0, _linear(*points[:2],start))]
        clipped.extend(EnergySample((t-start)/1e9,w) for t,w in points[1:-1])
        clipped.append(EnergySample((end-start)/1e9,_linear(*points[-2:],end)))
        result["energy_j"] = integrate_energy(clipped)[1]
    counts, result["counter_error"] = _series(samples,start,end,limit,True)
    if counts:
        # Interpolate relative to a local mJ origin to avoid subtracting large floats.
        offset = counts[0][1]
        relative = [(t,m-offset) for t,m in counts]
        delta = _linear(*relative[-2:],end)-_linear(*relative[:2],start)
        if delta > 0:
            result.update(counter_j=delta/1000)
        else:
            result["counter_error"] = "no counter increment"
    return result


def verify_trace(profile, trace):
    if profile["energy"]["mode"]=="off":
        check(trace is None, "unexpected OFF measurements")
        return
    check(trace and trace["device"]==profile["device"] and trace["config"]==profile["energy"],
          "energy device/settings drift")
    verify_identity(profile["device"],trace["identity"])
    probe = trace["probe_mj"]
    check((probe is None)==bool(trace["probe_error"]) and
          (probe is None or (type(probe) is int and probe >= 0)), "counter probe")
    previous = -1
    for s in trace["samples"]:
        t, u = s["t_ns"], s["counter_ns"]
        check(type(t) is type(u) is int and previous < t <= u, "non-increasing power time")
        previous = u
        w, m = s["power_w"], s["counter_mj"]
        check((w is None)==bool(s["error"]) and
              (w is None or (type(w) in (float,int) and math.isfinite(w) and w>0)), "invalid power")
        check((m is None)==bool(s["counter_error"]) and
              (m is None or (not trace["probe_error"] and type(m) is int and m>=0)), "invalid counter")


def trial_bounds(events,warm):
    start = events[0]["wall"]
    terminal, = [e["wall"] for e in events if e["event"]=="terminal"]
    closed = events[-1]["wall"]
    begin = warm[0]["evidence"]["entered"]
    finish = warm[-1]["evidence"]["saved"]
    check(begin < finish <= start < terminal <= closed, "trial phase ordering")
    return dict(warmup=(begin,finish),evaluation=(start,terminal),drain=(terminal,closed),
                inclusive=(start,closed))


def save(folder, profile, trace, bounds, binding):
    verify_trace(profile,trace)
    spans = {key:window(trace,a,b) for key,(a,b) in bounds.items()}
    publish(folder/"energy.json",dict(binding=binding,profile=digest(profile),trace=trace,spans=spans))


def save_trial(folder, profile, trace):
    events = [json.loads(line) for line in (folder/"events.jsonl").read_text().splitlines()]
    save(folder,profile,trace,trial_bounds(events,read(folder/"warmup.json")),folder.name)


def save_load(session,profile,trace,start,end,ready):
    save(session,profile,trace,{"load":(start,end)},ready["identity"])
    ready["energy_load"] = dict(session=session.name,sha=sha(session/"energy.json"),start_ns=start,end_ns=end)
