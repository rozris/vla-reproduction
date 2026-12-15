"""CPU only: actual sampling thread, fake board, loopback RPC and independent replay."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import board_energy as meter
import calibrate
import go_sweep as sweep
from energy_audit import verify_span
from energy_report import compare,enrich,METRICS
from go_report import report
from tail_spec import ENERGY,ENERGY_PLAN as layout,FOUR_PLAN,publish,read,sha
from test_go import mock_launch
from test_libero4 import fixtures

DEVICE = dict(index=1,uuid="GPU-mock-1",pci="0000:a8:00.0")
IDENTITY = dict(gpu_index=1,gpu_uuid="GPU-mock-1",pci_bus_id="00000000:A8:00.0")


class FakeBoard:
    def __init__(self,device):
        self.identity = IDENTITY
        meter.verify_identity(device,self.identity)
        self.probe_mj,self.probe_error = self.counter()

    def power(self):
        return 120.

    def counter(self):
        return perf_counter_ns()*120//10**6,None

    def close(self):
        pass


def profiles(mode):
    result = fixtures("smoke")
    for pr in result.values():
        pr.update(experiment=ENERGY,device=DEVICE,energy=meter.settings(mode,50))
    return result


def wave():
    # P(t) = 100 + 200*t W; cumulative joules = 100*t + 100*t**2
    samples = [dict(t_ns=i*10**6,counter_ns=i*10**6,power_w=100+i/5,
                    counter_mj=100*i+i*i//10,error=None,counter_error=None)
               for i in (0,30,50,100,170,200)]
    return dict(config=meter.settings("on",50),device=DEVICE,identity=IDENTITY,
                probe_mj=0,probe_error=None,samples=samples)


def execute(root,phase,mode,stop=False):
    ps = profiles(mode)
    args = SimpleNamespace(scope="smoke",phase=phase,resume=True,bytes=10**9)
    def launch(a):
        mock_launch(a)
        if stop:(root/"STOP").touch()
    with patch("run.launch",launch),patch("board_energy.Board",FakeBoard if mode=="on" else None):
        sweep.dispatch(args,root,ps,layout)


class EnergyTests(unittest.TestCase):
    def test_window_linear_and_exact_boundaries(self):
        trace = wave()
        for a,b in ((0,200),(10,170),(25,95),(100,110),(95,120)):
            bounds = a*10**6,b*10**6
            span = meter.window(trace,*bounds)
            expected = .1*(b-a)+.0001*(b*b-a*a)
            self.assertAlmostEqual(span["energy_j"],expected)
            verify_span(trace,span,bounds)
            span["energy_j"] += .1
            with self.assertRaises(ValueError):verify_span(trace,span,bounds)
        for a,b in ((-1,50000000),(0,200000001)):
            span = meter.window(trace,a,b)
            self.assertIsNone(span["energy_j"])
            self.assertEqual(span["error"],"unbracketed")
        with self.assertRaises(ValueError):meter.window(trace,5,5)

    def test_dropouts_gap_counter_fault_and_tamper(self):
        trace = wave()
        pr = dict(device=DEVICE,energy=trace["config"])
        trace["samples"][2].update(power_w=None,error="lost")
        span = meter.window(trace,1,90_000_000)
        self.assertEqual((span["error"],span["energy_j"]),("missing",None))
        verify_span(trace,span,(1,90_000_000))
        self.assertGreater(meter.window(trace,100_000_000,200_000_000)["energy_j"],0)
        span["energy_j"] = 0
        with self.assertRaises(ValueError):verify_span(trace,span,(1,90_000_000))
        bad = wave()
        bad["samples"][2]["t_ns"] = bad["samples"][1]["t_ns"]
        with self.assertRaises(ValueError):meter.verify_trace(pr,bad)
        bad = wave()
        bad["samples"][2]["power_w"] = float("nan")
        with self.assertRaises(ValueError):meter.verify_trace(pr,bad)
        bad = wave()
        bad["config"] = meter.settings("on",10)
        self.assertEqual(meter.window(bad,1,80_000_000)["error"],"gap")
        bad = wave()
        bad["samples"][2]["counter_mj"] = 4
        span = meter.window(bad,1,80_000_000)
        self.assertEqual((span["counter_j"],span["counter_error"]),(None,"counter reset"))
        self.assertGreater(span["energy_j"],0)
        span = meter.window(None,1,2)
        self.assertIsNone(span["energy_j"])

    def test_physical_identity_and_counter_support(self):
        for field,value in (("gpu_index",0),("gpu_uuid","GPU-mock-0"),("pci_bus_id","0000:98:00.0")):
            with self.assertRaises(ValueError):
                meter.verify_identity(DEVICE,{**IDENTITY,field:value})
        class Library:
            def nvmlInit_v2(self):return 0
            def nvmlShutdown(self):return 0
            def nvmlDeviceGetHandleByUUID(self,uid,ptr):
                ptr._obj.value=42
                return 0
            def nvmlDeviceGetUUID(self,handle,buf,n):
                buf.value=self.uid
                return 0
            def nvmlDeviceGetPowerUsage(self,handle,ptr):
                ptr._obj.value=123000
                return 0
        lib = Library()
        with patch("board_energy.gpu_identity",return_value=IDENTITY),patch("ctypes.CDLL",return_value=lib):
            lib.uid=b"GPU-mock-0"
            with self.assertRaisesRegex(ValueError,"UUID"):meter.Board(DEVICE)
            lib.uid=b"GPU-mock-1"
            board=meter.Board(DEVICE)
            self.assertEqual(board.power(),123)
            self.assertIsNone(board.probe_mj)
            self.assertEqual(board.probe_error,"symbol unavailable")
            board.close()
            lib.nvmlDeviceGetTotalEnergyConsumption=lambda handle,ptr:3
            board=meter.Board(DEVICE)
            self.assertEqual(board.probe_error,"NVML rc=3")
            board.close()

    def test_policy_drift_and_phase_boundaries(self):
        ps=profiles("on")
        changed=deepcopy(ps)
        next(iter(changed.values()))["energy"]=meter.settings("on",25)
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            publish(out/"sweep.json",sweep.header("smoke",ps,layout))
            with patch("sys.argv",["energy_sweep.py","--scope","smoke","--energy","on",
                                   "--out",tmp,"--dry-run","--interval-ms","25"]):
                with self.assertRaisesRegex(ValueError,"policy drift"):sweep.main(layout)
            other=out/"mixed"
            other.mkdir()
            publish(other/"sweep.json",sweep.header("smoke",changed,layout))
            with self.assertRaisesRegex(ValueError,"mixed energy"):
                sweep.check_header(other,"smoke",layout)
        trace=wave()
        span=meter.window(trace,1,10)
        with self.assertRaisesRegex(ValueError,"boundary"):verify_span(trace,span,(1,11))
        for ms in (0,4,1001):
            with self.assertRaises(ValueError):meter.settings("on",ms)

    def test_task_equal_means(self):
        data = dict(tasks=[],summary=[dict(group="k",p=0)],trials=[])
        results = {("k",0):{}}
        for t,vals in (("0",[1,1,1]),("1",[5]),("2",[None])):
            data["tasks"].append(dict(group="k",p=0,task=t))
            for i,v in enumerate(vals):
                uid = f"{t}/{i}"
                row = dict(group="k",p=0,task=t,trial=str(i),audit="PASS",success=True)
                data["trials"].append(row)
                trial = dict.fromkeys(METRICS,v)
                trial.update(load_session="s")
                results["k",0][uid] = dict(energy=dict(trial=trial,load={}))
        coverage=dict(complete=True,planned=5)
        enrich(data,coverage,{"k":dict(energy=meter.settings("on",50))},results)
        self.assertEqual(data["summary"][0]["equal_task_success_evaluation_energy_j"],3)
        self.assertEqual(data["summary"][0]["success_tasks_evaluation_energy_j"],2)
        self.assertFalse(coverage["energy_complete"])

    def test_mock_64_both_modes_stop_resume_comparison(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            for mode in ("off","on"):
                root=base/mode
                root.mkdir()
                ps=profiles(mode)
                publish(root/"sweep.json",sweep.header("smoke",ps,layout))
                with self.assertRaises(ValueError):sweep.check_header(root,"smoke",FOUR_PLAN)
                with self.assertRaisesRegex(ValueError,"STOP"):execute(root,"sync",mode,True)
                (root/"STOP").rename(root/"old-stop")
                execute(root,"sync",mode)
                pins={p:sha(p) for p in root.glob("*/calibration.json")}
                self.assertEqual(len(pins),8)
                execute(root,"b",mode)
                self.assertEqual({p:sha(p) for p in pins},pins)
                data,cov=report(root,"smoke",base/("report-"+mode),layout)
                self.assertTrue(cov["complete"])
                self.assertEqual(cov["valid"],64)
                self.assertEqual(len(data["model_loads"]),32)
                self.assertEqual(cov["energy_complete"],True if mode=="on" else None)
                for row in data["trials"]:
                    self.assertEqual(row["evaluation_end_ns"]-row["evaluation_start_ns"],row["W_ns"])
                    if mode=="on":
                        self.assertAlmostEqual(row["mean_power_w"],120)
                        self.assertAlmostEqual(row["virtual_normalized_w"],row["evaluation_energy_j"]*1e9/row["V_ns"])
                        self.assertAlmostEqual(row["inclusive_energy_j"],row["evaluation_energy_j"]+row["drain_energy_j"])
                        self.assertAlmostEqual(row["generated_per_j"],row["generated"]/row["evaluation_energy_j"])
                        self.assertAlmostEqual(row["applied_per_j"],row["N"]/row["evaluation_energy_j"])
                    else:
                        self.assertIsNone(row["mean_power_w"])
                if mode=="on":
                    with self.assertRaises(ValueError):execute(root,"b","off")
                    for k,pr in ps.items():
                        with self.assertRaises(ValueError):
                            calibrate.verified(base/"off"/k/"calibration.json",pr,"smoke")
            compare(base/"off",base/"on","smoke",base/"comparison")
            diff=read(base/"comparison/comparison.json")
            self.assertEqual((diff["pairs"],diff["trajectory_changes"],diff["action_changes"]),(64,0,0))
            folder=next(root.glob("*/sync/attempts/*"))
            path=folder/"energy.json"
            trace=read(path)
            trace["spans"]["evaluation"]["energy_j"] += 10
            path.write_text(json.dumps(trace))
            with self.assertRaisesRegex(ValueError,"independent integration"):report(root,"smoke",None,layout)
