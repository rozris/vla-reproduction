"""CPU unit and integration tests for Step 2 queue candidate screening."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from object_audit import replay
from object_diag import dispatch, plan_header
from object_queue import evaluate
from object_spec import allocation, treatment
from step2_audit import replay_step2
from step2_protocol import SPEC, audit, expected, seed, uids
from step2_queue import compute_m_rtt, evaluate_step2
from step2_report import report as step2_report
from tail_audit import trial_seed
from tail_spec import (CAL, CAL50, DESIGNS, FIXED, HERE, K, STEP2_DYNAMIC_MODES,
                       STEP2_MODES, STEP2_SCHEMAS, publish, read)
from test_libero4 import fixtures
from test_object import fake_group, make_header
from test_p50 import Inline
from test_tail import fake_apply


def step2_fixture(suite, schema, scope="smoke"):
    ps = make_header()["profiles"]
    devices = {m: p["device"] for m, p in ps.items()}
    src = fixtures("trials5" if scope == "pilot" else "smoke")
    for m, p in ps.items():
        p.update(src[suite + "__" + m])
        p.update(
            experiment=schema, with_head=False, scope=scope, device=devices[m],
            allocation_sha=allocation(devices, schema), seed_rule=SPEC["seed_rule"],
        )
        p["trial_seeds"] = {u: trial_seed(p, u) for u in uids(scope)}
    return plan_header(ps)


def sim_step2(mode, model, target_n, rtt_ns, *, cal_r_ns=128_000_000, suite="libero_goal",
              schema=STEP2_SCHEMAS[1], resolve_after=1):
    period, p = treatment(mode)
    cal = dict(R_ns=[cal_r_ns, 1]) if p else None
    c = DESIGNS[schema].condition(suite, model, mode, period, p, cal)
    events = []
    count = stamp = 0

    def clock():
        nonlocal stamp
        stamp += 1
        return stamp

    def rpc(rid, obs):
        nonlocal stamp
        send = clock()
        dur = rtt_ns(rid) if callable(rtt_ns) else rtt_ns
        stamp += max(1, dur)
        actions = np.zeros((K[model], 7), dtype=np.float64)
        for i in range(K[model]):
            actions[i, 0] = rid * 100 + i
        return dict(
            rid=rid, send=send, received=stamp, actions=actions,
            evidence=dict(entered=send, server_begin=send, server_end=stamp,
                          trace_received=stamp, saved=stamp,
                          raw_sha="fake", canonical_sha="fake"),
        )

    def apply(x, ticks):
        nonlocal count
        count += 1
        return fake_apply(count, ticks, target_n)

    if mode in STEP2_DYNAMIC_MODES:
        with patch("step2_queue.now", clock), patch("step2_queue.ThreadPoolExecutor", Inline):
            evaluate_step2(c, lambda: {}, rpc, apply, events.append, resolve_after=resolve_after)
    else:
        with patch("object_queue.now", clock), patch("object_queue.ThreadPoolExecutor", Inline):
            evaluate(c, lambda: {}, rpc, apply, events.append)
    return c, events


class Step2QueueTests(unittest.TestCase):
    def test_phase_limits(self):
        from step2_protocol import timing
        c, events = sim_step2("arr_head", "openvla_oft", 20, 300_000_000)
        summary, _, _ = replay(c, events)
        with self.assertRaisesRegex(ValueError,"depleted"):
            timing("arr_head", summary)
        from step2_protocol import smoke_gate
        row = dict(max_abs_clock_error_ns=0, later_wait_ns=123, max_late_arrival_steps=0, late_arrival_count=0)
        timing("sync_k",row)
        for mode in STEP2_MODES[1:]:
            with self.assertRaises(ValueError):
                timing(mode,row)
        row["later_wait_ns"]=0
        for key in ("max_abs_clock_error_ns","max_late_arrival_steps","late_arrival_count"):
            with self.assertRaises(ValueError):
                timing("arr_head",dict(row,**{key:1}))
        with TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                smoke_gate(Path(d),{})

    def test_independent_rounding_and_rtt(self):
        with patch("step2_queue.compute_m_rtt",return_value=0):
            c,events=sim_step2("rtt_drop_fifo","openvla_oft",18,120_000_000)
        with self.assertRaises(ValueError):
            replay(c,events)
        for mode in STEP2_MODES[1:]:
            c,events=sim_step2(mode,"openvla_oft",18,120_000_000)
            next(e for e in events if e["event"]=="install")["rtt_ns"]+=1
            with self.assertRaises(ValueError):
                replay(c,events)

    def test_smoke_load_binding(self):
        from step2_protocol import smoke_gate
        with TemporaryDirectory() as d:
            base=Path(d)/"libero_goal"
            dest=base/"load-comparison"/"loads.json"
            dest.parent.mkdir(parents=True)
            loads=dict(sync_mean_max_rtt_ns={m:{} for m in K})
            reviews={}
            for name,schema in zip(("serial","dual"),STEP2_SCHEMAS):
                h=step2_fixture(base.name,schema)
                rows=[dict(model=m,condition_id="sync_k",max_rtt_ns=100,peer_fraction=.2) for m in K]
                loads[name]=dict(schema=schema,valid=24,planned=24,missing=0,complete=True,
                                 invalid_attempts=0,whole_elapsed_ns=100,round_elapsed_ns=100,model_W_ns={})
                for m in K:
                    loads["sync_mean_max_rtt_ns"][m][name]=100
                reviews[name]=(h,rows,dict(loads[name],phase_pass=True,revision="mock",max_late_arrival_steps=0))
            dest.write_text(json.dumps(loads))
            manifest=dict(revision="mock",assets="test")
            with patch("step2_protocol.phase_review",side_effect=lambda path,name:reviews[name]):
                smoke_gate(base,manifest)
                loads["sync_mean_max_rtt_ns"]["pi05"]["dual"]=101
                dest.write_text(json.dumps(loads))
                with self.assertRaisesRegex(ValueError,"loads RTT mismatch"):
                    smoke_gate(base,manifest)

    def test_screening(self):
        from step2_report import screen
        rows=[]
        for m in K:
            for mode in STEP2_MODES:
                sync=mode=="sync_k"
                wins=50 if sync else (40 if m=="pi05" else 35)
                rows.append(dict(model=m,condition_id=mode,planned=50,suite="libero_goal",
                                 complete=True,sr=wins/50,successes=wins,gen_over_exec_rate=1.4,
                                 successful_task_mean_V_ns=20 if sync else 15))
        self.assertTrue(screen(rows)["candidates"]["arr_head"]["meets_all"])
        rows[-1]["gen_over_exec_rate"]=1.7
        self.assertFalse(screen(rows)["candidates"]["fifo_a"]["meets_all"])
        self.assertEqual(screen(rows[:-1])["status"],"unavailable")

    def test_m_rtt_rounding(self):
        # C = 48 ms, RTT = 120 ms -> 2.5 -> half-up = 3
        self.assertEqual(compute_m_rtt(120_000_000, 48_000_000, 8), 3)
        # C = 50 ms, RTT = 120 ms -> 2.4 -> half-up = 2
        self.assertEqual(compute_m_rtt(120_000_000, 50_000_000, 8), 2)
        # Clamped to [0, k - 1]
        self.assertEqual(compute_m_rtt(900_000_000, 48_000_000, 8), 7)
        self.assertEqual(compute_m_rtt(1_000_000, 48_000_000, 8), 0)

    def test_rtt_drop_fifo_exact_and_spike(self):
        # OFT: cal_r=128ms -> target=48ms -> C=48ms, F=50ms, K=8, L=4
        # RTT=120ms -> m_rtt = 3 -> chunk 1 uses [0..7] (8), chunk 2+ uses [3..7] (5)
        c, ev = sim_step2("rtt_drop_fifo", "openvla_oft", 25, 120_000_000, cal_r_ns=128_000_000)
        self.assertEqual((c["control_period_ns"], c["physics_period_ns"]), (48_000_000, 50_000_000))
        s, reqs, actions = replay(c, ev)
        self.assertTrue(s["success"])
        self.assertEqual(s["N"], 25)
        self.assertEqual(s["replaced_active"], 0)
        self.assertEqual(s["later_wait_ns"], 0)
        self.assertEqual(s["max_abs_clock_error_ns"], 0)
        self.assertEqual(reqs[0]["skip"], 0)
        for r in reqs[1:s["installed"]]:
            self.assertEqual(r["skip"], 3)
            self.assertEqual(r["m_rtt"], 3)
        # Check action indices: chunk 1 starts at 0, chunk 2+ start at 3
        self.assertEqual([a["index"] for a in actions[:8]], list(range(8)))
        self.assertEqual([a["index"] for a in actions[8:13]], list(range(3, 8)))
        # gen/applied ratio ~ 8/5 = 1.6 (with chunk 1 having skip=0, slightly below 1.6)
        self.assertGreater(s["gen_over_exec_rate"], 1.30)
        self.assertLess(s["gen_over_exec_rate"], 1.75)

        # Extreme RTT spike: RTT=240ms -> m_rtt=5 -> k - skip = 3 < lead (4)
        # Must not deadlock or raise "missed prefetch"
        c2, ev2 = sim_step2("rtt_drop_fifo", "openvla_oft", 20, 240_000_000, cal_r_ns=128_000_000)
        s2, reqs2, _ = replay(c2, ev2)
        self.assertTrue(s2["success"])
        self.assertEqual(s2["N"], 20)
        self.assertTrue(all(r["skip"] == 5 for r in reqs2[1:s2["installed"]]))

    def test_arr_head_and_arr_align(self):
        # OFT: C=48ms, K=8, L=4. RTT=120ms -> ready = capture_v + 120ms -> installs after 3 steps (144ms >= 120ms)
        # Old chunk had 4 actions left at submit, executed 3 steps -> 1 action replaced!
        c_h, ev_h = sim_step2("arr_head", "openvla_oft", 30, 120_000_000, cal_r_ns=128_000_000)
        sh, reqs_h, acts_h = replay(c_h, ev_h)
        self.assertTrue(sh["success"])
        self.assertEqual(sh["N"], 30)
        self.assertEqual(sh["later_wait_ns"], 0)
        self.assertEqual(sh["max_late_arrival_steps"], 0)
        self.assertGreater(sh["replaced_active"], 0)
        self.assertEqual(sh["prefix_drop"], 0)
        self.assertTrue(all(r["skip"] == 0 for r in reqs_h))
        # First replacement: submit at n=4 (active_rem=4), installs at n=7 (elapsed=3, replaced_active=1)
        self.assertEqual(reqs_h[1]["installed_at"], 7)
        self.assertEqual(reqs_h[1]["replaced_active"], 1)

        # arr_align: installs at same boundary n=7, elapsed=3 -> skip=3, offset=0 on all actions
        c_a, ev_a = sim_step2("arr_align", "openvla_oft", 30, 120_000_000, cal_r_ns=128_000_000)
        sa, reqs_a, acts_a = replay(c_a, ev_a)
        self.assertTrue(sa["success"])
        self.assertEqual(sa["N"], 30)
        self.assertEqual(sa["later_wait_ns"], 0)
        self.assertEqual(sa["max_late_arrival_steps"], 0)
        self.assertGreater(sa["replaced_active"], 0)
        self.assertTrue(all(a["offset"] == 0 for a in acts_a))
        self.assertEqual(reqs_a[1]["skip"], 3)

    def test_arr_align_anti_double_submit(self):
        # Force k - elapsed <= lead: K=8, L=4, C=48ms, RTT=192ms -> elapsed=4 -> k-elapsed=4 == lead
        # Also test RTT=260ms -> elapsed=6 -> k-elapsed=2 < lead (queue starves then installs 2 actions)
        for rtt in (192_000_000, 260_000_000, 400_000_000):
            c, ev = sim_step2("arr_align", "openvla_oft", 25, rtt, cal_r_ns=128_000_000)
            s, reqs, acts = replay(c, ev)
            self.assertTrue(s["success"])
            self.assertEqual(s["N"], 25)
            # Verify no two submits happened at the same capture_n
            sub_ns = [r["capture_n"] for r in reqs]
            self.assertEqual(len(sub_ns), len(set(sub_ns)))
            # Action conservation
            self.assertEqual(
                s["generated"],
                s["applied"] + s["prefix_drop"] + s["suffix_drop"]
                + s["replaced_active"] + s["active_left"] + s["drain_unused"],
            )

    def test_late_arrival_detection_and_tampering(self):
        # Force resolve_after=4 with fast RTT=10ms (C=48ms).
        # Submit at n=4 (v=192ms), ready=202ms. With resolve_after=4, fetched at n=8 (v=384ms).
        # Overshoot = (384 - 202) // 48 = 3 steps!
        # Use a mock future whose done() returns False until result() is called.
        class SlowDonePool(Inline):
            def submit(self, fn, *args):
                f = super().submit(fn, *args)
                f.done = lambda: False
                return f

        period, p = treatment("arr_head")
        c = DESIGNS[STEP2_SCHEMAS[1]].condition(
            "libero_goal", "openvla_oft", "arr_head", period, p, dict(R_ns=[128_000_000, 1])
        )
        events = []
        count = stamp = 0

        def clock():
            nonlocal stamp
            stamp += 1
            return stamp

        def rpc(rid, obs):
            nonlocal stamp
            send = clock()
            stamp += 10_000_000
            return dict(
                rid=rid, send=send, received=stamp, actions=np.zeros((8, 7)),
                evidence=dict(entered=send, server_begin=send, server_end=stamp,
                              trace_received=stamp, saved=stamp,
                              raw_sha="fake", canonical_sha="fake"),
            )

        def apply(x, ticks):
            nonlocal count
            count += 1
            return fake_apply(count, ticks, 12)

        with patch("step2_queue.now", clock), patch("step2_queue.ThreadPoolExecutor", SlowDonePool):
            evaluate_step2(c, lambda: {}, rpc, apply, events.append, resolve_after=4)

        s, reqs, _ = replay_step2(c, events)
        self.assertGreater(s["max_late_arrival_steps"], 0)
        self.assertGreater(s["late_arrival_count"], 0)

        # Tampering with late_arrival_steps must fail audit
        install_ev = next(e for e in events if e["event"] == "install" and e["rid"] == 2)
        install_ev["late_arrival_steps"] = 0
        with self.assertRaises(ValueError):
            replay_step2(c, events)

    def test_fifo_a_and_tail_a_mode_a_clocks(self):
        # OFT: cal_r=128ms -> C=48ms -> F=48ms, ticks=24
        # pi05: cal_r=95ms -> target=28.5ms -> C=30ms -> F=30ms, ticks=15
        for model, cal_r, exp_c, exp_ticks in [
            ("openvla_oft", 128_000_000, 48_000_000, 24),
            ("pi05", 95_000_000, 30_000_000, 15),
        ]:
            for mode in ("fifo_a", "tail_a"):
                c, ev = sim_step2(mode, model, 25, cal_r, cal_r_ns=cal_r)
                self.assertEqual(c["period_mode"], CAL)
                self.assertEqual(c["control_period_ns"], exp_c)
                self.assertEqual(c["physics_period_ns"], exp_c)
                self.assertEqual(c["physics_ticks"], exp_ticks)
                s, reqs, acts = replay(c, ev)
                self.assertTrue(s["success"])
                self.assertEqual(s["N"], 25)
                if mode == "fifo_a":
                    self.assertTrue(all(r["skip"] == 0 for r in reqs))
                    self.assertTrue(all(a["offset"] == K[model] // 2 for a in acts if a["rid"] > 1))
                else:
                    self.assertTrue(all(r["skip"] == K[model] // 2 for r in reqs[1:s["installed"]]))
                    self.assertTrue(all(a["offset"] == 0 for a in acts))

    def test_matrix_dry_run_and_supervisors(self):
        for suite in SPEC["budget"]:
            for scope, count in [("smoke", 24), ("pilot", 600)]:
                with TemporaryDirectory() as d:
                    dest = Path(d) / "preview"
                    for phase, n in [("all", count), ("sync", count // 6), ("compare", 5 * count // 6)]:
                        raw = subprocess.check_output([
                            sys.executable, "-S", HERE / "step2_diag.py",
                            "--suite", suite, "--scope", scope, "--out", dest,
                            "--gpu-map", "openvla_oft=0,pi05=1", "--phase", phase, "--dry-run",
                        ])
                        rows = list(map(json.loads, raw.splitlines()))
                        self.assertEqual(sum(r["trials"] for r in rows), n)
                        for r in rows:
                            self.assertEqual(r["budget"], SPEC["budget"][suite])
                            if r["mode"] in ("tail_a", "fifo_a"):
                                self.assertEqual(r["period_mode"], CAL)
                            elif r["mode"] == "sync_k":
                                self.assertEqual(r["period_mode"], FIXED)
                                self.assertEqual(r["physics_ticks"], 25)
                            else:
                                self.assertEqual(r["period_mode"], CAL50)
                                self.assertEqual(r["physics_ticks"], 25)
                    self.assertFalse(dest.exists())

        # Reject non-step2 modes under STEP2_SCHEMAS
        layout = DESIGNS[STEP2_SCHEMAS[0]]
        for bad in ("tail_b", "fifo_k", "head_d", "sync_d"):
            with self.assertRaises(ValueError):
                layout.condition("libero_goal", "pi05", bad, *treatment(bad), preview=True)

        # Full supervisor + protocol + report test for both serial and dual
        with TemporaryDirectory() as d:
            for schema in STEP2_SCHEMAS:
                root = Path(d) / schema
                root.mkdir()
                h = step2_fixture("libero_goal", schema, "smoke")
                publish(root / "sweep.json", h)
                a = SimpleNamespace(out=root, phase="sync", fault="")
                dispatch(a, h, fake_group)

                def status():
                    cmd = [sys.executable, HERE / "step2_protocol.py", "audit", "--root", root]
                    proc = subprocess.run(cmd, capture_output=True)
                    return proc.returncode, json.loads(proc.stdout)

                rc, data = status()
                self.assertEqual((rc, data.get("valid")), (2, 4), data)
                a.phase = "compare"
                dispatch(a, h, fake_group)
                dispatch(a, h, lambda *_: self.fail("duplicate"))
                rc, data = status()
                self.assertEqual((rc, data.get("valid"), data.get("max_late_arrival_steps")), (0, 24, 0), data)

                rep = Path(d) / (schema + "-report")
                step2_report([root], rep)
                with (rep / "trials.csv").open() as f:
                    trial_rows = list(csv.DictReader(f))
                self.assertEqual(len(trial_rows), 24)
                for col in ("replaced_active", "prefix_drop", "unused",
                            "gen_over_v_per_s", "gen_over_exec_rate",
                            "max_late_arrival_steps", "later_wait_ns"):
                    self.assertIn(col, trial_rows[0])

                # Tamper calibration -> audit must fail with rc=3
                path = root / "pi05" / "calibration.json"
                path.write_bytes((root / "openvla_oft" / "calibration.json").read_bytes())
                self.assertEqual(status()[0], 3)


if __name__ == "__main__":
    unittest.main()
