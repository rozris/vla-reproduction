"""Coverage, provenance and operation checks without model weights or GPUs."""

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from contract import completed_folder, marker, SCHEMA
from gate import validate_smoke
from launch import plan
from results import report, run_identity


class Reports(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(
            suite="libero_object",
            phase="study",
            mode="zero",
            fixed_ms=None,
            base=self.root,
            manifest=None,
            manifest_sha256="1" * 64,
        )
        self.plan = plan(self.args)
        (self.root / "plan.json").write_text(json.dumps(self.plan))

    def test_coverage(self):
        name = marker(0, 0, 50, "fifo_full")
        (self.root / (name + ".json")).write_text(json.dumps({"episode": "../elsewhere"}))
        with self.assertRaises(ValueError):
            completed_folder(self.root, name)
        out = report([self.root], False)
        self.assertFalse(out["complete"])
        self.assertEqual(out["planned"], 300)
        self.assertEqual(out["episodes"][0]["status"], "invalid")
        self.assertEqual(out["episodes"][1]["status"], "missing")
        self.assertIsNone(out["short_task_equal_sr"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            report([self.root, self.root], False)
        with self.assertRaisesRegex(ValueError, "unrelated"):
            report([self.root], True)

    def test_gate_and_budget(self):
        with self.assertRaises(ValueError):
            validate_smoke(self.root, self.plan)
        self.args.phase = "smoke"
        smoke = plan(self.args)
        (self.root / "plan.json").write_text(json.dumps(smoke))
        with self.assertRaises(FileNotFoundError):
            validate_smoke(self.root, self.plan)
        with self.assertRaisesRegex(ValueError, "manifest"):
            validate_smoke(self.root, dict(self.plan, manifest_sha256="2" * 64))
        with self.assertRaises(ValueError):
            run_identity(dict(self.plan, policy_action_budget=220))

    def test_gate_rejects_changed_observation_or_initialization(self):
        self.args.phase = "smoke"
        smoke = plan(self.args)
        for key in ("fixed_ms", "env_seed", "warmups", "stabilize_native_steps", "sensor_phase_ms",
                    "sensor_latency_ms", "extra_transport_ms"):
            with self.subTest(key=key):
                (self.root / "plan.json").write_text(json.dumps(dict(smoke, **{key: 99})))
                with self.assertRaisesRegex(ValueError, key):
                    validate_smoke(self.root, self.plan)

    def test_equal_task_time(self):
        def cell(root, name, suite, task, trial, policy, v1):
            return dict(
                status="valid",
                success=task == 0 or trial == 0,
                physical_sec=float(task + 1),
                end="success",
            )

        with patch("results.outcome", cell):
            out = report([self.root], False)
        obj = next(v for v in out["by_suite"] if v["suite"] == "libero_object")
        self.assertAlmostEqual(obj["sr_valid_task_equal"], 0.19)
        self.assertAlmostEqual(obj["success_time_task_equal"], 5.5)
        self.assertEqual(obj["success_task_count"], 10)
