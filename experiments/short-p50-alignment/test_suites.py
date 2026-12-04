import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from contract import BUDGET, REV, SPATIAL_SHA, model_id, design, check_metadata, verify_manifest
from audit import audit, validate_config
from evaluate import evaluate
from test_scheduler import ClockFixture, scripted


class SuiteTests(unittest.TestCase):
    def test_budget_and_grid(self):
        for suite in ("libero_object", "libero_goal"):
            self.assertEqual(design(suite, "smoke")[:3], ([0, 6], 1, [0, 50]))
            tasks, trials, ps, policies, video = design(suite, "study")
            self.assertEqual(len(tasks) * trials * len(ps) * len(policies), 100)
            with TemporaryDirectory() as tmp:
                out = Path(tmp) / "full"
                ep = evaluate(ClockFixture(), scripted, out, p=50, limit=BUDGET[suite], suite=suite)
                self.assertAlmostEqual(ep["physics_elapsed_sec"], BUDGET[suite] * 0.05)
                audit(out, 50, BUDGET[suite])
                with self.assertRaises(ValueError):
                    evaluate(
                        ClockFixture(), scripted, out, p=50, limit=BUDGET[suite] + 1, suite=suite
                    )

    def test_handshake(self):
        for suite in BUDGET:
            plan = dict(
                manifest_sha256=SPATIAL_SHA if suite == "libero_spatial" else "1" * 64, suite=suite
            )
            md = dict(
                model="openvla_oft",
                suite=suite,
                model_id=model_id(suite),
                checkpoint_revision=REV[suite],
                checkpoint_manifest_sha256=plan["manifest_sha256"],
                precision="bf16",
                load_in_4bit=False,
                seed=7,
                compilation="disabled",
                chunk_size=8,
                unnorm_key=suite + "_no_noops",
                component_dtypes={"vla": "torch.bfloat16"},
            )
            check_metadata(md, plan)
            for key in (
                "suite",
                "unnorm_key",
                "checkpoint_revision",
                "checkpoint_manifest_sha256",
                "precision",
            ):
                with self.assertRaises(ValueError):
                    check_metadata(dict(md, **{key: "wrong"}), plan)

    def test_snapshot_content_hash(self):
        import hashlib

        suite = "libero_object"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = []
            for name in ("config.json", "dataset_statistics.json", "one.safetensors"):
                (root / name).write_bytes(b"ok")
                files.append(
                    dict(
                        path=name, size=2, blob_id=hashlib.sha1(b"blob 2\0ok").hexdigest(), lfs=None
                    )
                )
            path = root / "manifest.json"
            path.write_text(
                json.dumps(
                    dict(
                        model_id=model_id(suite),
                        resolved_revision=REV[suite],
                        snapshot=str(root),
                        files=files,
                    )
                )
            )
            plan = dict(
                manifest=str(path),
                manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                suite=suite,
            )
            verify_manifest(plan, True)
            (root / "one.safetensors").write_bytes(b"no")
            with self.assertRaisesRegex(ValueError, "digest"):
                verify_manifest(plan, True)
