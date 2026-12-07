"""Exercise the offline recorder and report aggregation without weights or GPUs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from offline import replay
from report_future import summarize


class OfflineClient:
    def __init__(self, args):
        self.args = args
        self.md = {"server_instance": "offline"}
        self.worker = SimpleNamespace(close=lambda: None)
        self.next_id = 0

    def predict(self, obs, task):
        self.next_id += 1
        out = np.full((8, 7), obs["x"][0], dtype=float)
        key = f"{self.next_id}.json"
        np.savez(
            self.args.output / "trace" / f"{self.next_id}.npz", x=obs["x"], raw=out, canonical=out
        )
        return out, out.copy(), 0.0, key


class Analysis(unittest.TestCase):
    def test_offline_coverage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep = root / "episode"
            (ep / "trace").mkdir(parents=True)
            out = root / "offline"
            server = root / "model"
            server.mkdir()
            (server / "policy_metadata.json").write_text('{"server_instance":"offline"}')
            (root / "plan.json").write_text('{"cells":[{"task":0,"trial":0}]}')
            (ep / "configuration.json").write_text(
                '{"language":"fixture","policy_metadata":{"server_instance":"online"}}'
            )
            np.savez(ep / "pred-8.npz", x=[0.2])
            np.savez(ep / "true-8.npz", x=[0.3])
            online = np.full((8, 7), 0.2)
            np.savez(ep / "chunk-2.npz", raw=online, canonical=online)
            np.savez(ep / "trace/online.npz", x=[0.2], raw=online, canonical=online)
            events = [
                dict(kind="model_request", rid=1),
                dict(kind="install", rid=1),
                dict(kind="model_request", rid=2, origin="pred-8", target=8),
                dict(kind="receipt", rid=2, wire="online.json"),
                dict(kind="install", rid=2),
                dict(kind="model_request", rid=3),
            ]
            (ep / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
            with (
                patch("offline.validated", return_value=ep),
                patch("offline.ModelClient", OfflineClient),
            ):
                replay(root, out, server)
            actual = json.loads((out / "task0-trial0/0002.json").read_text())
            self.assertEqual(actual["input_changed_fraction"], {"x": 1.0})
            np.testing.assert_allclose(actual["metrics"]["raw"]["translation"]["rmse"], [0.1] * 8)
            self.assertEqual(json.loads((out / "complete.json").read_text())[0]["requests"], [2])

    def test_paired_coverage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "plan.json").write_text(
                json.dumps(
                    dict(
                        phase="study",
                        git_sha="fixture",
                        scripts={},
                        predictor="oracle",
                        p=50,
                        delta=0,
                    )
                )
            )

            def row(t, i, ok):
                return dict(
                    success=ok,
                    physical_s=1.0,
                    issued=3,
                    reason="success" if ok else "policy_budget",
                    states=["state"],
                    initial=f"{t}-{i}",
                )

            with (
                patch(
                    "report_future.hist", side_effect=lambda root, t, i, p, tail: row(t, i, i < 4)
                ),
                patch(
                    "report_future.current", side_effect=lambda root, t, i, ref: row(t, i, i < 7)
                ),
            ):
                result = summarize([root], root, None)
            oracle = next(g for g in result["task_equal"] if g["condition"][0] == "oracle")
            self.assertAlmostEqual(oracle["sr"], 0.7)
            contrast = result["contrasts"][-1]
            self.assertEqual(
                (contrast["matched"], contrast["fail_to_success"], contrast["common_success"]),
                (20, 6, 8),
            )
