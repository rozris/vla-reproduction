"""Local WebSocket and real CPU tensor fixture for the shared simulator/model contract."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from websockets.sync.server import serve

from audit import audit, read_csv
from beyond_eval.serving.protocol import ACTION_SPACE, VERSION
from evaluate import evaluate, json_file
from model_trace import serve_recorded
from run_episode import MANIFEST, MODEL, REV, ModelClient
from test_scheduler import ClockFixture


class InputFixture(ClockFixture):
    def capture(self):
        return dict(
            agentview_image=np.full((8, 8, 3), len(self.applied), dtype=np.uint8),
            robot0_eye_in_hand_image=np.zeros((8, 8, 3), dtype=np.uint8),
            robot0_eef_pos=np.array([self.elapsed(), 0.0, 0.0]),
            robot0_eef_quat=np.array([0.0, 0.0, 0.0, 1.0]),
            robot0_gripper_qpos=np.zeros(2),
        )


class BlackBoxFixture:
    def predict_action(self, **kw):
        raw = np.zeros((8, 7))
        raw[:, 0] = kw["proprio"][0]
        raw[:, -1] = np.linspace(0, 1, 8)
        return raw, None


class BackendFixture:
    def __init__(self):
        self.parts = [BlackBoxFixture()]

    def synchronize(self):
        pass

    def predict(self, obs, task):
        raw, _ = self.parts[0].predict_action(
            pixel_values=torch.from_numpy(obs["agentview_image"]).to(torch.bfloat16),
            input_ids=torch.tensor([[11, 12]], dtype=torch.int64),
            attention_mask=torch.ones(1, 2, dtype=torch.int64),
            proprio=obs["robot0_eef_pos"],
            unnorm_key="fixture",
            use_film=False,
        )
        converted = raw.copy()
        converted[:, -1] = np.where(raw[:, -1] >= 0.5, -1.0, 1.0)
        return converted


class EndToEnd(unittest.TestCase):
    def test_websocket_input_to_applied_and_tamper(self):
        md = dict(
            trace_schema=1,
            seed=7,
            model="openvla_oft",
            suite="libero_spatial",
            model_id=MODEL,
            checkpoint_revision=REV,
            checkpoint_manifest_sha256=MANIFEST,
            chunk_size=8,
            precision="bf16",
            load_in_4bit=False,
            compilation="disabled",
            action_space=ACTION_SPACE,
            protocol_version=VERSION,
        )
        with TemporaryDirectory() as d:
            output = Path(d) / "trial"
            output.mkdir()
            server_dir = Path(d) / "server"
            started = Event()
            sockets = []

            def ephemeral(handler, host, port, **kw):
                sock = serve(handler, host, 0, **kw)
                sockets.append(sock)
                started.set()
                return sock

            with patch("websockets.sync.server.serve", ephemeral):
                thread = Thread(
                    target=serve_recorded,
                    args=(BackendFixture(), md, server_dir / "requests", "127.0.0.1", 0),
                    daemon=True,
                )
                thread.start()
                self.assertTrue(started.wait(5))
                self.addCleanup(thread.join, 5)
                self.addCleanup(sockets[0].shutdown)
                port = sockets[0].socket.getsockname()[1]
                client = ModelClient(
                    SimpleNamespace(output=output, server=server_dir, url=f"ws://127.0.0.1:{port}")
                )
                self.addCleanup(client.worker.close)
                world = InputFixture()
                task = "test task"
                warm = [client.predict(world.capture(), task)[-1] for _ in range(2)]
                json_file(
                    output / "configuration.json",
                    dict(
                        policy_metadata=client.md,
                        task_language=task,
                        warmup_trace_paths_relative_to_trace=warm,
                    ),
                )
                folder = output / "trace"
                evaluate(world, lambda obs, rid: client.predict(obs, task), folder, p=50, limit=9)
                audit(folder, 50, 9)
                req = read_csv(folder / "inference_requests.csv")[1]
                file = folder / req["model_trace"]
                self.assertEqual(file.stem, "00004")
                with np.load(file.with_suffix(".npz")) as z:
                    np.testing.assert_array_equal(
                        z["pixel_values"],
                        torch.full((8, 8, 3), 4.0, dtype=torch.bfloat16)
                        .view(torch.int16)
                        .numpy()
                        .view(np.uint16),
                    )
                    np.testing.assert_array_equal(z["input_ids"], [[11, 12]])
                    np.testing.assert_array_equal(z["proprio"], [0.2, 0, 0])
                    np.testing.assert_array_equal(z["canonical"][0], world.applied[8])
                    self.assertNotEqual(z["raw"][0, -1], world.applied[8][-1])
                file.with_suffix(".npz").write_bytes(b"tamper test")
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    audit(folder, 50, 9)


if __name__ == "__main__":
    unittest.main()
