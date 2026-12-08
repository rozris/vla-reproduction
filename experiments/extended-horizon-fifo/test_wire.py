"""Exercise the suite-specific server/client boundary using a CPU policy and a real socket."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from websockets.sync.server import serve
from beyond_eval.serving.protocol import ACTION_SPACE, VERSION

from contract import REV, model_id
from evaluate import evaluate, json_file
from model_trace import serve_recorded
from run_episode import ModelClient
from test_scheduler import ClockFixture
from launch import plan
from audit import audit, record_audit
from report import report


class Observations(ClockFixture):
    def capture(self):
        image = np.full((8, 8, 3), len(self.applied), dtype=np.uint8)
        return dict(
            agentview_image=image,
            robot0_eye_in_hand_image=image.copy(),
            robot0_eef_pos=np.array([self.elapsed(), 0, 0]),
            robot0_eef_quat=np.array([0.0, 0.0, 0.0, 1.0]),
            robot0_gripper_qpos=np.zeros(2),
        )


class FakeModel:
    def predict_action(self, **kwargs):
        values = np.zeros((12, 7))
        values[:, 0] = kwargs["proprio"][0] + np.arange(12) * 0.01
        values[:, -1] = np.arange(12) / 11
        return values, None


class Backend:
    def __init__(self, suite):
        self.parts = [FakeModel()]
        self.suite = suite
        self.generated_horizon=12
        self.hidden_shape=[1,84,4]

    def synchronize(self):
        pass

    def predict(self, obs, task):
        raw, _ = self.parts[0].predict_action(
            pixel_values=torch.tensor(obs["agentview_image"]).to(torch.bfloat16),
            input_ids=torch.tensor([[1, 2]]),
            proprio=obs["robot0_eef_pos"],
            unnorm_key=self.suite,
        )
        self.normalized=raw.copy()
        out = raw.copy()
        out[:, -1] = np.where(raw[:, -1] > 0.5, -1.0, 1.0)
        return out


class SuiteWire(TestCase):
    def test_live_boundary_and_archive(self):
        for suite in ("libero_spatial",):
            with self.subTest(suite=suite), TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = plan(
                    SimpleNamespace(
                        base=root,
                        compatibility_root=root, manifest_sha256=None,
                        manifest=None,
                        suite=suite,
                        phase="study",
                        mode="zero",
                        fixed_ms=None,
                    )
                )
                json_file(root / "plan.json", cfg)
                attempt = root / ("attempt-" + "b" * 32)
                episode = attempt / "task0-trial0-p50-fifo_full"
                episode.mkdir(parents=True)
                server = attempt / "model"
                server.mkdir()
                metadata = dict(
                    seed=7,
                    model="openvla_oft",
                    suite=suite,
                    model_id=model_id(suite),
                    checkpoint_revision=REV[suite],
                    checkpoint_manifest_sha256=cfg["manifest_sha256"],
                    chunk_size=12,
                    precision="bf16",
                    load_in_4bit=False,
                    compilation="disabled",
                    action_space=ACTION_SPACE,
                    protocol_version=VERSION,
                    unnorm_key=suite,
                    component_dtypes=dict(vla="torch.bfloat16"),
                    server_instance="test-instance",
                )
                json_file(server / "policy_metadata.json", metadata)
                started = Event()
                sockets = []

                def ephemeral(handler, host, port, **kwargs):
                    sock = serve(handler, host, 0, **kwargs)
                    sockets.append(sock)
                    started.set()
                    return sock

                with patch("websockets.sync.server.serve", ephemeral):
                    thread = Thread(
                        target=serve_recorded,
                        args=(Backend(suite), metadata, server / "requests", "127.0.0.1", 0),
                        daemon=True,
                    )
                    thread.start()
                    self.assertTrue(started.wait(5))
                    try:
                        port = sockets[0].socket.getsockname()[1]
                        client = ModelClient(
                            SimpleNamespace(
                                config=cfg,
                                output=episode,
                                server=server,
                                url=f"ws://127.0.0.1:{port}",
                            )
                        )
                        try:
                            world = Observations(success_at=13)
                            task = "CPU suite wire fixture"
                            warm = [client.predict(world.capture(), task)[-1] for _ in range(2)]
                            budget = cfg["policy_action_budget"]
                            json_file(
                                episode / "configuration.json",
                                dict(
                                    schema=cfg["schema"],
                                    suite=suite,
                                    policy_action_budget=budget,
                                    task_id=0,
                                    trial=0,
                                    policy="fifo_full",
                                    overlap_pct=50,
                                    virtual_rtt_mode="zero",
                                    fixed_rtt_ms=None,
                                    control_ms=50,
                                    model_ms=2,
                                    chunk_size=8,
                                    env_seed=0,
                                    seed=7,
                                    stabilization_ms=500,
                                    policy_metadata=client.md,
                                    task_language=task,
                                    initial_state_sha="fixture",
                                    warmup_trace_paths_relative_to_trace=warm,
                                ),
                            )
                            evaluate(
                                world,
                                lambda obs, rid: client.predict(obs, task),
                                episode / "trace",
                                p=50,
                                suite=suite,
                                limit=budget,
                            )
                            import subprocess
                            subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=size=16x16:rate=20","-frames:v","13",str(episode/"physics.mp4")],check=True)
                            record_audit(episode / "trace", 50, budget)
                            json_file(
                                root / (episode.name + ".json"),
                                dict(episode=str(episode.relative_to(root))),
                            )
                            report(root,root/"summary")
                            self.assertTrue((root/"summary/success.png").exists())
                            self.assertEqual(len(list((root/"summary").glob("*.png"))),5)
                        finally:
                            client.worker.close()
                    finally:
                        sockets[0].shutdown()
                        thread.join(5)
