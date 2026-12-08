"""CPU coverage of the real CLI, before any checkpoint, socket or GPU is needed."""
import io
import json
import os
import sys
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
import serve
from beyond_eval.serving.backends import OpenVLA
from model_trace import recorded_prediction
from contract import REV, SPATIAL_SHA, model_id


class ServerStartup(unittest.TestCase):
    def startup(self, h, load_only, quantization, expected, mismatch=None):
        suite = "libero_spatial"
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            manifest = root / "manifest"
            manifest.touch()
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text("{}")
            plan = root / "plan.json"
            plan.write_text(json.dumps(dict(suite=suite, manifest=str(manifest),
                                            compatibility_root=tmp, manifest_sha256=SPATIAL_SHA)))
            part = torch.nn.Linear(2, 1).bfloat16()
            part.config = SimpleNamespace(quantization_config=quantization)
            backend = SimpleNamespace(parts=[part]*3, cfg=SimpleNamespace(unnorm_key=suite))
            proof = {"weights":{"head":"hash"}}
            prior = dict(horizon_proof=proof, unnorm_key=suite)
            if mismatch == "weights":
                prior["horizon_proof"] = {"weights":{"head":"different"}}
            if mismatch == "unnorm_key":
                prior["unnorm_key"] = "other"
            a1 = root / "h12/policy_metadata.json"
            if not load_only:
                a1.parent.mkdir()
                a1.write_text(json.dumps(prior))
            out = root / "run"
            argv = ["serve.py","--manifest",str(manifest),"--plan",str(plan),
                    "--output-dir",str(out),"--horizon",str(h),"--gpu-authorized"]
            if load_only:
                argv += ["--load-only","--corpus",str(root/"corpus.json")]
            def mock(target, **kwargs):
                return stack.enter_context(patch(target, **kwargs))
            stack.enter_context(patch.object(sys,"argv",argv))
            stack.enter_context(patch.object(sys,"path",sys.path.copy()))
            stack.enter_context(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
            stack.enter_context(patch.dict(sys.modules, {
                "tensorflow":Mock(), "transformers":Mock(), "run_sweep":Mock(),
                "experiments.robot.robot_utils":Mock(),
                "prismatic.vla.constants":SimpleNamespace(NUM_ACTIONS_CHUNK=8)}))
            stack.callback(os.chdir,Path.cwd())
            mock("serve.verify_manifest",return_value=dict(snapshot=tmp,model_id=model_id(suite),
                                                           resolved_revision=REV[suite]))
            mock("serve.runtime_view",return_value=checkpoint)
            mock("serve.inventory",return_value=dict(git_commit={"stdout":"fixture"},vcs_commits={
                "transformers":"bc339d9ad707454c0c115970db43c260067c61ab",
                "dlimp":"040105d256bd28866cc6620621a3d5f7b6b91b46"}))
            mock("serve.digest",return_value=SPATIAL_SHA)
            mock("serve.execution",return_value={})
            mock("serve.torch_inventory",return_value=dict(gpu_name="mock",bf16_supported=True))
            mock("launch.idle")
            mock("launch.port_open",return_value=False)
            mock("torch.cuda.synchronize")
            mock("torch.cuda.max_memory_allocated",return_value=0)
            mock("beyond_eval.serving.backends.OpenVLA",return_value=backend)
            configure = mock("horizon.configure",return_value=proof)
            probe = mock("compatibility.probe")
            server = mock("model_trace.serve_recorded")
            reads = mock("serve.read",wraps=serve.read)
            with redirect_stdout(io.StringIO()):
                if mismatch:
                    with self.assertRaisesRegex(ValueError,"head or normalization differs"):
                        serve.main()
                else:
                    serve.main()
            configure.assert_called_once_with(backend,h)
            self.assertEqual(sum(call.args==(a1,) for call in reads.call_args_list),int(not load_only))
            self.assertEqual(probe.call_count,int(load_only))
            self.assertEqual(server.call_count,int(not load_only and not mismatch))
            metadata = out / "policy_metadata.json"
            if mismatch:
                self.assertFalse(metadata.exists())
            else:
                self.assertEqual(json.loads(metadata.read_text())["quantization_config"],expected)

    def test_supported_startups(self):
        for h,load_only in [(8,True),(12,True),(12,False)]:
            obj = Mock()
            obj.to_dict.return_value = {"serialized":True}
            for quant,expected in [(None,None),({"bits":16},{"bits":16}),(obj,{"serialized":True})]:
                with self.subTest(h=h,load_only=load_only,quant=expected):
                    self.startup(h,load_only,quant,expected)
            obj.to_dict.assert_called_once_with()

    def test_a1_mismatch(self):
        for field in ("weights","unnorm_key"):
            with self.subTest(field=field):
                self.startup(12,False,None,None,field)

    def test_h12_backend_boundary(self):
        # Real OpenVLA.predict and trace collector; substitute preprocessing and model forward.
        values = np.arange(84,dtype=float).reshape(12,7)/84
        model = SimpleNamespace(predict_action=lambda **kwargs:(values.copy(),None))
        backend = object.__new__(OpenVLA)
        backend.parts = model,None,None,None,None
        backend.cfg,backend.generated_horizon,backend.torch = SimpleNamespace(),12,torch
        inputs = dict(input_ids=torch.ones(1,2),pixel_values=torch.ones(1,3),proprio=np.zeros(8))
        robot = SimpleNamespace(get_image_resize_size=lambda cfg:224,
                                get_action=lambda cfg,m,item,task,**kw:m.predict_action(**item)[0])
        libero = SimpleNamespace(prepare_observation=lambda obs,size:(obs,None),
                                 process_action=lambda row,family:np.negative(row))
        with patch.dict(sys.modules,{"experiments.robot.robot_utils":robot,
                                    "experiments.robot.libero.run_libero_eval":libero}):
            _,_,raw,canonical = recorded_prediction(backend,inputs,"fixture")
        np.testing.assert_array_equal(raw,values)
        np.testing.assert_array_equal(canonical,-values)
