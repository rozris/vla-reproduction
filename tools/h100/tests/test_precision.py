import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools/h100'))
sys.path.insert(0, str(ROOT / 'openvla-oft'))
from precision_audit import audit_precision, capture_forward_dtypes


@unittest.skipUnless(importlib.util.find_spec('torch'), 'CPU Torch required for precision tests')
class PrecisionTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        nn = torch.nn
        model = nn.Module()
        model.vision_backbone = nn.Linear(2, 2).to(torch.bfloat16)
        model.language_model = nn.Linear(2, 2).to(torch.bfloat16)
        model.register_buffer('deliberately_fp32_buffer', torch.ones(2))
        head = nn.Module(); head.model = nn.Linear(2, 2).to(torch.bfloat16)
        self.parts = (model, head, nn.Linear(2, 2).to(torch.bfloat16), None, None)

    def test_bf16_flags_and_all_parameter_inventory(self):
        report = audit_precision(self.parts, 'bf16')
        self.assertTrue(report['pass_check'])
        self.assertTrue(report['all_components_floating_parameters_bf16'])
        self.assertIn('torch.float32', report['components']['vla']['buffer_numel_by_dtype'])

    def test_mixed_backbone_is_reported_without_recasting(self):
        self.parts[0].extra = self.torch.nn.Parameter(self.torch.ones(2))
        report = audit_precision(self.parts, 'bf16')
        self.assertTrue(report['pass_check'])
        self.assertFalse(report['all_components_floating_parameters_bf16'])
        self.assertEqual(self.parts[0].extra.dtype, self.torch.float32)

    def test_quantized_module_is_detected_even_if_flags_are_missing(self):
        fake_bnb = type('Linear4bit', (self.torch.nn.Linear,), {'__module__': 'bitsandbytes.nn'})
        self.parts[0].quantized = fake_bnb(2, 2)
        report = audit_precision(self.parts, 'bf16')
        self.assertFalse(report['pass_check'])
        self.assertIn('quantized', report['components']['vla']['quantized_module_names'])

    def test_4bit_flag_is_required_and_bf16_rejects_it(self):
        self.assertFalse(audit_precision(self.parts, '4bit')['pass_check'])
        self.parts[0].is_loaded_in_4bit = True
        self.assertTrue(audit_precision(self.parts, '4bit')['pass_check'])
        self.assertFalse(audit_precision(self.parts, 'bf16')['pass_check'])

    def test_fp32_action_head_is_not_accepted_as_bf16(self):
        self.parts[1].float()
        self.assertFalse(audit_precision(self.parts, 'bf16')['pass_check'])

    def test_all_fp32_vla_is_not_accepted_as_bf16(self):
        self.parts[0].float()
        self.assertFalse(audit_precision(self.parts, 'bf16')['pass_check'])

    def test_packed_integer_parameters_are_not_mistaken_for_bf16(self):
        self.parts[0].packed = self.torch.nn.Parameter(self.torch.ones(2, dtype=self.torch.uint8), requires_grad=False)
        self.assertFalse(audit_precision(self.parts, 'bf16')['pass_check'])

    def test_probe_hooks_observe_called_submodules_and_are_removed_on_error(self):
        model, head, proprio = self.parts[:3]
        x = self.torch.ones(1, 2, dtype=self.torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            with capture_forward_dtypes(self.parts) as records:
                x = model.vision_backbone(x)
                x = model.language_model(input=x)
                x = head.model(x)
                proprio(x)
                raise RuntimeError('fixture')
        self.assertEqual(set(records), {'vision_backbone', 'language_model', 'action_head', 'proprio_projector'})
        self.assertEqual(records['language_model']['kwargs']['input']['dtype'], 'torch.bfloat16')
        for module in (model.vision_backbone, model.language_model, head.model, proprio):
            self.assertFalse(module._forward_hooks)

    def test_existing_backend_propagates_both_precision_flags_and_same_checkpoint(self):
        from beyond_eval.serving.backends import OpenVLA
        fake = types.ModuleType('experiments.robot.libero.run_libero_eval')
        fake.GenerateConfig = lambda **kwargs: types.SimpleNamespace(**kwargs)
        fake.initialize_model = lambda cfg: self.parts
        for flag in (False, True):
            with patch.dict(sys.modules, {fake.__name__: fake}):
                backend = OpenVLA(types.SimpleNamespace(checkpoint='/immutable/same-checkpoint',
                    suite='libero_spatial', load_in_4bit=flag, seed=7))
            self.assertIs(backend.cfg.load_in_4bit, flag)
            self.assertFalse(backend.cfg.load_in_8bit)
            self.assertEqual(backend.cfg.pretrained_checkpoint, '/immutable/same-checkpoint')
            self.assertEqual(backend.cfg.num_open_loop_steps, 8)

if __name__ == '__main__': unittest.main()
