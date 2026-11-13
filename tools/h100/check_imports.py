#!/usr/bin/env python3
"""CPU-only import probe; never loads model weights or initializes CUDA."""
import argparse
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from common import execution, inventory, write_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role', choices=('model', 'simulator'), required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists(): p.error('Output exists; choose a new file')
    config = os.environ.get('LIBERO_CONFIG_PATH')
    if not config or not (Path(config) / 'config.yaml').is_file():
        p.error('Configure LIBERO_CONFIG_PATH first to avoid an interactive LIBERO import')
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ.setdefault('MUJOCO_GL', 'osmesa')
    subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
    import torch
    import mujoco
    import robosuite
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()['libero_spatial']()
    result = {**inventory(), **execution(), 'role': args.role, 'libero_spatial_tasks': suite.n_tasks}
    if args.role == 'model':
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        from experiments.robot.libero.run_libero_eval import GenerateConfig, initialize_model
        from prismatic.vla.constants import NUM_ACTIONS_CHUNK
        if NUM_ACTIONS_CHUNK != 8: raise RuntimeError('Expected chunk8')
        expected = {'transformers': 'bc339d9ad707454c0c115970db43c260067c61ab',
                    'dlimp': '040105d256bd28866cc6620621a3d5f7b6b91b46'}
        result['fork_commits'] = {}
        for package, revision in expected.items():
            direct = json.loads(metadata.distribution(package).read_text('direct_url.json') or '{}')
            actual = direct.get('vcs_info', {}).get('commit_id')
            if actual != revision: raise RuntimeError(f'{package} fork revision mismatch: {actual}')
            result['fork_commits'][package] = actual
        result['action_chunk'] = NUM_ACTIONS_CHUNK
        # Random, tiny CPU model: verify that the pinned fork actually exposes
        # later tokens to an earlier token through OFT's bidirectional SDPA path.
        from transformers import LlamaConfig, LlamaModel
        torch.manual_seed(7)
        tiny = LlamaModel(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            _attn_implementation='sdpa')).eval()
        with torch.inference_mode():
            a = tiny(torch.tensor([[1, 2, 3, 4]]), use_cache=False).last_hidden_state[:, 0]
            b = tiny(torch.tensor([[1, 2, 3, 5]]), use_cache=False).last_hidden_state[:, 0]
        delta = float((a - b).abs().max())
        if delta <= 1e-6: raise RuntimeError('Expected bidirectional SDPA: first token did not respond to future token')
        result['bidirectional_sdpa_cpu_probe'] = {'pass': True, 'first_token_max_delta': delta,
            'attention_class': type(tiny.layers[0].self_attn).__name__, 'random_tiny_model_only': True}
    if torch.cuda.is_initialized(): raise RuntimeError('CPU import probe unexpectedly initialized CUDA')
    result.update(pass_check=True, cuda_initialized=False, weights_loaded=False)
    write_new(args.output, result)
    print(args.output)

if __name__ == '__main__': main()
