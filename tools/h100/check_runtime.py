#!/usr/bin/env python3
"""Inventory by default. CUDA operations require an explicit allocation flag."""
import argparse
import json
from pathlib import Path
from common import inventory, execution, require_gpu_authorization, torch_inventory, write_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu-authorized', action='store_true')
    p.add_argument('--tensor-test', action='store_true')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.output and args.output.exists(): p.error('Output exists; choose a new file')
    report = {**inventory(), **execution(), 'gpu_test': None}
    if args.tensor_test:
        require_gpu_authorization(args.gpu_authorized)
        import torch
        report['cuda'] = torch_inventory(torch)
        a = torch.ones((32, 32), device='cuda', dtype=torch.bfloat16)
        b = a @ a
        torch.cuda.synchronize()
        if not torch.equal(b.float().cpu(), torch.full((32, 32), 32.)):
            raise RuntimeError('BF16 CUDA matmul produced unexpected result')
        report['gpu_test'] = {'pass': True, 'operation': '32x32 BF16 matrix multiply',
                              'peak_allocated_bytes': torch.cuda.max_memory_allocated()}
    if args.output: write_new(args.output, report)
    print(json.dumps(report, indent=2))

if __name__ == '__main__': main()
