#!/usr/bin/env python3
"""Existing policy handshake and optional ONE prediction. Plan first; no model downloads."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'openvla-oft'))
from beyond_eval.serving.registry import MODELS, SUITES
from common import digest, execution, write_new


def probe(url, model, suite, observation=None, task=None):
    from beyond_eval.serving.client import RemoteInferenceWorker
    worker = RemoteInferenceWorker(url, model, suite)
    try:
        result = {'policy_metadata': worker.metadata, 'handshake_pass': True, 'prediction': None}
        if observation is not None:
            prediction = worker.submit(observation, task, perf_counter()).result()
            result['prediction'] = dict(shape=list(prediction.actions.shape), server_inference_ms=prediction.server_inference_ms,
                actions=prediction.actions.tolist(),
                client_pipeline_ms=1000. * (prediction.finished_at - prediction.inference_started_at),
                client_turnaround_ms=prediction.turnaround_ms,
                note='One cold/warm-unspecified call, not RTT calibration or success-rate evidence')
        return result
    finally: worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=tuple(MODELS), required=True)
    p.add_argument('--suite', choices=SUITES, default='libero_spatial')
    p.add_argument('--policy-url', required=True)
    p.add_argument('--observation', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--gpu-authorized', action='store_true')
    args = p.parse_args()
    if args.output.exists(): p.error('Output exists; choose a NEW file')
    print(json.dumps(dict(model=args.model, chunk_size=MODELS[args.model].chunk_size,
        execute=args.execute, observation=str(args.observation) if args.observation else None)))
    if not args.execute: return
    if not args.gpu_authorized: p.error('Confirm server GPU allocation with --gpu-authorized before --execute')
    observation, task = None, None
    if args.observation:
        import numpy as np
        from beyond_eval.serving.protocol import RAW_KEYS, validate_observation
        with np.load(args.observation, allow_pickle=False) as archive:
            observation = {key: archive[key] for key in RAW_KEYS}
            task = str(archive['task_description'])
        validate_observation(observation)
    result = probe(args.policy_url, args.model, args.suite, observation, task)
    write_new(args.output, {**execution(), **result,
        'observation_sha256': digest(args.observation) if args.observation else None})
    print(args.output)

if __name__ == '__main__': main()
