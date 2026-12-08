"""Client-only worker: no model framework required on the simulator node."""
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
from beyond_eval.policy_types import Prediction
from beyond_eval.serving.protocol import ACTION_SPACE, MAX_BYTES, VERSION, RAW_KEYS, encode_request, unpack, validate_actions
from beyond_eval.serving.registry import MODELS

class RemoteInferenceWorker:
    def __init__(self, url, model, suite, timeout=180., *, connection_type=None):
        from websockets.sync.client import connect
        self.connection = connect(url, open_timeout=timeout, max_size=MAX_BYTES, compression=None,
                                  proxy=None, create_connection=connection_type)
        try:
            self.metadata = json.loads(self.connection.recv(timeout=timeout))
            m = self.metadata
            if (m['protocol_version'] != VERSION or m['action_space'] != ACTION_SPACE
                    or m['model'] != model or m['suite'] != suite
                    or m['chunk_size'] != 12):
                raise ValueError('Policy handshake mismatch (model/suite/action convention/chunk size/version)')
        except BaseException:
            self.connection.close()
            raise
        self.suite = suite
        self.timeout = timeout
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='remote-vla')
        self.next_id = 0

    def submit(self, observation, task_description, captured_at):
        self.next_id += 1
        copied = {key: np.array(observation[key], copy=True) for key in RAW_KEYS}
        return self.executor.submit(self._predict, copied, task_description, captured_at,
                                    perf_counter(), self.next_id)

    def _predict(self, obs, task, captured, requested, request_id):
        started = perf_counter()
        self.connection.send(encode_request(obs, task, self.suite, request_id))
        response = self.connection.recv(timeout=self.timeout)
        if isinstance(response, str):
            raise RuntimeError(f'Policy server error: {response}')
        decoded = unpack(response)
        if int(decoded['request_id']) != request_id:
            raise ValueError('Response request ID mismatch')
        actions = validate_actions(decoded['actions'], self.metadata['chunk_size'])
        inference_ms = float(decoded['server_inference_ms'])
        if not np.isfinite(inference_ms) or inference_ms < 0:
            raise ValueError('Invalid server inference duration')
        finished = perf_counter()
        return Prediction(actions, captured, requested, started, finished, request_id,
                          server_inference_ms=inference_ms)

    def close(self):
        self.executor.shutdown(wait=True)
        self.connection.close()
