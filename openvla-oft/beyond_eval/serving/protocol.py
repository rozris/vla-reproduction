"""Raw native LIBERO observations in; canonical OSC delta actions out. No pickle."""
import io
import json
import zipfile
import numpy as np

VERSION = 1
MAX_BYTES = 16 * 1024 * 1024
RAW_KEYS = ('agentview_image', 'robot0_eye_in_hand_image', 'robot0_eef_pos',
            'robot0_eef_quat', 'robot0_gripper_qpos')
ACTION_SPACE = 'libero_osc_delta_xyz_axisangle_gripper_minus1_open_plus1_close'

def validate_observation(obs):
    for key in RAW_KEYS[:2]:
        a = np.asarray(obs[key])
        if a.dtype != np.uint8 or a.ndim != 3 or a.shape[-1] != 3 or not 1 <= min(a.shape[:2]) <= max(a.shape[:2]) <= 1024:
            raise ValueError(f'{key}: expected native uint8 HWC RGB <=1024 pixels')
    for key, size in zip(RAW_KEYS[2:], (3, 4, 2)):
        a = np.asarray(obs[key])
        if a.shape != (size,) or not np.isfinite(a).all():
            raise ValueError(f'{key}: expected finite vector ({size},)')
    if not np.isclose(np.linalg.norm(obs['robot0_eef_quat']), 1., atol=1e-3):
        raise ValueError('Expected unit quaternion in xyzw order')

def validate_actions(actions, chunk_size):
    a = np.asarray(actions, dtype=np.float64)
    if a.shape != (chunk_size, 7) or not np.isfinite(a).all():
        raise ValueError(f'Expected finite ({chunk_size}, 7) actions; got {a.shape}')
    if np.any(np.abs(a[:, -1]) > 1 + 1e-6):
        raise ValueError('Canonical gripper must be in [-1,1]')
    return a

def pack(**arrays):
    stream = io.BytesIO()
    np.savez(stream, **arrays)  # Lossless RGB. Backend-specific JPEG stays backend-side.
    data = stream.getvalue()
    if len(data) > MAX_BYTES:
        raise ValueError('Packet too large')
    return data

def unpack(data):
    if not isinstance(data, bytes) or len(data) > MAX_BYTES:
        raise ValueError('Expected bounded binary packet')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(i.file_size for i in archive.infolist()) > MAX_BYTES:
            raise ValueError('Expanded packet too large')
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}

def encode_request(obs, task, suite, request_id):
    validate_observation(obs)
    meta = json.dumps(dict(task=str(task), suite=suite, request_id=request_id, protocol_version=VERSION)).encode()
    return pack(**{k: np.asarray(obs[k]) for k in RAW_KEYS}, meta=np.frombuffer(meta, dtype=np.uint8))

def decode_request(data):
    obs = unpack(data)
    meta = json.loads(obs.pop('meta').tobytes().decode())
    if meta['protocol_version'] != VERSION:
        raise ValueError('Protocol version mismatch')
    validate_observation(obs)
    return obs, meta
