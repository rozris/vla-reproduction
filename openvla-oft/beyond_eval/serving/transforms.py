"""Pure NumPy equivalents of upstream LIBERO boundary transforms, independently tested."""
import math
import numpy as np

def axisangle(quat):
    q = np.asarray(quat, dtype=float).copy()
    w = np.clip(q[3], -1., 1.)
    den = np.sqrt(1 - w*w)
    return np.zeros(3) if math.isclose(float(den), 0.) else q[:3] * (2*np.arccos(w)/den)

def state8(obs):
    return np.concatenate((obs['robot0_eef_pos'], axisangle(obs['robot0_eef_quat']),
                           obs['robot0_gripper_qpos'])).astype(np.float32)

def rotate180(image):
    return np.ascontiguousarray(image[::-1, ::-1])

def rlds_gripper_to_env(actions):
    a = np.asarray(actions, dtype=float).copy()
    # Same as GR00T LIBERO / OpenVLA normalize+binarize then invert.
    a[..., -1] = -np.sign(2*a[..., -1] - 1)
    return a

def groot_observation(obs, task):
    state = state8(obs)
    data = {'video.image': rotate180(obs['agentview_image'])[None, None],
            'video.wrist_image': rotate180(obs['robot0_eye_in_hand_image'])[None, None],
            'annotation.human.action.task_description': [task]}
    for i, key in enumerate(('x', 'y', 'z', 'roll', 'pitch', 'yaw')):
        data[f'state.{key}'] = state[i:i+1][None, None]
    data['state.gripper'] = state[6:][None, None]
    return data

def cosmos_observation(obs):
    # Official Cosmos LIBERO uses flipud ONLY and gripper+xyz+xyzw state (9D).
    return {'primary_image': np.ascontiguousarray(np.flipud(obs['agentview_image'])),
            'wrist_image': np.ascontiguousarray(np.flipud(obs['robot0_eye_in_hand_image'])),
            'proprio': np.concatenate((obs['robot0_gripper_qpos'], obs['robot0_eef_pos'], obs['robot0_eef_quat']))}
