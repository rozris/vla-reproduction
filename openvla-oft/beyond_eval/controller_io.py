"""Keep model frameworks out of the simulator in remote-policy mode."""
import numpy as np

REMOTE_FAMILY = 'remote_libero'

def prepare_observation(obs, resize_size, cfg):
    if cfg.model_family == REMOTE_FAMILY:
        return obs, None  # Native observation; model-specific transforms run on server.
    from experiments.robot.libero.run_libero_eval import prepare_observation as official
    return official(obs, resize_size)

def process_action(action, model_family):
    if model_family == REMOTE_FAMILY:
        return np.array(action, dtype=float, copy=True)  # Already converted by server.
    from experiments.robot.libero.run_libero_eval import process_action as official
    return official(action, model_family)

def get_libero_dummy_action(model_family):
    if model_family == REMOTE_FAMILY:
        return [0, 0, 0, 0, 0, 0, -1]
    from experiments.robot.libero.libero_utils import get_libero_dummy_action as official
    return official(model_family)

def get_libero_image(obs):
    return np.ascontiguousarray(obs['agentview_image'][::-1, ::-1])
