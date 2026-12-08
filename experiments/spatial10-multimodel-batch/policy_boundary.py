"""Compose the pinned, already-loaded adapters with Phase 0's trace interface."""
import numpy as np
from beyond_eval.serving.transforms import cosmos_observation,groot_observation,rotate180,state8
from beyond_eval.serving.transforms import rlds_gripper_to_env


def boundaries(model,backend):
    if model=="pi05":
        from openpi_client import image_tools
        def prepare(obs,language):
            result={"observation/state":state8(obs),"prompt":language}
            for src,dst in (("agentview_image","observation/image"),("robot0_eye_in_hand_image","observation/wrist_image")):
                result[dst]=image_tools.convert_to_uint8(image_tools.resize_with_pad(rotate180(obs[src]),224,224))
            return result
        def invoke(args):return {"actions":backend.policy.infer(args)["actions"]}
        return prepare,invoke,lambda v:np.asarray(v["actions"],dtype=float)
    if model=="gr00t_n16":
        def invoke(args):
            actions,_=backend.policy.get_action(args)
            return actions
        def convert(actions):
            keys=("x","y","z","roll","pitch","yaw","gripper")
            return rlds_gripper_to_env(np.concatenate([np.asarray(actions["action."+k])[0] for k in keys],axis=-1))
        return groot_observation,invoke,convert
    if model=="cosmos_policy":
        def prepare(obs,language):return dict(cosmos_observation(obs),language=language)
        def invoke(args):
            values=dict(args)
            language=values.pop("language")
            result=backend.utils.get_action(backend.cfg,backend.model,backend.stats,values,language,
                         seed=7,randomize_seed=False,num_denoising_steps_action=backend.cfg.num_denoising_steps_action,
                         generate_future_state_and_value_in_parallel=True,batch_size=1)
            return {"actions":result["actions"]}
        def convert(result):
            a=np.asarray(result["actions"],dtype=float)
            return a[0] if a.ndim==3 and a.shape[0]==1 else a
        return prepare,invoke,convert
    raise ValueError("unknown policy")
