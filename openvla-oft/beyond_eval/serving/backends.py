"""Lazy official-policy adapters. Import each backend only in its own environment."""
from pathlib import Path
import numpy as np
from .transforms import cosmos_observation, groot_observation, rotate180, rlds_gripper_to_env, state8

class OpenVLA:
    def __init__(self, args):
        import torch
        from experiments.robot.libero.run_libero_eval import GenerateConfig, initialize_model
        self.cfg = GenerateConfig(pretrained_checkpoint=args.checkpoint, task_suite_name=args.suite,
            use_l1_regression=True, use_diffusion=False, use_film=False, num_images_in_input=2,
            use_proprio=True, load_in_4bit=args.load_in_4bit, load_in_8bit=False, center_crop=True,
            num_open_loop_steps=8, seed=args.seed)
        self.parts = initialize_model(self.cfg)
        for part in self.parts[:4]:
            if hasattr(part, 'eval'): part.eval()
        self.torch = torch

    def predict(self, obs, task):
        from experiments.robot.libero.run_libero_eval import prepare_observation, process_action
        from experiments.robot.robot_utils import get_action, get_image_resize_size
        model, head, proprio, noisy, processor = self.parts
        item, _ = prepare_observation(obs, get_image_resize_size(self.cfg))
        with self.torch.inference_mode():
            actions = get_action(self.cfg, model, item, task, processor=processor,
                action_head=head, proprio_projector=proprio, noisy_action_projector=noisy,
                use_film=False)
        return np.stack([process_action(np.asarray(a).copy(), 'openvla') for a in actions])

class Pi05:
    def __init__(self, args):
        import jax
        if not any(d.platform == "gpu" for d in jax.devices()):
            raise RuntimeError("pi05 requires a GPU-enabled JAX environment")
        from openpi.policies import policy_config
        from openpi.training import config
        self.policy = policy_config.create_trained_policy(config.get_config('pi05_libero'),
            args.checkpoint, sample_kwargs={'num_steps': args.denoising_steps})

    def predict(self, obs, task):
        from openpi_client import image_tools
        data = {'observation/state': state8(obs), 'prompt': task}
        for raw, key in [('agentview_image', 'observation/image'), ('robot0_eye_in_hand_image', 'observation/wrist_image')]:
            data[key] = image_tools.convert_to_uint8(image_tools.resize_with_pad(rotate180(obs[raw]), 224, 224))
        # Official LIBERO client passes these actions straight to env.step.
        return np.asarray(self.policy.infer(data)['actions'])

class GrootN16:
    def __init__(self, args):
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper
        checkpoint = Path(args.checkpoint)
        if not checkpoint.is_dir():
            raise ValueError('GR00T N1.6 requires a downloaded LIBERO-finetuned checkpoint directory')
        core = Gr00tPolicy(embodiment_tag=EmbodimentTag.LIBERO_PANDA,
                          model_path=str(checkpoint), device='cuda', strict=True)
        head = core.model.action_head
        # Reject incompatible architectures rather than quietly serving N1.7.
        if core.model.config.model_type != 'Gr00tN1d6':
            raise ValueError('Expected GR00T N1.6 model_type Gr00tN1d6')
        head.num_inference_timesteps = args.denoising_steps
        modalities = core.modality_configs
        if len(modalities['video'].delta_indices) != 1 or len(modalities['state'].delta_indices) != 1:
            raise ValueError('Only single-observation LIBERO checkpoints are supported')
        if len(modalities['action'].delta_indices) != 16:
            raise ValueError('Expected GR00T LIBERO action horizon 16')
        self.policy = Gr00tSimPolicyWrapper(core)

    def predict(self, obs, task):
        actions, _ = self.policy.get_action(groot_observation(obs, task))
        values = np.concatenate([np.asarray(actions[f'action.{k}'])[0]
            for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper')], axis=-1)
        return rlds_gripper_to_env(values)

class Cosmos:
    def __init__(self, args):
        from cosmos_policy.experiments.robot.libero.run_libero_eval import PolicyEvalConfig
        from cosmos_policy.experiments.robot import cosmos_utils
        self.cfg = PolicyEvalConfig(config='cosmos_predict2_2b_480p_libero__inference_only',
            config_file='cosmos_policy/config/config.py', ckpt_path=args.checkpoint,
            dataset_stats_path=args.dataset_stats or f'{args.checkpoint}/libero_dataset_statistics.json',
            t5_text_embeddings_path=args.text_embeddings or f'{args.checkpoint}/libero_t5_embeddings.pkl',
            task_suite_name=args.suite, num_denoising_steps_action=args.denoising_steps,
            chunk_size=16, num_open_loop_steps=16, use_wrist_image=True, use_proprio=True,
            normalize_proprio=True, unnormalize_actions=True, trained_with_image_aug=True,
            use_jpeg_compression=True, flip_images=True, ar_future_prediction=False,
            ar_value_prediction=False, seed=args.seed)
        self.utils = cosmos_utils
        self.stats = cosmos_utils.load_dataset_stats(self.cfg.dataset_stats_path)
        cosmos_utils.init_t5_text_embeddings_cache(self.cfg.t5_text_embeddings_path)
        self.model, config = cosmos_utils.get_model(self.cfg)
        if config.dataloader_train.dataset.chunk_size != 16:
            raise ValueError('Expected Cosmos LIBERO chunk size 16')
        self.seed = args.seed

    def predict(self, obs, task):
        output = self.utils.get_action(self.cfg, self.model, self.stats, cosmos_observation(obs),
            task, seed=self.seed, randomize_seed=False,
            num_denoising_steps_action=self.cfg.num_denoising_steps_action,
            generate_future_state_and_value_in_parallel=True, batch_size=1)
        actions = np.asarray(output['actions'])
        if actions.ndim == 3 and actions.shape[0] == 1:
            actions = actions[0]
        # Official Cosmos LIBERO evaluation performs no further gripper transform.
        return actions

def create_backend(args):
    if args.model != 'openvla_oft' and args.load_in_4bit:
        raise ValueError('--load-in-4bit is only supported for OpenVLA-OFT')
    return {'openvla_oft': OpenVLA, 'pi05': Pi05, 'gr00t_n16': GrootN16,
            'cosmos_policy': Cosmos}[args.model](args)
