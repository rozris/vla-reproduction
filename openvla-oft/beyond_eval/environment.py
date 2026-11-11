"""LIBERO construction at an explicit environment integration interval.

The MuJoCo model timestep is unchanged. Environment ticks must be an integer
multiple of that timestep; otherwise robosuite silently truncates its substeps.
"""
import math
import os


def create_libero_env(task, resolution=256, env_step_ms=50.0, camera_obs=True):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    if not math.isfinite(env_step_ms) or env_step_ms <= 0:
        raise ValueError("env_step_ms must be finite and positive")
    env = OffScreenRenderEnv(
        bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
        camera_heights=resolution, camera_widths=resolution,
        control_freq=1000.0 / env_step_ms, use_camera_obs=camera_obs,
    )
    core = env.env
    ratio = core.control_timestep / core.model_timestep
    if ratio < 1 or not math.isclose(ratio, round(ratio), abs_tol=1e-7):
        env.close()
        raise ValueError("env_step_ms must be an integer multiple of MuJoCo model timestep")
    env.seed(0)  # Same convention as the official OpenVLA-OFT environment factory.
    return env, task.language
