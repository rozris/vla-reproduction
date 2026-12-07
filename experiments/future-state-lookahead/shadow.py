"""Independent native50 branch for fixed LIBERO-Spatial / MuJoCo 3.3.2."""

import ctypes
import hashlib
import pickle
import random
from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
import sys
import mujoco
import numpy as np

BASE = Path(__file__).resolve().parents[1] / "simplified-time-control"
sys.path.append(str(BASE))
from physics import Physics, stabilize
from beyond_eval.environment import create_libero_env

MODEL_FIELDS = ("body_pos", "body_quat", "site_rgba")
OBS_FIELDS = ("_current_observed_value", "_sampled", "_time_since_last_sample", "_current_delay")


def rng():
    return random.getstate(), np.random.get_state()


def restore(state):
    random.setstate(state[0])
    np.random.set_state(state[1])


@contextmanager
def isolated_rng(state):
    live = rng()
    try:
        restore(state)
        yield
    finally:
        restore(live)


class BranchPhysics(Physics):
    """robosuite 1.4.1 render/read_pixels assume the owning GL context is current."""

    def step(self, action):
        self.sim._render_context_offscreen.gl_ctx.make_current()
        return super().step(action)

    def capture(self):
        self.sim._render_context_offscreen.gl_ctx.make_current()
        return super().capture()


def new_world(task, initial):
    env, _ = create_libero_env(task, resolution=256)
    try:
        warmup_obs = stabilize(env, initial)
        world = BranchPhysics(env)
        world.warmup_obs = warmup_obs
        return world
    except BaseException:
        env.close()
        raise


def fields(w):
    """Yield named owners and value fields. Environment/resource references stay local."""
    c = w.robot.controller
    if type(c).__name__ != "OperationalSpaceController" or any(
        getattr(c, k) is not None for k in ("interpolator_pos", "interpolator_ori")
    ):
        raise ValueError("unsupported controller")
    yield "osc", c, sorted(set(vars(c)) - {"sim"})
    yield "robot", w.robot, ("torques", "base_pos", "base_ori")
    yield "gripper", w.robot.gripper, ("current_action",)
    for name in sorted(k for k in vars(w.robot) if k.startswith("recent_")):
        buffer = getattr(w.robot, name)
        yield name, buffer, sorted(vars(buffer))
    yield "env", w.core, ("timestep", "cur_time", "done", "_obs_cache")
    for name, obs in sorted(w.core._observables.items()):
        yield name, obs, OBS_FIELDS


def state(w):
    result = {"integration": w.integration()}
    for name in MODEL_FIELDS:
        result["model/" + name] = getattr(w.model, name).copy()
    for group, owner, keys in fields(w):
        for k in keys:
            result[group + "/" + k] = deepcopy(getattr(owner, k))
    return result


def digest(value):
    """Hash by numeric content rather than Python reference sharing."""
    h = hashlib.sha256()

    def add(v):
        if isinstance(v, np.ndarray):
            h.update(pickle.dumps((v.dtype.str, v.shape)))
            h.update(v.tobytes())
        elif isinstance(v, (list, tuple, dict)):
            h.update(type(v).__name__.encode())
            for x in sorted(v.items()) if isinstance(v, dict) else v:
                add(x)
        else:
            h.update(pickle.dumps(v))

    add(value)
    return h.hexdigest()


def synchronize(main, branch):
    if mujoco.mj_versionString() != "3.3.2":
        raise ValueError("unexpected MuJoCo ABI")
    for a, b in (
        (main.model, branch.model),
        (main.data, branch.data),
        (main.robot.controller, branch.robot.controller),
        (main.sim._render_context_offscreen, branch.sim._render_context_offscreen),
    ):
        if a is b:
            raise ValueError("shared simulation resource")
    for k in MODEL_FIELDS:
        np.copyto(getattr(branch.model, k), getattr(main.model, k))

    # Compare the compiled model before using its layout to copy native MjData.
    def compiled(w):
        buf = np.empty(mujoco.mj_sizeModel(w.model), dtype=np.uint8)
        mujoco.mj_saveModel(w.model, None, buf)
        return hashlib.sha256(buf).digest()

    if compiled(main) != compiled(branch):
        raise ValueError("compiled models differ")
    lib = ctypes.CDLL(str(Path(mujoco.__file__).with_name("libmujoco.so.3.3.2")))
    copy_data = lib.mj_copyData
    copy_data.argtypes = [ctypes.c_void_p] * 3
    copy_data.restype = ctypes.c_void_p
    if (
        copy_data(branch.data._address, branch.model._address, main.data._address)
        != branch.data._address
    ):
        raise RuntimeError("native MjData copy failed")
    for (g, a, ks), (other, b, bs) in zip(fields(main), fields(branch), strict=True):
        if (g, ks) != (other, bs) or a is b:
            raise ValueError("incompatible control state")
        for k in ks:
            setattr(b, k, deepcopy(getattr(a, k)))
    branch.origin = main.origin
    if digest(state(main)) != digest(state(branch)):
        raise ValueError("source sync mismatch")
