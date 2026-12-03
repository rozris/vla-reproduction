"""LIBERO-Spatial / robosuite 1.4.1 endpoint observation on isolated MjData."""

from hashlib import sha256
from importlib.metadata import version

import mujoco
import numpy as np
from beyond_eval.actuation import step_with_hold
from beyond_eval.controller_io import get_libero_dummy_action
from beyond_eval.serving.protocol import RAW_KEYS, validate_observation
from robosuite import macros
from robosuite.utils import transform_utils as T
from robosuite.utils.binding_utils import MjData, _MjSim_render_lock
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

DT = 0.05
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def digest(a):
    a = np.asarray(a)
    h = sha256(f"{a.dtype}:{a.shape}:".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def stabilize(env, initial):
    """Stage E native50 initialization. Warmups use the last native observation."""
    env.reset()
    obs = env.set_init_state(initial)
    core = env.env
    start = core.sim.data.time
    dummy = get_libero_dummy_action("remote_libero")
    for index in range(10):
        obs, _, done, _ = step_with_hold(env, dummy, "hold_target" if index else None)
        if done or core.done:
            raise RuntimeError("terminal during Stage E stabilization")
    if abs(core.sim.data.time - start - 0.5) > 2e-7:
        raise RuntimeError("invalid stabilization duration")
    return obs


class Physics:
    def __init__(self, env):
        self.env = env
        self.core = env.env
        self.sim = self.core.sim
        self.model = self.sim.model._model
        self.data = self.sim.data._data
        (self.robot,) = self.core.robots
        if (
            version("robosuite") != "1.4.1"
            or version("mujoco") != "3.3.2"
            or self.core.control_freq != 20
            or self.core.control_timestep != DT
            or self.core.model_timestep != 0.002
            or self.model.opt.timestep != 0.002
        ):
            raise ValueError("unsupported simulator or control rate")
        self.scratch = MjData(self.sim.model)
        self.origin = self.data.time
        self.objects = dict(self.core.obj_body_id)
        self.last_ticks = 0

    def integration(self):
        state = np.empty(mujoco.mj_stateSize(self.model, STATE))
        mujoco.mj_getState(self.model, self.data, state, STATE)
        return state

    def elapsed(self):
        return self.data.time - self.origin

    def synchronized_data(self):
        state = self.integration()
        d = self.scratch._data
        mujoco.mj_setState(self.model, d, state, STATE)
        mujoco.mj_forward(self.model, d)
        return state, d

    def telemetry(self):
        state, data = self.synchronized_data()
        return dict(
            state_sha=digest(state),
            qpos=data.qpos.tolist(),
            qvel=data.qvel.tolist(),
            eef=data.site_xpos[self.robot.eef_site_id].tolist(),
            objects={name: [*data.xpos[i], *data.xquat[i]] for name, i in self.objects.items()},
        )

    def capture(self):
        before, data = self.synchronized_data()
        robot = self.robot
        body = self.sim.model.body_name2id(robot.robot_model.eef_name)
        obs = dict(
            robot0_eef_pos=data.site_xpos[robot.eef_site_id],
            robot0_eef_quat=T.convert_quat(data.xquat[body], to="xyzw"),
            robot0_gripper_qpos=data.qpos[robot._ref_gripper_joint_pos_indexes],
        )
        ctx = self.sim._render_context_offscreen
        orientation = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
        # Use the native camera convention, visual options and resources. Only the
        # renderer reads scratch data. Never swap live sim.data or update Observables.
        with _MjSim_render_lock:
            original = ctx.data
            try:
                ctx.data = self.scratch
                for name in RAW_KEYS[:2]:
                    camera = name.removesuffix("_image")
                    index = self.core.camera_names.index(camera)
                    w, h = self.core.camera_widths[index], self.core.camera_heights[index]
                    ctx.render(w, h, camera_id=self.sim.model.camera_name2id(camera))
                    obs[name] = ctx.read_pixels(w, h)[::orientation]
            finally:
                ctx.data = original
        obs = {k: np.array(obs[k], copy=True, order="C") for k in RAW_KEYS}
        validate_observation(obs)
        if not np.array_equal(before, self.integration()):
            raise RuntimeError("snapshot changed live integration state")
        for value in obs.values():
            value.setflags(write=False)
        return obs

    def step(self, action):
        before = self.data.time
        self.last_ticks = 0
        original = self.sim.step

        def counted():
            t = self.data.time
            original()
            if abs(self.data.time - t - 0.002) > 1e-9:
                raise RuntimeError("unexpected internal integration interval")
            self.last_ticks += 1

        # Scope the counter even if env.step raises.
        from unittest.mock import patch

        with patch.object(self.sim, "step", counted):
            obs, _, success, _ = self.env.step(action)
        if self.last_ticks != 25 or abs(self.data.time - before - DT) > 2e-7:
            raise RuntimeError("incomplete native50 action")
        if self.core.done and not success:
            raise RuntimeError("unexpected environment horizon")
        return bool(success)
