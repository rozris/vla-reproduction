"""Hold an OSC target while continuing normal physics and gripper updates.

``zero_delta`` sets a NEW target at the current Cartesian position. In contrast,
``hold_target`` suppresses only OSC set_goal during this env.step. The existing
target and interpolator are retained; run_controller still updates torques.
This adapter intentionally supports the single-arm robosuite 1.4 OSC interface
used by LIBERO and fails closed on other controller interfaces.
"""
def step_with_hold(env, action, hold_policy=None):
    if hold_policy != "hold_target":
        return env.step(action)
    core = getattr(env, "env", env)
    robots = getattr(core, "robots", ())
    if len(robots) != 1:
        raise ValueError("hold_target requires one LIBERO OSC robot")
    controller = getattr(robots[0], "controller", None)
    if (controller is None or not callable(getattr(controller, "set_goal", None))
            or not hasattr(controller, "goal_pos") or not hasattr(controller, "goal_ori")):
        raise ValueError("hold_target requires robosuite 1.4 single-arm OSC_POSE")
    if controller.goal_pos is None or controller.goal_ori is None:
        raise ValueError("OSC target is uninitialized; stabilize before hold_target")
    # Scoped to a single main-thread env.step, restored even on simulator error.
    # Gripper commands are still processed normally by robot.control().
    had_override = "set_goal" in vars(controller)
    override = vars(controller).get("set_goal")
    controller.set_goal = lambda *a, **kw: None
    try:
        return env.step(action)
    finally:
        if had_override:
            controller.set_goal = override
        else:
            del controller.set_goal
