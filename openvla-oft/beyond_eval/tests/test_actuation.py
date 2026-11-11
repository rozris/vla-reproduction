import types
import unittest

from beyond_eval.actuation import step_with_hold


class Controller:
    def __init__(self):
        self.goal_pos = .05
        self.goal_ori = 1.
        self.current_pos = .02
        self.updates = 0

    def set_goal(self, action):
        self.goal_pos = self.current_pos + action[0]
        self.updates += 1


class Env:
    def __init__(self):
        self.controller = Controller()
        self.robots = [types.SimpleNamespace(controller=self.controller)]
        self.physics_updates = 0
        self.fail = False

    def step(self, action):
        self.controller.set_goal(action)
        self.physics_updates += 1
        self.gripper = action[-1]
        if self.fail:
            raise RuntimeError("simulator failure")
        return {}, 0, False, {}


class ActuationTests(unittest.TestCase):
    def test_target_preserved_while_physics_and_gripper_continue(self):
        env = Env()
        step_with_hold(env, [0, 0, 0, 0, 0, 0, 1], "hold_target")
        self.assertEqual(env.controller.goal_pos, .05)
        self.assertEqual(env.physics_updates, 1)
        self.assertEqual(env.gripper, 1)
        self.assertNotIn("set_goal", vars(env.controller))
        step_with_hold(env, [.1, 0, 0, 0, 0, 0, -1])
        self.assertAlmostEqual(env.controller.goal_pos, .12)

    def test_zero_delta_is_a_different_control_law(self):
        env = Env()
        step_with_hold(env, [0] * 7, "zero_delta")
        self.assertEqual(env.controller.goal_pos, .02)

    def test_restore_on_error(self):
        env = Env()
        original = env.controller.set_goal
        env.fail = True
        with self.assertRaises(RuntimeError):
            step_with_hold(env, [0] * 7, "hold_target")
        self.assertEqual(env.controller.set_goal, original)

    def test_reject_unrecognized_controller(self):
        with self.assertRaisesRegex(ValueError, "one LIBERO OSC"):
            step_with_hold(types.SimpleNamespace(robots=[]), [0] * 7, "hold_target")
