"""No GPU/robosuite required: deadline arithmetic and action properties."""
import unittest
import numpy as np
from beyond_eval.action_queue import ActionQueue
from beyond_eval.timebase import DispatchClock, validate_options


class TestTimebase(unittest.TestCase):
    def test_simulated_deadlines_respect_env_dt(self):
        c = DispatchClock(0.20, 0.05, "sim_continuous", 10)
        self.assertTrue(c.is_due(10.05, 0))
        deadline, skipped = c.consume(10.05, 0)
        self.assertEqual((deadline, skipped), (0., 0))
        self.assertFalse(c.is_due(10.10, 0.05))
        self.assertTrue(c.is_due(10.15, 0.20))

    def test_wall_deadline_skip_not_replayed(self):
        c = DispatchClock(0.05, 0.05, "wall_continuous", 10)
        self.assertFalse(c.is_due(10.049, 0))
        self.assertTrue(c.is_due(10.051, 0))
        scheduled, skipped = c.consume(10.051, 0)
        self.assertAlmostEqual(scheduled, 10.05)
        self.assertEqual(skipped, 0)
        self.assertTrue(c.is_due(10.28, 0.05))
        _, skipped = c.consume(10.28, 0.05)
        self.assertEqual(skipped, 3)
        self.assertEqual(c.missed_control_slots, 3)
        self.assertAlmostEqual(c.next_wall_s, 10.30)

    def test_action_only_waits_until_control_deadline(self):
        c = DispatchClock(0.2, 0.05, "wall_action_only", 5)
        self.assertAlmostEqual(c.wait_until(5.051), 5.05)
        c.consume(5.05, 0.0)
        self.assertAlmostEqual(c.wait_until(5.10), 5.25)
        self.assertEqual(c.dispatches, 1)

    def test_invalid_options_and_short_sim_period(self):
        with self.assertRaises(ValueError):
            DispatchClock(.01, .05, "sim_continuous", 0)
        with self.assertRaises(ValueError):
            validate_options("wrong", "zero_delta", "zero_delta")

    def test_repeat_last_is_not_neutral_delta(self):
        q = ActionQueue("sync", .1, 8)
        processed = np.array([.2, -.3, 0., 0., .4, 0., 1.])
        q.record_applied(processed)
        np.testing.assert_allclose(q.hold("repeat_last").values, processed)
        np.testing.assert_allclose(q.hold("zero_delta").values, [0, 0, 0, 0, 0, 0, 1])
        with self.assertRaises(ValueError):
            q.hold("unknown")


if __name__ == "__main__":
    unittest.main()
