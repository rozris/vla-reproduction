"""Quick scheduling checks. From repo root: python -m unittest discover -s beyond_eval/tests"""
import unittest
import numpy as np
from beyond_eval.action_queue import ActionQueue
from beyond_eval.policy_types import Prediction


def prediction(request_id):
    return Prediction(np.zeros((8,7)), 1.0, 1.0, 1.1, 1.2, request_id)


class TestQueue(unittest.TestCase):
    def test_sync_launches_after_chunk(self):
        q = ActionQueue('sync', 0.10, 8)
        self.assertTrue(q.wants_request())
        q.mark_requested()
        q.complete(prediction(1))
        for _ in range(8):
            self.assertFalse(q.wants_request())
            self.assertEqual(q.pop().source, 'policy')
        self.assertTrue(q.wants_request())

    def test_async_prefetches_with_one_action_left(self):
        q = ActionQueue('async', 0.10, 8)
        self.assertEqual(q.threshold, 1)
        q.mark_requested()
        q.complete(prediction(1))
        for _ in range(7):
            q.pop()
        self.assertTrue(q.wants_request())
        q.mark_requested()
        q.complete(prediction(2))
        self.assertEqual(q.pop().request_id, 1)
        self.assertEqual(q.pop().request_id, 2)
        self.assertEqual(q.chunks_installed, 2)

    def test_async_25_percent_has_two_actions_of_overlap(self):
        q = ActionQueue('async', 0.25, 8)
        self.assertEqual(q.threshold, 2)
        q.mark_requested()
        q.complete(prediction(1))
        for _ in range(6):
            q.pop()
        self.assertTrue(q.wants_request())

    def test_hold_is_neutral_and_preserves_gripper(self):
        q = ActionQueue('sync', 0.1, 8)
        q.record_applied(np.array([.1,.2,.3,0,0,0,1]))
        np.testing.assert_array_equal(q.hold().values, [0,0,0,0,0,0,1])


if __name__ == '__main__':
    unittest.main()
