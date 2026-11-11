import unittest

from beyond_eval.metrics import summarize_episodes


class MetricsTests(unittest.TestCase):
    def test_equal_tasks_not_successful_episode_pool(self):
        rows = [dict(task_id=0, trial=i, success=True, virtual_task_sec=10, wall_sec=1000)
                for i in range(3)]
        rows += [dict(task_id=1, trial=0, success=True, virtual_task_sec=50, wall_sec=1),
                 dict(task_id=1, trial=1, success=False, virtual_task_sec=""),
                 dict(task_id=2, trial=0, success=False, virtual_task_sec="")]
        result = summarize_episodes(rows)
        self.assertEqual(result["successful_robot_sec_task_equal"], 30)
        self.assertAlmostEqual(result["success_rate_task_equal_pct"], 50)
        self.assertEqual(result["zero_success_tasks"], ["/2"])
        self.assertEqual(result["successful_task_count"], 2)

    def test_task_ids_are_namespaced_by_suite(self):
        rows = [dict(suite=s, task_id=0, trial=0, success=True, virtual_task_sec=t)
                for s, t in [("a", 10), ("b", 50)]]
        self.assertEqual(summarize_episodes(rows)["tasks"], 2)

    def test_no_success_is_undefined_not_zero(self):
        result = summarize_episodes([dict(task_id=0, trial=0, success=False)])
        self.assertIsNone(result["successful_robot_sec_task_equal"])

    def test_missing_virtual_success_time_never_falls_back_to_host(self):
        with self.assertRaisesRegex(ValueError, "Missing successful robot time"):
            summarize_episodes([dict(task_id=0, trial=0, timeline="virtual_event", success=True, wall_sec=1)])

    def test_duplicate_rejected(self):
        row = dict(task_id=0, trial=0, success=False)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize_episodes([row, row])
