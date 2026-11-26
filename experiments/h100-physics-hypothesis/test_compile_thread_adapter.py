import contextlib
import io
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from compile_thread_adapter import adapt_apply


class CompileThreadTest(unittest.TestCase):
    def test_prewarm_serving_and_sync_share_thread(self):
        ids = []
        def predict(*args):
            ids.append(threading.get_ident())
            return args
        def sync():
            ids.append(threading.get_ident())
        backend = SimpleNamespace(predict=predict, synchronize=sync)
        def original(b, mode, **kwargs):
            b.predict("warm")
            b.synchronize()
            return {"compile_mode": mode}
        with ThreadPoolExecutor(max_workers=1) as worker:
            info = adapt_apply(original, worker)(backend, "max-autotune")
            with ThreadPoolExecutor(max_workers=2) as callers:
                futures = [callers.submit(backend.predict, i) for i in range(4)]
                self.assertEqual([f.result() for f in futures], [(i,) for i in range(4)])
            backend.synchronize()
        self.assertEqual(len(ids), 7)
        self.assertEqual(len(set(ids)), 1)
        self.assertNotEqual(ids[0], threading.get_ident())
        self.assertEqual(info["compile_execution_thread"], "single_persistent_worker")

    def test_failure_logs_traceback_and_is_not_suppressed(self):
        def fail():
            raise AssertionError("test error")
        backend = SimpleNamespace(predict=fail, synchronize=lambda: None)
        with ThreadPoolExecutor(max_workers=1) as worker:
            adapt_apply(lambda *a, **k: {}, worker)(backend, "max-autotune")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                with self.assertRaisesRegex(AssertionError, "test error"):
                    backend.predict()
            self.assertIn("Traceback (most recent call last)", stderr.getvalue())
            self.assertIn("AssertionError: test error", stderr.getvalue())

    def test_off_is_unchanged(self):
        with ThreadPoolExecutor(max_workers=1) as worker:
            self.assertEqual(adapt_apply(lambda b, m: m, worker)(None, "off"), "off")


if __name__ == "__main__":
    unittest.main()
