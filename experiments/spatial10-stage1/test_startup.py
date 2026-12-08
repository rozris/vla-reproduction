"""Check worker imports and startup failure reporting in clean interpreters."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import paths
from runtime import server


def probe():
    import sysconfig
    import profile
    import cProfile

    for module in (profile, cProfile):
        if Path(module.__file__).resolve().parent != Path(sysconfig.get_path("stdlib")).resolve():
            raise AssertionError(module.__file__)
    cProfile.Profile().runcall(lambda: None)


class Startup(unittest.TestCase):
    def test_worker_search_path(self):
        with tempfile.TemporaryDirectory() as upstream:
            # This file and model.py share sys.path[0] and both import paths at startup.
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [
                paths.ROOT / "openvla-oft", Path(upstream) / "src", upstream])))
            subprocess.run([sys.executable, Path(__file__).resolve(), "--probe"],
                           cwd=upstream, env=env, check=True)

    def test_eof_preserves_exit_code_and_logs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            python = root / "failed-worker"
            python.write_text("#!/bin/sh\necho 'worker import failed' >&2\nexit 17\n")
            python.chmod(0o700)
            config = root / "config.json"
            config.write_text(json.dumps(dict(python=str(python), upstream=td)))
            with self.assertRaisesRegex(RuntimeError, "startup EOF .*exit code 17") as error:
                with server(config, root):
                    self.fail("worker unexpectedly became ready")
            log, = root.glob("model-*.log")
            self.assertIn(str(log), str(error.exception))
            self.assertIn("worker import failed", log.read_text())


if __name__ == "__main__" and sys.argv[1:] == ["--probe"]:
    probe()
