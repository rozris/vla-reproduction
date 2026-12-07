import random
import unittest
from threading import Thread
from unittest.mock import patch

import numpy as np
from websockets.sync.client import ClientConnection, connect
from websockets.sync.server import serve

from engine import rng_components
from shadow import rng, isolated_rng
from transport import SimulationConnection


class RngTests(unittest.TestCase):
    def test_independent_components(self):
        with isolated_rng(rng()):
            before = rng_components()
            random.random()
            python = rng_components()
            np.random.random()
            numpy = rng_components()
        self.assertNotEqual(before["python_rng"], python["python_rng"])
        self.assertEqual(before["numpy_rng"], python["numpy_rng"])
        self.assertEqual(python["python_rng"], numpy["python_rng"])
        self.assertNotEqual(python["numpy_rng"], numpy["numpy_rng"])

    def test_ping_payload_rng(self):
        # Complete a real ping/pong using the same no-payload call as keepalive.
        with serve(lambda ws: ws.recv(), "127.0.0.1", 0, ping_interval=None) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                for cls in (ClientConnection, SimulationConnection):
                    with self.subTest(cls=cls.__name__), connect(
                        f"ws://127.0.0.1:{server.socket.getsockname()[1]}",
                        proxy=None, create_connection=cls, ping_interval=None
                    ) as client, isolated_rng(rng()):
                        before = rng_components()
                        with patch.object(random, "getrandbits", wraps=random.getrandbits) as draws:
                            self.assertTrue(client.ping(ack_on_close=True).wait(2))
                            if cls is ClientConnection:
                                draws.assert_called_once_with(32)
                            else:
                                draws.assert_not_called()
                        after = rng_components()
                        self.assertEqual(before["numpy_rng"], after["numpy_rng"])
                        self.assertEqual(before["python_rng"] == after["python_rng"], cls is SimulationConnection)
                        client.send("done")
            finally:
                server.shutdown()
                thread.join()
