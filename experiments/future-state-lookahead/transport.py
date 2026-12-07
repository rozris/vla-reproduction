"""Preserve websocket keepalives without drawing from the simulation's Python RNG."""

import os
from websockets.sync.client import ClientConnection


class SimulationConnection(ClientConnection):
    def ping(self, data=None, ack_on_close=False):
        # Connection.ping(None) in websockets 15 uses global random.getrandbits.
        # The keepalive thread calls this even while the main thread runs MuJoCo.
        return super().ping(os.urandom(16) if data is None else data, ack_on_close)
