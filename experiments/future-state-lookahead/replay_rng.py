"""Replay an Oracle prefix from saved OFT chunks; no network or model needed."""

from contextlib import contextmanager, nullcontext
from threading import Thread
import argparse
import json
import random
from pathlib import Path

from episode import run, ReplayBoundary, baseline_hash
from engine import comparison, write_json
from evidence import read_arrays, same
from shadow import digest, isolated_rng, rng, synchronize


@contextmanager
def legacy_ping():
    """Local transport only. Trigger the exact websockets 15 keepalive call on demand."""
    from websockets.sync.client import connect
    from websockets.sync.server import serve

    with serve(lambda ws: list(ws), "127.0.0.1", 0, ping_interval=None) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            port = server.socket.getsockname()[1]
            with connect(f"ws://127.0.0.1:{port}", proxy=None, ping_interval=None) as ws:
                def ping():
                    if not ws.ping(ack_on_close=True).wait(5):
                        raise RuntimeError("local diagnostic ping timed out")
                yield ping
        finally:
            server.shutdown()
            worker.join()


class Replay:
    def __init__(self, source, output, stop):
        if output.resolve().is_relative_to(source.resolve()):
            raise ValueError("replay output must be outside the source episode")
        self.source, self.output, self.stop = source, output, stop
        self.config = json.loads((source / "configuration.json").read_text())
        if self.config["predictor"] != "oracle" or not self.config["video"]:
            raise ValueError("expected saved Oracle episode with video")
        self.events = [json.loads(s) for s in (source / "events.jsonl").read_text().splitlines()]
        self.ends = {e["n"]: e for e in self.events if e["kind"] == "action_end"}
        self.target = next(e for e in self.events if e["kind"] == "live_forecast_match" and e["n"] == stop)
        self.shadow = next(e for e in self.events if e["kind"] == "shadow_step" and e["at"] == stop)
        self.ping = None
        self.req = 0

    def check_start(self, initial, main):
        if (baseline_hash(initial), baseline_hash(main.integration())) != (
            self.config["initial_hash"], self.config["start_hash"]
        ):
            raise ValueError("initial state differs from archived episode")

    def predict(self, obs):
        self.req += 1
        if not same(obs, read_arrays(self.source, f"input-{self.req}")):
            raise ValueError(f"archived model input differs at request {self.req}")
        chunk = read_arrays(self.source, f"chunk-{self.req}")
        return chunk["raw"], chunk["canonical"], 0.0, "saved-chunk"

    def boundary(self, n, main, branch):
        # Compare every applied action and its telemetry, not just the endpoint.
        end = self.ends[n]
        if main.telemetry() != end["state"]:
            raise ValueError(f"archived main state differs at {n}")
        if self.ping and n == self.stop - 1:
            from engine import rng_components
            before = rng_components()
            self.ping()
            write_json(self.output / "injected_ping.json", dict(after_action=n, before=before,
                                                               after=rng_components()))
        if n != self.stop:
            return
        self.verify_prefix()
        old = self.source
        # Earlier background pings may have advanced the seeded MT stream.
        # Search privately; never install the candidate state in the main world.
        live_python, numpy_state = rng()
        probe = random.Random(0)
        probe.setstate(live_python)
        report = dict(action=n, archived_shadow=self.shadow["rng_sha"],
                      archived_main=self.target["rng_sha"], single_ping_match=False)
        for draws in range(2049):
            before = probe.getstate()
            found = digest((before, numpy_state)) == report["archived_shadow"]
            probe.getrandbits(32)
            if found:
                after = probe.getstate()
                report.update(prior_draws=draws,
                              single_ping_match=digest((after, numpy_state)) == report["archived_main"])
                if report["single_ping_match"]:
                    branches = []
                    for py in (before, after):
                        trajectory = []
                        with isolated_rng((py, numpy_state)):
                            synchronize(main, branch)
                            for j in range(n, self.config["budget"]):
                                key = f"chunk-{j // 8 + 1}"
                                if not (old / (key + ".npz")).is_file():
                                    break
                                cmd = read_arrays(old, key)["canonical"][j % 8]
                                done = branch.step(cmd.copy())
                                measurements = comparison(branch, branch.capture(), done)
                                trajectory.append({k: measurements[k] for k in
                                                   ("physics_control", "observation", "success")})
                                if done:
                                    break
                        branches.append(trajectory)
                    report.update(future_steps=[len(t) for t in branches],
                                  future_trajectories=branches,
                                  future_exact=branches[0] == branches[1] if all(branches) else None)
                break
        write_json(self.output / "replay_report.json", report)
        raise ReplayBoundary()

    def verify_prefix(self):
        old = self.source
        for p in self.output.glob("*.npz"):
            if not same(read_arrays(self.output, p.stem), read_arrays(old, p.stem)):
                raise ValueError(f"archived evidence differs: {p.stem}")
        rows = [json.loads(s) for s in (self.output / "events.jsonl").read_text().splitlines()]
        for kind, fields in [("action_begin", ("n","rid","index","action")),
                             ("action_end", ("n","success","ticks","state"))]:
            def project(events):
                return [[e[k] for k in fields] for e in events if e["kind"] == kind]
            observed = project(rows)
            if observed != project(self.events)[:len(observed)]:
                raise ValueError(f"archived {kind} differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stop", type=int, default=96)
    parser.add_argument("--inject-legacy-ping", action="store_true",
                        help="controlled fault immediately before target action; separate output required")
    args = parser.parse_args()
    replay = Replay(args.source, args.output, args.stop)
    with legacy_ping() if args.inject_legacy_ping else nullcontext() as ping:
        replay.ping = ping
        try:
            run(args.output, replay.config, replay=replay)
        except ValueError as exc:
            if not ping or str(exc) != f"oracle differs at {args.stop}: python_rng":
                raise
            replay.verify_prefix()
            rows = [json.loads(s) for s in (args.output / "events.jsonl").read_text().splitlines()]
            live = rows[-1]
            sh = next(e for e in rows if e["kind"] == "shadow_step" and e["at"] == args.stop)
            if live["rng_sha"] != replay.target["rng_sha"] or sh["rng_sha"] != replay.shadow["rng_sha"]:
                raise ValueError("injected mismatch differs from archived RNG transition") from exc
            write_json(args.output / "replay_report.json",
                       dict(action=args.stop, reproduced=True, matches=live["matches"],
                            archived_main=live["rng_sha"], archived_shadow=sh["rng_sha"]))
        else:
            if ping:
                raise RuntimeError("injected ping did not reproduce the archived failure")
    if not (args.output / "replay_report.json").is_file():
        raise RuntimeError("requested boundary was not reached")
