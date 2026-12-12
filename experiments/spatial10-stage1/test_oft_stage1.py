import errno
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

import paths
from inventory import read,sha
from oft import capture_counts,compare_capture,video_free
from oft_preflight import UUID,corpus_files,groups,port_check,validate_plan
from smoke import inspect


class OFT(unittest.TestCase):
    def test_pinned_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[]
            for t in (0,6):
                for i in range(10):
                    f=root/f"{t}-{i}"
                    f.write_bytes(bytes([t,i]))
                    rows.append(dict(task=t,stage=["initial","before","grasp","move"][i%4],language="pick",
                                     observation=str(f),reference=str(f),obs_sha=sha(f),reference_sha=sha(f)))
            corpus=root/"corpus.json"
            corpus.write_text(json.dumps(rows))
            self.assertEqual(len(corpus_files(corpus)),21)
            f.write_bytes(b"xx")
            with self.assertRaises(ValueError):corpus_files(corpus)
            f.unlink()
            with self.assertRaises(FileNotFoundError):corpus_files(corpus)

    def test_actual_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            for family,mode,p,d in groups():
                root=Path(tmp)/f"{family}-{mode}-{p}-{d}"
                root.mkdir()
                subprocess.run([sys.executable,paths.HERE/"oft_child.py","plan",family,root,
                                "--base",tmp,"--a1",tmp,"--p",str(p),"--delta",str(d),"--predictor",mode],check=True)
                plan=read(root/"plan.json")
                validate_plan(plan,family,mode,p,d)
                with self.assertRaises(ValueError):validate_plan(dict(plan,chunk=12),family,mode,p,d)
                if family=="h12":
                    with self.assertRaises(ValueError):validate_plan(dict(plan,generated_horizon=8),family,mode,p,d)

    def test_request_boundaries(self):
        def counts(xs,n):capture_counts([{"capture_count":x} for x in xs],n,50)
        counts([0],4)
        counts([0,4],5)
        counts([0,4],9)
        for xs in ([0],[0,5],[0,4,8]):
            with self.assertRaises(ValueError):counts(xs,9)

    def test_ninth_applied_row(self):
        from evidence import ninth
        import numpy as np
        chunk=np.arange(84,dtype=float).reshape(12,7)
        actions=[{} for _ in range(8)]+[dict(start_n=8,end_n=9,rid=2,index=4,action=chunk[4].copy())]
        terminal=dict(applied=9,reason="success")
        self.assertEqual(ninth(actions,chunk,"align12",terminal),"PASS")
        actions[-1]["action"]=chunk[0]
        with self.assertRaises(ValueError):ninth(actions,chunk,"align12",terminal)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux TCP close semantics")
    def test_restart_with_server_time_wait(self):
        with socket.create_server(("127.0.0.1", 0)) as server:
            address = server.getsockname()
            with socket.create_connection(address, timeout=2) as client:
                connection, _ = server.accept()
                with connection:
                    connection.settimeout(2)
                    connection.shutdown(socket.SHUT_WR)
                    self.assertEqual(client.recv(1), b"")
                    client.shutdown(socket.SHUT_WR)
                    self.assertEqual(connection.recv(1), b"")
        # The server actively closed first. A plain bind reproduces the old failure.
        with socket.socket() as plain, self.assertRaises(OSError) as caught:
            plain.bind(address)
        self.assertEqual(caught.exception.errno, errno.EADDRINUSE)
        port_check(address[1])
        with socket.create_server(address) as restarted:
            with self.assertRaises(OSError) as busy:
                port_check(address[1])
            self.assertEqual(busy.exception.errno, errno.EADDRINUSE)
            self.assertTrue(restarted.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN))

    def test_stop_owned_server_and_restart(self):
        from oft_preflight import stop_server
        script = """
import socket
import sys
with socket.create_server(("127.0.0.1", 0)) as server:
    print(server.getsockname()[1], flush=True)
    sys.stdin.read()
"""
        with subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as child:
            port = int(child.stdout.readline())
            stop_server(child, timeout=2, port=port)
            self.assertIsNotNone(child.poll())
            with socket.create_server(("127.0.0.1", port)):
                with self.assertRaises(OSError):
                    port_check(port)

    def test_port_and_approval(self):
        s=dict(approved_scope="oft",gpu0_uuid=UUID,oft_trace_budget_bytes=1,approved_available_bytes=2,
               reserve_bytes=0,timeout_s=60)
        self.assertEqual(inspect(s,False,{"oft"}),{})
        with self.assertRaises(ValueError):inspect(dict(s,approved_scope="pi05"),False,{"oft"})
        with socket.socket() as listener:
            listener.bind(("127.0.0.1",0))
            listener.listen()
            with self.assertRaises(OSError):port_check(listener.getsockname()[1])
        with tempfile.TemporaryDirectory() as tmp:
            plan=Path(tmp)/"plan.json"
            from batch import code
            plan.write_text(json.dumps(dict(s,code_commit=code()["commit"])))
            # Confirm authorization precedes asset inspection or accelerator inventory.
            from unittest.mock import patch
            from smoke import main
            with patch.object(sys,"argv",["smoke","run",str(plan),"--only","oft","--approved-spec-sha256","bad"]),patch("smoke.subprocess.check_output",side_effect=[code()["commit"],b""]):
                with self.assertRaisesRegex(ValueError,"approved spec"):main()

    def test_video_and_capture_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,state in (("omit","a"),("keep","b")):
                ep=root/name
                ep.mkdir()
                video_free(ep)
                (ep/"episode.json").write_text(json.dumps(dict(reason="success",issued=1,applied=1,used_requests=1,physical_s=.05,virtual_s=.05)))
                (ep/"events.jsonl").write_text(json.dumps(dict(kind="action_end",n=1,state=state)))
            with self.assertRaisesRegex(ValueError,"trajectory"):compare_capture(root/"omit",root/"keep",True)
            (ep/"physics.mp4").touch()
            with self.assertRaises(ValueError):video_free(ep)
