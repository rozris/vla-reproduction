import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from slim_review import closed_rounds
from tail_spec import K, digest, sha


class SlimReview(unittest.TestCase):
    def make(self, root, mode="sync_k", peer=1, corrupt=False):
        (root/"sweep.json").write_text("{}")
        profiles = {m:{"model":m} for m in K}
        name = "a"*32
        d = root/"rounds"/name
        d.mkdir(parents=True)
        raw = {"approval":True, "models":list(K), "mode":mode,
               "sweep":sha(root/"sweep.json"), "profile":{m:digest(profiles[m]) for m in K}}
        end = dict(status="ok",codes=dict.fromkeys(K,0),start_ns=10,end_ns=100)
        if corrupt:
            end["codes"]["pi05"] = 2
        for k,obj in [("round.json",raw),("end.json",end),("start",dict(at_ns=20)),("evaluate",dict(at_ns=30))]:
            (d/k).write_text(json.dumps(obj))
        rows = [dict(model=m,condition_id=mode,round_id=name,start_ns=40,end_ns=60,peer_overlap_ns=peer)
                for m in K]
        return profiles, rows, d

    def test_complete_dual_round(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            p, rows, _ = self.make(root)
            self.assertEqual(closed_rounds(root,p,rows,("sync_k",),False),1)

    def test_no_ending_receipt(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            p, rows, d = self.make(root)
            (d/"end.json").unlink()
            with self.assertRaisesRegex(ValueError,"round receipt"):
                closed_rounds(root,p,rows,("sync_k",),False)

    def test_bad_child_or_missing_overlap(self):
        for peer, corrupt, error in ((0,False,"peer interval"),(1,True,"did not finish")):
            with self.subTest(peer=peer), TemporaryDirectory() as tmp:
                root=Path(tmp)
                p, rows, _ = self.make(root,peer=peer,corrupt=corrupt)
                with self.assertRaisesRegex(ValueError,error):
                    closed_rounds(root,p,rows,("sync_k",),False)


if __name__=="__main__":
    unittest.main()
