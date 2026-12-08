import json
import tempfile
import unittest
from pathlib import Path
from inventory import ROOTS, PIN, scan


class Inventory(unittest.TestCase):
    def test_missing_candidate_changed_checkpoint_and_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / ROOTS["ref"]
            name = "task0-trial0-p0"
            relative = Path("attempt-" + "0"*32) / name
            ep = run / relative
            ep.mkdir(parents=True)
            def write(path, obj):
                path.write_text(json.dumps(obj))
            def status():
                rows = scan(root)["rows"]
                return next(r["status"] for r in rows if r["source"]=="ref" and
                            all(r["coordinate"][f]==0 for f in ("task","trial","p")))
            self.assertEqual(status(), "incomplete")
            write(run / (name+".json"), dict(episode=str(relative)))
            write(run / "plan.json", dict(phase="study", video=True))
            md = dict(checkpoint_manifest_sha256=PIN, precision="bf16", load_in_4bit=False,
                      model_id="moojink/openvla-7b-oft-finetuned-libero-spatial",
                      checkpoint_revision="6d0231af0e48c5985f1ff86908f4674b84bc049b")
            cfg = dict(task_id=0, trial=0, overlap_pct=0, initial_state_sha="a"*64, policy_metadata=md)
            write(ep / "configuration.json", cfg)
            self.assertEqual(status(), "candidate")
            md["checkpoint_revision"]="wrong"
            write(ep / "configuration.json", cfg)
            self.assertEqual(status(), "invalid")
            for n in ("one","two"):
                folder=root/ROOTS["future"]/n
                folder.mkdir(parents=True)
                write(folder/"plan.json",dict(phase="study",predictor="oracle",p=10,delta=0))
            rows=scan(root)["rows"]
            self.assertEqual(sum(r["status"]=="duplicate" for r in rows),20)
