"""Cross-version A1 comparison using CPU-generated, separately stored payloads."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from a1_bridge import compare
from batch import code
from legacy_audit import H12


class A1(unittest.TestCase):
    def test_replayed_case_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            gate=root/"experiments/extended-horizon-fifo/gate.py"
            gate.parent.mkdir(parents=True)
            gate.write_text("# fixture")
            plans=[]
            for label,rev in (("old",H12),("new",code()["commit"])):
                run=root/label
                run.mkdir()
                (run/"corpus.json").write_text(json.dumps(list(range(20))))
                plan=run/"plan.json"
                plan.write_text(json.dumps(dict(git_commit=rev)))
                plans.append(plan)
                for h in (8,12):
                    folder=run/f"h{h}"
                    folder.mkdir()
                    md={k:"fixture" for k in ("quantization_config","checkpoint_revision","checkpoint_manifest_sha256",
                        "runtime_config_code_sha256","component_dtypes","unnorm_key","precision",
                        "load_in_4bit","numeric_settings","attention_implementation","chunk_size")}
                    md["runtime_inventory"]=dict(packages={},vcs_commits={},locks={})
                    md["horizon_proof"]={"weights":"head",**{k:dict(sha256="hash") for k in
                        ("extern/hf/modeling_prismatic.py","models/action_heads.py")}}
                    (folder/"policy_metadata.json").write_text(json.dumps(md))
                    cases=[]
                    for i in range(20):
                        np.savez(folder/f"case-{i}.npz",raw=np.full((h,7),i))
                        cases.append(dict(signature={"index":i},hidden=[1,h*7]))
                    (folder/"compatibility.json").write_text(json.dumps(dict(cases=cases)))
            def run():
                # Isolate the cross-version comparator from the two external audited gates.
                with (patch("a1_bridge.subprocess.check_output",side_effect=[H12,""]),
                      patch("a1_bridge.subprocess.run"),
                      patch("a1_bridge.code",return_value={"commit":rev})):
                    return compare(root/"old",root/"new",root,*plans)
            self.assertEqual(run()["status"],"PASS")
            np.savez(root/"new/h12/case-19.npz",raw=np.full((12,7),18))
            with self.assertRaises(ValueError):
                run()
