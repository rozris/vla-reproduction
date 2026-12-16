"""CPU-only paper-protocol integration through the same CLI used for a real audit."""
import json
from pathlib import Path
from subprocess import run
import tempfile
from types import SimpleNamespace
import unittest

from object_diag import dispatch
from paper_protocol import cell, manifest, table7
from tail_spec import HERE, publish, sha
from test_object import fake_group, make_header


def cli(*args):
    return run(["bash",HERE/"h100.sh","paper_protocol.py",*map(str,args)], text=True,
               capture_output=True, check=False)


class PaperProtocol(unittest.TestCase):
    def test_all_printed_table7_values_and_negative(self):
        m=manifest()
        rows=table7(m["paper"])
        self.assertEqual(len(rows),12)
        self.assertEqual(sum(len(r["L"]) for r in rows),36)
        x=next(r for r in rows if (r["model"],r["platform"])==("openvla_oft","rtx4090"))
        self.assertEqual(x["common_RTT_ns"],[[446000000,3],[148700000,1]])
        m["paper"]["table7"]["openvla_oft"]["rtx4090"][2]+=1
        with self.assertRaisesRegex(ValueError,"no common rounded RTT"):
            table7(m["paper"])
        local=cell(m,"openvla_oft","tail_a",{"R_ns":[148700000,1]})
        self.assertEqual((local["target_ns"],local["control_period_ns"],local["physics_period_ns"]),
                         ([55762500,1],56000000,56000000))

    def test_preview_and_live_planner_agree(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"never-written"
            for scope in ("smoke","pilot"):
                for head in ([],["--with-head"]):
                    for allocation in ("serial","dual"):
                        with self.subTest(scope=scope,head=head,allocation=allocation):
                            report=cli("dry-run","--scope",scope,"--allocation",allocation,*head)
                            self.assertEqual(report.returncode,0,report.stderr)
                            dry=json.loads(report.stdout)
                            cmd=["bash",HERE/"h100.sh","object_diag.py","--dry-run","--scope",scope,
                                 "--out",out,*head]
                            if allocation=="dual":
                                cmd += ["--gpu-map","openvla_oft=0,pi05=1"]
                            result=run(cmd,text=True,capture_output=True,check=True)
                            planner=[json.loads(line) for line in result.stdout.splitlines()]
                            keys=("model","suite","condition_id","target_ns","physics_period_ns",
                                  "control_period_ns","p","K","L","D","reference_D","effective_pct",
                                  "budget","calibration_group","first_take","steady_take","physics_ticks")
                            view=lambda rows:[{key:r[key] for key in keys} for r in rows]
                            self.assertEqual(view(dry["cells"]),view(planner))
                            self.assertEqual(sum(r["planned"] for r in dry["cells"]),
                                             (24 if head else 20)*(25 if scope=="pilot" else 1))
                            self.assertFalse(dry["can_claim_paper_reproduced"])
            self.assertFalse(out.exists())

    def test_read_only_incomplete_complete_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"diagnostic"
            root.mkdir()
            h=make_header()
            publish(root/"sweep.json",h)
            a=SimpleNamespace(out=root,phase="sync",fault="")
            dispatch(a,h,fake_group)
            def audit():
                def snapshot():
                    return {str(x.relative_to(root)):sha(x) for x in root.rglob("*") if x.is_file()}
                before=snapshot()
                result=cli("audit","--root",root)
                self.assertEqual(snapshot(),before)
                return result.returncode,json.loads(result.stdout)
            rc, report=audit()
            self.assertEqual((rc,report["planned"],report["audited"],report["calibration_status"]),
                             (2,24,4,"verified"))
            a.phase="compare"
            dispatch(a,h,fake_group)
            rc, report=audit()
            self.assertEqual((rc,report["planned"],report["audited"],report["audit_status"]),
                             (0,24,24,"complete"))
            self.assertFalse(report["can_claim_paper_reproduced"])
            of=[r for r in report["cells"] if r["model"]=="openvla_oft" and r["condition_id"]=="fifo_k"][0]
            self.assertEqual(of["next_offset_steps"],4)
            self.assertIsNotNone(of["calibration_sha256"])
            plan=root/"openvla_oft"/"tail_b"/"plan.json"
            original=plan.read_bytes()
            changed=json.loads(original)
            changed["condition"]["physics_period_ns"] += 2_000_000
            plan.write_text(json.dumps(changed))
            rc,invalid=audit()
            self.assertEqual((rc,invalid["audit_status"]),(3,"error"))
            self.assertIn("manifest condition mismatch: physics_period_ns",invalid["reason"])
            plan.write_bytes(original)
            self.assertEqual(audit()[0],0)
            wire=next((root/"pi05"/"tail_b").glob("attempts/*/wire-1.npz"))
            original=wire.read_bytes()
            wire.write_bytes(b"tampered response")
            rc,report=audit()
            self.assertEqual((rc,report["audit_status"],report["can_claim_paper_reproduced"]),(3,"error",False))
            wire.write_bytes(original)
            self.assertEqual(audit()[0],0)
