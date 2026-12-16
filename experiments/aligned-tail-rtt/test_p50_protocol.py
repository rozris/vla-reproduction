from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile
import unittest

from p50_protocol import SPEC,uids
from p50_report import tables,export,METRICS
from test_p50 import fixture
from tail_spec import validate_profile


class Protocol(unittest.TestCase):
    def test_balance(self):
        suites=SPEC["order"]+["libero_object"]
        rows=[dict(suite=s,model=m,condition_id=c,uid=u,seed=7,initial=u,
                   success=(u[0]!="0" and (c!="fifo_k" or u[-1]!="1")),
                   **{key:int(u[0]) for key in METRICS})
              for s in suites for m in SPEC["horizons"] for c in SPEC["modes"] for u in uids("pilot")]
        def table():
            return tables(rows,suites,"pilot")
        self.assertEqual(len(rows),1200)
        data=table()
        self.assertEqual(len(data["tasks"]),240)
        short=next(r for r in data["summary"] if r["suite"]=="Short" and r["condition_id"]=="tail_b")
        self.assertEqual((short["sr"],short["excluded_tasks"],short["successful_task_mean_P_ns"]),(.9,3,5))
        pair=next(r for r in data["comparisons"] if r["left"]=="tail_b" and r["task"]=="all")
        self.assertEqual((pair["only_left"],pair["both"],pair["neither"],pair["left_minus_right_pp"]),(9,36,5,18))
        rows.pop()
        self.assertEqual(len(table()["missing"]),1)
        self.assertTrue(any(r["sr"] is None for r in table()["summary"] if r["suite"]=="Short"))
        rows[0]["seed"]=9
        with self.assertRaises(ValueError):table()
        rows[0]["seed"]=7
        data=tables(rows[:900],suites[:3],"pilot")
        self.assertFalse(any(r["suite"]=="Short" for r in data["summary"]))

    def test_pin_rejection(self):
        pr=fixture("libero_goal",SPEC["schemas"][1])["profiles"]["openvla_oft"]
        for key in ("statistics_sha","revision","inventory_sha","unnorm_key"):
            bad=deepcopy(pr)
            bad["asset"][key]="changed"
            with self.assertRaises(ValueError):validate_profile(bad,"smoke")
        pr["initial"]["0/0"]="broken"
        with self.assertRaises(ValueError):validate_profile(pr,"smoke")

    def test_export_scope(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            d=path/"run"/"aggregate"
            d.mkdir(parents=True)
            (d/"audit.json").write_text("{}")
            (d/"raw.npz").write_text("x")
            (d/"code.sha").symlink_to(d/"raw.npz")
            out=path/"out.tar.gz"
            export(d.parent,out)
            with tarfile.open(out) as f:
                self.assertEqual(f.getnames(),["aggregate/audit.json"])
