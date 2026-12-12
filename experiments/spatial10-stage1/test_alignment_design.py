import unittest
from collections import Counter
from alignment_design import design_rows,stage_rows,PI,OFT
from priority_plan import conditions
from design import digest

class Alignment(unittest.TestCase):
    def test_stages(self):
        states={f"{t}/{i}":digest([t,i]) for t in range(10) for i in range(10)}
        contracts={m:{k:digest([m,k]) for k in ("normalization","sampling","checkpoint")} for m in (OFT,PI)}
        rows=[stage_rows(stage,states,contracts) for stage in range(1,5)]
        self.assertEqual([len(group) for group in rows],[700,700,1500,1500])
        seen=set()
        for group in rows:
            for row in group:
                self.assertTrue(set(row["requires"])<=seen)
                seen.add(row["cell_id"])
                c=row["conditions"]
                self.assertEqual(c["K"],8)
                self.assertEqual(c["L"],(8*c["p"]+99)//100)
        self.assertEqual(len(seen),4400)
        prior=conditions(states,contracts)
        self.assertEqual({r["cell_id"] for r in rows[0]+rows[2]}, {r["cell_id"] for r in prior if r["conditions"]["model"]==OFT})
        self.assertEqual(sum(bool(r["source"]) for group in rows for r in group),520)
        self.assertFalse(seen & {r["cell_id"] for r in prior if r["conditions"]["model"]==PI})
