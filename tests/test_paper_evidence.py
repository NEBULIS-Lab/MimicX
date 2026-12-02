import runpy
import unittest
from pathlib import Path


mod = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/paper_evidence.py"))


class PaperEvidenceTests(unittest.TestCase):
    def test_frozen_studies(self):
        lines = list(mod["report"](mod["ROOT"]))
        self.assertEqual([s.split(": ")[1].split()[0] for s in lines[:4]],
                         ["120/144", "132/144", "132/144", "60/72"])
        for value in ("30.83%", "18.44%", "9/15", "12/15", "879 to 677", "879 to 689"):
            self.assertIn(value, "\n".join(lines))
        self.assertIn("Broad Jump slot 4 at 2000 updates: Joint local/global guard; training parent 500, retained 500", lines)
        self.assertIn("Broad Jump slot 5 at 2500 updates: Accepted; training parent 500, retained 2500", lines)

    def test_duplicate_cannot_cover_missing_cell(self):
        rows = mod["read"](mod["ROOT"] / "motion-study/all_tasks.csv")
        rows[-1] = rows[3]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            mod["motion_table"](rows)

    def test_released_policy_denominator(self):
        rows = mod["read"](mod["ROOT"] / "motion-study/all_tasks.csv")
        next(r for r in rows if r["method"] == "sonic")["count"] = "6"
        with self.assertRaisesRegex(ValueError, "denominator"):
            mod["motion_table"](rows)
