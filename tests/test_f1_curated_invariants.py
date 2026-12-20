import json
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foodenzy_bench.project_config import resolve_paths


class TestPhase1FrozenInvariants(unittest.TestCase):
    def test_gate1_passed_zero_leaks(self):
        p = resolve_paths()
        val = json.loads((p.results_dir / "f1_curation" / "gate1_validation.json").read_text())
        self.assertEqual(val["gate1_status"], "PASS")
        self.assertEqual(val["failure_count"], 0)
        self.assertEqual(val["checks"]["s30_cv_vs_holdout_leaks"], {"fwd": 0, "rev": 0})
        self.assertEqual(val["checks"]["lopo_source_vs_target_leaks_id40"]["fwd"], 0)
        self.assertEqual(val["checks"]["lopo_source_vs_target_leaks_id40"]["rev"], 0)
        self.assertEqual(val["checks"]["wt_residue_alignment_mismatches"], 0)

    def test_curated_tables_readable_and_nonempty(self):
        p = resolve_paths()
        la = pd.read_parquet(p.curated_dir / "layer_a_proteingym_dms.parquet")
        lb = pd.read_parquet(p.curated_dir / "foodenzy_db_v1.parquet")
        scaf = pd.read_parquet(p.curated_dir / "foodenzy_scaffolds_v1.parquet")
        lc = pd.read_parquet(p.curated_dir / "layer_c_imbalanced_mic.parquet")
        self.assertGreater(len(la), 25000)
        self.assertGreater(len(lb), 2000)
        self.assertGreater(len(scaf), 400)
        self.assertGreater(len(lc), 10000)


if __name__ == "__main__":
    unittest.main()
