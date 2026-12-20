import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foodenzy_bench.project_config import resolve_paths
from foodenzy_bench.tool_envelope import BudgetLedger, compute_cache_key, make_envelope


class TestConfigAndContracts(unittest.TestCase):
    def test_paths_resolve(self):
        p = resolve_paths()
        self.assertTrue((p.spec_dir / "SPEC.md").exists())
        self.assertTrue((p.configs_dir / "workstation_codex_linux.yaml").exists())

    def test_cache_key_deterministic(self):
        k1 = compute_cache_key("tool_xtb_barrier_scan", "1.0.0", {"b": 2, "a": 1})
        k2 = compute_cache_key("tool_xtb_barrier_scan", "1.0.0", {"a": 1, "b": 2})
        self.assertEqual(k1, k2)

    def test_not_run_forbids_payload(self):
        with self.assertRaises(ValueError):
            make_envelope(
                tool_name="tool_xtb_barrier_scan",
                tool_version="1.0.0",
                call_id="c1",
                inputs={},
                status="NOT_RUN",
                payload={"barrier": 15.0},
                not_run_reason="missing xtb",
            )
        env = make_envelope(
            tool_name="tool_xtb_barrier_scan",
            tool_version="1.0.0",
            call_id="c2",
            inputs={},
            status="NOT_RUN",
            payload=None,
            not_run_reason="foodenzy_phys not installed",
        )
        self.assertEqual(env["status"], "NOT_RUN")
        self.assertIsNone(env["payload"])

    def test_budget_ledger_enforcement(self):
        ledger = BudgetLedger(max_boltz2_calls=1, max_gpu_hours=2.0)
        ok, _ = ledger.can_afford("tool_boltz2_cofold", est_gpu_hours=0.5)
        self.assertTrue(ok)
        ledger.charge("c1", "tool_boltz2_cofold", gpu_hours=0.5, status="OK")
        ok2, reason = ledger.can_afford("tool_boltz2_cofold", est_gpu_hours=0.5)
        self.assertFalse(ok2)
        self.assertIn("max_boltz2_calls", reason)


if __name__ == "__main__":
    unittest.main()
