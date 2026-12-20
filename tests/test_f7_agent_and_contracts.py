"""Verification tests for Phase 5 Replay Cache and Phase 6 F7 AgentBench / Gate 4 contracts."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPLAY_CACHE_EXPECTED_SHA256 = "3c8fd929023f66bf1333e275643f45c9dc4e2304084892c9a248c617f96694a7"


def test_replay_cache_frozen_and_schema():
    rc_p = ROOT / "results/replay_cache/index.parquet"
    assert rc_p.is_file()
    assert os.access(rc_p, os.R_OK)
    actual_sha = hashlib.sha256(rc_p.read_bytes()).hexdigest()
    assert actual_sha == REPLAY_CACHE_EXPECTED_SHA256, (
        f"Replay cache SHA-256 mismatch: expected {REPLAY_CACHE_EXPECTED_SHA256}, got {actual_sha}"
    )
    df = pd.read_parquet(rc_p)
    assert len(df) == 1190
    req = {
        "cache_key", "tool_name", "record_id", "status",
        "gpu_hours_charged", "cpu_hours_charged", "slurm_job_id", "payload_json",
    }
    assert req.issubset(set(df.columns))
    assert (df["gpu_hours_charged"] >= 0).all()
    assert (df["cpu_hours_charged"] >= 0).all()
    assert df["cache_key"].str.startswith("sha256:").all()


def test_gate4_pass_zero_hallucination_and_budget_compliance():
    g4 = json.loads((ROOT / "results/f7_agent/gate4_summary.json").read_text(encoding="utf-8"))
    assert g4["verdict"] == "PASS"
    am = g4["audit_metrics"]
    assert am["schema_valid_rate"] >= 0.98
    assert am["hallucinations"] == 0
    assert am["hallucination_rate"] == 0.0
    assert am["budget_violations"] == 0
    assert am["metric_reverify_max_diff"] < 1e-5
    for tier in ("B1_Low_1x", "B2_Med_2x", "B3_High_4x"):
        b = g4["summary_by_budget"][tier]
        assert b["A3_FoodEnzyAgent"]["mean_dead_catalyst_fpr_at_10"] == 0.0
        assert b["A3_FoodEnzyAgent"]["mean_ndcg10_functional"] > b["A0_SeqPLM"]["mean_ndcg10_functional"]
        assert b["A3_FoodEnzyAgent"]["mean_ndcg10_functional"] > b["A2_StaticPipe"]["mean_ndcg10_functional"]
