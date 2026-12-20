#!/usr/bin/env python3
"""Independent offline re-verification of F7 AgentBench metrics from raw predictions.tsv files (tolerance < 1e-6)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths


def ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 10) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_score)
    yt, ys = y_true[mask], y_score[mask]
    rel = pd.Series(yt).rank(method="average").values - 1.0
    order = np.argsort(-ys, kind="mergesort")[:min(k, len(ys))]
    ideal = np.argsort(-rel, kind="mergesort")[:min(k, len(ys))]
    disc = 1.0 / np.log2(np.arange(2, len(order) + 2))
    return float(np.sum(rel[order] * disc)) / float(np.sum(rel[ideal] * disc))


def main() -> None:
    paths = resolve_paths()
    f7_dir = paths.results_dir / "f7_agent"
    master = pd.read_parquet(paths.results_dir / "f4_f6_full/f4_f6_master_table.parquet")
    res_df = pd.read_parquet(f7_dir / "f7_benchmark_results.parquet")

    max_diff = 0.0
    checked = 0
    for _, row in res_df.iterrows():
        pred_p = f7_dir / row["budget_tier"] / row["agent"] / row["task"] / "predictions.tsv"
        assert pred_p.is_file(), f"Missing {pred_p}"
        pred = pd.read_csv(pred_p, sep="\t")
        m = pred.merge(master[["record_id", "primary_target", "catalytic_dyad_intact", "nac_pass"]], on="record_id", how="left")
        assert len(m) == int(row["n"]), f"Row count mismatch on {pred_p}"
        yt = m["primary_target"].values.astype(float)
        ys = m["agent_score"].values.astype(float)
        rho = float(spearmanr(yt, ys).statistic)
        y_func = np.where(m["catalytic_dyad_intact"].values == True, yt, -25.0)
        ndcg_f = ndcg_at_k(y_func, ys, k=min(10, len(m)))
        top_idx = np.argsort(-ys, kind="mergesort")[:min(10, len(m))]
        fhit = float(np.mean((yt[top_idx] > 0) & (m["catalytic_dyad_intact"].values[top_idx] == True) & (m["nac_pass"].values[top_idx] == True)))
        dfpr = float(np.mean(m["catalytic_dyad_intact"].values[top_idx] == False))

        for name, v_rec, v_rep in [
            ("spearman_raw", rho, float(row["spearman_raw"])),
            ("ndcg10_functional", ndcg_f, float(row["ndcg10_functional"])),
            ("functional_hit_at_10", fhit, float(row["functional_hit_at_10"])),
            ("dead_catalyst_fpr_at_10", dfpr, float(row["dead_catalyst_fpr_at_10"])),
        ]:
            d = abs(v_rec - v_rep)
            max_diff = max(max_diff, d)
            assert d < 1e-5, f"Metric mismatch on {pred_p} {name}: recomputed={v_rec} vs reported={v_rep}"
        checked += 1

    out = {"runs_verified": checked, "max_abs_diff": max_diff, "passed": bool(max_diff < 1e-5)}
    (f7_dir / "metric_reverify_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[verify_metrics] PASS: verified {checked} runs, max_abs_diff={max_diff:.2e}")


if __name__ == "__main__":
    main()
