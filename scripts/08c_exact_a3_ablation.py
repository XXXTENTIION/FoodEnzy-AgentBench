#!/usr/bin/env python3
"""Zero-discrepancy F7 A3 causal ablation importing 06a_run_agentbench_f7 evaluators verbatim."""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths

_s6 = importlib.util.spec_from_file_location("m06a", ROOT / "scripts/06a_run_agentbench_f7.py")
m06a = importlib.util.module_from_spec(_s6)
sys.modules["m06a"] = m06a
_s6.loader.exec_module(m06a)

_s8 = importlib.util.spec_from_file_location("m08b", ROOT / "scripts/08b_jcim_reinforcement.py")
m08b = importlib.util.module_from_spec(_s8)
sys.modules["m08b"] = m08b
_s8.loader.exec_module(m08b)


def main() -> None:
    paths = resolve_paths()
    master = pd.read_parquet(paths.results_dir / "f4_f6_full/f4_f6_master_table.parquet")
    cache_df = pd.read_parquet(paths.results_dir / "replay_cache/index.parquet")

    paired_keys = set()
    for (uid, mut), g in master[master["matrix_id"].isin(["M1_AcidJuice", "M0_Buffer"])].groupby(["uniprot_id", "mature_mutation_str"]):
        if set(g["matrix_id"]) >= {"M1_AcidJuice", "M0_Buffer"}:
            paired_keys.add((uid, mut))
    t5_df = master[master["matrix_id"].isin(["M1_AcidJuice", "M0_Buffer"]) & master.apply(lambda r: (r["uniprot_id"], r["mature_mutation_str"]) in paired_keys, axis=1)].copy()
    tasks = {
        "T1_T4L_AcidJuice": master[(master["uniprot_id"] == "P00720") & (master["matrix_id"] == "M1_AcidJuice")].copy(),
        "T2_HEWL_AcidBeverage": master[(master["uniprot_id"] == "P00698") & (master["matrix_id"].isin(["M1_AcidJuice", "M1b_MildAcid"]))].copy(),
        "T3_HEWL_ColdPasteur65C": master[(master["uniprot_id"] == "P00698") & (master["matrix_id"] == "M4_ColdPasteur")].copy(),
        "T4_HumanLyso_AcidJuice": master[(master["uniprot_id"] == "P61626") & (master["matrix_id"] == "M1_AcidJuice")].copy(),
        "T5_CrossEnzyme_AcidShift79": t5_df.copy(),
        "T6_Global340_FunctionalTop10": master.copy(),
    }

    variants = ["A3_Full", "A3_NoHardVeto", "A3_NoUncTriage", "A3_HeavyMDRMSD"]
    ab_rows = []
    for bt_name in ["B1_Low_1x", "B2_Med_2x", "B3_High_4x"]:
        bt = m06a.BUDGET_TIERS[bt_name]
        for vname in variants:
            task_ms = {}
            tot_gpu = 0.0
            for tname, tdf_raw in tasks.items():
                tdf = tdf_raw.sort_values("record_id").reset_index(drop=True)
                ledger = m06a.BudgetLedger(**bt)
                if tname == "T5_CrossEnzyme_AcidShift79" and bt_name == "B3_High_4x":
                    ledger.max_boltz2 = 160
                ex = m06a.ReplaySandboxExecutor(cache_df, ledger, f"{bt_name[:2]}_{vname}_{tname[:2]}")
                pred = m08b.run_a3_variant(vname, tdf, ex)
                pred["uniprot_id"] = tdf["uniprot_id"].astype(str).values
                pred["mature_mutation_str"] = tdf["mature_mutation_str"].astype(str).values
                pred["matrix_id"] = tdf["matrix_id"].astype(str).values
                ev = m06a.eval_task_predictions(pred, tdf, k=10)
                if tname == "T5_CrossEnzyme_AcidShift79":
                    ev.update(m06a.eval_paired_shift(pred, tdf))
                task_ms[tname] = ev
                tot_gpu += ledger.gpu_hours_used
            ab_rows.append({
                "budget_tier": bt_name,
                "variant": vname,
                "mean_ndcg10_functional": round(float(np.mean([x["ndcg10_functional"] for x in task_ms.values()])), 4),
                "mean_functional_hit_at_10": round(float(np.mean([x["functional_hit_at_10"] for x in task_ms.values()])), 4),
                "t2_hewl_acid_ndcg10": round(float(task_ms["T2_HEWL_AcidBeverage"]["ndcg10_functional"]), 4),
                "t2_hewl_acid_dead_fpr10": round(float(task_ms["T2_HEWL_AcidBeverage"]["dead_catalyst_fpr_at_10"]), 4),
                "t3_hewl_65c_ndcg10": round(float(task_ms["T3_HEWL_ColdPasteur65C"]["ndcg10_functional"]), 4),
                "mean_nac_fail_fpr_at_10": round(float(np.mean([x["nac_fail_fpr_at_10"] for x in task_ms.values()])), 4),
                "t5_acid_shift_spearman": round(float(task_ms["T5_CrossEnzyme_AcidShift79"]["pair_shift_spearman"]), 4),
                "t5_sign_flips_resolved": f"{task_ms['T5_CrossEnzyme_AcidShift79']['sign_flips_resolved']}/{task_ms['T5_CrossEnzyme_AcidShift79']['n_sign_flips']}",
                "total_gpu_hours_6tasks": round(tot_gpu, 4),
            })

    # Assert exact parity with Gate 4 published numbers!
    b2_full = [r for r in ab_rows if r["budget_tier"] == "B2_Med_2x" and r["variant"] == "A3_Full"][0]
    b3_full = [r for r in ab_rows if r["budget_tier"] == "B3_High_4x" and r["variant"] == "A3_Full"][0]
    assert abs(b2_full["mean_ndcg10_functional"] - 0.8629) < 1e-4, f"B2 mismatch: {b2_full}"
    assert abs(b3_full["t5_acid_shift_spearman"] - 0.3462) < 1e-4, f"B3 T5 mismatch: {b3_full}"

    # Merge into existing a3_ablation_and_stats.json preserving bootstrap & pure-ddG audit
    out_p = paths.results_dir / "f7_agent/ablation_jcim/a3_ablation_and_stats.json"
    prev = json.loads(out_p.read_text())
    prev["a3_ablation"] = ab_rows
    out_p.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    pd.DataFrame(ab_rows).to_csv(out_p.parent / "a3_ablation.tsv", sep="\t", index=False)
    print("[08c] EXACT ZERO-DISCREPANCY ABLATION VERIFIED (B2=0.8629, B3 T5=0.3462):")
    print(pd.DataFrame(ab_rows).to_string(index=False))


if __name__ == "__main__":
    main()
