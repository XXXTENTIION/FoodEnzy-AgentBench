#!/usr/bin/env python3
"""Phase 5 (Stage 5.0): Deterministically select F4-F6 Full panels across 3 antimicrobial muramidases (P00720, P00698, P61626)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths

SIGNAL_LEN = {"P00720": 0, "P00698": 18, "P61626": 18}


def to_mature_mut(mut_str: str, sig_len: int) -> str:
    if sig_len == 0:
        return mut_str
    parts = []
    for tok in str(mut_str).split(":"):
        tok = tok.strip()
        wt, pos, mt = tok[0], int(tok[1:-1]), tok[-1]
        parts.append(f"{wt}{pos - sig_len}{mt}")
    return ":".join(parts)


def main() -> None:
    paths = resolve_paths()
    out_dir = paths.results_dir / "f4_f6_full"
    out_dir.mkdir(parents=True, exist_ok=True)

    db = pd.read_parquet(paths.curated_dir / "foodenzy_db_v1.parquet")
    f2 = pd.read_parquet(paths.results_dir / "f2_tier1/predictions_layer_b_f2.parquet")
    pilot30 = pd.read_parquet(paths.results_dir / "pilot_gate3/pilot30_panel.parquet")
    pilot_ids = set(pilot30["record_id"].astype(str).tolist())

    df = db.merge(
        f2[["record_id", "esm2_t33_llr", "esmc_600m_llr", "stabilityarc_score", "tier1_consensus_all", "evidgnn_pred_ddg", "evidgnn_epistemic_std"]],
        on="record_id",
        how="left",
    )
    # Keep 3 antimicrobial muramidases & exclude upstream FireProtDB anomalous pH rows (pH < 1 or pH > 13)
    df = df[df["uniprot_id"].isin(["P00720", "P00698", "P61626"])].copy()
    bad_ph = df["pH"].notna() & ((df["pH"] < 1.0) | (df["pH"] > 13.0))
    n_bad_ph = int(bad_ph.sum())
    df = df[~bad_ph].copy()

    # Add mature sequence & mature mutation string
    df["mature_sequence"] = [str(r["mutated_sequence"])[SIGNAL_LEN[r["uniprot_id"]]:] for _, r in df.iterrows()]
    df["mature_wt_sequence"] = [str(r["wt_sequence"])[SIGNAL_LEN[r["uniprot_id"]]:] for _, r in df.iterrows()]
    df["mature_mutation_str"] = [to_mature_mut(r["mutation_str"], SIGNAL_LEN[r["uniprot_id"]]) for _, r in df.iterrows()]
    df["in_pilot30"] = df["record_id"].isin(pilot_ids)

    # --- 1. Select F4 Unique Mutants per Enzyme ---
    # 1a. P00698 (HEWL): ALL 62/62 unique mutants (100% coverage of all 118 HEWL records!)
    hewl_sub = df[df["uniprot_id"] == "P00698"]
    hewl_muts = sorted(hewl_sub["mature_mutation_str"].unique().tolist())

    # 1b. P00720 (T4L): 60 unique mutants = 12 Pilot + top paired acid/neutral (all sign-flips first!) + top epistemic uncertainty
    t4_sub = df[df["uniprot_id"] == "P00720"]
    pilot_t4_muts = sorted(t4_sub[t4_sub["in_pilot30"]]["mature_mutation_str"].unique().tolist())
    # Compute paired M1_AcidJuice vs M0_Buffer shifts for T4L
    t4_m1 = t4_sub[t4_sub["matrix_id"] == "M1_AcidJuice"].set_index("mature_mutation_str")["primary_target"]
    t4_m0 = t4_sub[t4_sub["matrix_id"] == "M0_Buffer"].set_index("mature_mutation_str")["primary_target"]
    t4_paired_muts = sorted(set(t4_m1.index) & set(t4_m0.index))
    t4_pair_info = []
    for m in t4_paired_muts:
        y1, y0 = float(t4_m1.loc[m]), float(t4_m0.loc[m])
        is_flip = bool((y1 * y0) < 0)
        unc = float(t4_sub[t4_sub["mature_mutation_str"] == m]["evidgnn_epistemic_std"].mean())
        t4_pair_info.append((m, is_flip, abs(y1 - y0), unc))
    t4_pair_info.sort(key=lambda x: (x[1], x[2], x[3]), reverse=True)

    sel_t4 = list(pilot_t4_muts)
    for m, is_flip, dshift, unc in t4_pair_info:
        if len(sel_t4) >= 42:
            break
        if m not in sel_t4:
            sel_t4.append(m)
    # Fill remaining up to 60 from highest epistemic uncertainty in M1_AcidJuice & M4_ColdPasteur
    t4_rem = (
        t4_sub[(~t4_sub["mature_mutation_str"].isin(sel_t4)) & (t4_sub["matrix_id"].isin(["M1_AcidJuice", "M4_ColdPasteur"]))]
        .groupby("mature_mutation_str")["evidgnn_epistemic_std"]
        .max()
        .sort_values(ascending=False)
    )
    for m in t4_rem.index.tolist():
        if len(sel_t4) >= 60:
            break
        sel_t4.append(m)

    # 1c. P61626 (Human Lysozyme): 30 unique paired M1_AcidJuice + M0_Buffer mutants (all sign-flips first + highest shift/unc!)
    hly_sub = df[df["uniprot_id"] == "P61626"]
    hly_m1 = hly_sub[hly_sub["matrix_id"] == "M1_AcidJuice"].set_index("mature_mutation_str")["primary_target"]
    hly_m0 = hly_sub[hly_sub["matrix_id"] == "M0_Buffer"].set_index("mature_mutation_str")["primary_target"]
    hly_paired_muts = sorted(set(hly_m1.index) & set(hly_m0.index))
    hly_pair_info = []
    for m in hly_paired_muts:
        y1, y0 = float(hly_m1.loc[m]), float(hly_m0.loc[m])
        is_flip = bool((y1 * y0) < 0)
        unc = float(hly_sub[hly_sub["mature_mutation_str"] == m]["evidgnn_epistemic_std"].mean())
        hly_pair_info.append((m, is_flip, abs(y1 - y0), unc))
    hly_pair_info.sort(key=lambda x: (x[1], x[2], x[3]), reverse=True)
    sel_hly = [m for m, _, _, _ in hly_pair_info[:30]]

    # Build F4 Full Record Panel (all records of selected unique mutants!)
    sel_pairs = (
        {("P00698", m) for m in hewl_muts}
        | {("P00720", m) for m in sel_t4}
        | {("P61626", m) for m in sel_hly}
    )
    f4_records = df[df.apply(lambda r: (r["uniprot_id"], r["mature_mutation_str"]) in sel_pairs, axis=1)].copy()
    f4_records = f4_records.sort_values(["uniprot_id", "matrix_id", "record_id"]).reset_index(drop=True)

    # --- 2. Select F5 Targeted Explicit-Matrix MD Panel (30 Pilot + 55 New = 85 variant-matrix pairs + 7 WT = 92 MD runs!) ---
    md_ids = set(pilot_ids)
    # 2a. ALL 36/36 HEWL M4_ColdPasteur (30 new beyond the 6 in Pilot!)
    hewl_m4_ids = f4_records[(f4_records["uniprot_id"] == "P00698") & (f4_records["matrix_id"] == "M4_ColdPasteur")]["record_id"].tolist()
    md_ids.update(hewl_m4_ids)

    # 2b. +15 NEW T4L records: prioritize unseen sign-flip paired mutants (both M1 & M0!) then highest epistemic uncertainty M1_AcidJuice
    t4_new_md = []
    for m, is_flip, dshift, unc in t4_pair_info:
        if len(t4_new_md) >= 12:
            break
        sub_m = f4_records[(f4_records["uniprot_id"] == "P00720") & (f4_records["mature_mutation_str"] == m) & (f4_records["matrix_id"].isin(["M1_AcidJuice", "M0_Buffer"]))]
        for rid in sub_m["record_id"].tolist():
            if rid not in md_ids and rid not in t4_new_md:
                t4_new_md.append(rid)
    # Top up to 15 new T4L MD pairs with highest epistemic uncertainty in M1_AcidJuice
    t4_unc_cands = f4_records[(f4_records["uniprot_id"] == "P00720") & (f4_records["matrix_id"] == "M1_AcidJuice") & (~f4_records["record_id"].isin(md_ids | set(t4_new_md)))].sort_values("evidgnn_epistemic_std", ascending=False)
    for rid in t4_unc_cands["record_id"].tolist():
        if len(t4_new_md) >= 15:
            break
        t4_new_md.append(rid)
    md_ids.update(t4_new_md[:15])

    # 2c. +10 NEW P61626 records: top 5 paired mutants x 2 matrices (M1_AcidJuice + M0_Buffer)
    hly_new_md = []
    for m, is_flip, dshift, unc in hly_pair_info[:5]:
        sub_m = f4_records[(f4_records["uniprot_id"] == "P61626") & (f4_records["mature_mutation_str"] == m) & (f4_records["matrix_id"].isin(["M1_AcidJuice", "M0_Buffer"]))]
        hly_new_md.extend(sub_m["record_id"].tolist())
    md_ids.update(hly_new_md)

    f4_records["selected_for_md"] = f4_records["record_id"].isin(md_ids)
    f4_records["md_source"] = np.where(f4_records["in_pilot30"], "pilot_5ns", np.where(f4_records["selected_for_md"], "phase5_3ns", "f4_propka_only"))

    # Unique sequences table for Boltz-2 (152 mutants + 3 WTs = 155)
    wt_rows = []
    for uid in ["P00720", "P00698", "P61626"]:
        wseq = f4_records[f4_records["uniprot_id"] == uid]["mature_wt_sequence"].iloc[0]
        wt_rows.append({"uniprot_id": uid, "mature_mutation_str": "WT", "mature_sequence": wseq, "is_wt": True})
    mut_rows = f4_records[["uniprot_id", "mature_mutation_str", "mature_sequence"]].drop_duplicates().copy()
    mut_rows["is_wt"] = False
    uniq_seqs = pd.concat([pd.DataFrame(wt_rows), mut_rows], ignore_index=True)

    # Mark which unique sequences are already in Pilot Boltz-2
    pilot_b2 = pd.read_parquet(paths.results_dir / "pilot_gate3/pilot_f4_boltz2_metrics.parquet")
    done_b2 = set(zip(pilot_b2["uniprot_id"], pilot_b2["mature_mutation_str"]))
    uniq_seqs["in_pilot_boltz2"] = [((r["uniprot_id"], r["mature_mutation_str"]) in done_b2) for _, r in uniq_seqs.iterrows()]

    f4_records.to_parquet(out_dir / "f4_full_records_panel.parquet", index=False)
    f4_records.to_csv(out_dir / "f4_full_records_panel.tsv", sep="\t", index=False)
    uniq_seqs.to_parquet(out_dir / "f4_full_unique_sequences.parquet", index=False)
    uniq_seqs.to_csv(out_dir / "f4_full_unique_sequences.tsv", sep="\t", index=False)

    summary = {
        "excluded_anomalous_ph_rows": n_bad_ph,
        "f4_total_records": len(f4_records),
        "f4_records_by_enzyme_matrix": {f"{k[0]}_{k[1]}": int(v) for k, v in f4_records.groupby(["uniprot_id", "matrix_id"]).size().items()},
        "f4_unique_sequences_total": len(uniq_seqs),
        "f4_unique_already_in_pilot": int(uniq_seqs["in_pilot_boltz2"].sum()),
        "f4_unique_new_to_fold": int((~uniq_seqs["in_pilot_boltz2"]).sum()),
        "f5_md_variant_records_total": int(f4_records["selected_for_md"].sum()),
        "f5_md_pilot_5ns": int((f4_records["md_source"] == "pilot_5ns").sum()),
        "f5_md_new_3ns_variants": int((f4_records["md_source"] == "phase5_3ns").sum()),
        "f5_md_new_3ns_wt_baselines": 2,
        "f5_md_by_enzyme_matrix": {f"{k[0]}_{k[1]}": int(v) for k, v in f4_records[f4_records["selected_for_md"]].groupby(["uniprot_id", "matrix_id"]).size().items()},
        "t4_paired_sign_flips_selected": int(sum(1 for m, fl, _, _ in t4_pair_info if fl and m in sel_t4)),
        "hly_paired_sign_flips_selected": int(sum(1 for m, fl, _, _ in hly_pair_info if fl and m in sel_hly)),
    }
    (out_dir / "phase5_panel_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
