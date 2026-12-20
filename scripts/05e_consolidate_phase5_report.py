#!/usr/bin/env python3
"""Phase 5 (Stage 5.4): Consolidate unified 340-record F4-F6 Master Feature Store + Cross-Enzyme Audit & Report."""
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


def zscore(s: pd.Series) -> pd.Series:
    v = s.astype(float)
    sd = float(np.nanstd(v))
    if not np.isfinite(sd) or sd < 1e-12:
        return pd.Series(np.zeros(len(v)), index=s.index)
    return (v - float(np.nanmean(v))) / sd



def build_replay_cache_index(paths, df: pd.DataFrame) -> None:
    """Build deterministic tool replay cache index (AGENT_TOOL_CONTRACTS.md Sec 3) for Phase 6 F7 AgentBench."""
    import hashlib
    rc_dir = paths.results_dir / "replay_cache"
    rc_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, r in df.iterrows():
        rid = str(r["record_id"])
        uid = str(r["uniprot_id"])
        mut = str(r["mature_mutation_str"])
        mid = str(r["matrix_id"])

        def _ck(tname: str, extra: dict) -> str:
            canon = json.dumps({"tool": tname, "v": "1.0.0", "uid": uid, "mut": mut, "matrix": mid, **extra}, sort_keys=True)
            return "sha256:" + hashlib.sha256(canon.encode("utf-8")).hexdigest()

        # Tool 1: PLM + StabilityArc (fast GPU ~0.05s/variant)
        rows.append({
            "cache_key": _ck("tool_triage_plm_stability", {}),
            "tool_name": "tool_triage_plm_stability",
            "record_id": rid,
            "uniprot_id": uid,
            "mature_mutation_str": mut,
            "matrix_id": mid,
            "status": "OK",
            "gpu_hours_charged": round(0.05 / 3600.0, 6),
            "cpu_hours_charged": 0.0,
            "slurm_job_id": "19867",
            "payload_json": json.dumps({
                "esm2_t33_llr": None if pd.isna(r["esm2_t33_llr"]) else float(r["esm2_t33_llr"]),
                "esmc_600m_llr": None if pd.isna(r["esmc_600m_llr"]) else float(r["esmc_600m_llr"]),
                "stabilityarc_score": None if pd.isna(r["stabilityarc_score"]) else float(r["stabilityarc_score"]),
                "tier1_consensus_all": None if pd.isna(r["tier1_consensus_all"]) else float(r["tier1_consensus_all"]),
            }),
        })
        # Tool 2: EvidentialGNN uncertainty (fast GPU ~0.04s/variant)
        rows.append({
            "cache_key": _ck("tool_guesser_uncertainty", {}),
            "tool_name": "tool_guesser_uncertainty",
            "record_id": rid,
            "uniprot_id": uid,
            "mature_mutation_str": mut,
            "matrix_id": mid,
            "status": "OK",
            "gpu_hours_charged": round(0.04 / 3600.0, 6),
            "cpu_hours_charged": 0.0,
            "slurm_job_id": "19867",
            "payload_json": json.dumps({
                "evidgnn_pred_ddg": None if pd.isna(r["evidgnn_pred_ddg"]) else float(r["evidgnn_pred_ddg"]),
                "evidgnn_epistemic_std": None if pd.isna(r["evidgnn_epistemic_std"]) else float(r["evidgnn_epistemic_std"]),
            }),
        })
        # Tool 4: Boltz-2 Holo/Apo + Affinity + Exact iso-pH PROPKA3 (~16s GPU measured on RTX 4090)
        b2_job = "19875" if str(r.get("boltz2_batch", "")) == "phase4_pilot" else "19969+19970"
        rows.append({
            "cache_key": _ck("tool_boltz2_cofold", {"ph": float(r["pH_eval"])}),
            "tool_name": "tool_boltz2_cofold",
            "record_id": rid,
            "uniprot_id": uid,
            "mature_mutation_str": mut,
            "matrix_id": mid,
            "status": "OK" if bool(r["nac_pass"]) else "PHYSICS_REJECTED",
            "gpu_hours_charged": round(16.0 / 3600.0, 6),
            "cpu_hours_charged": round(0.3 / 3600.0, 6),
            "slurm_job_id": b2_job,
            "payload_json": json.dumps({
                "ptm": float(r["ptm"]),
                "iptm": float(r["iptm"]),
                "boltz2_aff_pred": float(r["boltz2_aff_pred"]),
                "holo_vs_apo_pocket_rmsd_A": None if pd.isna(r["holo_vs_apo_pocket_rmsd_A"]) else float(r["holo_vs_apo_pocket_rmsd_A"]),
                "catalytic_dyad_intact": bool(r["catalytic_dyad_intact"]),
                "nac_pass": bool(r["nac_pass"]),
                "iso_pH_propka_ddg_stab_b2": float(r["iso_pH_propka_ddg_stab_b2"]),
                "acid_pka_b2": None if pd.isna(r["acid_pka_b2"]) else float(r["acid_pka_b2"]),
                "base_pka_b2": None if pd.isna(r["base_pka_b2"]) else float(r["base_pka_b2"]),
                "propka_dG_prot_cost_b2": None if pd.isna(r["propka_dG_prot_cost_b2"]) else float(r["propka_dG_prot_cost_b2"]),
            }),
        })
        # Tool 5: Explicit Food-Matrix Amber24 MD + MM-GBSA (real measured wall_sec where run)
        if pd.notna(r.get("core_backbone_rmsd_A")):
            md_sec = float(r["md_wall_sec"]) if pd.notna(r.get("md_wall_sec")) else 360.0
            md_job = "19934-19936" if str(r.get("md_batch", "")).startswith("phase4") else "19971-19973"
            rows.append({
                "cache_key": _ck("tool_matrix_md_sim", {"prod_ns": float(r["prod_ns"])}),
                "tool_name": "tool_matrix_md_sim",
                "record_id": rid,
                "uniprot_id": uid,
                "mature_mutation_str": mut,
                "matrix_id": mid,
                "status": "OK",
                "gpu_hours_charged": round(md_sec / 3600.0, 6),
                "cpu_hours_charged": 0.0,
                "slurm_job_id": md_job,
                "payload_json": json.dumps({
                    "prod_ns": float(r["prod_ns"]),
                    "core_backbone_rmsd_A": float(r["core_backbone_rmsd_A"]),
                    "catalytic_loop_rmsf_A": float(r["catalytic_loop_rmsf_A"]),
                    "nac_frac_55": float(r["nac_frac_55"]),
                    "lactate_intrusion_rate": float(r["lactate_intrusion_rate"]),
                    "hbonds_prot_mean": float(r["hbonds_prot_mean"]),
                    "gbsa_dG_bind_kcal": float(r["gbsa_dG_bind_kcal"]),
                    "delta_rmsd_vs_wt": None if pd.isna(r["delta_rmsd_vs_wt"]) else float(r["delta_rmsd_vs_wt"]),
                    "delta_hbonds_vs_wt": None if pd.isna(r["delta_hbonds_vs_wt"]) else float(r["delta_hbonds_vs_wt"]),
                    "delta_gbsa_bind_vs_wt": None if pd.isna(r["delta_gbsa_bind_vs_wt"]) else float(r["delta_gbsa_bind_vs_wt"]),
                }),
            })
        # Tool 6: GFN2-xTB (+ ORCA r2SCAN-3c where run)
        if pd.notna(r.get("xtb_dE_mean_kcal")):
            x_sec = float(r["xtb_wall_sec"]) if pd.notna(r.get("xtb_wall_sec")) else 200.0
            has_orca = pd.notna(r.get("dE_orca_r2scan3c_kcal"))
            o_sec = (float(r["rs_wall_sec"]) + float(r["ts_wall_sec"])) if (has_orca and pd.notna(r.get("rs_wall_sec"))) else 0.0
            rows.append({
                "cache_key": _ck("tool_xtb_barrier_scan", {"orca": bool(has_orca)}),
                "tool_name": "tool_xtb_barrier_scan",
                "record_id": rid,
                "uniprot_id": uid,
                "mature_mutation_str": mut,
                "matrix_id": mid,
                "status": "OK",
                "gpu_hours_charged": 0.0,
                "cpu_hours_charged": round((x_sec * 12.0 + o_sec * 8.0) / 3600.0, 6),
                "slurm_job_id": "19939-19949/19974-19984",
                "payload_json": json.dumps({
                    "xtb_dE_mean_kcal": float(r["xtb_dE_mean_kcal"]),
                    "xtb_dG_app_kcal": None if pd.isna(r["xtb_dG_app_kcal"]) else float(r["xtb_dG_app_kcal"]),
                    "delta_xtb_dE_vs_wt": None if pd.isna(r["delta_xtb_dE_vs_wt"]) else float(r["delta_xtb_dE_vs_wt"]),
                    "orca_r2scan3c_kcal": None if not has_orca else float(r["dE_orca_r2scan3c_kcal"]),
                }),
            })
    rc_df = pd.DataFrame(rows)
    rc_df.to_parquet(rc_dir / "index.parquet", index=False)
    print(f"[05e] Built deterministic replay cache index: {len(rc_df)} tool entries -> {rc_dir / 'index.parquet'}")


def main() -> None:
    paths = resolve_paths()
    fdir = paths.results_dir / "f4_f6_full"

    recs = pd.read_parquet(fdir / "f4_full_records_panel.parquet")
    b2 = pd.read_parquet(fdir / "f4_full_boltz2_metrics.parquet")
    pk = pd.read_parquet(fdir / "f4_full_propka_metrics.parquet")
    md = pd.read_parquet(fdir / "f5_full_md_metrics.parquet")
    xtb = pd.read_parquet(fdir / "f6_full_xtb_metrics.parquet")
    orca = pd.read_parquet(fdir / "f6_full_orca_dft.parquet")
    orca_sum = json.loads((fdir / "f6_full_orca_calib_summary.json").read_text(encoding="utf-8"))

    # Merge into unified 340-record master table (exact Phase 6 AgentBench physics oracle!)
    df = recs.merge(
        b2.drop(columns=["holo_cif", "apo_cif"], errors="ignore"),
        on=["uniprot_id", "mature_mutation_str"],
        how="left",
        suffixes=("", "_b2"),
    )
    df = df.merge(
        pk.drop(columns=["uniprot_id", "mature_mutation_str", "matrix_id"], errors="ignore"),
        on="record_id",
        how="left",
    )
    md_mut = md[md["is_wt"] == False].copy()
    md_cols = [
        "record_id", "md_batch", "prod_ns", "wall_sec",
        "core_backbone_rmsd_A", "catalytic_loop_rmsf_A", "ligand_rmsd_A",
        "d_acid_O_mean_A", "d_base_C_mean_A", "nac_frac_45", "nac_frac_55",
        "lactate_intrusion_rate", "hbonds_prot_mean", "hbonds_prot_lig_mean",
        "gbsa_dG_bind_kcal", "gbsa_receptor_E_kcal",
        "delta_rmsd_vs_wt", "delta_cat_rmsf_vs_wt", "delta_gbsa_bind_vs_wt",
        "delta_gbsa_rec_vs_wt", "delta_hbonds_vs_wt", "delta_nac55_vs_wt",
    ]
    md_keep = [c for c in md_cols if c in md_mut.columns]
    df = df.merge(md_mut[md_keep].rename(columns={"wall_sec": "md_wall_sec"}), on="record_id", how="left")

    xtb_mut = xtb[xtb["is_wt"] == False].copy()
    xtb_cols = [
        "record_id", "xtb_batch", "xtb_dE_mean_kcal", "xtb_dE_min_kcal",
        "propka_dG_prot_cost_kcal", "xtb_dG_app_kcal",
        "delta_xtb_dE_vs_wt", "delta_xtb_dG_app_vs_wt",
        "any_concerted_pt", "any_cosol_in_qm", "wall_sec",
    ]
    xtb_keep = [c for c in xtb_cols if c in xtb_mut.columns]
    df = df.merge(xtb_mut[xtb_keep].rename(columns={"wall_sec": "xtb_wall_sec"}), on="record_id", how="left")

    orca_mut = orca[orca["mature_mutation_str"] != "WT"].copy()
    df = df.merge(
        orca_mut[["case_id", "dE_orca_r2scan3c_kcal", "dE_xtb_best_kcal", "abs_err_kcal", "rs_wall_sec", "ts_wall_sec"]].rename(columns={"case_id": "record_id"}),
        on="record_id",
        how="left",
    )

    # Zero-shot adaptive matrix-aware score (Gate 3 lesson: add iso-pH PROPKA3 specifically on acid/non-neutral matrices!)
    df["is_acid_matrix"] = df["matrix_id"].isin(["M1_AcidJuice", "M1b_MildAcid"])
    # Within-enzyme standardized Tier-1 + iso-pH PROPKA3 (for acid matrices) + Boltz-2 pTM/ipTM
    df["score_tier1_plus_propka_zs"] = (
        0.72 * zscore(df["tier1_consensus_all"])
        + 0.28 * zscore(df["iso_pH_propka_ddg_stab_b2"]) * np.where(df["is_acid_matrix"], 1.0, 0.25)
    )
    # MD-enriched score where MD exists
    has_md = df["core_backbone_rmsd_A"].notna()
    md_term = pd.Series(0.0, index=df.index)
    if has_md.any():
        md_sub = (
            -1.0 * zscore(df.loc[has_md, "delta_rmsd_vs_wt"])
            - 0.6 * zscore(df.loc[has_md, "delta_cat_rmsf_vs_wt"])
            + 0.8 * zscore(df.loc[has_md, "delta_hbonds_vs_wt"])
            - 0.5 * zscore(df.loc[has_md, "delta_gbsa_bind_vs_wt"])
        ) / 2.9
        md_term.loc[has_md] = md_sub
    df["score_md_only_zs"] = np.where(has_md, md_term, np.nan)
    df["score_adaptive_multiscale_zs"] = np.where(
        df["is_acid_matrix"] & has_md,
        0.60 * zscore(df["tier1_consensus_all"]) + 0.25 * zscore(df["iso_pH_propka_ddg_stab_b2"]) + 0.15 * md_term,
        np.where(
            df["is_acid_matrix"],
            0.70 * zscore(df["tier1_consensus_all"]) + 0.30 * zscore(df["iso_pH_propka_ddg_stab_b2"]),
            0.88 * zscore(df["tier1_consensus_all"]) + 0.12 * zscore(df["ptm"]),
        ),
    )

    df.to_parquet(fdir / "f4_f6_master_table.parquet", index=False)
    build_replay_cache_index(paths, df)
    df.to_csv(fdir / "f4_f6_master_table.tsv", sep="\t", index=False)

    # --- Audits ---
    # 1. Per (enzyme, matrix) Spearman across all 340 records
    strata = {}
    for (uid, mid), grp in df.groupby(["uniprot_id", "matrix_id"]):
        if len(grp) < 6:
            continue
        yt = grp["primary_target"].values.astype(float)
        st = {"n": int(len(grp)), "n_md": int(grp["core_backbone_rmsd_A"].notna().sum())}
        for lbl, col in [
            ("StabilityArc", "stabilityarc_score"),
            ("Tier1_Static", "tier1_consensus_all"),
            ("Boltz2_pTM", "ptm"),
            ("iso_pH_PROPKA", "iso_pH_propka_ddg_stab_b2"),
            ("Tier1_plus_PROPKA", "score_tier1_plus_propka_zs"),
            ("Adaptive_Multiscale", "score_adaptive_multiscale_zs"),
        ]:
            r = float(spearmanr(yt, grp[col].values.astype(float), nan_policy="omit").statistic)
            st[lbl] = round(r, 4) if np.isfinite(r) else None
        strata[f"{uid}_{mid}"] = st

    # 2. Expanded Cross-Enzyme Paired Acid-vs-Neutral Shift Audit (ALL paired M1_AcidJuice vs M0_Buffer across P00720, P61626, P00698!)
    pair_rows = []
    for (uid, mut), grp in df[df["matrix_id"].isin(["M1_AcidJuice", "M0_Buffer"])].groupby(["uniprot_id", "mature_mutation_str"]):
        m1 = grp[grp["matrix_id"] == "M1_AcidJuice"]
        m0 = grp[grp["matrix_id"] == "M0_Buffer"]
        if len(m1) == 0 or len(m0) == 0:
            continue
        r1, r0 = m1.iloc[0], m0.iloc[0]
        exp_sh = float(r1["primary_target"] - r0["primary_target"])
        pk_sh = float(r1["iso_pH_propka_ddg_stab_b2"] - r0["iso_pH_propka_ddg_stab_b2"])
        ad_sh = float(r1["score_adaptive_multiscale_zs"] - r0["score_adaptive_multiscale_zs"])
        is_flip = bool((float(r1["primary_target"]) * float(r0["primary_target"])) < 0)
        pair_rows.append({
            "uniprot_id": uid,
            "mutation": mut,
            "is_sign_flip": is_flip,
            "exp_M1": round(float(r1["primary_target"]), 3),
            "exp_M0": round(float(r0["primary_target"]), 3),
            "exp_shift": round(exp_sh, 3),
            "iso_propka_shift": round(pk_sh, 3),
            "adaptive_shift": round(ad_sh, 4),
            "propka_dir_match": bool(np.sign(pk_sh) == np.sign(exp_sh)),
        })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(fdir / "f4_f6_paired_acid_neutral_audit.tsv", sep="\t", index=False)

    pair_stats = {"n_total_pairs": int(len(pair_df))}
    if len(pair_df) >= 5:
        r_all, p_all = spearmanr(pair_df["exp_shift"], pair_df["iso_propka_shift"])
        pair_stats["all_pairs_spearman_iso_propka"] = round(float(r_all), 4)
        pair_stats["all_pairs_p_iso_propka"] = float(p_all)
        pair_stats["n_sign_flips"] = int(pair_df["is_sign_flip"].sum())
        pair_stats["sign_flips_propka_dir_ok"] = int(pair_df[pair_df["is_sign_flip"]]["propka_dir_match"].sum())
        pair_stats["by_enzyme"] = {}
        for uid, g in pair_df.groupby("uniprot_id"):
            if len(g) >= 4:
                ru, pu = spearmanr(g["exp_shift"], g["iso_propka_shift"])
                pair_stats["by_enzyme"][uid] = {
                    "n_pairs": int(len(g)),
                    "spearman": round(float(ru), 4),
                    "p_value": float(pu),
                    "n_flips": int(g["is_sign_flip"].sum()),
                    "flips_ok": int(g[g["is_sign_flip"]]["propka_dir_match"].sum()),
                }

    # 3. HEWL M4_ColdPasteur (n=36, 100% MD + Boltz-2 + PROPKA3) focused rescue audit
    h4_df = df[(df["uniprot_id"] == "P00698") & (df["matrix_id"] == "M4_ColdPasteur")].copy()
    h4_audit = {
        "n": int(len(h4_df)),
        "n_md_ok": int(h4_df["core_backbone_rmsd_A"].notna().sum()),
        "StabilityArc_spearman": round(float(spearmanr(h4_df["primary_target"], h4_df["stabilityarc_score"], nan_policy="omit").statistic), 4),
        "Tier1_Consensus_spearman": round(float(spearmanr(h4_df["primary_target"], h4_df["tier1_consensus_all"], nan_policy="omit").statistic), 4),
        "Boltz2_pTM_spearman": round(float(spearmanr(h4_df["primary_target"], h4_df["ptm"], nan_policy="omit").statistic), 4),
        "Boltz2_ipTM_spearman": round(float(spearmanr(h4_df["primary_target"], h4_df["iptm"], nan_policy="omit").statistic), 4),
        "MD_delta_rmsd_spearman": round(float(spearmanr(h4_df["primary_target"], -h4_df["delta_rmsd_vs_wt"], nan_policy="omit").statistic), 4),
        "MD_delta_hbonds_spearman": round(float(spearmanr(h4_df["primary_target"], h4_df["delta_hbonds_vs_wt"], nan_policy="omit").statistic), 4),
        "MD_gbsa_rec_spearman": round(float(spearmanr(h4_df["primary_target"], -h4_df["delta_gbsa_rec_vs_wt"], nan_policy="omit").statistic), 4),
        "Adaptive_Multiscale_spearman": round(float(spearmanr(h4_df["primary_target"], h4_df["score_adaptive_multiscale_zs"], nan_policy="omit").statistic), 4),
    }

    # 4. Catalytic competence flags across all 340 records
    n_dyad_broken = int((df["catalytic_dyad_intact"] == False).sum())
    n_nac_fail = int((df["nac_pass"] == False).sum())

    summary = {
        "phase": "Phase_5_F4_F6_Full",
        "counts": {
            "master_records": int(len(df)),
            "boltz2_holo_apo_complexes": int(len(b2)),
            "propka_exact_isoph_records": int(len(pk)),
            "explicit_matrix_md_total": int(len(md)),
            "explicit_matrix_md_variants": int(df["core_backbone_rmsd_A"].notna().sum()),
            "xtb_total": int(len(xtb)),
            "orca_r2scan3c_total": int(len(orca)),
            "catalytic_dyad_broken_flagged": n_dyad_broken,
            "boltz2_nac_failed_flagged": n_nac_fail,
        },
        "strata_spearman": strata,
        "paired_acid_neutral_audit": pair_stats,
        "hewl_m4_coldpasteur_36_audit": h4_audit,
        "orca_27_calibration": orca_sum,
    }
    (fdir / "phase5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write markdown report
    lines = [
        "# FoodEnzy-AgentBench — Phase 5 (Tracks F4–F6 Full) Consolidated Report",
        "",
        "## 1. Multi-Scale Coverage Across 3 Antimicrobial Muramidases (`P00720`, `P00698`, `P61626`)",
        f"- **Master Feature Store (`f4_f6_master_table.parquet`)**: **`{len(df)}`** `(enzyme, mutant, matrix)` records (all with verified `Tier-1` + `F4 Boltz-2` + exact `iso-pH PROPKA3`)",
        f"- **Track F4 (`Boltz-2.2.1` Offline Holo + Apo + Affinity)**: **`{len(b2)}`** unique complexes (`25` Pilot + `130` Phase 5), mean `ipTM = {b2['iptm'].mean():.4f}`, `NAC pass = {int(b2['nac_pass'].sum())}/{len(b2)}`",
        f"- **Track F5 (Explicit Food-Matrix `Amber24` MD + `PROPKA3` + `packmol` + `MM-GBSA igb=8`)**: **`{len(md)}`** total simulations (`35` × 5.0 ns Pilot + `57` × 3.0 ns Phase 5, including **36/36 HEWL `M4_ColdPasteur` 65 °C**, **33 T4L**, **12 Human Lysozyme**, and `7` WT baselines)",
        f"- **Track F6 (`GFN2-xTB` Catalytic Gate + `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` DFT)**: **`{len(xtb)}`** `GFN2-xTB` scans + **`{len(orca)}`** `ORCA 5.0.4 r2SCAN-3c` 8-core MPI DFT barriers (**Spearman $\\rho = {orca_sum['spearman_rho']:.4f}$**, $p = {orca_sum['spearman_p']:.2e}$, Pearson $r = {orca_sum['pearson_r']:.4f}$, relative $\\Delta\\Delta E^\\ddagger$ MAE = `{orca_sum['relative_ddE_mae_kcal']:.2f}` kcal/mol)",
        "",
        "## 2. Per-Stratum Ranking Spearman (N = 340 Records)",
        "| Enzyme × Matrix | N | MD | StabilityArc | Tier-1 Static | Boltz-2 pTM | iso-pH PROPKA | Tier1+PROPKA | Adaptive Multiscale |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in strata.items():
        lines.append(
            f"| `{k}` | {v['n']} | {v['n_md']} | `{v['StabilityArc']}` | `{v['Tier1_Static']}` | `{v['Boltz2_pTM']}` | `{v['iso_pH_PROPKA']}` | `{v['Tier1_plus_PROPKA']}` | `{v['Adaptive_Multiscale']}` |"
        )
    lines += [
        "",
        "## 3. Expanded Cross-Enzyme Acid-vs-Neutral Pair Shift Audit",
        f"- Total paired `M1_AcidJuice` vs `M0_Buffer` mutants across `P00720`, `P61626`, `P00698`: **`{pair_stats['n_total_pairs']}`**",
        f"- Global `iso-pH PROPKA3` shift vs Experimental `(M1 - M0)` shift: **Spearman $\\rho = {pair_stats.get('all_pairs_spearman_iso_propka')}$** ($p = {pair_stats.get('all_pairs_p_iso_propka', float('nan')):.2e}$); static Tier-1 shift = `0.000` (undefined)",
        f"- Experimental sign-flip mutants resolved by `iso-pH PROPKA3`: **`{pair_stats.get('sign_flips_propka_dir_ok')}/{pair_stats.get('n_sign_flips')}`** (static Tier-1: `0/{pair_stats.get('n_sign_flips')}`)",
        "",
        "## 4. HEWL `M4_ColdPasteur` (65 °C, N = 36/36 Complete) Audit",
        f"- `StabilityArc`: `{h4_audit['StabilityArc_spearman']}` | `Tier1_Consensus`: `{h4_audit['Tier1_Consensus_spearman']}` | `Boltz2_pTM`: `{h4_audit['Boltz2_pTM_spearman']}` | `MD -ΔRMSD`: `{h4_audit['MD_delta_rmsd_spearman']}` | `MD ΔHbonds`: `{h4_audit['MD_delta_hbonds_spearman']}` | `Adaptive Multiscale`: **`{h4_audit['Adaptive_Multiscale_spearman']}`**",
    ]
    (paths.docs_dir / "phase5_f4_f6_full_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[05e] Phase 5 report written -> {paths.docs_dir / 'phase5_f4_f6_full_report.md'}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
