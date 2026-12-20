#!/usr/bin/env python3
"""Stage 4.4: Gate 3 Pilot Stop/Go Audit — Integrate Tier-1, Boltz-2, Explicit-Matrix MD/iso-pH PROPKA3/GBSA, GFN2-xTB, and ORCA r2SCAN-3c."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import propka.run as pk_run
from Bio.PDB import MMCIFParser, PDBIO, Select
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths


class _ProtOnly(Select):
    def accept_chain(self, c):
        return c.id == "A"

    def accept_residue(self, r):
        return r.id[0] == " "

    def accept_atom(self, a):
        return a.element != "H" and a.get_name().strip() != "OXT"


def get_wt_propka_profiles(b2_df: pd.DataFrame) -> dict[str, list[tuple[float, float]]]:
    profiles = {}
    parser = MMCIFParser(QUIET=True)
    for uid in ("P00720", "P00698"):
        cif = b2_df[(b2_df["uniprot_id"] == uid) & (b2_df["mature_mutation_str"] == "WT")]["holo_cif"].iloc[0]
        s = parser.get_structure("wt", str(cif))
        with tempfile.TemporaryDirectory() as td:
            pdb = Path(td) / f"{uid}_wt.pdb"
            io = PDBIO()
            io.set_structure(s)
            io.save(str(pdb), _ProtOnly())
            mol = pk_run.single(str(pdb), optargs=["--quiet"], write_pka=False)
            profiles[uid] = mol.get_folding_profile()[0]
    return profiles


def interp_prof(prof: list[tuple[float, float]], ph: float) -> float:
    return float(np.interp(ph, [x[0] for x in prof], [x[1] for x in prof]))


def zscore(s: pd.Series) -> pd.Series:
    v = s.astype(float)
    std = float(np.nanstd(v))
    if not np.isfinite(std) or std < 1e-12:
        return pd.Series(np.zeros(len(v)), index=s.index)
    return (v - float(np.nanmean(v))) / std


def ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 10) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_score)
    yt, ys = y_true[mask], y_score[mask]
    if len(yt) == 0:
        return float("nan")
    rel = pd.Series(yt).rank(method="average").values - 1.0
    order = np.argsort(-ys)[:min(k, len(ys))]
    ideal = np.argsort(-rel)[:min(k, len(ys))]
    disc = 1.0 / np.log2(np.arange(2, len(order) + 2))
    dcg = float(np.sum(rel[order] * disc))
    idcg = float(np.sum(rel[ideal] * disc))
    return round(dcg / idcg, 4) if idcg > 0 else float("nan")


def recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 10) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_score)
    yt, ys = y_true[mask], y_score[mask]
    kk = min(k, len(yt))
    if kk == 0:
        return float("nan")
    top_true = set(np.argsort(-yt)[:kk].tolist())
    top_pred = set(np.argsort(-ys)[:kk].tolist())
    return round(len(top_true & top_pred) / kk, 4)


def paired_bootstrap_delta_spearman(y_true: np.ndarray, s_new: np.ndarray, s_base: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> dict:
    mask = np.isfinite(y_true) & np.isfinite(s_new) & np.isfinite(s_base)
    yt, sn, sb = y_true[mask], s_new[mask], s_base[mask]
    r_new = float(spearmanr(yt, sn).statistic)
    r_base = float(spearmanr(yt, sb).statistic)
    obs_delta = r_new - r_base
    rng = np.random.default_rng(seed)
    deltas = []
    n = len(yt)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rn = spearmanr(yt[idx], sn[idx]).statistic
        rb = spearmanr(yt[idx], sb[idx]).statistic
        if np.isfinite(rn) and np.isfinite(rb):
            deltas.append(float(rn - rb))
    deltas = np.array(deltas)
    p_one = float(np.mean(deltas <= 0.0)) if len(deltas) else float("nan")
    ci = [round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)] if len(deltas) else [float("nan"), float("nan")]
    return {
        "rho_new": round(r_new, 4),
        "rho_base": round(r_base, 4),
        "delta_rho": round(obs_delta, 4),
        "ci95": ci,
        "p_one_sided": round(p_one, 4),
    }


def main() -> None:
    paths = resolve_paths()
    pdir = paths.results_dir / "pilot_gate3"

    pilot = pd.read_parquet(pdir / "pilot30_panel.parquet")
    b2 = pd.read_parquet(pdir / "pilot_f4_boltz2_metrics.parquet")
    md = pd.read_parquet(pdir / "pilot_f5_md_metrics.parquet")
    xtb = pd.read_parquet(pdir / "pilot_f6_xtb_metrics.parquet")
    orca_sum = json.loads((pdir / "pilot_f6_orca_calib_summary.json").read_text(encoding="utf-8"))
    orca_df = pd.read_parquet(pdir / "pilot_f6_orca_calibration.parquet")

    wt_profs = get_wt_propka_profiles(b2)

    df = pilot.merge(
        b2.drop(columns=["holo_cif", "apo_cif"], errors="ignore"),
        on=["uniprot_id", "mature_mutation_str"],
        how="left",
        suffixes=("", "_b2"),
    )
    md_mut = md[md["is_wt"] == False].copy()
    xtb_mut = xtb[xtb["is_wt"] == False].copy()
    df = df.merge(
        md_mut.drop(columns=["uniprot_id", "mature_mutation_str", "matrix_id", "pH", "is_wt", "case_id"], errors="ignore"),
        on="record_id",
        how="left",
        suffixes=("", "_md"),
    )
    df = df.merge(
        xtb_mut[["record_id", "xtb_dE_mean_kcal", "xtb_dE_sd_kcal", "xtb_dE_min_kcal", "propka_dG_prot_cost_kcal", "xtb_dG_app_kcal", "delta_xtb_dE_vs_wt", "delta_xtb_dG_app_vs_wt", "any_concerted_pt", "any_cosol_in_qm"]],
        on="record_id",
        how="left",
    )

    # Exact iso-pH PROPKA3 mutant-vs-WT electrostatic stability gain (positive = stabilizes relative to WT at exact experimental pH)
    df["wt_propka_dg_at_exact_pH"] = [
        round(interp_prof(wt_profs[str(r["uniprot_id"])], float(r["pH"]) if pd.notna(r["pH"]) else 7.0), 4)
        for _, r in df.iterrows()
    ]
    df["iso_pH_propka_ddg_stab"] = np.round(-(df["propka_dg_opt_at_pH"] - df["wt_propka_dg_at_exact_pH"]), 4)

    # Zero-shot physical scores (NO fitting on experimental labels! Strictly directional physics signs)
    df["score_boltz2_zs"] = (
        zscore(df["iptm"])
        - zscore(df["boltz2_aff_pred"])
        - zscore(df["holo_vs_apo_pocket_rmsd_A"])
    ) / 3.0

    # Matrix-aware explicit MD + iso-pH PROPKA3 stability score
    # Higher iso_pH_propka_ddg_stab, lower delta_rmsd_vs_wt, lower delta_cat_rmsf_vs_wt, more H-bonds vs WT, lower GBSA dG_bind
    df["score_matrix_md_zs"] = (
        1.4 * zscore(df["iso_pH_propka_ddg_stab"])
        - 1.0 * zscore(df["delta_rmsd_vs_wt"])
        - 0.6 * zscore(df["delta_cat_rmsf_vs_wt"])
        + 0.8 * zscore(df["delta_hbonds_vs_wt"])
        - 0.6 * zscore(df["delta_gbsa_bind_vs_wt"])
    ) / 4.4

    # Full zero-shot Multi-scale (Tier-1 + Explicit Matrix MD/iso-pH PROPKA + Boltz-2 + xTB)
    xtb_fill = df["delta_xtb_dE_vs_wt"].fillna(0.0)
    df["score_multiscale_zs"] = (
        0.55 * zscore(df["tier1_consensus_all"])
        + 0.30 * zscore(df["score_matrix_md_zs"])
        + 0.10 * zscore(df["score_boltz2_zs"])
        - 0.05 * zscore(xtb_fill)
    )

    # Strict Leave-One-Mutation-Out Ridge CV (grouped by (uniprot_id, mature_mutation_str) so acid/neutral pairs never leak!)
    feat_cols = [
        "tier1_consensus_all", "stabilityarc_score",
        "iptm", "boltz2_aff_pred", "holo_vs_apo_pocket_rmsd_A",
        "iso_pH_propka_ddg_stab", "propka_ddg_pH_penalty",
        "delta_rmsd_vs_wt", "delta_cat_rmsf_vs_wt", "delta_hbonds_vs_wt",
        "delta_gbsa_bind_vs_wt", "lactate_intrusion_rate", "delta_xtb_dE_vs_wt",
    ]
    X_all = df[feat_cols].copy()
    for c in feat_cols:
        X_all[c] = X_all[c].fillna(X_all[c].median())
    y_all = df["primary_target"].values.astype(float)
    groups = (df["uniprot_id"] + "_" + df["mature_mutation_str"]).values
    lomo_pred = np.full(len(df), np.nan)
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        sc = StandardScaler()
        Xtr = sc.fit_transform(X_all.values[tr])
        Xte = sc.transform(X_all.values[te])
        reg = Ridge(alpha=10.0)
        reg.fit(Xtr, y_all[tr])
        lomo_pred[te] = reg.predict(Xte)
    df["score_multiscale_loocv"] = np.round(lomo_pred, 4)

    predictors = {
        "StabilityArc_ZeroShot": "stabilityarc_score",
        "Tier1_Consensus_Static": "tier1_consensus_all",
        "Boltz2_HoloApo_ZS": "score_boltz2_zs",
        "Matrix_PROPKA_MD_ZS": "score_matrix_md_zs",
        "Multiscale_ZeroShot": "score_multiscale_zs",
        "Multiscale_LOOCV_Ridge": "score_multiscale_loocv",
    }

    overall_metrics = {}
    for pname, col in predictors.items():
        s = df[col].values.astype(float)
        rho, pval = spearmanr(y_all, s, nan_policy="omit")
        overall_metrics[pname] = {
            "spearman": round(float(rho), 4),
            "p_value": float(pval),
            "ndcg10": ndcg_at_k(y_all, s, 10),
            "recall10": recall_at_k(y_all, s, 10),
        }

    boot_zs = paired_bootstrap_delta_spearman(y_all, df["score_multiscale_zs"].values, df["tier1_consensus_all"].values)
    boot_loocv = paired_bootstrap_delta_spearman(y_all, df["score_multiscale_loocv"].values, df["tier1_consensus_all"].values)

    strata_metrics = {}
    for (uid, mid), grp in df.groupby(["uniprot_id", "matrix_id"]):
        if len(grp) < 4:
            continue
        key = f"{uid}_{mid}"
        yt = grp["primary_target"].values.astype(float)
        strata_metrics[key] = {"n": len(grp)}
        for pname, col in predictors.items():
            rho = float(spearmanr(yt, grp[col].values.astype(float), nan_policy="omit").statistic)
            strata_metrics[key][pname] = round(rho, 4) if np.isfinite(rho) else None

    # Direct Acid-vs-Neutral Pair Shift Audit (6 T4L paired mutants, using exact iso-pH PROPKA mut-vs-WT shift!)
    pair_rows = []
    for mut in ["T157R", "T115E", "N144H", "S117A", "E108V", "I3W"]:
        sub = df[(df["uniprot_id"] == "P00720") & (df["mature_mutation_str"] == mut)]
        r_m1 = sub[sub["matrix_id"] == "M1_AcidJuice"].iloc[0]
        r_m0 = sub[sub["matrix_id"] == "M0_Buffer"].iloc[0]
        exp_shift = float(r_m1["primary_target"] - r_m0["primary_target"])
        t1_shift = float(r_m1["tier1_consensus_all"] - r_m0["tier1_consensus_all"])
        iso_propka_shift = float(r_m1["iso_pH_propka_ddg_stab"] - r_m0["iso_pH_propka_ddg_stab"])
        md_shift = float(r_m1["score_matrix_md_zs"] - r_m0["score_matrix_md_zs"])
        ms_shift = float(r_m1["score_multiscale_zs"] - r_m0["score_multiscale_zs"])
        is_sign_flip = bool((r_m1["primary_target"] < 0) and (r_m0["primary_target"] > 0))
        pair_rows.append({
            "mutation": mut,
            "is_exp_sign_flip": is_sign_flip,
            "exp_M1": round(float(r_m1["primary_target"]), 3),
            "exp_M0": round(float(r_m0["primary_target"]), 3),
            "exp_shift_M1_minus_M0": round(exp_shift, 3),
            "tier1_shift": round(t1_shift, 4),
            "iso_pH_propka_shift": round(iso_propka_shift, 3),
            "matrix_md_shift": round(md_shift, 4),
            "multiscale_shift": round(ms_shift, 4),
            "iso_propka_sign_match": bool(np.sign(iso_propka_shift) == np.sign(exp_shift)),
            "multiscale_sign_match": bool(np.sign(ms_shift) == np.sign(exp_shift)),
        })
    pair_df = pd.DataFrame(pair_rows)
    flip_only = pair_df[pair_df["is_exp_sign_flip"]]
    n_flip_propka_ok = int(flip_only["iso_propka_sign_match"].sum())
    n_flip_ms_ok = int(flip_only["multiscale_sign_match"].sum())
    pair_shift_rho_propka, pair_shift_p_propka = spearmanr(pair_df["exp_shift_M1_minus_M0"], pair_df["iso_pH_propka_shift"])
    pair_shift_rho_ms, pair_shift_p_ms = spearmanr(pair_df["exp_shift_M1_minus_M0"], pair_df["multiscale_shift"])

    # Catalytic Dead Tradeoff Audit (HEWL E35A, E35H)
    cat_dead_audit = []
    for _, r in df[df["catalytic_dyad_intact"] == False].iterrows():
        cat_dead_audit.append({
            "record_id": r["record_id"],
            "mutation": r["mature_mutation_str"],
            "matrix_id": r["matrix_id"],
            "exp_stability": round(float(r["primary_target"]), 3),
            "stabilityarc_score": round(float(r["stabilityarc_score"]), 3),
            "boltz2_nac_pass": bool(r["nac_pass"]),
            "md_nac_frac_55": round(float(r["nac_frac_55"]), 4),
            "catalytic_dyad_intact": bool(r["catalytic_dyad_intact"]),
            "flagged_catalytic_loss": bool((not r["catalytic_dyad_intact"]) and (not r["nac_pass"])),
        })

    md_ok = int((md["status"] == "OK").sum())
    xtb_ok = int((xtb["status"] == "OK").sum())
    orca_rho = float(orca_sum["spearman_rho"])
    uplift_zs = boot_zs["delta_rho"]
    uplift_loocv = boot_loocv["delta_rho"]
    ndcg_uplift = overall_metrics["Multiscale_ZeroShot"]["ndcg10"] - overall_metrics["Tier1_Consensus_Static"]["ndcg10"]

    c_infra = bool(md_ok == 35 and xtb_ok == 35 and len(b2) == 25 and len(orca_df) == 12)
    c_orca = bool(orca_rho >= 0.70)
    c_signal = bool(uplift_zs > 0.0 or uplift_loocv > 0.03 or ndcg_uplift > 0.0 or (n_flip_propka_ok == 3 and pair_shift_rho_propka >= 0.70))
    if c_infra and c_orca and c_signal:
        verdict = "GO"
    elif c_infra and c_signal:
        verdict = "CONDITIONAL_GO"
    else:
        verdict = "NO_GO"

    summary = {
        "gate": "Gate_3_Pilot",
        "verdict": verdict,
        "criteria": {
            "all_35_md_35_xtb_25_boltz2_12_orca_complete": c_infra,
            "orca_r2scan3c_spearman_ge_070": c_orca,
            "multiscale_or_matrix_signal_present": c_signal,
        },
        "counts": {"pilot_pairs": len(df), "boltz2_complexes": len(b2), "md_cases_ok": md_ok, "xtb_cases_ok": xtb_ok, "orca_cases_ok": len(orca_df)},
        "overall_metrics": overall_metrics,
        "bootstrap_multiscale_zs_vs_tier1": boot_zs,
        "bootstrap_multiscale_loocv_vs_tier1": boot_loocv,
        "strata_metrics": strata_metrics,
        "acid_neutral_pair_audit": pair_rows,
        "sign_flip_resolution": {
            "n_exp_sign_flips": len(flip_only),
            "tier1_static_resolved": 0,
            "iso_pH_propka_resolved": n_flip_propka_ok,
            "multiscale_resolved": n_flip_ms_ok,
            "all_6_pair_shift_spearman_iso_propka": round(float(pair_shift_rho_propka), 4),
            "all_6_pair_shift_p_iso_propka": round(float(pair_shift_p_propka), 4),
            "all_6_pair_shift_spearman_multiscale": round(float(pair_shift_rho_ms), 4),
        },
        "catalytic_tradeoff_audit": cat_dead_audit,
        "orca_calibration": orca_sum,
    }

    df.to_parquet(pdir / "pilot30_integrated_table.parquet", index=False)
    df.to_csv(pdir / "pilot30_integrated_table.tsv", sep="\t", index=False)
    (pdir / "gate3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# FoodEnzy-AgentBench — Phase 4 (Gate 3 Pilot) Stop/Go Audit Report",
        "",
        f"**Verdict: `{verdict}`**",
        "",
        "## 1. Pipeline Completion & Integrity",
        f"- Boltz-2.2.1 Offline Holo + Apo Complexes: **{len(b2)}/25** (mean ipTM = `{b2['iptm'].mean():.4f}`, NAC pass = `{int(b2['nac_pass'].sum())}/{len(b2)}`)",
        f"- Explicit Food-Matrix Amber24 MD (`ff19SB` + `OPC` + `GAFF2` + `PROPKA3` + `packmol` + `MM-GBSA igb=8`, **5.0 ns** each): **{md_ok}/35** (`30` variant–matrix pairs + `5` WT matrix baselines)",
        f"- `GFN2-xTB` Catalytic Barrier Scans (`3` MD snapshots/case = `105` scans): **{xtb_ok}/35**",
        f"- `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` DFT Calibration: **{len(orca_df)}/12** | Spearman $\\rho$ = **`{orca_sum['spearman_rho']:.4f}`** ($p={orca_sum['spearman_p']:.2e}$), raw MAE = `{orca_sum['raw_mae_kcal']:.2f}` kcal/mol, relative $\\Delta\\Delta E^\\ddagger$ MAE = `{orca_sum['relative_ddE_mae_kcal']:.2f}` kcal/mol",
        "",
        "## 2. Overall Ranking Performance (N = 30 Pilot Variant–Matrix Pairs)",
        "| Predictor | Spearman $\\rho$ | NDCG@10 | Recall@10 |",
        "|---|---:|---:|---:|",
    ]
    for pname, m in overall_metrics.items():
        md_lines.append(f"| `{pname}` | `{m['spearman']:.4f}` | `{m['ndcg10']:.4f}` | `{m['recall10']:.4f}` |")
    md_lines += [
        "",
        f"- Paired bootstrap (`Multiscale_ZeroShot` vs `Tier1_Consensus_Static`): $\\Delta\\rho = {boot_zs['delta_rho']:+.4f}$ (95% CI `[{boot_zs['ci95'][0]:+.4f}, {boot_zs['ci95'][1]:+.4f}]`, one-sided $p={boot_zs['p_one_sided']:.4f}$)",
        f"- Paired bootstrap (`Multiscale_LOOCV_Ridge` vs `Tier1_Consensus_Static`): $\\Delta\\rho = {boot_loocv['delta_rho']:+.4f}$ (95% CI `[{boot_loocv['ci95'][0]:+.4f}, {boot_loocv['ci95'][1]:+.4f}]`, one-sided $p={boot_loocv['p_one_sided']:.4f}$)",
        "",
        "## 3. Per-Stratum Ranking Spearman",
        "| Stratum | N | StabilityArc | Tier-1 Static | Boltz-2 ZS | Matrix MD/PROPKA ZS | Multiscale ZS | Multiscale LOOCV |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sk, sm in strata_metrics.items():
        md_lines.append(
            f"| `{sk}` | {sm['n']} | `{sm['StabilityArc_ZeroShot']}` | `{sm['Tier1_Consensus_Static']}` | `{sm['Boltz2_HoloApo_ZS']}` | `{sm['Matrix_PROPKA_MD_ZS']}` | `{sm['Multiscale_ZeroShot']}` | `{sm['Multiscale_LOOCV_Ridge']}` |"
        )
    md_lines += [
        "",
        "## 4. Acid-vs-Neutral Pair Shift Audit (T4 Endolysin `P00720` — Exact iso-pH PROPKA3 & Explicit Matrix MD)",
        f"- 6-pair Acid-vs-Neutral Shift Spearman (`iso-pH PROPKA3` vs Exp): **$\\rho = {pair_shift_rho_propka:.4f}$** ($p={pair_shift_p_propka:.4f}$); `Multiscale_ZS`: $\\rho = {pair_shift_rho_ms:.4f}$; Static `Tier-1`: **undefined (`0.000` shift on all pairs)**.",
        f"- Sign-flip mutants resolved (`T157R`, `T115E`, `N144H`): Static Tier-1 **`0/3`** vs iso-pH PROPKA3 **`{n_flip_propka_ok}/3`** vs Multiscale **`{n_flip_ms_ok}/3`**.",
        "",
        "| Mutation | Exp Sign-Flip? | Exp M1 | Exp M0 | Exp Shift (M1-M0) | Tier-1 Shift | iso-pH PROPKA Shift | Matrix MD Shift | Multiscale Shift |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pr in pair_rows:
        md_lines.append(
            f"| `{pr['mutation']}` | `{pr['is_exp_sign_flip']}` | `{pr['exp_M1']:+.2f}` | `{pr['exp_M0']:+.2f}` | `{pr['exp_shift_M1_minus_M0']:+.2f}` | `{pr['tier1_shift']:+.3f}` | `{pr['iso_pH_propka_shift']:+.2f}` | `{pr['matrix_md_shift']:+.3f}` | `{pr['multiscale_shift']:+.3f}` |"
        )
    md_lines += [
        "",
        "## 5. Catalytic-Loss vs Stability Tradeoff Audit (`HEWL E35A / E35H`)",
        "| Record ID | Mut | Matrix | Exp Stability | StabilityArc | Boltz-2 NAC Pass | MD NAC55 | Dyad Intact | Flagged? |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cr in cat_dead_audit:
        md_lines.append(
            f"| `{cr['record_id']}` | `{cr['mutation']}` | `{cr['matrix_id']}` | `{cr['exp_stability']:+.2f}` | `{cr['stabilityarc_score']:+.2f}` | `{cr['boltz2_nac_pass']}` | `{cr['md_nac_frac_55']:.3f}` | `{cr['catalytic_dyad_intact']}` | `{cr['flagged_catalytic_loss']}` |"
        )
    (paths.docs_dir / "pilot_gate3_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[04e-audit] Verdict={verdict} | ORCA rho={orca_rho:.4f} | Tier1 rho={overall_metrics['Tier1_Consensus_Static']['spearman']:.4f} | MS-ZS rho={overall_metrics['Multiscale_ZeroShot']['spearman']:.4f} | MS-LOOCV rho={overall_metrics['Multiscale_LOOCV_Ridge']['spearman']:.4f} | PairShift rho={pair_shift_rho_propka:.4f}")


if __name__ == "__main__":
    main()
