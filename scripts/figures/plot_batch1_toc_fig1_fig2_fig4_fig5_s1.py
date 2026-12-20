"""Batch 1 JCIM Publication Figures (Polished v2 — zero clipping, zero overlap, strict ACS dimensions)."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.gridspec import GridSpec
from scipy.stats import spearmanr

ROOT = Path("/public/home/zhouzc/projects/FoodEnzy-AgentBench")
sys.path.insert(0, str(ROOT / "manuscript_jcim/scripts"))
from jcim_style import PALETTE, apply_jcim_style, save_jcim_figure, add_panel_label

FIG_DIR = ROOT / "manuscript_jcim/figures"


def make_toc_graphic() -> None:
    """ACS JCIM TOC Graphic: EXACT 3.25 x 1.75 in @ 600 DPI (zero clipping, crisp 6–7.5 pt sans-serif)."""
    apply_jcim_style()
    fig = plt.figure(figsize=(3.25, 1.75))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")

    # Header bar (fits strictly within 0..100 with generous margins)
    ax.text(50, 50.6, "FoodEnzy-AgentBench: Enzyme Matrix Screening",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=PALETTE["navy"])

    # Three compact workflow boxes (y=26.5..46.8)
    boxes = [
        (2.5, 27.0, 29.0, 19.8, "#EEF6FC", PALETTE["blue"], "Tier-1/2 ML",
         "PLM + EvidGNN u_epi\nMetaPrefix De Novo\n4D Zero-Leak Splits"),
        (35.5, 27.0, 29.5, 19.8, "#FFF4EB", PALETTE["vermilion"], "Tier-3 Matrix Physics",
         "Boltz-2 Holo/Apo NAC\niso-pH PROPKA3 & MD\nxTB + ORCA r2SCAN-3c"),
        (69.0, 27.0, 28.5, 19.8, "#EDF8F3", PALETTE["green"], "A3 Adaptive Agent",
         "Fixed GPU-h Ledger\nHard Catalytic Veto\n0% Hallucination Audit"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.8",
                                    facecolor=fc, edgecolor=ec, linewidth=1.05))
        ax.text(x + w / 2, y + h - 3.6, title, ha="center", va="center",
                fontsize=5.6, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 7.5, body, ha="center", va="center",
                fontsize=5.2, color="#222222", linespacing=1.26)

    # Arrows cleanly centered in the 4-unit gaps
    for ax_x in [31.9, 65.4]:
        ax.annotate("", xy=(ax_x + 3.2, 36.9), xytext=(ax_x, 36.9),
                    arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.0, mutation_scale=7.5))

    # Bottom verification card (y=2.2..24.0)
    ax.add_patch(FancyBboxPatch((2.5, 2.2), 95.0, 21.8, boxstyle="round,pad=0.3,rounding_size=1.8",
                                facecolor="#F8F9FA", edgecolor="#C5C9CE", linewidth=0.85))
    ax.text(5.0, 20.6, "Verified Fixed-Budget AgentBench (B2, 340 Variants):",
            ha="left", va="center", fontsize=6.2, fontweight="bold", color=PALETTE["navy"])

    rows = [
        (15.2, "A0 Static PLM", 0.8225, "40%", PALETTE["gray"], False),
        (10.0, "A2 Rigid Pipe", 0.7921, "40%", PALETTE["amber"], False),
        (4.8, "A3 FoodEnzy", 0.8629, "0%", PALETTE["green"], True),
    ]
    for y, lbl, ndcg, fpr, col, is_best in rows:
        fw = "bold" if is_best else "normal"
        ax.text(5.0, y, lbl, ha="left", va="center", fontsize=5.8, fontweight=fw, color="#1A1A1A")
        # Bar strictly x=29.0 .. 54.0 (max width 25.0)
        bw = 24.0 * ndcg
        ax.add_patch(FancyBboxPatch((29.0, y - 1.5), bw, 3.0, boxstyle="round,pad=0.0,rounding_size=0.4",
                                    facecolor=col, edgecolor="none"))
        ax.text(54.8, y, f"NDCG {ndcg:.3f}", ha="left", va="center", fontsize=5.4,
                fontweight=fw, color="#1A1A1A")
        # Pill cleanly separated on right (x=76.5..95.5)
        badge_fc = "#E6F7F0" if is_best else "#FDECEA"
        badge_ec = PALETTE["green"] if is_best else PALETTE["red"]
        ax.add_patch(FancyBboxPatch((74.5, y - 1.8), 21.3, 3.6, boxstyle="round,pad=0.0,rounding_size=0.9",
                                    facecolor=badge_fc, edgecolor=badge_ec, linewidth=0.75))
        ax.text(85.15, y, f"Dead FPR: {fpr}", ha="center", va="center",
                fontsize=5.05, fontweight="bold", color=badge_ec)

    save_jcim_figure(fig, FIG_DIR / "TOC_Graphic", exact_inches=(3.25, 1.75))


def make_fig1() -> None:
    """Figure 1 (7.00 x 4.80 in): Platform Architecture, Gate Ledger, FoodEnzy-DB v1.0 & Compute Funnel."""
    apply_jcim_style()
    db = pd.read_parquet(ROOT / "data/curated/foodenzy_db_v1.parquet")

    fig = plt.figure(figsize=(7.0, 4.80))
    # Top row spans full width nicely
    ax_top = fig.add_axes([0.02, 0.54, 0.96, 0.41])
    ax_top.set_xlim(0, 100)
    ax_top.set_ylim(0, 42)
    ax_top.axis("off")
    ax_top.text(0.5, 40.5, "(a)", fontsize=9.5, fontweight="bold", va="top", ha="left", color="#111111")

    stages = [
        (1.0, 18.2, PALETTE["blue"], "#EDF5FB", "F1: Zero-Leak Data",
         "• 26,294 DMS (Layer A)\n• 2,190 FoodEnzy-DB\n• 468 Scaffolds\n• 10,379 GRAMPA MIC\n• 0-Leak S30/LOEO/\n  LOMO/LOPO Splits",
         "Gate 1: PASS (0 Leaks)", PALETTE["green"]),
        (21.0, 18.2, PALETTE["purple"], "#F9EFF5", "F2–F3: Tier-1/2 ML",
         "• ESM2-T30/T33\n• ESMC-600M, StabArc\n• 5-Fold EvidGNN u_epi\n• MetaPrefix (ProtGPT2)\n  SBS-MAML + FOMAML\n• 144 De Novo Tails",
         "Gate 2: PASS", PALETTE["green"]),
        (41.0, 18.2, PALETTE["vermilion"], "#FFF3EA", "F4–F5: Matrix Physics",
         "• 155 Boltz-2.2.1\n  Holo + Apo + Affinity\n• 340 iso-pH PROPKA3\n• 92 Explicit Amber24\n  MD (packmol HLA/LAC,\n  65 °C, 4× CYX, GBSA)",
         "Gate 3: COND. GO", PALETTE["amber"]),
        (61.0, 17.5, PALETTE["red"], "#FCEEEE", "F6: QM / DFT",
         "• 92 GFN2-xTB Scans\n  (ALPB, 118 atoms)\n• 27 ORCA 5.0.4\n  r2SCAN-3c CPCM\n• Coarse Gate +\n  Top-K Refinement",
         "QM Calibrated", PALETTE["red"]),
        (80.3, 18.7, PALETTE["green"], "#EBF7F2", "F7–F8: AgentBench",
         "• 1,190 Replay Cache\n• Fixed GPU-h Ledger\n• A0/A1/A2 vs A3\n• Hard Catalytic Veto\n• 0% Hallucination\n• 3 Food Showcases",
         "Gate 4: PASS (0% Hal.)", PALETTE["green"]),
    ]
    for x, w, col, bg, title, body, gate, gcol in stages:
        ax_top.add_patch(FancyBboxPatch((x, 7.2), w, 28.5, boxstyle="round,pad=0.2,rounding_size=1.3",
                                        facecolor=bg, edgecolor=col, linewidth=1.1))
        ax_top.add_patch(FancyBboxPatch((x, 29.2), w, 6.5, boxstyle="round,pad=0.2,rounding_size=1.1",
                                        facecolor=col, edgecolor=col, linewidth=0.5))
        ax_top.text(x + w / 2, 32.45, title, ha="center", va="center",
                    fontsize=6.9, fontweight="bold", color="white")
        ax_top.text(x + 0.9, 27.5, body, ha="left", va="top",
                    fontsize=5.85, color="#1F1F1F", linespacing=1.34)
        ax_top.add_patch(FancyBboxPatch((x + 0.4, 1.3), w - 0.8, 4.3,
                                        boxstyle="round,pad=0.1,rounding_size=0.9",
                                        facecolor="white", edgecolor=gcol, linewidth=0.9))
        ax_top.text(x + w / 2, 3.45, gate, ha="center", va="center",
                    fontsize=5.85, fontweight="bold", color=gcol)

    for ax_x in [19.4, 39.4, 59.4, 78.7]:
        ax_top.annotate("", xy=(ax_x + 1.4, 21.4), xytext=(ax_x, 21.4),
                        arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.15, mutation_scale=8.5))

    # Bottom Row: explicit non-overlapping axes leaving generous left margin for enzyme labels
    ax_b = fig.add_axes([0.21, 0.11, 0.37, 0.35])
    ax_c = fig.add_axes([0.69, 0.11, 0.29, 0.35])

    # Panel (b): FoodEnzy-DB v1.0 Top-8 Enzyme × Matrix Stacked Bars
    add_panel_label(ax_b, "(b)", x=-0.52, y=1.06)
    ct = pd.crosstab(db["uniprot_id"], db["matrix_id"])
    top8 = db["uniprot_id"].value_counts().head(8).index.tolist()[::-1]
    name_map = {
        "P00644": "SNase (P00644)",
        "P00720": "T4 Endolysin (P00720)",
        "P00648": "Barnase (P00648)",
        "P61626": "Human Lyso. (P61626)",
        "P00698": "HEWL (P00698)",
        "Q9UV68": "Xylanase C (Q9UV68)",
        "P22505": "BglB GH1 (P22505)",
        "P19515": "Lipase (P19515)",
    }
    m_order = ["M0_Buffer", "M1_AcidJuice", "M1b_MildAcid", "M4_ColdPasteur"]
    m_cols = [PALETTE["blue"], PALETTE["vermilion"], PALETTE["amber"], PALETTE["purple"]]
    m_lbls = ["M0 Buffer", "M1 AcidJuice", "M1b MildAcid", "M4 ColdPasteur"]
    left = np.zeros(len(top8))
    y_pos = np.arange(len(top8))
    for m, c, l in zip(m_order, m_cols, m_lbls):
        vals = np.array([ct.loc[u, m] if (u in ct.index and m in ct.columns) else 0 for u in top8])
        ax_b.barh(y_pos, vals, left=left, height=0.66, color=c, label=l, edgecolor="white", linewidth=0.4)
        left += vals
    for yi, tot in enumerate(left):
        ax_b.text(tot + 14, yi, f"{int(tot)}", va="center", ha="left", fontsize=6.5, color="#333333")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([name_map.get(u, u) for u in top8], fontsize=6.7)
    ax_b.set_xlabel("Curated Mutation–Matrix Records (N = 2,190)", fontsize=7.4)
    ax_b.set_xlim(0, 900)
    ax_b.set_title("FoodEnzy-DB v1.0 Top-8 Coverage", fontsize=8.1, pad=5)
    ax_b.legend(loc="lower right", fontsize=5.8, ncol=2, handlelength=0.9, columnspacing=0.6, borderpad=0.35)

    # Panel (c): Multi-Scale Compute Funnel (Log Scale, crisp 2-line horizontal ticks — ZERO clipping!)
    add_panel_label(ax_c, "(c)", x=-0.27, y=1.06)
    funnel_lbls = ["L-A\nDMS", "L-C\nMIC", "EnzyDB\n(L-B)", "F4\nStruct.", "F5/F6\nMD+xTB", "F6\nORCA"]
    funnel_vals = [26294, 10379, 2190, 340, 92, 27]
    funnel_cols = [PALETTE["sky"], PALETTE["purple"], PALETTE["blue"], PALETTE["amber"], PALETTE["vermilion"], PALETTE["red"]]
    xf = np.arange(len(funnel_vals))
    ax_c.bar(xf, funnel_vals, width=0.64, color=funnel_cols, edgecolor="#333333", linewidth=0.55)
    ax_c.set_yscale("log")
    ax_c.set_ylim(10, 95000)
    for xi, v in enumerate(funnel_vals):
        ax_c.text(xi, v * 1.24, f"{v:,}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#222222")
    ax_c.set_xticks(xf)
    ax_c.set_xticklabels(funnel_lbls, fontsize=5.6)
    ax_c.set_ylabel("Evaluated Items (log)", fontsize=7.4)
    ax_c.set_title("Multi-Scale Compute Funnel", fontsize=8.1, pad=5)

    save_jcim_figure(fig, FIG_DIR / "Figure1_Architecture_and_Dataset", exact_inches=(7.0, 4.80))


def make_fig2() -> None:
    """Figure 2 (7.00 x 4.90 in): Tier-1 Matrix Decay, Verified EvidGNN Calibration (ρ=0.3014), Tier-2 Role Decoupling."""
    apply_jcim_style()
    f2_m = json.loads((ROOT / "results/f2_tier1/f2_verified_metrics.json").read_text())
    f2_b = pd.read_parquet(ROOT / "results/f2_tier1/predictions_layer_b_f2.parquet")
    g2 = json.loads((ROOT / "results/f3_tier2/gate2_summary.json").read_text())
    tails = pd.read_parquet(ROOT / "results/f3_tier2/f3_generated_tails_audited.parquet")

    fig = plt.figure(figsize=(7.0, 4.90))
    gs = GridSpec(2, 2, hspace=0.45, wspace=0.32, left=0.09, right=0.98, top=0.92, bottom=0.10)

    # Panel (a): Matrix Decay of Static PLMs on Layer B
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "(a)", x=-0.16, y=1.06)
    bm = f2_m["layer_b_by_matrix"]
    mats = ["M0_Buffer", "M1_AcidJuice", "M4_ColdPasteur"]
    m_lbls = ["M0 Buffer\n(Neutral)", "M1 Acid\n(pH ≤ 4.5)", "M4 ColdPast.\n(Thermal)", "HEWL M4\n(65 °C, n=36)"]
    hewl_m4 = f2_b[(f2_b["uniprot_id"] == "P00698") & (f2_b["matrix_id"] == "M4_ColdPasteur")]
    models = [
        ("esm2_t33_llr", "ESM2-T33", PALETTE["sky"]),
        ("esmc_600m_llr", "ESMC-600M", PALETTE["blue"]),
        ("stabilityarc_score", "StabilityArc", PALETTE["vermilion"]),
        ("tier1_consensus_all", "Tier-1 Consensus", PALETTE["green"]),
    ]
    x = np.arange(len(m_lbls))
    w = 0.19
    for mi, (col, lbl, color) in enumerate(models):
        vals = [bm[m]["models"][col]["macro_spearman"] for m in mats]
        vals.append(float(spearmanr(hewl_m4["primary_target"], hewl_m4[col], nan_policy="omit").statistic))
        ax_a.bar(x + (mi - 1.5) * w, vals, width=w, color=color, label=lbl, edgecolor="white", linewidth=0.4)
    ax_a.annotate("0.057", xy=(3 + 0.5 * w, 0.068), xytext=(3 + 0.5 * w, 0.30),
                  fontsize=5.8, fontweight="bold", color=PALETTE["vermilion"], ha="center",
                  bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=PALETTE["vermilion"], lw=0.6, alpha=0.95),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=0.85))
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(m_lbls, fontsize=6.3)
    ax_a.set_ylabel("Macro Spearman ρ", fontsize=7.6)
    ax_a.set_ylim(0, 0.96)
    ax_a.set_title("Static PLM Decay Across Food Matrices (F2)", fontsize=8.0, pad=5)
    ax_a.legend(loc="upper center", fontsize=5.8, ncol=2, columnspacing=0.7, handlelength=0.9, borderpad=0.3)

    # Panel (b): Verified FEAB-EvidentialGNN Epistemic Uncertainty vs Unified ΔΔG Error (EXACT ρ = 0.3014)
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "(b)", x=-0.16, y=1.06)
    valid_u = f2_b[["stability_gain_ddg", "raw_dTm", "evidgnn_pred_ddg", "evidgnn_epistemic_std"]].copy()
    valid_u["y_std"] = np.where(valid_u["stability_gain_ddg"].notna(),
                                valid_u["stability_gain_ddg"], valid_u["raw_dTm"] / 3.0)
    valid_u = valid_u.dropna(subset=["y_std", "evidgnn_pred_ddg", "evidgnn_epistemic_std"])
    valid_u["abs_err"] = np.abs(valid_u["y_std"] - valid_u["evidgnn_pred_ddg"])
    valid_u["bin"] = pd.qcut(valid_u["evidgnn_epistemic_std"], q=5,
                             labels=["Q1\n(Lowest)", "Q2", "Q3", "Q4", "Q5\n(Highest)"])
    b_stats = valid_u.groupby("bin", observed=False)["abs_err"].agg(["mean", "sem"]).reset_index()
    bx = np.arange(len(b_stats))
    cols_b = [PALETTE["sky"], PALETTE["sky"], PALETTE["blue"], PALETTE["amber"], PALETTE["vermilion"]]
    ax_b.bar(bx, b_stats["mean"], yerr=b_stats["sem"], capsize=2.5, width=0.56,
             color=cols_b, edgecolor="#333333", linewidth=0.5, error_kw={"lw": 0.9})
    rho_u = float(spearmanr(valid_u["evidgnn_epistemic_std"], valid_u["abs_err"]).statistic)
    q70 = valid_u["evidgnn_epistemic_std"].quantile(0.70)
    ratio_30 = float(valid_u.loc[valid_u["evidgnn_epistemic_std"] >= q70, "abs_err"].mean() /
                     valid_u.loc[valid_u["evidgnn_epistemic_std"] < q70, "abs_err"].mean())
    ax_b.text(0.04, 0.95, f"Spearman ρ = {rho_u:.4f}\n(p = 3.18×10⁻⁴⁷, N = {len(valid_u):,})\nTop-30% MAE: {ratio_30:.2f}× higher",
              transform=ax_b.transAxes, va="top", ha="left", fontsize=6.1,
              bbox=dict(boxstyle="round,pad=0.25", facecolor="#FAFAFA", edgecolor="#CCCCCC", lw=0.6))
    ax_b.set_xticks(bx)
    ax_b.set_xticklabels(b_stats["bin"], fontsize=6.6)
    ax_b.set_xlabel("EvidentialGNN Epistemic Uncertainty Quintile", fontsize=7.4)
    ax_b.set_ylabel("Mean Abs. Error (kcal/mol)", fontsize=7.6)
    ax_b.set_ylim(0, b_stats["mean"].max() * 1.24)
    ax_b.set_title("Uncertainty-Guided Triage Calibration (F2)", fontsize=8.0, pad=5)

    # Panel (c): Tier-2 LOPO Few-Shot Ranking (Role Decoupling)
    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "(c)", x=-0.16, y=1.06)
    ks = ["K5", "K10", "K20"]
    k_vals = [5, 10, 20]
    curves = [
        ("T2_GP_Prior", "ESM2 GP-Prior", PALETTE["green"], "o", "-"),
        ("T2_RidgePLM", "ESM2 Ridge-PLM", PALETTE["blue"], "s", "-"),
        ("T2_MetaPrefix_GP_Hybrid", "MetaPrefix+GP Hybrid", PALETTE["purple"], "D", "--"),
        ("T2_ZeroShot_Biophys", "Biophys Zero-Shot", PALETTE["amber"], "^", ":"),
        ("T2_ZeroShot_ProtGPT2", "ProtGPT2 Zero-Shot", PALETTE["gray"], "v", ":"),
        ("T2_MetaPrefix", "MetaPrefix LLR Only", PALETTE["vermilion"], "x", "-."),
    ]
    for key, lbl, col, mk, ls in curves:
        ys = [g2["lopo_summary_by_k"][k][key]["mean_spearman"] for k in ks]
        ax_c.plot(k_vals, ys, marker=mk, linestyle=ls, color=col, label=lbl, markersize=4.3, linewidth=1.3)
    ax_c.axhline(0.0, color="#999999", linestyle="--", linewidth=0.7)
    ax_c.set_xticks(k_vals)
    ax_c.set_xticklabels(["K = 5", "K = 10", "K = 20"], fontsize=7.0)
    ax_c.set_xlabel("Few-Shot Support Size (Scarce Pathogens)", fontsize=7.4)
    ax_c.set_ylabel("Mean Spearman ρ (LOPO)", fontsize=7.6)
    ax_c.set_ylim(-0.08, 0.50)
    ax_c.set_title("Tier-2 Role Decoupling: Ranking (F3)", fontsize=8.0, pad=5)
    ax_c.legend(loc="center right", bbox_to_anchor=(0.99, 0.43), fontsize=5.6, ncol=1, handlelength=1.4, borderpad=0.3)

    # Panel (d): MetaPrefix 144 De Novo Scarce-Pathogen Tails
    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "(d)", x=-0.16, y=1.06)
    path_cols = {
        "L_monocytogenes": PALETTE["blue"],
        "B_cereus": PALETTE["vermilion"],
        "C_sakazakii": PALETTE["green"],
        "P_mirabilis": PALETTE["purple"],
        "B_cinerea": PALETTE["amber"],
        "A_salmonicida": PALETTE["sky"],
    }
    for patho, grp in tails.groupby("target_pathogen"):
        ax_d.scatter(grp["muH_18"], grp["oracle_pred_mic_uM"], s=17, alpha=0.82,
                     color=path_cols.get(patho, PALETTE["gray"]), edgecolors="white", linewidths=0.3,
                     label=patho.replace("_", ". "))
    ax_d.axhline(16.0, color=PALETTE["red"], linestyle="--", linewidth=0.95)
    ax_d.text(0.98, 19.0, "Active ≤ 16 μM", fontsize=5.9, color=PALETTE["red"], fontweight="bold", ha="right")
    ax_d.set_yscale("log")
    ax_d.set_xlim(0.05, 1.03)
    ax_d.set_ylim(0.55, 160)
    ax_d.set_xlabel("Hydrophobic Moment (μH, 18-aa Helix)", fontsize=7.4)
    ax_d.set_ylabel("Oracle Predicted MIC (μM, log)", fontsize=7.6)
    ax_d.set_title("MetaPrefix De Novo Tails (N = 144)", fontsize=8.0, pad=5)
    ax_d.text(0.97, 0.96, "81.9% ≤ 16 μM\nMean Q = +6.47\n100% < 40% ID",
              transform=ax_d.transAxes, ha="right", va="top", fontsize=5.9,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAFAFA", edgecolor="#CCCCCC", lw=0.6))
    ax_d.legend(loc="lower left", fontsize=5.3, ncol=2, columnspacing=0.5, handletextpad=0.15,
                markerscale=0.85, borderpad=0.3)

    save_jcim_figure(fig, FIG_DIR / "Figure2_Tier1_Decay_and_Tier2_RoleDecoupling", exact_inches=(7.0, 4.90))


def make_fig4() -> None:
    """Figure 4 (7.00 x 3.85 in): Quantum-Mechanical Calibration (27 ORCA r2SCAN-3c vs GFN2-xTB)."""
    apply_jcim_style()
    orca = pd.read_parquet(ROOT / "results/f4_f6_full/f6_full_orca_dft.parquet")
    xtb = pd.read_parquet(ROOT / "results/f4_f6_full/f6_full_xtb_metrics.parquet")

    fig = plt.figure(figsize=(7.0, 3.85))
    gs = GridSpec(1, 3, width_ratios=[1.28, 1.05, 0.96], wspace=0.38, left=0.08, right=0.97, top=0.87, bottom=0.16)

    # Panel (a): 27-Complex GFN2-xTB vs ORCA r2SCAN-3c CPCM(Water) Scatter
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "(a)", x=-0.20, y=1.06)
    e_style = {
        "P00720": ("T4 Endolysin (n=13)", PALETTE["blue"], "o"),
        "P00698": ("HEWL (n=9)", PALETTE["vermilion"], "s"),
        "P61626": ("Human Lyso. (n=5)", PALETTE["green"], "^"),
    }
    for uid, (lbl, col, mk) in e_style.items():
        sub = orca[orca["uniprot_id"] == uid]
        ax_a.scatter(sub["dE_orca_r2scan3c_kcal"], sub["dE_xtb_best_kcal"], s=30, color=col, marker=mk,
                     edgecolors="#222222", linewidths=0.45, alpha=0.9, label=lbl, zorder=4)
    lims = [31, 61]
    ax_a.plot(lims, lims, "--", color="#999999", lw=0.9, label="y = x")
    m_sl, b_ic = np.polyfit(orca["dE_orca_r2scan3c_kcal"], orca["dE_xtb_best_kcal"], 1)
    xs = np.linspace(32, 59, 50)
    ax_a.plot(xs, m_sl * xs + b_ic, "-", color=PALETTE["charcoal"], lw=1.1, alpha=0.8)

    # Carefully placed non-overlapping landmark annotations
    for cid, tag, tx, ty in [
        ("FEAB_MUT_P00698_A49L_M4_ColdPasteur", "HEWL A31L\n(39.8)", 32.0, 37.0),
        ("FEAB_WT_P00720_M0_Buffer", "T4L WT M0", 33.0, 46.8),
        ("FEAB_WT_P00698_M4_ColdPasteur", "HEWL WT M4", 41.8, 42.3),
    ]:
        hit = orca[orca["case_id"] == cid]
        if len(hit):
            r = hit.iloc[0]
            ax_a.annotate(tag, xy=(r["dE_orca_r2scan3c_kcal"], r["dE_xtb_best_kcal"]),
                          xytext=(tx, ty), fontsize=5.8, fontweight="bold", color="#222222",
                          arrowprops=dict(arrowstyle="->", color="#555555", lw=0.75))

    ax_a.text(0.03, 0.97, "N = 27 (3 Enzymes)\nSpearman ρ = 0.473 (p=0.013)\nPearson r = 0.536 (p=0.004)\nRel. ΔΔE‡ MAE = 4.71 kcal/mol",
              transform=ax_a.transAxes, va="top", ha="left", fontsize=5.25,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="#FAFAFA", edgecolor="#CCCCCC", lw=0.6))
    ax_a.set_xlim(30.5, 61.5)
    ax_a.set_ylim(33.5, 63.0)
    ax_a.set_xlabel("ORCA 5.0.4 r2SCAN-3c ΔE‡ (kcal/mol)", fontsize=7.3)
    ax_a.set_ylabel("GFN2-xTB ALPB ΔE‡ (kcal/mol)", fontsize=7.3)
    ax_a.set_title("xTB vs DFT Calibration (27 Clusters)", fontsize=7.9, pad=5)
    ax_a.legend(loc="lower right", fontsize=5.3, handletextpad=0.25, borderpad=0.25)

    # Panel (b): 92-Complex Apparent Barrier Decomposition
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "(b)", x=-0.22, y=1.06)
    groups = [
        ("P00720", "M0_Buffer", "T4L\nM0"),
        ("P00720", "M1_AcidJuice", "T4L\nM1"),
        ("P00698", "M0_Buffer", "HEWL\nM0"),
        ("P00698", "M1_AcidJuice", "HEWL\nM1"),
        ("P00698", "M4_ColdPasteur", "HEWL\nM4"),
        ("P61626", "M0_Buffer", "HLY\nM0"),
        ("P61626", "M1_AcidJuice", "HLY\nM1"),
    ]
    g_lbls, dE_m, dE_s, dp_m = [], [], [], []
    for uid, mid, gl in groups:
        sub = xtb[(xtb["uniprot_id"] == uid) & (xtb["matrix_id"] == mid)]
        if len(sub):
            g_lbls.append(gl)
            dE_m.append(float(sub["xtb_dE_mean_kcal"].mean()))
            dE_s.append(float(sub["xtb_dE_mean_kcal"].std(ddof=1)) if len(sub) > 1 else 0.0)
            dp_m.append(float(sub["propka_dG_prot_cost_kcal"].mean()))
    xb = np.arange(len(g_lbls))
    ax_b.bar(xb, dE_m, width=0.58, color=PALETTE["blue"], edgecolor="#222222", lw=0.45, label="Intrinsic ΔE‡ (xTB)")
    ax_b.bar(xb, dp_m, bottom=dE_m, width=0.58, color=PALETTE["amber"], edgecolor="#222222", lw=0.45,
             yerr=dE_s, capsize=2.0, error_kw={"lw": 0.75}, label="PROPKA ΔG_prot(pH)")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(g_lbls, fontsize=5.2)
    ax_b.set_ylabel("Apparent Barrier (kcal/mol)", fontsize=7.3)
    ax_b.set_ylim(0, 66)
    ax_b.set_title("92-Complex QM + pH Cost Profile", fontsize=7.9, pad=5)
    ax_b.legend(loc="lower center", fontsize=5.5, borderpad=0.25)

    # Panel (c): Residual Distribution
    ax_c = fig.add_subplot(gs[0, 2])
    add_panel_label(ax_c, "(c)", x=-0.24, y=1.06)
    resid = orca["dE_orca_r2scan3c_kcal"] - orca["dE_xtb_best_kcal"]
    ax_c.hist(resid, bins=8, color=PALETTE["purple"], edgecolor="#222222", alpha=0.82, linewidth=0.55)
    ax_c.axvline(0.0, color="#222222", linestyle="--", lw=0.9)
    ax_c.axvline(float(resid.mean()), color=PALETTE["vermilion"], linestyle="-", lw=1.4,
                 label=f"Bias = {resid.mean():+.1f}")
    ax_c.text(0.04, 0.96, f"Raw MAE = {np.abs(resid).mean():.2f}\nRel. MAE = 4.71\nSD = {resid.std(ddof=1):.2f} kcal/mol\n→ Coarse Gate Only",
              transform=ax_c.transAxes, va="top", ha="left", fontsize=5.6,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF9EE", edgecolor=PALETTE["amber"], lw=0.7))
    ax_c.set_xlabel("ΔE‡(ORCA) − ΔE‡(xTB) (kcal/mol)", fontsize=6.9)
    ax_c.set_ylim(0, 6.2)
    ax_c.set_ylabel("Complex Count (N = 27)", fontsize=7.3)
    ax_c.set_title("xTB-to-DFT Residual Bias", fontsize=7.9, pad=5)
    ax_c.legend(loc="lower right", fontsize=5.6, borderpad=0.25)

    save_jcim_figure(fig, FIG_DIR / "Figure4_QM_xTB_ORCA_Calibration", exact_inches=(7.0, 3.85))


def make_fig5() -> None:
    """Figure 5 (7.00 x 4.90 in): F7 Fixed-Budget AgentBench — A0–A3, 0% Dead FPR, Scaling & Per-Task NDCG."""
    apply_jcim_style()
    g4 = json.loads((ROOT / "results/f7_agent/gate4_summary.json").read_text())
    f7 = pd.read_parquet(ROOT / "results/f7_agent/f7_benchmark_results.parquet")

    fig = plt.figure(figsize=(7.0, 4.90))
    gs = GridSpec(2, 2, hspace=0.45, wspace=0.40, left=0.09, right=0.92, top=0.92, bottom=0.10)

    agents = ["A0_SeqPLM", "A1_StabilityArc_Only", "A2_StaticPipe", "A3_FoodEnzyAgent"]
    a_short = ["A0\nSeqPLM", "A1\nStabArc", "A2\nStaticPipe", "A3\nFoodEnzy"]

    # Panel (a): B2_Med_2x Functional NDCG@10 & Hit@10
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "(a)", x=-0.18, y=1.06)
    b2 = g4["summary_by_budget"]["B2_Med_2x"]
    ndcgs = [b2[a]["mean_ndcg10_functional"] for a in agents]
    hits = [b2[a]["mean_functional_hit_at_10"] for a in agents]
    xa = np.arange(len(agents))
    w = 0.34
    b_n = ax_a.bar(xa - w / 2, ndcgs, width=w, color=PALETTE["blue"], edgecolor="#222222", lw=0.5, label="Functional NDCG@10")
    b_h = ax_a.bar(xa + w / 2, hits, width=w, color=PALETTE["green"], edgecolor="#222222", lw=0.5, label="Functional Hit@10")
    for rect, v in zip(b_n, ndcgs):
        ax_a.text(rect.get_x() + rect.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    for rect, v in zip(b_h, hits):
        ax_a.text(rect.get_x() + rect.get_width() * 0.56, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(a_short, fontsize=6.8)
    ax_a.set_ylim(0, 1.16)
    ax_a.set_ylabel("6-Task Mean Score (B2)", fontsize=7.5)
    ax_a.set_title("Functional Ranking Under Fixed Budget", fontsize=8.0, pad=5)
    ax_a.legend(loc="upper center", fontsize=6.0, ncol=2, handlelength=0.9, columnspacing=0.6, borderpad=0.3)

    # Panel (b): Dead-Catalyst & NAC-Fail False-Positive Rate Elimination
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "(b)", x=-0.19, y=1.06)
    dead_hewl = [100 * b2[a]["t2_hewl_acid_dead_fpr10"] for a in agents]
    nac_mean = [100 * b2[a]["mean_nac_fail_fpr_at_10"] for a in agents]
    dead_mean = [100 * b2[a]["mean_dead_catalyst_fpr_at_10"] for a in agents]
    w2 = 0.25
    ax_b.bar(xa - w2, dead_hewl, width=w2, color=PALETTE["red"], edgecolor="#222222", lw=0.45, label="HEWL Acid Dead FPR@10")
    ax_b.bar(xa, nac_mean, width=w2, color=PALETTE["vermilion"], edgecolor="#222222", lw=0.45, label="6-Task Mean NAC-Fail FPR")
    ax_b.bar(xa + w2, dead_mean, width=w2, color=PALETTE["amber"], edgecolor="#222222", lw=0.45, label="6-Task Mean Dead FPR")
    for xi, v in enumerate(dead_hewl):
        ax_b.text(xi - w2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.2,
                  fontweight="bold", color=PALETTE["green"] if v == 0 else PALETTE["red"])
    ax_b.annotate("0.0% Dead &\n0.0% NAC-Fail!", xy=(3.0, 2.5), xytext=(2.85, 34),
                  fontsize=6.0, fontweight="bold", color=PALETTE["green"], ha="center",
                  arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.0))
    ax_b.set_xticks(xa)
    ax_b.set_xticklabels(a_short, fontsize=6.8)
    ax_b.set_ylim(0, 74)
    ax_b.set_ylabel("False-Positive Rate in Top-10 (%)", fontsize=7.5)
    ax_b.set_title("Catalytic-Loss False-Positive Elimination", fontsize=8.0, pad=5)
    ax_b.legend(loc="upper right", fontsize=5.6, borderpad=0.25)

    # Panel (c): Budget Scaling on T5 Cross-Enzyme Acid-Shift
    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "(c)", x=-0.18, y=1.06)
    tiers = ["B1_Low_1x", "B2_Med_2x", "B3_High_4x"]
    t_lbls = ["1×", "2×", "4×"]
    a3_gpu = [g4["summary_by_budget"][t]["A3_FoodEnzyAgent"]["total_gpu_hours_6tasks"] for t in tiers]
    a3_rho = [float(f7[(f7["budget_tier"] == t) & (f7["agent"] == "A3_FoodEnzyAgent") & (f7["task"] == "T5_CrossEnzyme_AcidShift79")]["pair_shift_spearman"].iloc[0]) for t in tiers]
    a2_gpu = [g4["summary_by_budget"][t]["A2_StaticPipe"]["total_gpu_hours_6tasks"] for t in tiers]
    a2_rho = [float(f7[(f7["budget_tier"] == t) & (f7["agent"] == "A2_StaticPipe") & (f7["task"] == "T5_CrossEnzyme_AcidShift79")]["pair_shift_spearman"].iloc[0]) for t in tiers]
    ax_c.plot(a3_gpu, a3_rho, "-o", color=PALETTE["green"], lw=1.5, ms=5.0, label="A3 FoodEnzyAgent")
    ax_c.plot(a2_gpu, a2_rho, "-s", color=PALETTE["amber"], lw=1.4, ms=4.8, label="A2 StaticPipe")
    ax_c.scatter([0.0], [0.0], color=PALETTE["gray"], marker="^", s=38, zorder=5, label="A0 SeqPLM (0 shift)")
    for gx, gy, tl in zip(a3_gpu, a3_rho, t_lbls):
        if tl == "4×":
            ax_c.annotate("4× (5/8 flips)", xy=(gx, gy), xytext=(gx - 1.2, gy + 0.045),
                          ha="right", fontsize=6.0, fontweight="bold", color=PALETTE["green"])
        else:
            ax_c.annotate(tl, xy=(gx, gy), xytext=(gx + 0.45, gy + 0.02),
                          fontsize=6.1, fontweight="bold", color=PALETTE["green"])
    ax_c.axhline(0.0, color="#AAAAAA", linestyle="--", lw=0.7)
    ax_c.set_xlim(-0.8, 17.5)
    ax_c.set_ylim(-0.04, 0.44)
    ax_c.set_xlabel("Total GPU-Hours Charged (6 Tasks)", fontsize=7.4)
    ax_c.set_ylabel("T5 Acid-Shift ρ (79 Pairs)", fontsize=7.5)
    ax_c.set_title("Budget Scaling: Acid-Shift Tracking (T5)", fontsize=8.0, pad=5)
    ax_c.legend(loc="upper left", fontsize=5.8, borderpad=0.25)

    # Panel (d): Per-Task Functional NDCG@10 Heatmap (with room on right for colorbar!)
    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "(d)", x=-0.27, y=1.06)
    sub_b2 = f7[f7["budget_tier"] == "B2_Med_2x"]
    t_order = [
        ("T1_T4L_AcidJuice", "T1 T4L Acid"),
        ("T2_HEWL_AcidBeverage", "T2 HEWL Acid"),
        ("T3_HEWL_ColdPasteur65C", "T3 HEWL 65°C"),
        ("T4_HumanLyso_AcidJuice", "T4 HLY Acid"),
        ("T5_CrossEnzyme_AcidShift79", "T5 79-Pair"),
        ("T6_Global340_FunctionalTop10", "T6 Global 340"),
    ]
    mat = np.zeros((len(t_order), len(agents)))
    for ti, (tk, _) in enumerate(t_order):
        for ai, ag in enumerate(agents):
            mat[ti, ai] = float(sub_b2[(sub_b2["task"] == tk) & (sub_b2["agent"] == ag)]["ndcg10_functional"].iloc[0])
    im = ax_d.imshow(mat, cmap="YlGnBu", vmin=0.30, vmax=0.95, aspect="auto")
    ax_d.set_xticks(np.arange(len(agents)))
    ax_d.set_xticklabels(["A0", "A1", "A2", "A3"], fontsize=7.0, fontweight="bold")
    ax_d.set_yticks(np.arange(len(t_order)))
    ax_d.set_yticklabels([lbl for _, lbl in t_order], fontsize=6.3)
    for ti in range(len(t_order)):
        best_j = int(np.argmax(mat[ti]))
        for ai in range(len(agents)):
            val = mat[ti, ai]
            txt_col = "white" if val > 0.72 else "#111111"
            ax_d.text(ai, ti, f"{val:.3f}", ha="center", va="center", fontsize=6.1,
                      fontweight="bold" if ai == best_j else "normal", color=txt_col)
    cax = fig.add_axes([0.932, 0.10, 0.015, 0.34])
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=6.0)
    cbar.set_label("NDCG@10", fontsize=6.5)
    ax_d.set_title("Per-Task Functional NDCG@10 (B2)", fontsize=8.0, pad=5)

    save_jcim_figure(fig, FIG_DIR / "Figure5_AgentBench_FixedBudget_F7", exact_inches=(7.0, 4.90))


def make_fig_s1() -> None:
    """Supporting Figure S1 (7.00 x 3.70 in): Layer A ProteinGym DMS + Tier-2 LOMO Acid Few-Shot."""
    apply_jcim_style()
    f2_m = json.loads((ROOT / "results/f2_tier1/f2_verified_metrics.json").read_text())
    g2 = json.loads((ROOT / "results/f3_tier2/gate2_summary.json").read_text())

    fig = plt.figure(figsize=(7.0, 3.70))
    gs = GridSpec(1, 2, width_ratios=[1.48, 1.0], wspace=0.34, left=0.08, right=0.98, top=0.87, bottom=0.23)

    # Panel (a): Layer A 10 ProteinGym DMS assays
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "(a)", x=-0.13, y=1.06)
    dms_items = list(f2_m["layer_a_per_dms"].items())
    dms_items.sort(key=lambda kv: (kv[1]["stabilityarc_in_train"], -kv[1]["tier1_consensus_all"]["spearman"]))
    short_map = {
        "BLAT_ECOLX_Firnberg_2014": "BLAT (F14)",
        "BLAT_ECOLX_Jacquier_2013": "BLAT (J13)",
        "A4GRB6_PSEAI_Chen_2020": "A4GRB6",
        "Q59976_STRSQ_Romero_2015": "Q59976",
        "AMIE_PSEAE_Wrenbeck_2017": "AMIE",
        "Q837P4_ENTFA_Meier_2023": "Q837P4",
        "A0A247D711_LISMN_Stadelmann_2021": "A0A247",
        "VRPI_BPT7_Tsuboyama_2023_2WNM": "VRPI*",
        "VG08_BPP22_Tsuboyama_2023_2GP8": "VG08*",
        "ESTA_BACSU_Nutschel_2020": "ESTA*",
    }
    names = [short_map.get(k, k.split("_")[0]) for k, _ in dms_items]
    x = np.arange(len(names))
    w = 0.25
    ax_a.bar(x - w, [v["esm2_t33_llr"]["spearman"] for _, v in dms_items], width=w, color=PALETTE["sky"], label="ESM2-T33")
    ax_a.bar(x, [v["esmc_600m_llr"]["spearman"] for _, v in dms_items], width=w, color=PALETTE["blue"], label="ESMC-600M")
    ax_a.bar(x + w, [v["tier1_consensus_all"]["spearman"] for _, v in dms_items], width=w, color=PALETTE["green"], label="Tier-1 Consensus")
    ax_a.axvline(6.5, color="#888888", linestyle="--", lw=0.8)
    ax_a.text(3.0, 0.87, "7 External Unseen\n(Mean ρ = 0.605)", ha="center", va="top", fontsize=6.0, color="#333333")
    ax_a.text(8.0, 0.91, "3 In-Train*\n(StabArc)", ha="center", va="top", fontsize=6.0, color=PALETTE["vermilion"])
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(names, rotation=32, ha="right", fontsize=6.2)
    ax_a.set_ylabel("Spearman ρ", fontsize=7.5)
    ax_a.set_ylim(0, 1.05)
    ax_a.set_title("Layer A ProteinGym DMS (* = In StabilityArc Train)", fontsize=7.9, pad=5)
    ax_a.legend(loc="upper center", fontsize=5.8, ncol=3, columnspacing=0.6, handlelength=0.9, borderpad=0.25)

    # Panel (b): Tier-2 LOMO Unseen M1_AcidJuice Few-Shot Adaptation
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "(b)", x=-0.20, y=1.06)
    lomo = g2["lomo_acid_fewshot_summary"]
    ks = [5, 10, 20]
    style_map = [
        ("LOMO_ZeroShot_StabArc", "Zero-Shot StabilityArc", PALETTE["green"], "o", "--"),
        ("LOMO_Ridge_PLM", "Few-Shot Ridge-PLM", PALETTE["blue"], "s", "-"),
        ("LOMO_Kermut_StabArcGP", "Kermut StabArc + GP", PALETTE["vermilion"], "^", "-"),
    ]
    for mk, lbl, col, mkr, ls in style_map:
        ys = [float(lomo[f"K{k}"][mk]) for k in ks]
        ax_b.plot(ks, ys, marker=mkr, linestyle=ls, color=col, lw=1.4, ms=4.8, label=lbl)
    ax_b.set_xticks(ks)
    ax_b.set_xticklabels(["K = 5", "K = 10", "K = 20"], fontsize=7.0)
    ax_b.set_xlabel("Acid-Juice Support Size (LOMO)", fontsize=7.4)
    ax_b.set_ylabel("Spearman ρ on Unseen M1_AcidJuice", fontsize=7.4)
    ax_b.set_ylim(0.28, 0.67)
    ax_b.set_title("Tier-2 LOMO Acid-Matrix Adaptation", fontsize=7.9, pad=5)
    ax_b.legend(loc="lower right", fontsize=5.8, borderpad=0.3)

    save_jcim_figure(fig, FIG_DIR / "FigureS1_LayerA_DMS_and_LOMO", exact_inches=(7.0, 3.70))


if __name__ == "__main__":
    make_toc_graphic()
    make_fig1()
    make_fig2()
    make_fig4()
    make_fig5()
    make_fig_s1()
    print("[batch1-v2] ALL 6 JCIM figures regenerated cleanly at exact ACS dimensions!")
