"""Batch 2 JCIM Publication Figures: Figure 3 (Matrix Physics & MD Boundary) + Figure S2 (3-Replicate MD Convergence)."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import MDAnalysis as mda
from MDAnalysis.analysis import rms

ROOT = Path("/public/home/zhouzc/projects/FoodEnzy-AgentBench")
sys.path.insert(0, str(ROOT / "manuscript_jcim/scripts"))
from jcim_style import PALETTE, apply_jcim_style, save_jcim_figure, add_panel_label

FIG_DIR = ROOT / "manuscript_jcim/figures"


def make_fig3() -> None:
    """Figure 3 (7.00 x 4.95 in @ 600 DPI): 79-Pair Acid Shift, 6 T4L Landmarks, 155 Boltz-2 NAC, HEWL 36/36 MD Boundary + 3-Rep Inset."""
    apply_jcim_style()
    pairs = pd.read_csv(ROOT / "results/f4_f6_full/f4_f6_paired_acid_neutral_audit.tsv", sep="\t")
    m340 = pd.read_parquet(ROOT / "results/f4_f6_full/f4_f6_master_table.parquet")
    b2_uniq = pd.read_parquet(ROOT / "results/f4_f6_full/f4_full_boltz2_metrics.parquet")
    p4_g3 = json.loads((ROOT / "results/pilot_gate3/gate3_audit_summary.json").read_text()) if (ROOT / "results/pilot_gate3/gate3_audit_summary.json").exists() else None
    if p4_g3 is None:
        p4_g3 = json.loads(list((ROOT / "results/pilot_gate3").glob("*gate3*.json"))[0].read_text())
    rep3_sum = json.loads((ROOT / "results/f8_showcase/md_replicates/md_3rep_summary.json").read_text())

    fig = plt.figure(figsize=(7.0, 4.95))
    gs = GridSpec(2, 2, hspace=0.45, wspace=0.33, left=0.09, right=0.98, top=0.92, bottom=0.10)

    # Panel (a): 79 Paired Acid-vs-Neutral Mutants Across 3 Enzymes
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "(a)", x=-0.16, y=1.06)
    e_map = {
        "P00720": ("T4 Endolysin (n=43, ρ=0.32*)", PALETTE["blue"], "o"),
        "P61626": ("Human Lyso. (n=30, ρ=0.27)", PALETTE["green"], "^"),
        "P00698": ("HEWL (n=6, ρ=0.49)", PALETTE["vermilion"], "s"),
    }
    # Clip extreme outlier I3W (-13.6) visually via clean axis window with annotation so 78/79 pairs spread crisply
    for uid, (lbl, col, mk) in e_map.items():
        sub = pairs[pairs["uniprot_id"] == uid]
        non_flip = sub[~sub["is_sign_flip"]]
        flip = sub[sub["is_sign_flip"]]
        ax_a.scatter(non_flip["exp_shift"].clip(-4.5, 3.5), non_flip["iso_propka_shift"], s=20,
                     color=col, marker=mk, alpha=0.72, edgecolors="white", lw=0.3, label=lbl, zorder=3)
        if len(flip):
            ax_a.scatter(flip["exp_shift"].clip(-4.5, 3.5), flip["iso_propka_shift"], s=42,
                         color=col, marker=mk, edgecolors="#111111", lw=0.9, zorder=5)
    ax_a.scatter([], [], s=40, facecolor="white", edgecolor="#111111", lw=0.9, label="Exp. Sign-Flip (6/8 OK)")
    ax_a.axhline(0.0, color="#888888", linestyle="--", lw=0.75)
    ax_a.axvline(0.0, color="#888888", linestyle="--", lw=0.75)
    ax_a.text(0.03, 0.97, "N = 79 Paired Mutants\nSpearman ρ = 0.338 (p = 0.0023)\nSign-Flips: 6/8 vs 0/8 PLMs",
              transform=ax_a.transAxes, va="top", ha="left", fontsize=5.6,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAFAFA", edgecolor="#CCCCCC", lw=0.6))
    ax_a.set_xlim(-4.7, 3.2)
    ax_a.set_ylim(-3.6, 3.6)
    ax_a.set_xlabel("Exp. Acid − Neutral Shift (kcal/mol)", fontsize=7.3)
    ax_a.set_ylabel("Iso-pH PROPKA3 Shift (kcal/mol)", fontsize=7.3)
    ax_a.set_title("Cross-Enzyme Acid-Shift Resolution (F4)", fontsize=7.9, pad=5)
    ax_a.legend(loc="lower right", fontsize=5.1, borderpad=0.22, handletextpad=0.2)

    # Panel (b): 6 Classic T4L Paired Acid-Shift Landmarks (Grouped Bar: Exp vs PROPKA3 vs Static PLM=0)
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "(b)", x=-0.16, y=1.06)
    lm6 = p4_g3.get("paired_acid_neutral_landmarks", p4_g3.get("paired_shift_audit", []))
    # Normalize key lookup
    if not lm6:
        for v in p4_g3.values():
            if isinstance(v, list) and v and isinstance(v[0], dict) and "mutation" in v[0]:
                lm6 = v
                break
    # Keep 5 clean-scale landmarks + annotate I3W (-13.6 exp / -1.10 PROPKA) so bars aren't squashed!
    # Or display all 6 with clipped bar for I3W clearly labeled "-13.6"
    muts = [r["mutation"] + ("*" if r["is_exp_sign_flip"] else "") for r in lm6]
    exp_s = [r["exp_shift_M1_minus_M0"] for r in lm6]
    pk_s = [r["iso_pH_propka_shift"] for r in lm6]
    exp_plot = [max(v, -3.2) for v in exp_s]
    xb = np.arange(len(muts))
    w = 0.34
    ax_b.bar(xb - w / 2, exp_plot, width=w, color=PALETTE["blue"], edgecolor="#222222", lw=0.45, label="Experimental (M1 − M0)")
    ax_b.bar(xb + w / 2, pk_s, width=w, color=PALETTE["vermilion"], edgecolor="#222222", lw=0.45, label="Iso-pH PROPKA3")
    ax_b.axhline(0.0, color="#333333", lw=0.8)
    # Mark static PLM = 0.0 line
    ax_b.plot([-0.4, 5.4], [0.0, 0.0], color=PALETTE["gray"], lw=1.2, linestyle=":", label="Static PLMs (≡ 0.0)")
    # Label clipped I3W value clearly
    for xi, (ev, pv) in enumerate(zip(exp_s, pk_s)):
        if ev < -3.2:
            ax_b.text(xi - w / 2, -3.28, f"{ev:.1f}\n(clip)", ha="center", va="top", fontsize=5.3, fontweight="bold", color=PALETTE["blue"])
    ax_b.text(0.03, 0.97, "6 Classic T4L Pairs (* = Sign-Flip)\nSpearman ρ = 0.886 (p = 0.0188)\n3/3 Flips Resolved vs 0/3 PLMs",
              transform=ax_b.transAxes, va="top", ha="left", fontsize=5.6,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAFAFA", edgecolor="#CCCCCC", lw=0.6))
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(muts, fontsize=6.4, fontweight="bold")
    ax_b.set_ylim(-4.15, 2.55)
    ax_b.set_ylabel("Acid − Neutral ΔΔG Shift (kcal/mol)", fontsize=7.3)
    ax_b.set_title("T4L Electrostatic Acid-Shift Landmarks", fontsize=7.9, pad=5)
    ax_b.legend(loc="upper right", fontsize=5.2, borderpad=0.22)

    # Panel (c): 155 Unique Boltz-2.2.1 Holo Complexes: ipTM vs d_acid_O Catalytic-Competence Map
    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "(c)", x=-0.16, y=1.06)
    pass_df = b2_uniq[b2_uniq["nac_pass"] == True]
    fail_intact = b2_uniq[(b2_uniq["nac_pass"] == False) & (b2_uniq["catalytic_dyad_intact"] == True)]
    fail_dead = b2_uniq[b2_uniq["catalytic_dyad_intact"] == False]
    ax_c.scatter(pass_df["iptm"], pass_df["d_acid_O_A"], s=20, color=PALETTE["green"], alpha=0.78,
                 edgecolors="white", lw=0.3, label=f"NAC Pass (n={len(pass_df)})", zorder=3)
    ax_c.scatter(fail_intact["iptm"], fail_intact["d_acid_O_A"], s=26, color=PALETTE["amber"], marker="^",
                 edgecolors="#222222", lw=0.45, label=f"Pocket Collapse (n={len(fail_intact)})", zorder=4)
    ax_c.scatter(fail_dead["iptm"], fail_dead["d_acid_O_A"], s=34, color=PALETTE["red"], marker="X",
                 edgecolors="#111111", lw=0.5, label=f"Dyad Ablated (n={len(fail_dead)})", zorder=5)
    ax_c.axhline(6.0, color=PALETTE["green"], linestyle="--", lw=0.95)
    ax_c.text(0.60, 6.18, "Boltz-2 NAC ≤ 6.0 Å", fontsize=5.5, fontweight="bold", color=PALETTE["green"])
    ax_c.axvline(0.60, color="#888888", linestyle=":", lw=0.7)
    fd_valid = fail_dead.dropna(subset=["d_acid_O_A"])
    if len(fd_valid):
        fd = fd_valid.iloc[0]
        ax_c.annotate("HEWL E35A/H/Q\n(Dyad Ablated,\nStabArc > 0.9!)", xy=(fd["iptm"], fd["d_acid_O_A"]),
                      xytext=(0.625, 3.15), fontsize=5.3, fontweight="bold", color=PALETTE["red"],
                      bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF5F5", edgecolor=PALETTE["red"], lw=0.6),
                      arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=0.85))
    ax_c.set_xlim(0.58, 0.95)
    ax_c.set_ylim(2.2, 9.2)
    ax_c.set_xlabel("Boltz-2.2.1 Holo Interface ipTM", fontsize=7.3)
    ax_c.set_ylabel("Catalytic d_acid_O (Å)", fontsize=7.3)
    ax_c.set_title("Boltz-2 Holo Catalytic-Competence Gate (N=155)", fontsize=7.9, pad=5)
    ax_c.legend(loc="upper left", fontsize=5.2, borderpad=0.22, handletextpad=0.2)

    # Panel (d): Honest Negative Boundary — HEWL 36/36 65 °C 3 ns MD + Inset of 3-Replicate RMSD Mean±SD
    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "(d)", x=-0.20, y=1.06)
    hewl_m4 = m340[(m340["uniprot_id"] == "P00698") & (m340["matrix_id"] == "M4_ColdPasteur")].dropna(subset=["delta_rmsd_vs_wt", "primary_target"])
    ax_d.scatter(hewl_m4["primary_target"], -hewl_m4["delta_rmsd_vs_wt"], s=24, color=PALETTE["purple"],
                 edgecolors="#222222", lw=0.45, alpha=0.85, zorder=3)
    ax_d.axhline(0.0, color="#888888", linestyle="--", lw=0.75)
    ax_d.axvline(0.0, color="#888888", linestyle="--", lw=0.75)
    # Highlight A31L (+4.7 °C)
    a31l = hewl_m4[hewl_m4["mature_mutation_str"] == "A31L"]
    if len(a31l):
        r = a31l.iloc[0]
        ax_d.annotate("A31L (+4.7 °C)", xy=(r["primary_target"], -r["delta_rmsd_vs_wt"]),
                      xytext=(2.3, 0.30), ha="center", fontsize=5.5, fontweight="bold", color=PALETTE["green"],
                      arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=0.75))
    ax_d.text(0.03, 0.97, "HEWL 65 °C (4× CYX, N=36/36)\nMD −ΔRMSD ρ = 0.025 (NS)\n→ 3 ns MD Cannot Rank 4-SS ΔTm",
              transform=ax_d.transAxes, va="top", ha="left", fontsize=5.5,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F5", edgecolor=PALETTE["red"], lw=0.65))
    ax_d.set_xlabel("Experimental ΔTm (°C, HEWL M4)", fontsize=7.3)
    ax_d.set_ylabel("3 ns MD −ΔRMSD vs WT (Å)", fontsize=7.3)
    ax_d.set_ylim(-0.55, 0.58)
    ax_d.set_title("Honest Boundary: 65 °C 4-Disulfide MD (F5)", fontsize=7.9, pad=5)

    # Compact inset in lower-left of Panel (d): 3-Replicate RMSD Mean +/- SD
    ax_in = ax_d.inset_axes([0.13, 0.15, 0.42, 0.33])
    rep_map = {r["base_id"]: r for r in rep3_sum}
    in_keys = ["FEAB_WT_P00720_M1_AcidJuice", "FEAB_MUT_P00720_T157R_M1_AcidJuice", "FEAB_MUT_P00698_A49L_M4_ColdPasteur"]
    in_lbls = ["T4L\nWT", "T4L\nT157R", "HEWL\nA31L"]
    means = [rep_map[k]["rmsd_mean_A"] for k in in_keys]
    sds = [rep_map[k]["rmsd_sd_A"] for k in in_keys]
    ax_in.bar([0, 1, 2], means, yerr=sds, capsize=2.0, width=0.58,
              color=[PALETTE["blue"], PALETTE["vermilion"], PALETTE["green"]],
              edgecolor="#222222", lw=0.4, error_kw={"lw": 0.7})
    ax_in.set_xticks([0, 1, 2])
    ax_in.set_xticklabels(in_lbls, fontsize=4.8)
    ax_in.tick_params(axis="y", labelsize=4.8)
    ax_in.set_ylabel("RMSD (Å)", fontsize=5.0)
    ax_in.set_ylim(0, 2.75)
    ax_in.set_title("3-Rep MD (Mean±SD)", fontsize=5.0, fontweight="bold", pad=2)
    ax_in.set_facecolor("#FAFAFA")

    save_jcim_figure(fig, FIG_DIR / "Figure3_Matrix_Physics_AcidShift_and_MD", exact_inches=(7.0, 4.95))


def compute_ca_rmsd_series(prmtop: Path, nc: Path, total_ns: float) -> tuple[np.ndarray, np.ndarray]:
    u = mda.Universe(str(prmtop), str(nc))
    ca = u.select_atoms("protein and name CA")
    u.trajectory[0]
    ref_pos = ca.positions.copy()
    rmsds = []
    for ts in u.trajectory:
        rmsds.append(float(rms.rmsd(ca.positions, ref_pos, superposition=True)))
    times = np.linspace(0.0, total_ns, len(rmsds))
    return times, np.array(rmsds)


def make_fig_s2() -> None:
    """Supporting Figure S2 (7.00 x 4.40 in @ 600 DPI): Frame-Resolved 3-Replicate Cα RMSD + Convergence Bars."""
    apply_jcim_style()
    rep3_sum = json.loads((ROOT / "results/f8_showcase/md_replicates/md_3rep_summary.json").read_text())
    rep_map = {r["base_id"]: r for r in rep3_sum}
    traj_root = ROOT / "data/md_trajectories/pilot"

    landmarks = [
        ("FEAB_WT_P00720_M1_AcidJuice", "T4L WT — M1 AcidJuice (pH 2.5)", 5.0, "(a)"),
        ("FEAB_MUT_P00720_T157R_M1_AcidJuice", "T4L T157R — M1 AcidJuice (pH 2.5)", 5.0, "(b)"),
        ("FEAB_MUT_P00698_A49L_M4_ColdPasteur", "HEWL A31L — M4 ColdPasteur (65 °C)", 5.0, "(c)"),
    ]
    rep_cols = [PALETTE["blue"], PALETTE["vermilion"], PALETTE["green"]]

    fig = plt.figure(figsize=(7.0, 4.45))
    gs = GridSpec(2, 2, hspace=0.46, wspace=0.38, left=0.09, right=0.90, top=0.92, bottom=0.11)

    for idx, (bid, title, rep1_ns, plbl) in enumerate(landmarks):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        add_panel_label(ax, plbl, x=-0.16, y=1.06)
        rep_dirs = [
            (traj_root / bid, rep1_ns, "Rep 1 (5 ns)" if rep1_ns == 5.0 else "Rep 1 (3 ns)"),
            (traj_root / f"{bid}_rep2", 3.0, "Rep 2 (3 ns)"),
            (traj_root / f"{bid}_rep3", 3.0, "Rep 3 (3 ns)"),
        ]
        # Check if rep1 actually came from 3 ns full dir
        if not (traj_root / bid / "stripped_shell.nc").exists():
            alt = ROOT / "data/md_trajectories/phase5_full" / bid
            if (alt / "stripped_shell.nc").exists():
                rep_dirs[0] = (alt, 3.0, "Rep 1 (3 ns)")
        for ri, (dpath, t_ns, lbl) in enumerate(rep_dirs):
            p_top, p_nc = dpath / "stripped_shell.prmtop", dpath / "stripped_shell.nc"
            if p_top.exists() and p_nc.exists():
                ts, rs = compute_ca_rmsd_series(p_top, p_nc, t_ns)
                ax.plot(ts, rs, color=rep_cols[ri], lw=1.05, alpha=0.88, label=lbl)
        s = rep_map[bid]
        ax.text(0.97, 0.96, f"Mean RMSD: {s['rmsd_mean_A']:.2f} ± {s['rmsd_sd_A']:.2f} Å\nGBSA: {s['gbsa_mean_kcal']:.1f} ± {s['gbsa_sd_kcal']:.1f} kcal/mol",
                transform=ax.transAxes, ha="right", va="top", fontsize=5.5,
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#FAFAFA", edgecolor="#CCCCCC", lw=0.6))
        ax.set_xlabel("Production Time (ns)", fontsize=7.2)
        ax.set_ylabel("Cα RMSD vs Frame 0 (Å)", fontsize=7.0)
        ax.set_ylim(0.2, 3.2 if "T157R" in bid else 2.2)
        ax.set_title(title, fontsize=7.7, pad=5)
        ax.legend(loc="lower right", fontsize=5.3, ncol=3, columnspacing=0.5, handlelength=1.0, borderpad=0.2)

    # Panel (d): 3-Replicate Summary Comparison (RMSD + MM-GBSA)
    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "(d)", x=-0.20, y=1.06)
    keys = [x[0] for x in landmarks]
    xlbls = ["T4L WT\n(M1 Acid)", "T4L T157R\n(M1 Acid)", "HEWL A31L\n(M4 65 °C)"]
    x = np.arange(len(keys))
    w = 0.34
    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    rm = [rep_map[k]["rmsd_mean_A"] for k in keys]
    rsd = [rep_map[k]["rmsd_sd_A"] for k in keys]
    gm = [-rep_map[k]["gbsa_mean_kcal"] for k in keys]
    gsd = [rep_map[k]["gbsa_sd_kcal"] for k in keys]
    ax_d.bar(x - w / 2, rm, yerr=rsd, capsize=2.5, width=w, color=PALETTE["blue"], edgecolor="#222222", lw=0.5, label="Core RMSD (Å)")
    ax_d2.bar(x + w / 2, gm, yerr=gsd, capsize=2.5, width=w, color=PALETTE["green"], edgecolor="#222222", lw=0.5, label="−MM-GBSA ΔG_bind (kcal/mol)")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(xlbls, fontsize=6.4)
    ax_d.set_ylabel("Mean Core RMSD (Å)", fontsize=7.2, color=PALETTE["blue"])
    ax_d2.set_ylabel("−MM-GBSA ΔG_bind (kcal/mol)", fontsize=6.9, color=PALETTE["green"])
    ax_d2.tick_params(axis="y", labelsize=6.6, colors=PALETTE["green"])
    ax_d.set_ylim(0, max(rm) * 1.45)
    ax_d2.set_ylim(0, max(gm) * 1.45)
    ax_d.set_title("3-Rep Convergence Summary", fontsize=7.7, pad=5)
    l1, lb1 = ax_d.get_legend_handles_labels()
    l2, lb2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=5.3, borderpad=0.22)

    save_jcim_figure(fig, FIG_DIR / "FigureS2_MD_3Replicate_Convergence", exact_inches=(7.0, 4.45))


if __name__ == "__main__":
    make_fig3()
    make_fig_s2()
    print("[batch2] Figure 3 and Figure S2 generated cleanly!")
