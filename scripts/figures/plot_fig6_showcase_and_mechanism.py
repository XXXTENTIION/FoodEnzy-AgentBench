"""Figure 6 v3 (7.00 x 5.15 in @ 600 DPI): Case 2 Top-5 vs E35 Traps, Case 3 GSGSG vs (EAAAK)3
MSA-Backed Holo Chimera Audit, and Kabsch-Aligned 3D Distal-Lobe Mis-Docking."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from Bio.PDB import MMCIFParser

ROOT = Path("/public/home/zhouzc/projects/FoodEnzy-AgentBench")
sys.path.insert(0, str(ROOT / "manuscript_jcim/scripts"))
from jcim_style import PALETTE, apply_jcim_style, save_jcim_figure, add_panel_label

FIG_DIR = ROOT / "manuscript_jcim/figures"


def parse_cif_coords(cif_path: Path):
    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure("m", str(cif_path))
    model = next(struct.get_models())
    ca_coords, ca_resids, cat_coords, lig_coords = [], [], {}, []
    for chain in model:
        for res in chain:
            if res.id[0] == " ":
                if "CA" in res:
                    ca_coords.append(res["CA"].coord.copy())
                    ca_resids.append(res.id[1])
                if res.id[1] in (11, 20):
                    pts = [a.coord.copy() for a in res if a.element != "H"]
                    cat_coords[res.id[1]] = np.array(pts)
            else:
                for a in res:
                    if a.element != "H":
                        lig_coords.append(a.coord.copy())
    return np.array(ca_coords), np.array(ca_resids), cat_coords, np.array(lig_coords)


def kabsch_align(P: np.ndarray, Q: np.ndarray):
    t_p, t_q = P.mean(axis=0), Q.mean(axis=0)
    H = (P - t_p).T @ (Q - t_q)
    U, _, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt
    return R, t_p, t_q


def make_fig6() -> None:
    apply_jcim_style()
    c2_top = pd.read_csv(ROOT / "results/f8_showcase/case2_hewl_coldpasteur_top5.tsv", sep="\t")
    c2_veto = pd.read_csv(ROOT / "results/f8_showcase/case2_hewl_dead_catalyst_vetos.tsv", sep="\t")
    ch_gs = pd.read_parquet(ROOT / "results/f8_showcase/chimera_msa_holo/t4l_metaprefix_holo_chimeras.parquet")
    ch_ea = pd.DataFrame(json.loads((ROOT / "results/f8_showcase/chimera_eaaak3_holo/t4l_eaaak3_holo_chimeras.json").read_text()))
    f4_master = pd.read_parquet(ROOT / "results/f4_f6_full/f4_f6_master_table.parquet")

    i3l_row = f4_master[f4_master["record_id"] == "FEAB_MUT_P00720_I3L_M1_AcidJuice"].iloc[0]
    i3l_d_acid = float(i3l_row["d_acid_O_A"])
    i3l_iptm = float(i3l_row["iptm"])

    cif_core = ROOT / "data/boltz2/pilot_holo_out/boltz_results_pilot_holo_yamls/predictions/P00720_I3L_holo/P00720_I3L_holo_model_0.cif"
    cif_chim = Path(ch_gs[ch_gs["chimera_id"] == "T4L_I3L_CSAK05"].iloc[0]["cif_path"])

    ca_ref, _, cat_ref, lig_ref = parse_cif_coords(cif_core)
    ca_ch, _, cat_ch, lig_ch = parse_cif_coords(cif_chim)

    R, tp, tq = kabsch_align(ca_ch[:164], ca_ref[:164])
    ca_ch_al = (ca_ch - tp) @ R + tq
    lig_ch_al = (lig_ch - tp) @ R + tq
    cat_ch_al = {k: (v - tp) @ R + tq for k, v in cat_ch.items()}

    glu11_c = cat_ref[11].mean(axis=0)
    tail_c = ca_ch_al[169:].mean(axis=0)
    origin = ca_ref.mean(axis=0)

    e1 = (tail_c - origin) / np.linalg.norm(tail_c - origin)
    v2 = (glu11_c - origin) - np.dot(glu11_c - origin, e1) * e1
    e2 = v2 / np.linalg.norm(v2)
    e3 = np.cross(e1, e2)

    def proj(pts):
        p = pts - origin
        return np.column_stack([p @ e1, p @ e2, p @ e3])

    p_ca_ref, p_lig_ref = proj(ca_ref), proj(lig_ref)
    p_cat_ref = {k: proj(v) for k, v in cat_ref.items()}
    p_ca_ch, p_lig_ch = proj(ca_ch_al), proj(lig_ch_al)
    p_cat_ch = {k: proj(v) for k, v in cat_ch_al.items()}

    fig = plt.figure(figsize=(7.0, 5.15))
    gs = GridSpec(2, 2, hspace=0.46, wspace=0.36, left=0.09, right=0.91, top=0.92, bottom=0.14)

    # Panel (a): Case 2 HEWL 65 °C Top-5 vs Vetoed E35A/H/Q Traps
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "(a)", x=-0.18, y=1.06)
    muts_top = c2_top["mature_mutation_str"].tolist()
    dtms_top = c2_top["primary_target"].tolist()
    veto_m1 = c2_veto[c2_veto["record_id"].str.contains("M1_AcidJuice")].copy()
    all_lbls = muts_top + veto_m1["mature_mutation_str"].tolist()
    all_vals = dtms_top + veto_m1["primary_target"].tolist()
    cols_a = [PALETTE["green"]] * 5 + [PALETTE["red"]] * len(veto_m1)
    xa = np.arange(len(all_lbls))
    ax_a.bar(xa, all_vals, width=0.64, color=cols_a, edgecolor="#222222", lw=0.5)
    ax_a.axhline(0.0, color="#333333", lw=0.75)
    ax_a.axvline(4.5, color="#888888", linestyle="--", lw=0.85)
    for xi, (v, is_top) in enumerate(zip(all_vals, [True]*5 + [False]*len(veto_m1))):
        y_off = 0.22 if v >= 0 else -0.22
        ax_a.text(xi, v + y_off, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top",
                  fontsize=5.6, fontweight="bold", color=PALETTE["green"] if is_top else PALETTE["red"])
    ax_a.text(2.0, 6.85, "A3 Top-5 Dairy (65 °C)\n5/5 Stabilizing • 4× CYX",
              ha="center", va="top", fontsize=5.6, fontweight="bold", color=PALETTE["green"])
    ax_a.text(6.0, 6.85, "A3 Vetoed\nE35 Traps\n(StabArc>0.9)",
              ha="center", va="top", fontsize=5.5, fontweight="bold", color=PALETTE["red"])
    ax_a.annotate("ORCA 39.8 (WT 55.8)", xy=(0.1, 4.7), xytext=(1.05, 5.10),
                  fontsize=5.1, color=PALETTE["navy"], fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.7))
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(all_lbls, fontsize=6.0, fontweight="bold")
    ax_a.set_ylim(-4.0, 7.2)
    ax_a.set_ylabel("Experimental ΔTm (°C)", fontsize=7.2)
    ax_a.set_title("Case 2: HEWL 65 °C Top-5 vs E35 Traps", fontsize=7.6, pad=5)

    # Panel (b): Core vs GSGSG vs Rigid (EAAAK)3 Chimeras (d_acid_O bars + ipTM twin-axis markers)
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "(b)", x=-0.18, y=1.06)
    gs_map = {r["tail_id"]: (float(r["d_acid_O_A"]), float(r["iptm"])) for _, r in ch_gs.iterrows()}
    ea_map = {r["tail_id"]: (float(r["d_acid_O_A"]), float(r["iptm"])) for _, r in ch_ea.iterrows()}
    tails = ["GEN_C_sakazakii_05", "GEN_L_monocytogenes_10", "GEN_B_cereus_12"]
    ch_lbls = ["T4L I3L\n(Core)", "T4L I3L+\nCSAK05", "T4L I3L+\nLMON10", "T4L WT+\nBCER12"]
    xb = np.arange(len(ch_lbls))
    w = 0.34

    # Core bar at x=0
    ax_b.bar(0.0, i3l_d_acid, width=0.44, color=PALETTE["green"], edgecolor="#222222", lw=0.55,
             label="Core d_acid_O (PASS)")
    ax_b.text(0.0, 2.0, f"{i3l_d_acid:.1f}", ha="center", va="center",
              fontsize=5.4, fontweight="bold", color="white")

    # Chimera grouped bars at x=1,2,3
    gs_d = [gs_map[t][0] for t in tails]
    ea_d = [ea_map[t][0] for t in tails]
    gs_ip = [gs_map[t][1] for t in tails]
    ea_ip = [ea_map[t][1] for t in tails]

    ax_b.bar(xb[1:] - w / 2, gs_d, width=w, color=PALETTE["red"], edgecolor="#222222", lw=0.5,
             label="GSGSG d_acid_O (FAIL)")
    ax_b.bar(xb[1:] + w / 2, ea_d, width=w, color=PALETTE["vermilion"], edgecolor="#222222", lw=0.5,
             hatch="///", label="(EAAAK)3 d_acid_O (FAIL)")

    pill_gs = dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88)
    pill_ea = dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.92)
    for i, (dg, de) in enumerate(zip(gs_d, ea_d), start=1):
        ax_b.text(i - w / 2, 0.52 * dg, f"{dg:.1f}", ha="center", va="center", fontsize=5.1,
                  fontweight="bold", color=PALETTE["red"], bbox=pill_gs, zorder=5)
        y_ea_txt = 2.7 if de < 12.0 else 0.52 * de
        ax_b.text(i + w / 2, y_ea_txt, f"{de:.1f}", ha="center", va="center", fontsize=5.1,
                  fontweight="bold", color="#9C4200", bbox=pill_ea, zorder=5)

    ax_b.axhline(6.0, color=PALETTE["green"], linestyle="--", lw=1.0, zorder=4, label="NAC ≤ 6.0 Å cutoff")

    # Twin axis for Boltz-2 ipTM diamond markers (scaled so ipTM floats cleanly ABOVE all bars)
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ip_x = [0.0] + [i - w / 2 for i in range(1, 4)] + [i + w / 2 for i in range(1, 4)]
    ip_y = [i3l_iptm] + gs_ip + ea_ip
    ax_b2.scatter(ip_x, ip_y, marker="D", s=24, color=PALETTE["blue"], edgecolors="white", lw=0.55,
                  zorder=10, label="Boltz-2 ipTM")
    ax_b2.text(0.0, i3l_iptm + 0.048, f"{i3l_iptm:.2f}", ha="center", va="bottom",
               fontsize=5.0, fontweight="bold", color=PALETTE["blue"])
    for i, (ig, ie) in enumerate(zip(gs_ip, ea_ip), start=1):
        ax_b2.text(i - w / 2, ig + 0.048, f"{ig:.2f}", ha="center", va="bottom",
                   fontsize=5.0, fontweight="bold", color=PALETTE["blue"])
        ax_b2.text(i + w / 2, ie + 0.052, f"{ie:.2f}", ha="center", va="bottom",
                   fontsize=5.0, fontweight="bold", color=PALETTE["blue"])

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(ch_lbls, fontsize=5.9)
    ax_b.set_ylabel("Catalytic d_acid_O (Å)", fontsize=7.1, color="#222222")
    ax_b2.set_ylabel("Boltz-2 ipTM (♦)", fontsize=7.1, color=PALETTE["blue"])
    ax_b2.tick_params(axis="y", labelsize=6.6, colors=PALETTE["blue"])
    ax_b.set_ylim(0, 34.0)
    ax_b2.set_ylim(0, 1.30)
    ax_b.set_title("Case 3: GSGSG & (EAAAK)3 (0/6 NAC)", fontsize=7.6, pad=5)
    l1, lb1 = ax_b.get_legend_handles_labels()
    l2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(l1 + l2, lb1 + lb2, loc="upper left", ncol=2, fontsize=4.65,
                columnspacing=0.6, handlelength=1.2, borderpad=0.22, frameon=True, framealpha=0.92)

    # Shared spatial bounds for (c) and (d)
    all_x = np.concatenate([p_ca_ref[:, 0], p_ca_ch[:, 0], p_lig_ref[:, 0], p_lig_ch[:, 0]])
    all_y = np.concatenate([p_ca_ref[:, 1], p_ca_ch[:, 1], p_lig_ref[:, 1], p_lig_ch[:, 1]])
    xlim = (all_x.min() - 4.0, all_x.max() + 4.5)
    ylim = (all_y.min() - 4.5, all_y.max() + 5.5)

    def draw_structure_panel(ax, p_ca, p_cat, p_lig, is_chimera: bool, title: str, badge: str, badge_col: str):
        h_core, = ax.plot(p_ca[:164, 0], p_ca[:164, 1], "-", color="#5A7EA0", lw=1.35, alpha=0.82, zorder=2, label="T4L I3L Core (1–164)")
        ax.scatter(p_ca[:164, 0], p_ca[:164, 1], s=4.5, color="#5A7EA0", alpha=0.55, zorder=2)
        h_link, h_tail = None, None
        if is_chimera:
            h_link, = ax.plot(p_ca[163:170, 0], p_ca[163:170, 1], "--", color="#777777", lw=1.2, zorder=3, label="GSGSG Linker")
            h_tail, = ax.plot(p_ca[169:, 0], p_ca[169:, 1], "-", color=PALETTE["purple"], lw=2.3, alpha=0.95, zorder=4, label="CSAK05 Tail (+18, pLDDT 89)")
            ax.scatter(p_ca[169:, 0], p_ca[169:, 1], s=13, color=PALETTE["purple"], edgecolors="white", lw=0.35, zorder=5)

        e11 = p_cat[11].mean(axis=0)
        ax.scatter(p_cat[11][:, 0], p_cat[11][:, 1], s=21, color=PALETTE["red"], edgecolors="#111111", lw=0.4, zorder=6)
        ax.scatter(p_cat[20][:, 0], p_cat[20][:, 1], s=21, color=PALETTE["vermilion"], edgecolors="#111111", lw=0.4, zorder=6)
        h_dyad = ax.scatter([], [], s=24, color=PALETTE["red"], edgecolors="#111111", lw=0.4, label="Glu11 / Asp20 Dyad")
        h_lig = ax.scatter(p_lig[:, 0], p_lig[:, 1], s=24, color=PALETTE["amber"], edgecolors="#111111", lw=0.45, zorder=7, label="NAG-NAM (-1)")
        lig_c = p_lig.mean(axis=0)

        ax.plot([e11[0], lig_c[0]], [e11[1], lig_c[1]], ":", color=badge_col, lw=1.4, zorder=8)
        mid = 0.5 * (e11 + lig_c)
        dist_txt = f"{i3l_d_acid:.2f} Å" if not is_chimera else "20.46 Å!"
        ax.text(mid[0] + (9.5 if not is_chimera else -2.0), mid[1] + (2.0 if not is_chimera else 2.2),
                dist_txt, fontsize=6.0, fontweight="bold", color=badge_col, ha="center",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=badge_col, lw=0.65, alpha=0.95), zorder=9)

        ax.annotate("Glu11/Asp20", xy=(e11[0], e11[1]), xytext=(-21.0, 17.5),
                    fontsize=5.5, fontweight="bold", color=PALETTE["red"],
                    arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=0.7), zorder=9)
        if is_chimera:
            ax.annotate("Distal C-lobe\n(Gly113–Ser136)", xy=(lig_c[0], lig_c[1]), xytext=(-12.5, -21.0),
                        fontsize=5.3, fontweight="bold", color=PALETTE["vermilion"], ha="center",
                        arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=0.7), zorder=9)

        ax.text(0.97, 0.96, badge, transform=ax.transAxes, ha="right", va="top", fontsize=5.5,
                fontweight="bold", color=badge_col,
                bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=badge_col, lw=0.7))
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Core → Tail Axis (Å)", fontsize=6.9)
        ax.set_ylabel("Active-Cleft Axis (Å)", fontsize=6.9)
        ax.set_title(title, fontsize=7.6, pad=5)
        return h_core, h_link, h_tail, h_dyad, h_lig

    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "(c)", x=-0.18, y=1.06)
    draw_structure_panel(
        ax_c, p_ca_ref, p_cat_ref, p_lig_ref, is_chimera=False,
        title="Productive Holo: T4L I3L Core + NAG-NAM",
        badge=f"NAC PASS\nipTM = {i3l_iptm:.3f}\nd_acid_O = {i3l_d_acid:.2f} Å",
        badge_col=PALETTE["green"],
    )

    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "(d)", x=-0.18, y=1.06)
    h_core, h_link, h_tail, h_dyad, h_lig = draw_structure_panel(
        ax_d, p_ca_ch, p_cat_ch, p_lig_ch, is_chimera=True,
        title="Chimera Holo: T4L I3L–GSGSG–CSAK05",
        badge="NAC FAIL (Distal Mis-Dock)\nipTM = 0.870 | Core 96.6\nTail pLDDT = 89.0",
        badge_col=PALETTE["red"],
    )

    fig.legend(
        [h_core, h_link, h_tail, h_dyad, h_lig],
        ["T4L I3L Core (1–164)", "GSGSG Linker", "CSAK05 Tail (+18, pLDDT 89)", "Glu11/Asp20 Dyad", "NAG-NAM (-1)"],
        loc="lower center", bbox_to_anchor=(0.50, 0.01), ncol=5, fontsize=5.8,
        frameon=True, facecolor="#FAFAFA", edgecolor="#CCCCCC", columnspacing=0.9, handlelength=1.4, handletextpad=0.35,
    )

    save_jcim_figure(fig, FIG_DIR / "Figure6_ThreeTarget_Showcase_and_Mechanism", exact_inches=(7.0, 5.15))


if __name__ == "__main__":
    make_fig6()
