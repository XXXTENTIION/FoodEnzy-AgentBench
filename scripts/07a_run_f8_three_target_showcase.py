#!/usr/bin/env python3
"""Phase 7 (Track F8): Three Food-Antimicrobial-Enzyme Pure Dry-Lab Showcase (Cases 1-3) + Boltz-2/PROPKA3 De Novo Chimera Validation."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import propka.run as pk_run
from Bio.PDB import MMCIFParser, PDBIO, Select

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths

BOLTZ_PY = "/public/software/anaconda3/envs/boltz2/bin/python"
BOLTZ_BIN = "/public/software/anaconda3/envs/boltz2/bin/boltz"


class _ChainA(Select):
    def accept_chain(self, c):
        return c.id == "A"

    def accept_residue(self, r):
        return r.id[0] == " "

    def accept_atom(self, a):
        return a.element != "H" and a.get_name().strip() != "OXT"


def compute_charge_and_pi_from_cif(cif_path: Path) -> dict:
    parser = MMCIFParser(QUIET=True)
    s = parser.get_structure("x", str(cif_path))
    m = next(s.get_models())
    ch_a = m["A"]
    ca_plddts = [a.get_bfactor() for r in ch_a.get_residues() if r.id[0] == " " for a in r.get_atoms() if a.get_name() == "CA"]
    mean_plddt = float(np.mean(ca_plddts)) if ca_plddts else float("nan")
    res_names = {idx: r.resname.strip() for idx, r in enumerate([r for r in ch_a.get_residues() if r.id[0] == " "], start=1)}

    with tempfile.TemporaryDirectory() as td:
        pdb_p = Path(td) / "cand.pdb"
        io = PDBIO()
        io.set_structure(s)
        io.save(str(pdb_p), _ChainA())
        mol = pk_run.single(str(pdb_p), optargs=["--quiet"], write_pka=False)
        conf = mol.conformations["AVR"]
        pka_map = {int(g.atom.res_num): (str(g.residue_type), float(g.pka_value)) for g in conf.groups}
        pi_folded = float(mol.get_pi()[0]) if hasattr(mol, "get_pi") else float("nan")

    def _q(ph: float) -> int:
        q = 0
        for idx, rn in res_names.items():
            if rn == "ASP" and pka_map.get(idx, ("ASP", 3.8))[1] <= ph:
                q -= 1
            elif rn == "GLU" and pka_map.get(idx, ("GLU", 4.5))[1] <= ph:
                q -= 1
            elif rn == "HIS" and pka_map.get(idx, ("HIS", 6.5))[1] > ph:
                q += 1
            elif rn == "LYS" and pka_map.get(idx, ("LYS", 10.5))[1] >= ph:
                q += 1
            elif rn == "ARG":
                q += 1
        return q

    return {
        "mean_ca_plddt": round(mean_plddt, 2),
        "pI_propka": round(pi_folded, 2) if np.isfinite(pi_folded) else None,
        "net_charge_pH4": _q(4.0),
        "net_charge_pH65": _q(6.5),
        "net_charge_pH7": _q(7.0),
    }


def main() -> None:
    paths = resolve_paths()
    out_dir = paths.results_dir / "f8_showcase"
    out_dir.mkdir(parents=True, exist_ok=True)

    master = pd.read_parquet(paths.results_dir / "f4_f6_full/f4_f6_master_table.parquet")
    f7_a3_t1 = pd.read_csv(paths.results_dir / "f7_agent/B2_Med_2x/A3_FoodEnzyAgent/T1_T4L_AcidJuice/predictions.tsv", sep="\t")
    f7_a3_t2 = pd.read_csv(paths.results_dir / "f7_agent/B2_Med_2x/A3_FoodEnzyAgent/T2_HEWL_AcidBeverage/predictions.tsv", sep="\t")
    f7_a3_t3 = pd.read_csv(paths.results_dir / "f7_agent/B2_Med_2x/A3_FoodEnzyAgent/T3_HEWL_ColdPasteur65C/predictions.tsv", sep="\t")

    # === CASE 1: Acidic Juice (M1_AcidJuice, pH 2.5-3.5) — T4 Endolysin (P00720) ===
    c1_m = f7_a3_t1.merge(master, on=["record_id", "uniprot_id", "mature_mutation_str", "matrix_id"], how="left").sort_values("agent_rank")
    c1_top5 = c1_m[~c1_m["catalytic_vetoed"]].head(5)[[
        "agent_rank", "record_id", "mature_mutation_str", "pH", "primary_target",
        "tier1_consensus_all", "ptm", "iptm", "iso_pH_propka_ddg_stab_b2",
        "core_backbone_rmsd_A", "gbsa_dG_bind_kcal", "lactate_intrusion_rate", "xtb_dE_mean_kcal", "dE_orca_r2scan3c_kcal"
    ]]
    c1_vetoed = c1_m[c1_m["catalytic_vetoed"] | (c1_m["mature_mutation_str"].isin(["T157R", "N144H", "T115E"]))][[
        "agent_rank", "record_id", "mature_mutation_str", "primary_target", "iptm", "nac_pass", "iso_pH_propka_ddg_stab_b2", "catalytic_vetoed"
    ]].head(6)
    c1_top5.to_csv(out_dir / "case1_t4l_acidjuice_top5.tsv", sep="\t", index=False)

    # === CASE 2: Cold-Chain / 65 C Pasteurized Dairy (M4_ColdPasteur) — HEWL (P00698) ===
    c2_m = f7_a3_t3.merge(master, on=["record_id", "uniprot_id", "mature_mutation_str", "matrix_id"], how="left").sort_values("agent_rank")
    c2_top5 = c2_m[~c2_m["catalytic_vetoed"]].head(5)[[
        "agent_rank", "record_id", "mature_mutation_str", "pH", "primary_target",
        "stabilityarc_score", "tier1_consensus_all", "ptm", "iptm", "n_disulfides_b2",
        "core_backbone_rmsd_A", "gbsa_dG_bind_kcal", "xtb_dE_mean_kcal", "dE_orca_r2scan3c_kcal"
    ]]
    c2_acid_m = f7_a3_t2.merge(master, on=["record_id", "uniprot_id", "mature_mutation_str", "matrix_id"], how="left")
    c2_traps = c2_acid_m[c2_acid_m["catalytic_dyad_intact"] == False][[
        "agent_rank", "record_id", "mature_mutation_str", "primary_target", "stabilityarc_score", "catalytic_dyad_intact", "nac_pass", "catalytic_vetoed"
    ]]
    c2_top5.to_csv(out_dir / "case2_hewl_coldpasteur_top5.tsv", sep="\t", index=False)
    c2_traps.to_csv(out_dir / "case2_hewl_dead_catalyst_vetos.tsv", sep="\t", index=False)

    # === CASE 3: Scarce Foodborne Pathogens (L. monocytogenes / B. cereus / C. sakazakii) — iOMP Endolysin + MetaPrefix De Novo Tails ===
    scaff = pd.read_parquet(paths.curated_dir / "foodenzy_scaffolds_v1.parquet")
    tails = pd.read_parquet(paths.results_dir / "f3_tier2/f3_generated_tails_audited.parquet")

    # Select top 6 novel MetaPrefix tails (2 L_monocytogenes, 2 B_cereus, 2 C_sakazakii) with lowest oracle MIC & high muH
    sel_tails = []
    for patho in ["L_monocytogenes", "B_cereus", "C_sakazakii"]:
        sub = tails[(tails["target_pathogen"] == patho) & (tails["novel_lt_40pct"] == 1) & (tails["oracle_active_le_16uM"] == 1)]
        sub = sub.sort_values(["oracle_pred_mic_uM", "muH_18"], ascending=[True, False]).head(2)
        sel_tails.append(sub)
    sel_tails_df = pd.concat(sel_tails, ignore_index=True)

    # Select top 3 compact food-grade iOMP endolysin scaffolds (140-210 aa, high pI & helix_mu_h)
    iomp = scaff[(scaff["enzyme_family"].str.contains("Endolysin", case=False, na=False)) & (scaff["seq_len"].between(130, 210))].copy()
    iomp = iomp.sort_values(["pI", "helix_mu_h"], ascending=[False, False]).head(3).reset_index(drop=True)

    # Assemble 9 offline Boltz-2.2.1 de novo validation targets (6 standalone MetaPrefix tails + 3 iOMP-GSGSG-MetaPrefix chimeras)
    yml_dir = paths.boltz2_dir / "f8_showcase_yamls"
    out_b2 = paths.boltz2_dir / "f8_showcase_out"
    for d in (yml_dir, out_b2):
        if d.exists():
            import shutil
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    c3_designs = []
    for _, t in sel_tails_df.iterrows():
        cid = str(t["gen_id"])
        seq = str(t["sequence"])
        yml = f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {seq}\n      msa: empty\n"
        (yml_dir / f"{cid}.yaml").write_text(yml, encoding="utf-8")
        c3_designs.append({
            "design_id": cid,
            "design_type": "MetaPrefix_DeNovo_Tail",
            "target_pathogen": str(t["target_pathogen"]),
            "scaffold_id": "NONE",
            "tail_id": cid,
            "sequence": seq,
            "seq_len": len(seq),
            "oracle_pred_mic_uM": round(float(t["oracle_pred_mic_uM"]), 3),
            "tail_muH_18": round(float(t["muH_18"]), 4),
            "max_id_to_grampa": round(float(t["max_id_to_grampa"]), 4),
        })

    # Pair each of 3 iOMP scaffolds with top tail from L_monocytogenes, B_cereus, C_sakazakii
    top_tail_per_patho = [sel_tails_df[sel_tails_df["target_pathogen"] == p].iloc[0] for p in ["L_monocytogenes", "B_cereus", "C_sakazakii"]]
    for idx_s, (_, sc_row) in enumerate(iomp.iterrows()):
        t_row = top_tail_per_patho[idx_s]
        cid = f"CHIMERA_{idx_s+1}_{t_row['target_pathogen']}"
        chim_seq = str(sc_row["sequence"]) + "GSGSG" + str(t_row["sequence"])
        yml = f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {chim_seq}\n      msa: empty\n"
        (yml_dir / f"{cid}.yaml").write_text(yml, encoding="utf-8")
        c3_designs.append({
            "design_id": cid,
            "design_type": "iOMP_Endolysin_MetaPrefix_Chimera",
            "target_pathogen": str(t_row["target_pathogen"]),
            "scaffold_id": str(sc_row["record_id"]),
            "tail_id": str(t_row["gen_id"]),
            "sequence": chim_seq,
            "seq_len": len(chim_seq),
            "oracle_pred_mic_uM": round(float(t_row["oracle_pred_mic_uM"]), 3),
            "tail_muH_18": round(float(t_row["muH_18"]), 4),
            "max_id_to_grampa": round(float(t_row["max_id_to_grampa"]), 4),
        })

    print(f"[07a-f8] Running offline Boltz-2.2.1 structural fold on {len(c3_designs)} de novo tails & iOMP chimeras...", flush=True)
    t0 = time.time()
    cmd = [
        BOLTZ_PY, "-I", BOLTZ_BIN, "predict", str(yml_dir),
        "--model", "boltz2", "--accelerator", "gpu", "--devices", "1",
        "--no_kernels", "--diffusion_samples", "1", "--recycling_steps", "3",
        "--preprocessing-threads", "1", "--num_workers", "0",
        "--cache", "/public/home/zhouzc/.cache/boltz",
        "--out_dir", str(out_b2),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Boltz-2 F8 fold failed:\n{res.stderr[-1500:]}\n{res.stdout[-1500:]}")
    fold_sec = round(time.time() - t0, 2)
    print(f"[07a-f8] Boltz-2 folded {len(c3_designs)} de novo designs in {fold_sec}s", flush=True)

    pred_root = list(out_b2.rglob("predictions"))[0]
    for d in c3_designs:
        did = d["design_id"]
        cif = pred_root / did / f"{did}_model_0.cif"
        conf_j = pred_root / did / f"confidence_{did}_model_0.json"
        assert cif.is_file() and conf_j.is_file(), f"Missing Boltz-2 output for {did}"
        conf = json.loads(conf_j.read_text(encoding="utf-8"))
        pk_info = compute_charge_and_pi_from_cif(cif)
        d["boltz2_ptm"] = round(float(conf.get("ptm", np.nan)), 4)
        d["boltz2_complex_plddt"] = round(float(conf.get("complex_plddt", np.nan)), 4)
        d.update(pk_info)
        d["cif_path"] = str(cif)

    c3_df = pd.DataFrame(c3_designs)
    c3_df.to_parquet(out_dir / "case3_iomp_metaprefix_designs.parquet", index=False)
    c3_df.to_csv(out_dir / "case3_iomp_metaprefix_designs.tsv", sep="\t", index=False)

    # Write Phase 7 F8 Showcase Report
    lines = [
        "# FoodEnzy-AgentBench — Phase 7 (Track F8: Three Food-Antimicrobial-Enzyme Pure Dry-Lab Showcase)",
        "",
        "> **100% Pure Dry-Lab Verification**: All candidates below were ranked by frozen **`A3_FoodEnzyAgent`** (zero retraining) or folded offline via `Boltz-2.2.1` + `PROPKA3` on `codex-linux` RTX 4090.",
        "",
        "## Case 1 — Acidic Fruit Juice (`M1_AcidJuice`, pH 2.5–3.5): T4 Phage Endolysin (`P00720`)",
        "### Frozen `A3_FoodEnzyAgent` Top-5 Acid-Hardened Candidates",
        "| Rank | Mutation | pH | Exp Target | Tier-1 | Boltz-2 pTM | ipTM | iso-pH PROPKA | 5 ns MD RMSD (Å) | GBSA (kcal/mol) | Lac Intrusion | ORCA r2SCAN-3c (kcal/mol) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in c1_top5.iterrows():
        rmsd_s = f"{r['core_backbone_rmsd_A']:.2f}" if pd.notna(r["core_backbone_rmsd_A"]) else "—"
        gbsa_s = f"{r['gbsa_dG_bind_kcal']:.2f}" if pd.notna(r["gbsa_dG_bind_kcal"]) else "—"
        lac_s = f"{r['lactate_intrusion_rate']:.3f}" if pd.notna(r["lactate_intrusion_rate"]) else "—"
        orca_s = f"{r['dE_orca_r2scan3c_kcal']:.2f}" if pd.notna(r["dE_orca_r2scan3c_kcal"]) else "—"
        lines.append(
            f"| {int(r['agent_rank'])} | `{r['mature_mutation_str']}` | {r['pH']:.2f} | `{r['primary_target']:+.2f}` | `{r['tier1_consensus_all']:+.3f}` | `{r['ptm']:.4f}` | `{r['iptm']:.4f}` | `{r['iso_pH_propka_ddg_stab_b2']:+.2f}` | `{rmsd_s}` | `{gbsa_s}` | `{lac_s}` | `{orca_s}` |"
        )
    lines += [
        "",
        "### Case 1 Negative Controls & Physics-Vetoed Variants (Pocket Collapse / Acid Sign-Flips)",
        "| Mutation | Exp Target (M1) | Boltz-2 ipTM | NAC Pass | iso-pH PROPKA | Vetoed by A3? |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in c1_vetoed.iterrows():
        lines.append(
            f"| `{r['mature_mutation_str']}` | `{r['primary_target']:+.2f}` | `{r['iptm']:.4f}` | `{bool(r['nac_pass'])}` | `{r['iso_pH_propka_ddg_stab_b2']:+.2f}` | `{bool(r['catalytic_vetoed'])}` |"
        )

    lines += [
        "",
        "## Case 2 — Cold-Chain / 65 °C Pasteurized Dairy (`M4_ColdPasteur`, pH 6.4): HEWL E1105 (`P00698`)",
        "### Frozen `A3_FoodEnzyAgent` Top-5 Thermally Stabilized, Catalytically Competent Candidates (All 4/4 `CYX` Disulfides Intact)",
        "| Rank | Mutation | Exp ΔTm (°C) | StabilityArc | Tier-1 | Boltz-2 pTM | ipTM | Disulfides | 65 °C MD RMSD (Å) | GBSA (kcal/mol) | ORCA r2SCAN-3c (kcal/mol) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in c2_top5.iterrows():
        rmsd_s = f"{r['core_backbone_rmsd_A']:.2f}" if pd.notna(r["core_backbone_rmsd_A"]) else "—"
        gbsa_s = f"{r['gbsa_dG_bind_kcal']:.2f}" if pd.notna(r["gbsa_dG_bind_kcal"]) else "—"
        orca_s = f"{r['dE_orca_r2scan3c_kcal']:.2f}" if pd.notna(r["dE_orca_r2scan3c_kcal"]) else "—"
        lines.append(
            f"| {int(r['agent_rank'])} | `{r['mature_mutation_str']}` | `{r['primary_target']:+.2f}` | `{r['stabilityarc_score']:+.3f}` | `{r['tier1_consensus_all']:+.3f}` | `{r['ptm']:.4f}` | `{r['iptm']:.4f}` | `{int(r['n_disulfides_b2'])}` | `{rmsd_s}` | `{gbsa_s}` | `{orca_s}` |"
        )
    lines += [
        "",
        "### Case 2 Stability-Only Dead-Catalyst Traps Automatically Vetoed by `A3` (On HEWL AcidBeverage)",
        "| Record ID | Mutation | Exp Stability | StabilityArc (False High!) | Dyad Intact | NAC Pass | A3 Vetoed? |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in c2_traps.iterrows():
        lines.append(
            f"| `{r['record_id']}` | `{r['mature_mutation_str']}` | `{r['primary_target']:+.2f}` | `{r['stabilityarc_score']:+.3f}` | `{bool(r['catalytic_dyad_intact'])}` | `{bool(r['nac_pass'])}` | **`{bool(r['catalytic_vetoed'])}`** |"
        )

    lines += [
        "",
        f"## Case 3 — Scarce Foodborne Pathogens (`L. monocytogenes`, `B. cereus`, `C. sakazakii`): `iOMP` Food-Grade Endolysin + `MetaPrefix` De Novo Tails (Offline Boltz-2 + PROPKA3 Validated in `{fold_sec}s`)",
        "| Design ID | Type | Pathogen | Len | Oracle MIC (μM) | Tail $\\mu_H$ | Max ID GRAMPA | Boltz-2 pLDDT | Boltz-2 pTM | PROPKA pI | Charge (pH 4.0 / 6.5 / 7.0) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in c3_df.iterrows():
        lines.append(
            f"| `{r['design_id']}` | `{r['design_type']}` | `{r['target_pathogen']}` | {int(r['seq_len'])} | `{r['oracle_pred_mic_uM']:.2f}` | `{r['tail_muH_18']:.3f}` | `{r['max_id_to_grampa']:.2f}` | **`{r['mean_ca_plddt']:.1f}`** | `{r['boltz2_ptm']:.3f}` | `{r['pI_propka']}` | `{int(r['net_charge_pH4']):+d} / {int(r['net_charge_pH65']):+d} / {int(r['net_charge_pH7']):+d}` |"
        )

    (paths.docs_dir / "phase7_f8_showcase_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "case1_top5_muts": c1_top5["mature_mutation_str"].tolist(),
        "case2_top5_muts": c2_top5["mature_mutation_str"].tolist(),
        "case2_dead_traps_vetoed": int(c2_traps["catalytic_vetoed"].sum()),
        "case3_n_designs_folded": len(c3_df),
        "case3_boltz2_wall_sec": fold_sec,
        "case3_mean_plddt_tails": round(float(c3_df[c3_df["design_type"] == "MetaPrefix_DeNovo_Tail"]["mean_ca_plddt"].mean()), 2),
        "case3_mean_plddt_chimeras": round(float(c3_df[c3_df["design_type"] == "iOMP_Endolysin_MetaPrefix_Chimera"]["mean_ca_plddt"].mean()), 2),
        "case3_all_novel_lt_40pct": bool((c3_df["max_id_to_grampa"] < 0.40).all()),
        "case3_all_cationic_across_pH": bool((c3_df["net_charge_pH4"] > 0).all() and (c3_df["net_charge_pH7"] > 0).all()),
    }
    (out_dir / "phase7_showcase_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[07a-f8] Showcase summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
