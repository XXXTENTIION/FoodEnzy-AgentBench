#!/usr/bin/env python3
"""JCIM Polish Job: (1) MSA-backed Holo Boltz-2.2.1 validation of T4L-GSGSG-MetaPrefix chimeras; (2) 3-Replicate Explicit-Matrix MD convergence (rep2/rep3) on 3 landmark cases."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pandas as pd
import propka.run as pk_run
from Bio.PDB import MMCIFParser, PDBIO, Select

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths

_spec = importlib.util.spec_from_file_location("m04c", ROOT / "scripts/04c_run_pilot_matrix_md.py")
m04c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m04c)

BOLTZ_PY = "/public/software/anaconda3/envs/boltz2/bin/python"
BOLTZ_BIN = "/public/software/anaconda3/envs/boltz2/bin/boltz"
NAG_NAM_SMILES = "CC(=O)N[C@@H]1[C@H](O[C@H]2[C@H](O[C@@H](C)C(=O)[O-])[C@@H](NC(C)=O)[C@H](O)O[C@@H]2CO)O[C@@H](CO)[C@H](O)[C@H]1O"


def run_msa_backed_chimera_holo(paths) -> dict:
    """Fold 3 P00720_S117F/I3L-GSGSG-MetaPrefix chimeras HOLO with NAG-NAM reusing cached 3268-seq T4L MSA (gap-padded across de novo tail)."""
    out_dir = paths.results_dir / "f8_showcase/chimera_msa_holo"
    out_dir.mkdir(parents=True, exist_ok=True)
    yml_dir = paths.boltz2_dir / "f8_t4l_chimera_holo_yamls"
    msa_dir = paths.boltz2_dir / "f8_t4l_chimera_msas"
    b2_out = paths.boltz2_dir / "f8_t4l_chimera_holo_out"
    for d in (yml_dir, msa_dir, b2_out):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    wt_msa_lines = (paths.boltz2_dir / "pilot_msas/P00720_wt.csv").read_text(encoding="utf-8").splitlines()
    t4_wt_seq = wt_msa_lines[1].split(",", 1)[1].strip()
    assert len(t4_wt_seq) == 164
    # Build acid-hardened T4L_I3L backbone (verified +0.90 kcal/mol in M1_AcidJuice)
    t4_i3l_seq = t4_wt_seq[:2] + "L" + t4_wt_seq[3:]

    c3 = pd.read_parquet(paths.results_dir / "f8_showcase/case3_iomp_metaprefix_designs.parquet")
    top_tails = [
        ("T4L_I3L_CSAK05", "C_sakazakii", "GEN_C_sakazakii_05", t4_i3l_seq),
        ("T4L_I3L_LMON10", "L_monocytogenes", "GEN_L_monocytogenes_10", t4_i3l_seq),
        ("T4L_WT_BCER12",  "B_cereus", "GEN_B_cereus_12", t4_wt_seq),
    ]
    meta_rows = []
    for cid, patho, tid, base_seq in top_tails:
        trow = c3[c3["design_id"] == tid].iloc[0]
        tail_seq = str(trow["sequence"])
        linker = "GSGSG"
        full_seq = base_seq + linker + tail_seq
        pad = "-" * (len(linker) + len(tail_seq))

        # Gap-pad rows 1..N of cached 3,268-seq T4L MSA across the de novo C-terminal tail
        new_msa = [wt_msa_lines[0], f"-1,{full_seq}"]
        for ln in wt_msa_lines[2:]:
            if "," in ln:
                k, sq = ln.split(",", 1)
                new_msa.append(f"{k},{sq}{pad}")
        msa_p = msa_dir / f"{cid}.csv"
        msa_p.write_text("\n".join(new_msa) + "\n", encoding="utf-8")

        yml = (
            "version: 1\n"
            "sequences:\n"
            "  - protein:\n"
            "      id: A\n"
            f"      sequence: {full_seq}\n"
            f"      msa: {msa_p}\n"
            "  - ligand:\n"
            "      id: B\n"
            f"      smiles: '{NAG_NAM_SMILES}'\n"
            "properties:\n"
            "  - affinity:\n"
            "      binder: B\n"
        )
        (yml_dir / f"{cid}.yaml").write_text(yml, encoding="utf-8")
        meta_rows.append({
            "chimera_id": cid,
            "target_pathogen": patho,
            "tail_id": tid,
            "core_len": len(base_seq),
            "tail_len": len(tail_seq),
            "total_len": len(full_seq),
            "oracle_pred_mic_uM": float(trow["oracle_pred_mic_uM"]),
            "tail_muH_18": float(trow["tail_muH_18"]),
        })

    t0 = time.time()
    cmd = [
        BOLTZ_PY, "-I", BOLTZ_BIN, "predict", str(yml_dir),
        "--model", "boltz2", "--accelerator", "gpu", "--devices", "1",
        "--no_kernels", "--diffusion_samples", "1", "--recycling_steps", "3",
        "--preprocessing-threads", "1", "--num_workers", "0",
        "--cache", "/public/home/zhouzc/.cache/boltz",
        "--out_dir", str(b2_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Boltz-2 chimera Holo failed:\n{res.stderr[-1500:]}\n{res.stdout[-1500:]}")
    wall = round(time.time() - t0, 2)

    pred_root = list(b2_out.rglob("predictions"))[0]
    parser = MMCIFParser(QUIET=True)
    for row in meta_rows:
        cid = row["chimera_id"]
        cif = pred_root / cid / f"{cid}_model_0.cif"
        conf = json.loads((pred_root / cid / f"confidence_{cid}_model_0.json").read_text(encoding="utf-8"))
        aff = json.loads((pred_root / cid / f"affinity_{cid}.json").read_text(encoding="utf-8"))
        s = parser.get_structure("c", str(cif))
        m = next(s.get_models())
        ch_a, ch_b = m["A"], m["B"]
        ca_b = [r["CA"].get_bfactor() for r in ch_a.get_residues() if r.id[0] == " " and "CA" in r]
        core_plddt = float(np.mean(ca_b[:row["core_len"]]))
        tail_plddt = float(np.mean(ca_b[row["core_len"] + 5:]))
        # Check catalytic dyad Glu11/Asp20 to ligand distances
        lig_all = [a for r in ch_b.get_residues() for a in r.get_atoms() if a.element != "H"]
        lig_o = [a for a in lig_all if a.element == "O"]
        lig_c = [a for a in lig_all if a.element == "C"]
        r11, r20 = ch_a[(" ", 11, " ")], ch_a[(" ", 20, " ")]
        d_acid = min(float(r11[n] - lo) for n in ("OE1", "OE2") if n in r11 for lo in lig_o)
        d_base = min(float(r20[n] - lc) for n in ("OD1", "OD2") if n in r20 for lc in lig_c)
        row.update({
            "ptm": round(float(conf.get("ptm", np.nan)), 4),
            "iptm": round(float(conf.get("iptm", conf.get("ligand_iptm", np.nan))), 4),
            "boltz2_aff_pred": round(float(aff.get("affinity_pred_value", np.nan)), 4),
            "core_plddt": round(core_plddt, 2),
            "tail_plddt": round(tail_plddt, 2),
            "d_acid_O_A": round(d_acid, 3),
            "d_base_C_A": round(d_base, 3),
            "nac_pass": bool(float(conf.get("iptm", 0)) >= 0.60 and d_acid <= 6.0 and d_base <= 6.0),
            "cif_path": str(cif),
        })

    df = pd.DataFrame(meta_rows)
    df.to_parquet(out_dir / "t4l_metaprefix_holo_chimeras.parquet", index=False)
    df.to_csv(out_dir / "t4l_metaprefix_holo_chimeras.tsv", sep="\t", index=False)
    print(f"[08a-chimera] Completed 3 MSA-backed Holo chimeras in {wall}s:\n{df[['chimera_id','ptm','iptm','core_plddt','tail_plddt','d_acid_O_A','d_base_C_A','nac_pass']].to_string(index=False)}", flush=True)
    return {"wall_sec": wall, "rows": meta_rows}


def run_md_replicates(paths) -> dict:
    """Run rep2 & rep3 independent velocity replicates (3.0 ns each) on 3 landmark complexes for JCIM error bars & RMSD-vs-time curves."""
    rep_dir = paths.results_dir / "f8_showcase/md_replicates"
    rep_dir.mkdir(parents=True, exist_ok=True)
    b2 = pd.read_parquet(paths.results_dir / "f4_f6_full/f4_full_boltz2_metrics.parquet")
    cif_map = {(str(r["uniprot_id"]), str(r["mature_mutation_str"])): str(r["holo_cif"]) for _, r in b2.iterrows()}

    landmarks = [
        {"base_id": "FEAB_WT_P00720_M1_AcidJuice", "uniprot_id": "P00720", "mature_mutation_str": "WT", "matrix_id": "M1_AcidJuice", "pH": 2.5, "temp_K": 298.15, "is_wt": True},
        {"base_id": "FEAB_MUT_P00720_T157R_M1_AcidJuice", "uniprot_id": "P00720", "mature_mutation_str": "T157R", "matrix_id": "M1_AcidJuice", "pH": 2.25, "temp_K": 298.15, "is_wt": False},
        {"base_id": "FEAB_MUT_P00698_A49L_M4_ColdPasteur", "uniprot_id": "P00698", "mature_mutation_str": "A31L", "matrix_id": "M4_ColdPasteur", "pH": 6.4, "temp_K": 338.15, "is_wt": False},
    ]

    class _RepPaths:
        def __init__(self, base):
            self.md_dir = base.md_dir
            self.xtb_dir = base.xtb_dir / "md_replicates"
            self.results_dir = base.results_dir
            self.xtb_dir.mkdir(parents=True, exist_ok=True)
    rpaths = _RepPaths(paths)

    job_tag = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    scratch = Path(f"/tmp/feab_rep_{job_tag}")
    scratch.mkdir(parents=True, exist_ok=True)

    rows = []
    try:
        for lm in landmarks:
            # Load rep1 from verified Pilot 5.0 ns JSON
            rep1_j = paths.results_dir / "pilot_gate3/md_cases" / f"{lm['base_id']}.json"
            rep1 = json.loads(rep1_j.read_text(encoding="utf-8"))
            rep1["replicate"] = 1
            rep1["base_id"] = lm["base_id"]
            rows.append(rep1)

            # Run rep2 and rep3 (independent ig=-1 Langevin velocity seeds, 3.0 ns each!)
            for rep_idx in (2, 3):
                cid = f"{lm['base_id']}_rep{rep_idx}"
                out_j = rep_dir / f"{cid}.json"
                if out_j.is_file():
                    prev = json.loads(out_j.read_text(encoding="utf-8"))
                    if prev.get("status") == "OK":
                        prev["replicate"] = rep_idx
                        prev["base_id"] = lm["base_id"]
                        rows.append(prev)
                        print(f"[08a-rep] SKIP {cid} (already OK)", flush=True)
                        continue
                case = {
                    "case_id": cid,
                    "record_id": cid,
                    "uniprot_id": lm["uniprot_id"],
                    "mature_mutation_str": lm["mature_mutation_str"],
                    "matrix_id": lm["matrix_id"],
                    "pH": lm["pH"],
                    "temp_K": lm["temp_K"],
                    "is_wt": lm["is_wt"],
                    "holo_cif": cif_map[(lm["uniprot_id"], lm["mature_mutation_str"])],
                }
                print(f"[08a-rep] START {cid}", flush=True)
                res = m04c.run_one_case(case, rpaths, scratch, prod_ns=3.0, use_hmr=True)
                res["replicate"] = rep_idx
                res["base_id"] = lm["base_id"]
                out_j.write_text(json.dumps(res, indent=2), encoding="utf-8")
                rows.append(res)
                print(f"[08a-rep] DONE {cid} | RMSD={res['core_backbone_rmsd_A']}A | Hbonds={res['hbonds_prot_mean']} | GBSA={res['gbsa_dG_bind_kcal']} | LacInt={res['lactate_intrusion_rate']} | wall={res['wall_sec']}s", flush=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    df = pd.DataFrame(rows)
    df.to_parquet(rep_dir / "md_3rep_all.parquet", index=False)
    df.to_csv(rep_dir / "md_3rep_all.tsv", sep="\t", index=False)

    # Compute exact 3-replicate mean +/- SD summary table
    agg_rows = []
    for bid, g in df.groupby("base_id"):
        agg_rows.append({
            "base_id": bid,
            "n_reps": int(len(g)),
            "rmsd_mean_A": round(float(g["core_backbone_rmsd_A"].mean()), 3),
            "rmsd_sd_A": round(float(g["core_backbone_rmsd_A"].std(ddof=1)), 3),
            "cat_rmsf_mean_A": round(float(g["catalytic_loop_rmsf_A"].mean()), 3),
            "cat_rmsf_sd_A": round(float(g["catalytic_loop_rmsf_A"].std(ddof=1)), 3),
            "hbonds_mean": round(float(g["hbonds_prot_mean"].mean()), 2),
            "hbonds_sd": round(float(g["hbonds_prot_mean"].std(ddof=1)), 2),
            "gbsa_mean_kcal": round(float(g["gbsa_dG_bind_kcal"].mean()), 2),
            "gbsa_sd_kcal": round(float(g["gbsa_dG_bind_kcal"].std(ddof=1)), 2),
            "lac_intrusion_mean": round(float(g["lactate_intrusion_rate"].mean()), 4),
            "lac_intrusion_sd": round(float(g["lactate_intrusion_rate"].std(ddof=1)), 4),
        })
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(rep_dir / "md_3rep_summary.tsv", sep="\t", index=False)
    (rep_dir / "md_3rep_summary.json").write_text(json.dumps(agg_rows, indent=2), encoding="utf-8")
    print("\n[08a-rep] 3-Replicate Convergence Summary:\n" + agg_df.to_string(index=False), flush=True)
    return {"summary": agg_rows}


def main() -> None:
    paths = resolve_paths()
    c_res = run_msa_backed_chimera_holo(paths)
    r_res = run_md_replicates(paths)
    print("[08a] ALL JCIM POLISH RUNS DONE.", flush=True)


if __name__ == "__main__":
    main()
