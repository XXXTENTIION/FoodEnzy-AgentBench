#!/usr/bin/env python3
"""Phase 1 (Track F1): Curate Layers A/B/C and build S30/LOEO/LOMO/LOPO anti-leakage splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foodenzy_bench.project_config import DEFAULT_BIO_CLI_BIN, resolve_paths

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

FIREPROT_TARGET_ENZYMES = {
    "P00720": ("T4_Endolysin", "Endolysin_GH24", "Escherichia coli", "pg_muramidase_core"),
    "P03706": ("Lambda_Endolysin", "Endolysin_GH24", "Escherichia coli", "pg_muramidase_core"),
    "P00698": ("HEWL_E1105", "Lysozyme_GH22", "Gram_positive_foodborne", "pg_muramidase_core"),
    "P61626": ("Human_Lysozyme", "Lysozyme_GH22", "Gram_positive_foodborne", "pg_muramidase_core"),
    "P11436": ("AmiE_Amidase", "Amidase_Hydrolase", "Pseudomonas aeruginosa", "pg_amidase_core"),
    "Q8RJN5": ("Amidase_Q8RJN5", "Amidase_Hydrolase", "Food_microbe_hydrolase", "pg_amidase_core"),
    "P22505": ("BglB_GH1", "Glycosidase_GH1_GH18", "Paenibacillus_hydrolase", "chitotetraose"),
    "Q9UV68": ("Xylanase_C", "Glycosidase_GH1_GH18", "Food_hydrolase", "chitotetraose"),
    "P26514": ("Xylanase_A", "Glycosidase_GH1_GH18", "Food_hydrolase", "chitotetraose"),
    "P37957": ("EstA_Bacsu_Lipase", "Esterase_Lipase", "Bacillus subtilis", "c8_hsl"),
    "P19515": ("Lipase_P19515", "Esterase_Lipase", "Food_hydrolase", "c8_hsl"),
    "P00782": ("Subtilisin_BPN", "Protease_Nuclease_Hydrolase", "Bacillus amyloliquefaciens", "pentaglycine"),
    "P00644": ("Staph_Thermonuclease", "Protease_Nuclease_Hydrolase", "Staphylococcus aureus", "pg_amidase_core"),
    "P00648": ("Barnase_Bacillus", "Protease_Nuclease_Hydrolase", "Bacillus amyloliquefaciens", "pg_amidase_core"),
    "P00808": ("BetaLactamase_P00808", "BetaLactamase_Hydrolase", "Bacillus licheniformis", "pg_amidase_core"),
    "P62593": ("TEM1_BetaLactamase", "BetaLactamase_Hydrolase", "Escherichia coli", "pg_amidase_core"),
}

PG_FAMILY_MAP = {
    "Q59976_STRSQ_Romero_2015": ("Glycosidase_GH1_GH18", "M0_Buffer"),
    "ESTA_BACSU_Nutschel_2020": ("Esterase_Lipase", "M4_ColdPasteur"),
    "AMIE_PSEAE_Wrenbeck_2017": ("Amidase_Hydrolase", "M0_Buffer"),
    "A0A247D711_LISMN_Stadelmann_2021": ("Listeria_Enzyme", "M0_Buffer"),
    "BLAT_ECOLX_Firnberg_2014": ("BetaLactamase_Hydrolase", "M0_Buffer"),
    "BLAT_ECOLX_Jacquier_2013": ("BetaLactamase_Hydrolase", "M0_Buffer"),
    "A4GRB6_PSEAI_Chen_2020": ("BetaLactamase_Hydrolase", "M0_Buffer"),
    "VG08_BPP22_Tsuboyama_2023_2GP8": ("Phage_Protein", "M0_Buffer"),
    "VRPI_BPT7_Tsuboyama_2023_2WNM": ("Phage_Protein", "M0_Buffer"),
    "Q837P4_ENTFA_Meier_2023": ("Enterococcus_Protein", "M0_Buffer"),
}

GRAMPA_SOURCE_PATHOGENS = {
    "E. coli": "E_coli",
    "S. aureus": "S_aureus",
    "P. aeruginosa": "P_aeruginosa",
    "S. typhimurium": "S_enterica",
    "S. enterica": "S_enterica",
    "C. albicans": "C_albicans",
}

GRAMPA_SCARCE_FOOD_TARGETS = {
    "L. monocytogenes": "L_monocytogenes",
    "B. cereus": "B_cereus",
    "C. sakazakii": "C_sakazakii",
    "P. mirabilis": "P_mirabilis",
    "A. salmonicida": "A_salmonicida",
    "B. cinerea": "B_cinerea",
}

GRAMPA_PROBIOTIC_SAFETY = {
    "L. lactis": "L_lactis",
}


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def is_clean_seq(seq: str, min_len: int = 8, max_len: int = 2000) -> bool:
    if not isinstance(seq, str):
        return False
    s = seq.strip().upper()
    return min_len <= len(s) <= max_len and set(s).issubset(VALID_AA)


def run_mmseqs_cluster(
    seqs: dict[str, str],
    scratch_dir: Path,
    tag: str,
    min_seq_id: float = 0.30,
    coverage: float = 0.80,
    threads: int = 8,
) -> dict[str, str]:
    """Exact high-sensitivity all-vs-all mmseqs search + Union-Find Connected Components (0 cross-split leakage)."""
    mmseqs = DEFAULT_BIO_CLI_BIN / "mmseqs"
    assert mmseqs.is_file(), f"Missing mmseqs at {mmseqs}"
    wdir = scratch_dir / f"mmseqs_cc_{tag}"
    wdir.mkdir(parents=True, exist_ok=True)
    fasta = wdir / "input.faa"
    keys = sorted(seqs.keys())
    with fasta.open("w", encoding="utf-8") as fh:
        for sid in keys:
            fh.write(f">{sid}\n{seqs[sid]}\n")
    hits_tsv = wdir / "all_vs_all.tsv"
    tmp_dir = wdir / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    cmd = [
        str(mmseqs), "easy-search",
        str(fasta), str(fasta), str(hits_tsv), str(tmp_dir),
        "--min-seq-id", str(min_seq_id),
        "-c", str(coverage),
        "--cov-mode", "0",
        "-s", "7.5",
        "--max-seqs", "2000",
        "--threads", str(threads),
        "-v", "1",
    ]
    subprocess.run(cmd, check=True)
    parent = {k: k for k in keys}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    with hits_tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            q, t = parts[0], parts[1]
            if q in parent and t in parent:
                union(q, t)
    mapping = {k: find(k) for k in keys}
    assert set(mapping.keys()) == set(keys), f"Cluster count mismatch for {tag}"
    return mapping

def curate_layer_a(paths) -> pd.DataFrame:
    df = pd.read_parquet(paths.raw_dir / "proteingym/proteingym_hydrolase_microbe.parquet")
    wt_col = "target_seq" if "target_seq" in df.columns else "target_seq_x"
    rows = []
    for _, r in df.iterrows():
        wt = str(r[wt_col]).strip().upper()
        mut_seq = str(r["mutated_sequence"]).strip().upper()
        score = float(r["DMS_score"])
        if not (is_clean_seq(wt, 20, 2000) and is_clean_seq(mut_seq, 20, 2000) and np.isfinite(score)):
            continue
        dms_id = str(r["DMS_id"])
        fam, matrix_id = PG_FAMILY_MAP[dms_id]
        mut_str = str(r["mutant"]).strip()
        rows.append({
            "record_id": f"PG_{dms_id}_{mut_str}",
            "dms_id": dms_id,
            "uniprot_id": str(r["UniProt_ID"]),
            "enzyme_family": fam,
            "taxon": str(r["taxon"]),
            "source_organism": str(r["source_organism"]),
            "coarse_selection_type": str(r["coarse_selection_type"]),
            "wt_sequence": wt,
            "mutated_sequence": mut_seq,
            "mutation_str": mut_str,
            "n_mutations": len(mut_str.split(":")),
            "seq_sha256": sha256_str(mut_seq),
            "parent_seq_sha256": sha256_str(wt),
            "dms_score": score,
            "dms_score_bin": int(r["DMS_score_bin"]) if pd.notna(r["DMS_score_bin"]) else -1,
            "matrix_id": matrix_id,
            "evidence_tier": "E1_direct_exp",
            "source_provenance": f"ProteinGym_v1.1:{dms_id}",
        })
    out = pd.DataFrame(rows).drop_duplicates(subset=["record_id"]).reset_index(drop=True)
    assert len(out) > 20000 and out["dms_score"].notna().all()
    return out


def curate_layer_b(paths) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    fp = pd.read_csv(paths.raw_dir / "fireprotdb/fireprotdb_results.csv", low_memory=False)
    sub = fp[fp["uniprot_id"].isin(FIREPROT_TARGET_ENZYMES.keys())].copy()

    sub["ddG_num"] = pd.to_numeric(sub["ddG"], errors="coerce")
    sub["dTm_num"] = pd.to_numeric(sub["dTm"], errors="coerce")
    sub["pH_num"] = pd.to_numeric(sub["pH"], errors="coerce")
    sub["tm_num"] = pd.to_numeric(sub["tm"], errors="coerce")
    paired_sign = sub.dropna(subset=["ddG_num", "dTm_num"])
    sign_corr = float(paired_sign["ddG_num"].corr(paired_sign["dTm_num"])) if len(paired_sign) >= 10 else 0.0
    ddg_sign_multiplier = -1.0 if sign_corr < 0 else 1.0
    qc_info = {
        "fireprot_raw_subset_rows": int(len(sub)),
        "paired_ddg_dtm_count": int(len(paired_sign)),
        "empirical_corr_ddg_dtm": round(sign_corr, 4),
        "ddg_to_stability_gain_multiplier": ddg_sign_multiplier,
    }

    mut_rows = []
    rejected_align = 0
    rejected_prov = 0
    rejected_val = 0

    for _, r in sub.iterrows():
        uid = str(r["uniprot_id"]).strip()
        wt_seq = str(r["sequence"]).strip().upper()
        if not is_clean_seq(wt_seq, 30, 2000):
            rejected_align += 1
            continue
        try:
            pos = int(float(r["position"]))
        except Exception:
            rejected_align += 1
            continue
        wt_aa = str(r["wild_type"]).strip().upper()
        mut_aa = str(r["mutation"]).strip().upper()
        if (
            len(wt_aa) != 1 or len(mut_aa) != 1
            or wt_aa not in VALID_AA or mut_aa not in VALID_AA
            or wt_aa == mut_aa
            or not (1 <= pos <= len(wt_seq))
            or wt_seq[pos - 1] != wt_aa
        ):
            rejected_align += 1
            continue

        pmid = ""
        if pd.notna(r.get("publication_pubmed")):
            try:
                pmid = "PMID:" + str(int(float(r["publication_pubmed"])))
            except Exception:
                pmid = str(r["publication_pubmed"]).strip()
        doi = ""
        if pd.notna(r.get("publication_doi")) and str(r["publication_doi"]).strip() not in ("", "nan", "None"):
            doi = "DOI:" + str(r["publication_doi"]).strip()
        prov = ";".join([x for x in (pmid, doi) if x])
        if not prov:
            rejected_prov += 1
            continue

        dtm = float(r["dTm_num"]) if pd.notna(r["dTm_num"]) else np.nan
        ddg = float(r["ddG_num"]) if pd.notna(r["ddG_num"]) else np.nan
        if np.isnan(dtm) and np.isnan(ddg):
            rejected_val += 1
            continue

        ph = float(r["pH_num"]) if pd.notna(r["pH_num"]) else np.nan
        if not np.isnan(ph) and ph <= 4.5:
            matrix_id = "M1_AcidJuice"
        elif not np.isnan(ph) and ph < 6.0:
            matrix_id = "M1b_MildAcid"
        elif not np.isnan(dtm):
            matrix_id = "M4_ColdPasteur"
        else:
            matrix_id = "M0_Buffer"

        mut_seq = wt_seq[:pos - 1] + mut_aa + wt_seq[pos:]
        mut_str = f"{wt_aa}{pos}{mut_aa}"
        ename, efamily, pathogen, sub_id = FIREPROT_TARGET_ENZYMES[uid]
        stab_gain_ddg = ddg * ddg_sign_multiplier if not np.isnan(ddg) else np.nan

        mut_rows.append({
            "uniprot_id": uid,
            "enzyme_name": ename,
            "enzyme_family": efamily,
            "target_pathogen": pathogen,
            "canonical_substrate_id": sub_id,
            "pdb_id": str(r.get("pdb_id", "")) if pd.notna(r.get("pdb_id")) else "",
            "wt_sequence": wt_seq,
            "mutated_sequence": mut_seq,
            "mutation_str": mut_str,
            "position": pos,
            "wt_aa": wt_aa,
            "mut_aa": mut_aa,
            "matrix_id": matrix_id,
            "pH": ph,
            "raw_dTm": dtm,
            "raw_ddG": ddg,
            "stability_gain_ddg": stab_gain_ddg,
            "tm_C": float(r["tm_num"]) if pd.notna(r["tm_num"]) else np.nan,
            "is_in_catalytic_pocket": bool(r["is_in_catalytic_pocket"]) if pd.notna(r.get("is_in_catalytic_pocket")) else False,
            "pmid_or_doi": prov,
        })

    qc_info["rejected_alignment"] = rejected_align
    qc_info["rejected_missing_provenance"] = rejected_prov
    qc_info["rejected_missing_value"] = rejected_val

    raw_mut_df = pd.DataFrame(mut_rows)
    agg_rows = []
    for (uid, mut_str, mid), grp in raw_mut_df.groupby(["uniprot_id", "mutation_str", "matrix_id"], sort=True):
        first = grp.iloc[0]
        med_dtm = float(grp["raw_dTm"].median()) if grp["raw_dTm"].notna().any() else np.nan
        med_ddg = float(grp["raw_ddG"].median()) if grp["raw_ddG"].notna().any() else np.nan
        med_gain_ddg = float(grp["stability_gain_ddg"].median()) if grp["stability_gain_ddg"].notna().any() else np.nan
        med_ph = float(grp["pH"].median()) if grp["pH"].notna().any() else 7.0
        med_tm = float(grp["tm_C"].median()) if grp["tm_C"].notna().any() else np.nan
        if not np.isnan(med_gain_ddg):
            primary_metric_type = "stability_gain_ddg_kcal_mol"
            primary_target = med_gain_ddg
        else:
            primary_metric_type = "dTm_C"
            primary_target = med_dtm
        provs = sorted({p for s in grp["pmid_or_doi"] for p in s.split(";") if p})
        agg_rows.append({
            "record_id": f"FEAB_MUT_{uid}_{mut_str}_{mid}",
            "record_type": "mutation_phenotype",
            "uniprot_id": uid,
            "enzyme_name": first["enzyme_name"],
            "enzyme_family": first["enzyme_family"],
            "target_pathogen": first["target_pathogen"],
            "canonical_substrate_id": first["canonical_substrate_id"],
            "pdb_id": first["pdb_id"],
            "wt_sequence": first["wt_sequence"],
            "mutated_sequence": first["mutated_sequence"],
            "mutation_str": mut_str,
            "position": int(first["position"]),
            "wt_aa": first["wt_aa"],
            "mut_aa": first["mut_aa"],
            "seq_sha256": sha256_str(first["mutated_sequence"]),
            "parent_seq_sha256": sha256_str(first["wt_sequence"]),
            "matrix_id": mid,
            "pH": med_ph,
            "raw_dTm": med_dtm,
            "raw_ddG": med_ddg,
            "stability_gain_ddg": med_gain_ddg,
            "tm_C": med_tm,
            "primary_metric_type": primary_metric_type,
            "primary_target": float(primary_target),
            "n_replicates": int(len(grp)),
            "is_in_catalytic_pocket": bool(grp["is_in_catalytic_pocket"].any()),
            "evidence_tier": "E1_direct_exp",
            "source_provenance": "FireProtDB;" + ";".join(provs[:5]),
        })

    mut_df = pd.DataFrame(agg_rows)
    acid_pairs = set(zip(
        mut_df.loc[mut_df["matrix_id"] == "M1_AcidJuice", "uniprot_id"],
        mut_df.loc[mut_df["matrix_id"] == "M1_AcidJuice", "mutation_str"],
    ))
    neut_pairs = set(zip(
        mut_df.loc[mut_df["matrix_id"].isin(["M0_Buffer", "M4_ColdPasteur"]), "uniprot_id"],
        mut_df.loc[mut_df["matrix_id"].isin(["M0_Buffer", "M4_ColdPasteur"]), "mutation_str"],
    ))
    paired = acid_pairs & neut_pairs
    mut_df["has_paired_acid_neutral"] = [
        (u, m) in paired for u, m in zip(mut_df["uniprot_id"], mut_df["mutation_str"])
    ]
    qc_info["curated_unique_mutation_matrix_records"] = int(len(mut_df))
    qc_info["paired_acid_neutral_unique_mutants"] = int(len(paired))

    scaf_rows = []
    iomp = pd.read_csv("/public/home/zhouzc/projects/FoodLysinMine-Synergy/data/curated/iomp_gold.tsv", sep="\t")
    for _, r in iomp.iterrows():
        seq = str(r["sequence"]).strip().upper()
        if not is_clean_seq(seq, 40, 1800):
            continue
        ref = str(r.get("reference", "")).strip() or ("NCBI:" + str(r.get("accession", "")))
        scaf_rows.append({
            "record_id": "FEAB_IOMP_" + str(r["seq_id"]),
            "record_type": "scaffold_iomp",
            "enzyme_name": str(r["name"]),
            "accession": str(r["accession"]),
            "enzyme_family": "Endolysin_iOMP_Panel",
            "target_pathogen": str(r.get("host_genus", "Foodborne_bacteria")),
            "canonical_substrate_id": "pg_muramidase_core",
            "sequence": seq,
            "seq_sha256": sha256_str(seq),
            "seq_len": len(seq),
            "y_binary": int(r["y_iomp"]),
            "pI": float(r["pI"]) if pd.notna(r.get("pI")) else np.nan,
            "helix_mu_h": float(r["helix_mu_h"]) if pd.notna(r.get("helix_mu_h")) else np.nan,
            "helix_arg_ratio": float(r["helix_arg_ratio"]) if pd.notna(r.get("helix_arg_ratio")) else np.nan,
            "evidence_tier": str(r.get("evidence_tier", "E1")),
            "source_provenance": "iomp_gold:" + ref,
        })

    anti = pd.read_csv("/public/home/zhouzc/anti/data/curated/master_benchmark_v1.tsv", sep="\t")
    chit = anti[anti["class_label"] == "POS_CHITINASE"]
    for _, r in chit.iterrows():
        seq = str(r["sequence"]).strip().upper()
        if not is_clean_seq(seq, 60, 1800):
            continue
        acc = str(r["accession"])
        scaf_rows.append({
            "record_id": "FEAB_CHIT_" + acc,
            "record_type": "scaffold_chitinase",
            "enzyme_name": str(r["protein_name"]),
            "accession": acc,
            "enzyme_family": "Chitinase_" + str(r["family"]),
            "target_pathogen": "Fungi_Antifungal",
            "canonical_substrate_id": "chitotetraose",
            "sequence": seq,
            "seq_sha256": sha256_str(seq),
            "seq_len": len(seq),
            "y_binary": 1,
            "pI": np.nan,
            "helix_mu_h": np.nan,
            "helix_arg_ratio": np.nan,
            "evidence_tier": str(r.get("tier", "E1")),
            "source_provenance": "UniProt:" + acc + ";PDB:" + str(r.get("best_pdb_id", "")),
        })

    lm = json.loads((paths.raw_dir / "literature/landmark_sequences.json").read_text(encoding="utf-8"))
    for uid, rec in lm["uniprot_landmarks"].items():
        seq = str(rec["sequence"]).strip().upper()
        if not is_clean_seq(seq, 40, 1800):
            continue
        sub_id = "c8_hsl" if "Lactonase" in rec["enzyme_class"] else (
            "chitotetraose" if "Chitinase" in rec["enzyme_class"] else "pg_muramidase_core"
        )
        scaf_rows.append({
            "record_id": "FEAB_LM_" + uid,
            "record_type": "scaffold_landmark",
            "enzyme_name": rec["name"],
            "accession": uid,
            "enzyme_family": rec["enzyme_class"],
            "target_pathogen": rec["target_pathogen"],
            "canonical_substrate_id": sub_id,
            "sequence": seq,
            "seq_sha256": sha256_str(seq),
            "seq_len": len(seq),
            "y_binary": 1,
            "pI": np.nan,
            "helix_mu_h": np.nan,
            "helix_arg_ratio": np.nan,
            "evidence_tier": "E1_landmark",
            "source_provenance": rec["reference"],
        })

    scaf_df = pd.DataFrame(scaf_rows).drop_duplicates(subset=["record_id"]).reset_index(drop=True)
    qc_info["curated_scaffold_records"] = int(len(scaf_df))
    return mut_df, scaf_df, qc_info


def curate_layer_c(paths) -> pd.DataFrame:
    g = pd.read_csv(paths.raw_dir / "grampa/grampa.csv")
    g = g[g["is_modified"] == False].copy()
    g["seq_clean"] = g["sequence"].astype(str).str.strip().str.upper()
    g = g[g["seq_clean"].map(lambda s: is_clean_seq(s, 8, 80))].copy()
    g["val_num"] = pd.to_numeric(g["value"], errors="coerce")
    g = g[g["val_num"].notna() & np.isfinite(g["val_num"])].copy()

    all_map = {}
    role_map = {}
    for k, v in GRAMPA_SOURCE_PATHOGENS.items():
        all_map[k] = v
        role_map[v] = "LOPO_source"
    for k, v in GRAMPA_SCARCE_FOOD_TARGETS.items():
        all_map[k] = v
        role_map[v] = "LOPO_target"
    for k, v in GRAMPA_PROBIOTIC_SAFETY.items():
        all_map[k] = v
        role_map[v] = "probiotic_safety"

    g = g[g["bacterium"].isin(all_map.keys())].copy()
    g["pathogen_canon"] = g["bacterium"].map(all_map)
    g["domain_role"] = g["pathogen_canon"].map(role_map)

    agg_rows = []
    for (seq, patho), grp in g.groupby(["seq_clean", "pathogen_canon"], sort=True):
        mean_log10_mic = float(grp["val_num"].mean())
        mic_uM = float(10.0 ** mean_log10_mic)
        active = int(mic_uM <= 16.0)
        dbs = sorted({str(x) for x in grp["database"].dropna().unique()})
        sh = sha256_str(seq)
        agg_rows.append({
            "record_id": f"GRAMPA_{patho}_{sh[:16]}",
            "sequence": seq,
            "seq_sha256": sh,
            "seq_len": len(seq),
            "pathogen": patho,
            "domain_role": role_map[patho],
            "log10_mic_uM": mean_log10_mic,
            "mic_uM": mic_uM,
            "active_mic_le_16uM": active,
            "n_measurements": int(len(grp)),
            "evidence_tier": "E1_direct_exp",
            "source_provenance": "GRAMPA:" + ";".join(dbs[:4]),
        })
    out = pd.DataFrame(agg_rows).reset_index(drop=True)
    assert len(out) > 5000 and out["log10_mic_uM"].notna().all()
    return out


def build_splits(
    layer_a: pd.DataFrame,
    mut_df: pd.DataFrame,
    scaf_df: pd.DataFrame,
    layer_c: pd.DataFrame,
    scratch_dir: Path,
    threads: int,
) -> dict:
    all_prot_seqs: dict[str, str] = {}
    for _, r in layer_a[["parent_seq_sha256", "wt_sequence"]].drop_duplicates().iterrows():
        all_prot_seqs[r["parent_seq_sha256"]] = r["wt_sequence"]
    for _, r in mut_df[["parent_seq_sha256", "wt_sequence"]].drop_duplicates().iterrows():
        all_prot_seqs[r["parent_seq_sha256"]] = r["wt_sequence"]
    for _, r in scaf_df[["seq_sha256", "sequence"]].drop_duplicates().iterrows():
        all_prot_seqs[r["seq_sha256"]] = r["sequence"]

    clu30_prot = run_mmseqs_cluster(all_prot_seqs, scratch_dir, "prot30", min_seq_id=0.30, coverage=0.80, threads=threads)
    layer_a["cluster_30"] = layer_a["parent_seq_sha256"].map(clu30_prot)
    mut_df["cluster_30"] = mut_df["parent_seq_sha256"].map(clu30_prot)
    scaf_df["cluster_30"] = scaf_df["seq_sha256"].map(clu30_prot)

    rng = np.random.default_rng(42)
    unique_clusters = sorted(set(clu30_prot.values()))
    perm = rng.permutation(unique_clusters)
    n_hold = max(1, int(round(0.20 * len(perm))))
    holdout_clusters = set(perm[:n_hold])
    cv_clusters = list(perm[n_hold:])
    cluster_split = {}
    for c in holdout_clusters:
        cluster_split[c] = ("holdout", -1)
    for i, c in enumerate(cv_clusters):
        cluster_split[c] = ("cv", i % 5)

    s30_rows = []
    for sid in sorted(all_prot_seqs.keys()):
        c30 = clu30_prot[sid]
        sp, fold = cluster_split[c30]
        s30_rows.append({"seq_sha256": sid, "cluster_30": c30, "split_role": sp, "cv_fold": fold})
    s30_df = pd.DataFrame(s30_rows)

    fam_votes: dict[str, list[str]] = {}
    for df_src in (mut_df[["cluster_30", "enzyme_family"]], layer_a[["cluster_30", "enzyme_family"]]):
        for c30, fam in zip(df_src["cluster_30"], df_src["enzyme_family"]):
            fam_votes.setdefault(c30, []).append(fam)
    cluster_canon_fam = {
        c30: pd.Series(fams).value_counts().index[0] for c30, fams in fam_votes.items()
    }
    loeo_target_families = [
        "Endolysin_GH24",
        "Lysozyme_GH22",
        "Amidase_Hydrolase",
        "Glycosidase_GH1_GH18",
        "Esterase_Lipase",
    ]
    loeo_rows = []
    for held_fam in loeo_target_families:
        for c30, cfam in sorted(cluster_canon_fam.items()):
            loeo_rows.append({
                "loeo_task": f"LOEO_hide_{held_fam}",
                "heldout_family": held_fam,
                "cluster_30": c30,
                "cluster_family": cfam,
                "split_role": "test" if cfam == held_fam else "train",
            })
    loeo_df = pd.DataFrame(loeo_rows)

    lomo_rows = []
    for target_matrix in ["M1_AcidJuice", "M4_ColdPasteur"]:
        for _, r in mut_df.iterrows():
            if r["matrix_id"] == target_matrix:
                role = "test_target_matrix"
            elif r["matrix_id"] == "M0_Buffer":
                role = "train_neutral_buffer"
            else:
                role = "aux_other_matrix"
            lomo_rows.append({
                "lomo_task": f"LOMO_M0_to_{target_matrix}",
                "record_id": r["record_id"],
                "uniprot_id": r["uniprot_id"],
                "mutation_str": r["mutation_str"],
                "matrix_id": r["matrix_id"],
                "cluster_30": r["cluster_30"],
                "has_paired_acid_neutral": bool(r["has_paired_acid_neutral"]),
                "split_role": role,
            })
    lomo_df = pd.DataFrame(lomo_rows)

    pep_seqs = dict(layer_c[["seq_sha256", "sequence"]].drop_duplicates().values)
    clu40_pep = run_mmseqs_cluster(pep_seqs, scratch_dir, "pep40", min_seq_id=0.40, coverage=0.80, threads=threads)
    layer_c["cluster_40"] = layer_c["seq_sha256"].map(clu40_pep)

    source_clusters = set(layer_c.loc[layer_c["domain_role"] == "LOPO_source", "cluster_40"])
    lopo_rows = []
    for target_p in sorted(set(GRAMPA_SCARCE_FOOD_TARGETS.values())):
        t_df = layer_c[layer_c["pathogen"] == target_p].copy()
        t_iso = t_df[~t_df["cluster_40"].isin(source_clusters)].copy()
        t_iso_dedup = t_iso.sort_values("record_id").drop_duplicates(subset=["cluster_40"]).reset_index(drop=True)
        for k in (5, 10, 20):
            for seed in (42, 43, 44, 45, 46):
                rgen = np.random.default_rng(seed * 100 + k)
                pos_idx = t_iso_dedup.index[t_iso_dedup["active_mic_le_16uM"] == 1].to_numpy()
                neg_idx = t_iso_dedup.index[t_iso_dedup["active_mic_le_16uM"] == 0].to_numpy()
                n_pos = min(k // 2 + (k % 2), max(1, len(pos_idx) - 2)) if len(pos_idx) >= 3 else min(1, len(pos_idx))
                n_neg = min(k - n_pos, max(1, len(neg_idx) - 2)) if len(neg_idx) >= 3 else min(1, len(neg_idx))
                if n_pos + n_neg < 2 or len(t_iso_dedup) < 10:
                    continue
                sup_pos = set(rgen.choice(pos_idx, size=n_pos, replace=False).tolist()) if n_pos > 0 else set()
                sup_neg = set(rgen.choice(neg_idx, size=n_neg, replace=False).tolist()) if n_neg > 0 else set()
                sup_idx = sup_pos | sup_neg
                for idx_i, row in t_iso_dedup.iterrows():
                    lopo_rows.append({
                        "lopo_task": f"LOPO_{target_p}_K{k}_seed{seed}",
                        "target_pathogen": target_p,
                        "k_shot": k,
                        "seed": seed,
                        "record_id": row["record_id"],
                        "seq_sha256": row["seq_sha256"],
                        "cluster_40": row["cluster_40"],
                        "active_mic_le_16uM": int(row["active_mic_le_16uM"]),
                        "log10_mic_uM": float(row["log10_mic_uM"]),
                        "split_role": "support" if idx_i in sup_idx else "query",
                    })
    lopo_df = pd.DataFrame(lopo_rows)

    return {
        "s30": s30_df,
        "loeo": loeo_df,
        "lomo": lomo_df,
        "lopo": lopo_df,
        "stats": {
            "unique_protein_scaffolds": len(all_prot_seqs),
            "protein_cluster_30_count": len(unique_clusters),
            "unique_peptides": len(pep_seqs),
            "peptide_cluster_40_count": len(set(clu40_pep.values())),
            "lopo_source_cluster_40_count": len(source_clusters),
            "lopo_targets_built": sorted(lopo_df["target_pathogen"].unique().tolist()) if len(lopo_df) else [],
            "lopo_isolated_target_cluster_counts": {
                tp: int(lopo_df.loc[lopo_df["target_pathogen"] == tp, "cluster_40"].nunique())
                for tp in sorted(lopo_df["target_pathogen"].unique().tolist())
            } if len(lopo_df) else {},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    paths = resolve_paths()
    paths.curated_dir.mkdir(parents=True, exist_ok=True)
    paths.splits_dir.mkdir(parents=True, exist_ok=True)

    print("[01b] Curating Layer A (ProteinGym v1.1)...", flush=True)
    layer_a = curate_layer_a(paths)
    print("  Layer A:", len(layer_a), "mutations across", layer_a["dms_id"].nunique(), "DMS assays", flush=True)

    print("[01b] Curating Layer B (FoodEnzy-DB v1.0)...", flush=True)
    mut_df, scaf_df, b_qc = curate_layer_b(paths)
    print("  Layer B mutations:", len(mut_df), "scaffolds:", len(scaf_df), flush=True)
    print("  Layer B QC:", b_qc, flush=True)

    print("[01b] Curating Layer C (GRAMPA foodborne-pathogen MIC)...", flush=True)
    layer_c = curate_layer_c(paths)
    print("  Layer C:", len(layer_c), "rows across", layer_c["pathogen"].nunique(), "species", flush=True)

    print("[01b] Running mmseqs2 clustering & constructing S30/LOEO/LOMO/LOPO splits...", flush=True)
    splits = build_splits(layer_a, mut_df, scaf_df, layer_c, args.scratch_dir, args.threads)

    layer_a.to_parquet(paths.curated_dir / "layer_a_proteingym_dms.parquet", index=False)
    mut_df.to_parquet(paths.curated_dir / "foodenzy_db_v1.parquet", index=False)
    scaf_df.to_parquet(paths.curated_dir / "foodenzy_scaffolds_v1.parquet", index=False)
    layer_c.to_parquet(paths.curated_dir / "layer_c_imbalanced_mic.parquet", index=False)

    splits["s30"].to_parquet(paths.splits_dir / "s30_cv_holdout.parquet", index=False)
    splits["loeo"].to_parquet(paths.splits_dir / "loeo_family_splits.parquet", index=False)
    splits["lomo"].to_parquet(paths.splits_dir / "lomo_matrix_splits.parquet", index=False)
    splits["lopo"].to_parquet(paths.splits_dir / "lopo_fewshot_splits.parquet", index=False)

    summary = {
        "layer_a_rows": int(len(layer_a)),
        "layer_a_dms_counts": layer_a["dms_id"].value_counts().to_dict(),
        "layer_b_mutation_rows": int(len(mut_df)),
        "layer_b_matrix_counts": mut_df["matrix_id"].value_counts().to_dict(),
        "layer_b_enzyme_counts": mut_df["enzyme_name"].value_counts().to_dict(),
        "layer_b_scaffold_rows": int(len(scaf_df)),
        "layer_b_scaffold_types": scaf_df["record_type"].value_counts().to_dict(),
        "layer_b_qc": b_qc,
        "layer_c_rows": int(len(layer_c)),
        "layer_c_pathogen_counts": layer_c["pathogen"].value_counts().to_dict(),
        "split_stats": splits["stats"],
    }
    out_json = paths.results_dir / "f1_curation" / "curation_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[01b] Wrote", out_json, flush=True)


if __name__ == "__main__":
    main()
