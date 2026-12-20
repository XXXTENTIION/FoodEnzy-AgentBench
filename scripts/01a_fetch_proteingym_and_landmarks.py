#!/usr/bin/env python3
"""Fetch targeted ProteinGym v1 enzyme/microbe DMS subset (via hf-mirror to /tmp) & landmark UniProt/EPMC metadata."""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]

TARGET_DMS_IDS = [
    "Q59976_STRSQ_Romero_2015",            # GH1 beta-glucosidase hydrolase (Activity)
    "ESTA_BACSU_Nutschel_2020",            # B. subtilis LipA esterase T50 (Stability)
    "AMIE_PSEAE_Wrenbeck_2017",            # P. aeruginosa amidase (Activity)
    "A0A247D711_LISMN_Stadelmann_2021",    # L. monocytogenes enzyme (Activity)
    "BLAT_ECOLX_Firnberg_2014",            # E. coli TEM-1 beta-lactamase (OrganismalFitness)
    "BLAT_ECOLX_Jacquier_2013",            # E. coli TEM-1 beta-lactamase (OrganismalFitness)
    "A4GRB6_PSEAI_Chen_2020",              # P. aeruginosa VIM-2 metallo-hydrolase (OrganismalFitness)
    "VG08_BPP22_Tsuboyama_2023_2GP8",      # Salmonella phage P22 (Stability)
    "VRPI_BPT7_Tsuboyama_2023_2WNM",       # E. coli phage T7 (Stability)
    "Q837P4_ENTFA_Meier_2023",             # Enterococcus faecalis (Activity)
]

LANDMARK_UNIPROT = {
    "P00720": ("T4_Endolysin", "Endolysin_GH24", "Escherichia coli", "PMID:2002561;FireProtDB"),
    "P03706": ("Lambda_Endolysin", "Endolysin_GH24", "Escherichia coli", "FireProtDB"),
    "P00698": ("HEWL_E1105", "Lysozyme_GH22", "Gram_positive_foodborne", "FireProtDB;E1105"),
    "P61626": ("Human_Lysozyme", "Lysozyme_GH22", "Gram_positive_foodborne", "FireProtDB"),
    "P10547": ("Lysostaphin", "Lysostaphin_M23", "Staphylococcus aureus", "UniProt:P10547"),
    "P15057": ("Cpl1_Endolysin", "Endolysin_GH25", "Streptococcus pneumoniae", "UniProt:P15057"),
    "P07254": ("SmChiA", "Chitinase_GH18", "Fungi_Antifungal", "UniProt:P07254"),
    "P11797": ("SmChiB", "Chitinase_GH18", "Fungi_Antifungal", "UniProt:P11797"),
    "P20533": ("BcChiA1", "Chitinase_GH18", "Fungi_Antifungal", "UniProt:P20533"),
    "Q9L8R8": ("AiiA_Lactonase", "QQ_Lactonase", "Pseudomonas_spoilage", "UniProt:Q9L8R8"),
    "Q97VT7": ("SsoPox_Lactonase", "QQ_Lactonase", "Pseudomonas_spoilage", "UniProt:Q97VT7"),
    "A0A060I7W2": ("MomL_Lactonase", "QQ_Lactonase", "Pseudomonas_Vibrio", "UniProt:A0A060I7W2"),
}


def fetch_proteingym_subset() -> Path:
    out_pq = ROOT / "data/raw/proteingym/proteingym_hydrolase_microbe.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 100_000:
        print(f"[01a] Cached {out_pq}", flush=True)
        return out_pq
    meta = pd.read_csv(ROOT / "data/raw/proteingym/DMS_substitutions.csv")
    meta_sub = meta[meta["DMS_id"].isin(TARGET_DMS_IDS)].copy()
    print(f"[01a] Matched {len(meta_sub)}/{len(TARGET_DMS_IDS)} metadata rows", flush=True)

    frames = []
    with tempfile.TemporaryDirectory(prefix="feab_pg_") as tmpd:
        for i in range(5):
            fn = f"DMS_substitutions/train-0000{i}-of-00005.parquet"
            t0 = time.time()
            local_p = hf_hub_download(
                repo_id="OATML-Markslab/ProteinGym_v1",
                repo_type="dataset",
                filename=fn,
                local_dir=tmpd,
            )
            df = pd.read_parquet(local_p)
            id_col = "DMS_id" if "DMS_id" in df.columns else [c for c in df.columns if "dms" in c.lower()][0]
            hit = df[df[id_col].isin(TARGET_DMS_IDS)].copy()
            print(f"  shard {i}: total={len(df):7d}, matched={len(hit):6d} ({time.time()-t0:.1f}s) cols={list(df.columns)}", flush=True)
            if len(hit) > 0:
                frames.append(hit)
    full = pd.concat(frames, ignore_index=True)
    full = full.merge(
        meta_sub[["DMS_id", "UniProt_ID", "taxon", "source_organism", "target_seq", "coarse_selection_type", "raw_DMS_phenotype_name"]],
        on="DMS_id",
        how="left",
    )
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(out_pq, index=False)
    print(f"[01a] Saved {out_pq} ({len(full)} rows, {out_pq.stat().st_size/1e6:.2f} MB)", flush=True)
    return out_pq


def fetch_landmarks() -> Path:
    out_json = ROOT / "data/raw/literature/landmark_sequences.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.trust_env = False
    s.headers.update({"User-Agent": "FoodEnzyAgentBench/1.0 (academic research)"})
    records = {}
    for uid, (name, eclass, pathogen, ref) in LANDMARK_UNIPROT.items():
        r = s.get(f"https://rest.uniprot.org/uniprotkb/{uid}.json", timeout=20)
        if r.ok:
            jd = r.json()
            seq = jd.get("sequence", {}).get("value", "")
            pdb_ids = [x["id"] for x in jd.get("uniProtKBCrossReferences", []) if x.get("database") == "PDB"]
            records[uid] = {
                "uniprot_id": uid,
                "name": name,
                "enzyme_class": eclass,
                "target_pathogen": pathogen,
                "reference": ref,
                "sequence": seq,
                "length": len(seq),
                "pdb_ids": pdb_ids[:5],
            }
            print(f"  [UniProt] OK {uid} ({name}): len={len(seq)} pdbs={pdb_ids[:3]}", flush=True)
        else:
            print(f"  [UniProt] WARN {uid}: HTTP {r.status_code}", flush=True)
        time.sleep(0.35)

    # Also query EuropePMC for 2026 landmark papers (LysGPK, MLE-19, Lys6, DepPM75, CBI4, PbChi) to confirm accession mentions
    epmc_meta = {}
    for label, q in [
        ("LysGPK", "EXT_ID:42956452"),
        ("MLE-19", "EXT_ID:42547016"),
        ("Lys6", "EXT_ID:43138860"),
        ("DepPM75", "DOI:10.3390/ijms272411426"),
        ("CBI4_CBI12", "EXT_ID:43044463"),
        ("PbChi_BsCBD", "EXT_ID:42844818"),
    ]:
        r = s.get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}&resultType=core&format=json", timeout=20)
        if r.ok:
            res = r.json().get("resultList", {}).get("result", [])
            if res:
                top = res[0]
                epmc_meta[label] = {
                    "pmid": top.get("pmid"),
                    "doi": top.get("doi"),
                    "title": top.get("title"),
                    "pubYear": top.get("pubYear"),
                    "abstract_snippet": (top.get("abstractText") or "")[:300],
                }
                print(f"  [EPMC] OK {label}: PMID={top.get('pmid')} DOI={top.get('doi')}", flush=True)
        time.sleep(0.35)

    payload = {"uniprot_landmarks": records, "epmc_2026_landmarks": epmc_meta}
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[01a] Saved {out_json}", flush=True)
    return out_json


def inspect_grampa_food_pathogens() -> None:
    df = pd.read_csv(ROOT / "data/raw/grampa/grampa.csv")
    vc = df["bacterium"].value_counts()
    print("\n=== GRAMPA Bacteria (count >= 15, top 45) ===", flush=True)
    for b, n in vc[vc >= 15].head(45).items():
        print(f"  {b:32s}: {n:5d}", flush=True)


if __name__ == "__main__":
    fetch_proteingym_subset()
    fetch_landmarks()
    inspect_grampa_food_pathogens()
