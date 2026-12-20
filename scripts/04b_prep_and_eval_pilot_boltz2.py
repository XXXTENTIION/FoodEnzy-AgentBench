#!/usr/bin/env python3
"""Stage 4.1 (F4 Pilot): Prepare separated Holo/Apo offline Boltz-2.2.1 YAMLs reusing WT MSAs, and evaluate Holo/Apo/NAC/Affinity."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, Superimposer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths

NAG_NAM_DEPROT_SMILES = "CC(=O)N[C@@H]1[C@H](O[C@H]2[C@H](O[C@@H](C)C(=O)[O-])[C@@H](NC(C)=O)[C@H](O)O[C@@H]2CO)O[C@@H](CO)[C@H](O)[C@H]1O"

CATALYTIC_DYAD = {
    "P00720": {"acid": 11, "base": 20, "name": "T4_Endolysin"},
    "P00698": {"acid": 35, "base": 52, "name": "HEWL_E1105"},
}


def find_msa_csv(run_dir: Path) -> Path:
    hits = sorted(run_dir.rglob("*.csv"))
    msa_hits = [p for p in hits if "msa" in str(p).lower()]
    if msa_hits:
        return msa_hits[0]
    a3m_hits = sorted(run_dir.rglob("*.a3m"))
    if a3m_hits:
        return a3m_hits[0]
    raise FileNotFoundError(f"No MSA .csv/.a3m found inside {run_dir}")


def prep_yamls(t4_run: Path, hewl_run: Path) -> None:
    paths = resolve_paths()
    pilot = pd.read_parquet(paths.results_dir / "pilot_gate3/pilot30_panel.parquet")

    msa_dir = paths.boltz2_dir / "pilot_msas"
    msa_dir.mkdir(parents=True, exist_ok=True)
    msa_map = {}
    for uid, rdir in [("P00720", t4_run), ("P00698", hewl_run)]:
        src_msa = find_msa_csv(rdir)
        dst_msa = msa_dir / f"{uid}_wt{src_msa.suffix}"
        shutil.copy2(src_msa, dst_msa)
        msa_map[uid] = dst_msa

    holo_yaml_dir = paths.boltz2_dir / "pilot_holo_yamls"
    apo_yaml_dir = paths.boltz2_dir / "pilot_apo_yamls"
    for d in (holo_yaml_dir, apo_yaml_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    wt_t4 = pilot.loc[pilot["uniprot_id"] == "P00720", "wt_sequence"].iloc[0]
    wt_hewl = pilot.loc[pilot["uniprot_id"] == "P00698", "wt_sequence"].iloc[0][18:]

    entries = [("P00720", "WT", wt_t4), ("P00698", "WT", wt_hewl)]
    seen = set(entries)
    for _, r in pilot[["uniprot_id", "mature_mutation_str", "mature_sequence"]].drop_duplicates().iterrows():
        key = (str(r["uniprot_id"]), str(r["mature_mutation_str"]), str(r["mature_sequence"]))
        if key not in seen:
            seen.add(key)
            entries.append(key)

    manifest_rows = []
    for uid, mut, seq in entries:
        var_msa = msa_dir / f"{uid}_{mut}{msa_map[uid].suffix}"
        raw_lines = msa_map[uid].read_text(encoding="utf-8").splitlines()
        if msa_map[uid].suffix == ".csv":
            new_lines = [raw_lines[0]]
            replaced = False
            for ln in raw_lines[1:]:
                if not replaced and "," in ln:
                    k_part, _ = ln.split(",", 1)
                    new_lines.append(f"{k_part},{seq}")
                    replaced = True
                else:
                    new_lines.append(ln)
            var_msa.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        else:
            new_lines = list(raw_lines)
            for idx_l, ln in enumerate(new_lines):
                if not ln.startswith(">") and ln.strip():
                    new_lines[idx_l] = seq
                    break
            var_msa.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

        holo_id = f"{uid}_{mut}_holo"
        apo_id = f"{uid}_{mut}_apo"
        holo_yml = (
            "version: 1\n"
            "sequences:\n"
            "  - protein:\n"
            "      id: A\n"
            f"      sequence: {seq}\n"
            f"      msa: {var_msa}\n"
            "  - ligand:\n"
            "      id: B\n"
            f"      smiles: '{NAG_NAM_DEPROT_SMILES}'\n"
            "properties:\n"
            "  - affinity:\n"
            "      binder: B\n"
        )
        apo_yml = (
            "version: 1\n"
            "sequences:\n"
            "  - protein:\n"
            "      id: A\n"
            f"      sequence: {seq}\n"
            f"      msa: {var_msa}\n"
        )
        (holo_yaml_dir / f"{holo_id}.yaml").write_text(holo_yml, encoding="utf-8")
        (apo_yaml_dir / f"{apo_id}.yaml").write_text(apo_yml, encoding="utf-8")
        manifest_rows.append({"uniprot_id": uid, "mature_mutation_str": mut, "holo_id": holo_id, "apo_id": apo_id, "seq_len": len(seq)})

    pd.DataFrame(manifest_rows).to_csv(paths.results_dir / "pilot_gate3/pilot_boltz2_manifest.tsv", sep="\t", index=False)
    print(f"[04b-prep] Generated {len(manifest_rows)} Holo YAMLs ({holo_yaml_dir}) + {len(manifest_rows)} Apo YAMLs ({apo_yaml_dir})")


def parse_cif_geometry(holo_cif: Path, apo_cif: Path, acid_res: int, base_res: int) -> dict:
    parser = MMCIFParser(QUIET=True)
    sh = parser.get_structure("holo", str(holo_cif))
    mh = next(sh.get_models())
    ch_a = mh["A"]
    ch_b = mh["B"]

    lig_all = [a for r in ch_b.get_residues() for a in r.get_atoms() if a.element != "H"]
    lig_o = [a for a in lig_all if a.element == "O"]
    lig_c = [a for a in lig_all if a.element == "C"]
    lig_plddt = float(np.mean([a.get_bfactor() for a in lig_all])) if lig_all else float("nan")
    prot_atoms = [a for r in ch_a.get_residues() for a in r.get_atoms() if a.get_name() == "CA"]
    prot_plddt = float(np.mean([a.get_bfactor() for a in prot_atoms])) if prot_atoms else float("nan")

    res_acid = ch_a[(" ", acid_res, " ")]
    res_base = ch_a[(" ", base_res, " ")]
    acid_resname = res_acid.resname.strip()
    base_resname = res_base.resname.strip()
    dyad_intact = bool(acid_resname == "GLU" and base_resname == "ASP")

    acid_oxy = [res_acid[n] for n in ("OE1", "OE2", "OD1", "OD2") if n in res_acid]
    if not acid_oxy and acid_resname == "HIS":
        acid_oxy = [res_acid[n] for n in ("ND1", "NE2") if n in res_acid]
    base_oxy = [res_base[n] for n in ("OD1", "OD2", "OE1", "OE2") if n in res_base]

    d_acid_o = min(float(a - lo) for a in acid_oxy for lo in lig_o) if (acid_oxy and lig_o) else float("nan")
    d_base_c = min(float(b - lc) for b in base_oxy for lc in lig_c) if (base_oxy and lig_c) else float("nan")
    d_dyad_oo = min(float(a - b) for a in acid_oxy for b in base_oxy) if (acid_oxy and base_oxy) else float("nan")

    # Exact scissile glycosidic O (idx 6) and anomeric C (idx 5) in 34-atom SMILES order
    d_acid_scissile_o = float("nan")
    d_base_anomeric_c = float("nan")
    if len(lig_all) == 34:
        scissile_o = lig_all[6]
        anomeric_c = lig_all[5]
        if acid_oxy:
            d_acid_scissile_o = min(float(a - scissile_o) for a in acid_oxy)
        if base_oxy:
            d_base_anomeric_c = min(float(b - anomeric_c) for b in base_oxy)

    lig_xyz = np.array([a.get_coord() for a in lig_all])
    pocket_res_ids = []
    for r in ch_a.get_residues():
        if r.id[0] != " " or "CA" not in r:
            continue
        ca = r["CA"].get_coord()
        if np.min(np.linalg.norm(lig_xyz - ca, axis=1)) <= 8.5:
            pocket_res_ids.append(r.id)

    global_rmsd = float("nan")
    pocket_rmsd = float("nan")
    if apo_cif.is_file():
        sa = parser.get_structure("apo", str(apo_cif))
        ma = next(sa.get_models())
        ca_apo = ma["A"]
        fixed_all, moving_all = [], []
        fixed_pkt, moving_pkt = [], []
        for r in ch_a.get_residues():
            if r.id[0] == " " and "CA" in r and r.id in ca_apo and "CA" in ca_apo[r.id]:
                fixed_all.append(r["CA"])
                moving_all.append(ca_apo[r.id]["CA"])
                if r.id in pocket_res_ids:
                    fixed_pkt.append(r["CA"])
                    moving_pkt.append(ca_apo[r.id]["CA"])
        if len(fixed_all) >= 20:
            sup = Superimposer()
            sup.set_atoms(fixed_all, moving_all)
            global_rmsd = float(sup.rms)
            if len(fixed_pkt) >= 5:
                sup.apply(moving_pkt)
                diffs = [a.get_coord() - b.get_coord() for a, b in zip(fixed_pkt, moving_pkt)]
                pocket_rmsd = float(np.sqrt(np.mean(np.sum(np.array(diffs) ** 2, axis=1))))

    return {
        "acid_resname": acid_resname,
        "base_resname": base_resname,
        "catalytic_dyad_intact": dyad_intact,
        "prot_plddt": round(prot_plddt, 2),
        "ligand_plddt": round(lig_plddt, 2),
        "d_acid_O_A": round(d_acid_o, 3) if np.isfinite(d_acid_o) else float("nan"),
        "d_base_C_A": round(d_base_c, 3) if np.isfinite(d_base_c) else float("nan"),
        "d_acid_scissile_O_A": round(d_acid_scissile_o, 3) if np.isfinite(d_acid_scissile_o) else float("nan"),
        "d_base_anomeric_C_A": round(d_base_anomeric_c, 3) if np.isfinite(d_base_anomeric_c) else float("nan"),
        "d_dyad_OO_A": round(d_dyad_oo, 3) if np.isfinite(d_dyad_oo) else float("nan"),
        "holo_vs_apo_global_rmsd_A": round(global_rmsd, 3) if np.isfinite(global_rmsd) else float("nan"),
        "holo_vs_apo_pocket_rmsd_A": round(pocket_rmsd, 3) if np.isfinite(pocket_rmsd) else float("nan"),
        "n_pocket_residues": len(pocket_res_ids),
    }


def eval_outputs(holo_root: Path, apo_root: Path) -> None:
    paths = resolve_paths()
    man = pd.read_csv(paths.results_dir / "pilot_gate3/pilot_boltz2_manifest.tsv", sep="\t")
    h_pred = list(holo_root.rglob("predictions"))
    a_pred = list(apo_root.rglob("predictions"))
    assert h_pred and a_pred, f"Missing predictions dirs: holo={h_pred}, apo={a_pred}"
    h_root, a_root = h_pred[0], a_pred[0]

    rows = []
    for _, r in man.iterrows():
        uid = r["uniprot_id"]
        mut = r["mature_mutation_str"]
        hid, aid = r["holo_id"], r["apo_id"]
        hdir = h_root / hid
        adir = a_root / aid
        hcif = hdir / f"{hid}_model_0.cif"
        acif = adir / f"{aid}_model_0.cif"
        conf_j = hdir / f"confidence_{hid}_model_0.json"
        aff_j = hdir / f"affinity_{hid}.json"
        assert hcif.is_file() and conf_j.is_file() and aff_j.is_file() and acif.is_file(), f"Missing outputs for {hid}/{aid}"
        conf = json.loads(conf_j.read_text(encoding="utf-8"))
        aff = json.loads(aff_j.read_text(encoding="utf-8"))
        dyad = CATALYTIC_DYAD[uid]
        geom = parse_cif_geometry(hcif, acif, dyad["acid"], dyad["base"])
        iptm = float(conf.get("iptm", conf.get("ligand_iptm", np.nan)))
        ptm = float(conf.get("ptm", np.nan))
        nac_pass = bool(
            geom["catalytic_dyad_intact"]
            and np.isfinite(iptm) and iptm >= 0.60
            and np.isfinite(geom["d_acid_O_A"]) and geom["d_acid_O_A"] <= 6.0
            and np.isfinite(geom["d_base_C_A"]) and geom["d_base_C_A"] <= 6.0
        )
        rows.append({
            "uniprot_id": uid,
            "mature_mutation_str": mut,
            "holo_cif": str(hcif),
            "apo_cif": str(acif),
            "ptm": round(ptm, 4),
            "iptm": round(iptm, 4),
            "confidence_score": round(float(conf.get("confidence_score", np.nan)), 4),
            "boltz2_aff_pred": round(float(aff.get("affinity_pred_value", np.nan)), 4),
            "boltz2_aff_prob": round(float(aff.get("affinity_probability_binary", np.nan)), 4),
            **geom,
            "nac_pass": nac_pass,
        })
    df = pd.DataFrame(rows)
    out_p = paths.results_dir / "pilot_gate3/pilot_f4_boltz2_metrics.parquet"
    df.to_parquet(out_p, index=False)
    df.to_csv(paths.results_dir / "pilot_gate3/pilot_f4_boltz2_metrics.tsv", sep="\t", index=False)
    print(f"[04b-eval] Parsed {len(df)} Holo+Apo complexes -> {out_p} | nac_pass={int(df['nac_pass'].sum())}/{len(df)} | mean ipTM={df['iptm'].mean():.4f} | mean aff={df['boltz2_aff_pred'].mean():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prep", "eval"], required=True)
    ap.add_argument("--t4-run", type=Path)
    ap.add_argument("--hewl-run", type=Path)
    ap.add_argument("--holo-root", type=Path)
    ap.add_argument("--apo-root", type=Path)
    args = ap.parse_args()
    if args.mode == "prep":
        prep_yamls(args.t4_run, args.hewl_run)
    else:
        eval_outputs(args.holo_root, args.apo_root)
