#!/usr/bin/env python3
"""Phase 5 (F4 Full): Prepare & evaluate 130 new offline Boltz-2.2.1 Holo+Apo complexes (+25 Pilot = 155 total) + 340-record exact iso-pH PROPKA3."""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import propka.run as pk_run
from Bio.PDB import MMCIFParser, PDBIO, Select, Superimposer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths

NAG_NAM_DEPROT_SMILES = "CC(=O)N[C@@H]1[C@H](O[C@H]2[C@H](O[C@@H](C)C(=O)[O-])[C@@H](NC(C)=O)[C@H](O)O[C@@H]2CO)O[C@@H](CO)[C@H](O)[C@H]1O"

CATALYTIC_DYAD = {
    "P00720": {"acid": 11, "base": 20, "name": "T4_Endolysin"},
    "P00698": {"acid": 35, "base": 52, "name": "HEWL_E1105"},
    "P61626": {"acid": 35, "base": 53, "name": "Human_Lysozyme"},
}


class _ProtHeavySelect(Select):
    def accept_chain(self, c):
        return c.id == "A"

    def accept_residue(self, r):
        return r.id[0] == " "

    def accept_atom(self, a):
        return a.element != "H" and a.get_name().strip() != "OXT"


def find_msa_csv(run_dir: Path) -> Path:
    hits = sorted(run_dir.rglob("*.csv"))
    msa_hits = [p for p in hits if "msa" in str(p).lower()]
    if msa_hits:
        return msa_hits[0]
    a3m_hits = sorted(run_dir.rglob("*.a3m"))
    if a3m_hits:
        return a3m_hits[0]
    raise FileNotFoundError(f"No MSA .csv/.a3m found inside {run_dir}")


def safe_mut_id(mut: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", str(mut))


def prep_yamls(t4_msa: Path, hewl_msa: Path, hly_run: Path) -> None:
    paths = resolve_paths()
    uniq = pd.read_parquet(paths.results_dir / "f4_f6_full/f4_full_unique_sequences.parquet")
    to_fold = uniq[uniq["in_pilot_boltz2"] == False].copy().reset_index(drop=True)

    msa_dir = paths.boltz2_dir / "f4_full_msas"
    msa_dir.mkdir(parents=True, exist_ok=True)
    hly_src = find_msa_csv(hly_run)
    hly_dst = msa_dir / f"P61626_wt{hly_src.suffix}"
    shutil.copy2(hly_src, hly_dst)
    msa_map = {"P00720": t4_msa, "P00698": hewl_msa, "P61626": hly_dst}
    for uid, mp in msa_map.items():
        assert mp.is_file(), f"Missing WT MSA for {uid}: {mp}"
        print(f"[05b-prep] WT MSA {uid}: {mp} ({mp.stat().st_size} B)")

    holo_dir = paths.boltz2_dir / "f4_full_holo_yamls"
    apo_dir = paths.boltz2_dir / "f4_full_apo_yamls"
    for d in (holo_dir, apo_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for _, r in to_fold.iterrows():
        uid = str(r["uniprot_id"])
        mut = str(r["mature_mutation_str"])
        seq = str(r["mature_sequence"])
        smut = safe_mut_id(mut)
        wt_msa = msa_map[uid]
        var_msa = msa_dir / f"{uid}_{smut}{wt_msa.suffix}"
        raw_lines = wt_msa.read_text(encoding="utf-8").splitlines()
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

        holo_id = f"{uid}_{smut}_holo"
        apo_id = f"{uid}_{smut}_apo"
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
        (holo_dir / f"{holo_id}.yaml").write_text(holo_yml, encoding="utf-8")
        (apo_dir / f"{apo_id}.yaml").write_text(apo_yml, encoding="utf-8")
        manifest_rows.append({
            "uniprot_id": uid,
            "mature_mutation_str": mut,
            "safe_mut": smut,
            "holo_id": holo_id,
            "apo_id": apo_id,
            "seq_len": len(seq),
        })

    man_p = paths.results_dir / "f4_f6_full/f4_new_boltz2_manifest.tsv"
    pd.DataFrame(manifest_rows).to_csv(man_p, sep="\t", index=False)
    print(f"[05b-prep] Generated {len(manifest_rows)} NEW Holo + {len(manifest_rows)} NEW Apo YAMLs -> {man_p}")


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
    d_base_c = min(float(b - lc) for b in base_oxy for lc in lig_c) if (base_oxy and base_oxy and lig_c) else float("nan")
    d_dyad_oo = min(float(a - b) for a in acid_oxy for b in base_oxy) if (acid_oxy and base_oxy) else float("nan")

    d_acid_scissile_o = float("nan")
    d_base_anomeric_c = float("nan")
    if len(lig_all) == 34:
        if acid_oxy:
            d_acid_scissile_o = min(float(a - lig_all[6]) for a in acid_oxy)
        if base_oxy:
            d_base_anomeric_c = min(float(b - lig_all[5]) for b in base_oxy)

    lig_xyz = np.array([a.get_coord() for a in lig_all])
    pocket_res_ids = []
    for r in ch_a.get_residues():
        if r.id[0] != " " or "CA" not in r:
            continue
        if np.min(np.linalg.norm(lig_xyz - r["CA"].get_coord(), axis=1)) <= 8.5:
            pocket_res_ids.append(r.id)

    global_rmsd = float("nan")
    pocket_rmsd = float("nan")
    if apo_cif.is_file():
        sa = parser.get_structure("apo", str(apo_cif))
        ma = next(sa.get_models())
        ca_apo = ma["A"]
        fixed_all, moving_all, fixed_pkt, moving_pkt = [], [], [], []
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


def run_propka_on_cif(holo_cif: Path, uid: str) -> dict:
    parser = MMCIFParser(QUIET=True)
    s = parser.get_structure("h", str(holo_cif))
    m = next(s.get_models())
    ch_a = m["A"]
    res_list = [r for r in ch_a.get_residues() if r.id[0] == " "]
    cys_sg = {}
    res_names = {}
    for idx, r in enumerate(res_list, start=1):
        rn = r.resname.strip()
        res_names[idx] = rn
        if rn == "CYS" and "SG" in r:
            cys_sg[idx] = r["SG"].get_coord().copy()
    # Count disulfides
    paired = set()
    cids = sorted(cys_sg.keys())
    n_ss = 0
    for i, r1 in enumerate(cids):
        for r2 in cids[i + 1:]:
            if r1 not in paired and r2 not in paired and float(np.linalg.norm(cys_sg[r1] - cys_sg[r2])) < 2.5:
                paired.add(r1)
                paired.add(r2)
                n_ss += 1

    with tempfile.TemporaryDirectory() as td:
        pdb_p = Path(td) / "prot.pdb"
        io = PDBIO()
        io.set_structure(s)
        io.save(str(pdb_p), _ProtHeavySelect())
        mol = pk_run.single(str(pdb_p), optargs=["--quiet"], write_pka=False)
        conf = mol.conformations["AVR"]
        pka_map = {}
        for g in conf.groups:
            if g.residue_type in ("ASP", "GLU", "HIS", "LYS", "ARG", "TYR", "CYS"):
                pka_map[int(g.atom.res_num)] = (str(g.residue_type), float(g.pka_value))
        prof = mol.get_folding_profile()[0]
    return {"pka_map": pka_map, "profile": prof, "res_names": res_names, "paired_cys": paired, "n_disulfides": n_ss}


def interp_prof(prof: list[tuple[float, float]], ph: float) -> float:
    return float(np.interp(ph, [x[0] for x in prof], [x[1] for x in prof]))


def charge_at_ph(res_names: dict[int, str], pka_map: dict[int, tuple[str, float]], paired_cys: set[int], ph: float) -> int:
    q = 0
    for idx, rn in res_names.items():
        if idx in paired_cys:
            continue
        if rn == "ASP":
            if pka_map.get(idx, ("ASP", 3.8))[1] <= ph:
                q -= 1
        elif rn == "GLU":
            if pka_map.get(idx, ("GLU", 4.5))[1] <= ph:
                q -= 1
        elif rn == "HIS":
            if pka_map.get(idx, ("HIS", 6.5))[1] > ph:
                q += 1
        elif rn == "LYS":
            if pka_map.get(idx, ("LYS", 10.5))[1] >= ph:
                q += 1
        elif rn == "ARG":
            q += 1
    return q


def eval_outputs(holo_root: Path, apo_root: Path) -> None:
    paths = resolve_paths()
    out_dir = paths.results_dir / "f4_f6_full"
    man = pd.read_csv(out_dir / "f4_new_boltz2_manifest.tsv", sep="\t")
    h_root = holo_root / "predictions" if (holo_root / "predictions").is_dir() else list(holo_root.rglob("predictions"))[0]
    a_root = apo_root / "predictions" if (apo_root / "predictions").is_dir() else list(apo_root.rglob("predictions"))[0]

    new_rows = []
    for _, r in man.iterrows():
        uid = str(r["uniprot_id"])
        mut = str(r["mature_mutation_str"])
        hid, aid = str(r["holo_id"]), str(r["apo_id"])
        hcif = h_root / hid / f"{hid}_model_0.cif"
        acif = a_root / aid / f"{aid}_model_0.cif"
        conf_j = h_root / hid / f"confidence_{hid}_model_0.json"
        aff_j = h_root / hid / f"affinity_{hid}.json"
        assert hcif.is_file() and acif.is_file() and conf_j.is_file() and aff_j.is_file(), f"Missing outputs for {hid}/{aid}"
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
        new_rows.append({
            "uniprot_id": uid,
            "mature_mutation_str": mut,
            "boltz2_batch": "phase5_f4_full",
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

    pilot_b2 = pd.read_parquet(paths.results_dir / "pilot_gate3/pilot_f4_boltz2_metrics.parquet").copy()
    pilot_b2["boltz2_batch"] = "phase4_pilot"
    full_b2 = pd.concat([pilot_b2, pd.DataFrame(new_rows)], ignore_index=True)
    full_b2 = full_b2.drop_duplicates(subset=["uniprot_id", "mature_mutation_str"]).sort_values(["uniprot_id", "mature_mutation_str"]).reset_index(drop=True)
    full_b2.to_parquet(out_dir / "f4_full_boltz2_metrics.parquet", index=False)
    full_b2.to_csv(out_dir / "f4_full_boltz2_metrics.tsv", sep="\t", index=False)
    print(f"[05b-eval] Merged {len(full_b2)} Boltz-2 Holo+Apo complexes ({int(full_b2['nac_pass'].sum())}/{len(full_b2)} NAC pass, mean ipTM={full_b2['iptm'].mean():.4f})", flush=True)

    # Run PROPKA3 on all 155 Boltz-2 Holo structures and evaluate exact iso-pH PROPKA3 for all 340 records!
    print(f"[05b-propka] Running PROPKA3 on all {len(full_b2)} Holo structures...", flush=True)
    pk_cache = {}
    for _, r in full_b2.iterrows():
        key = (str(r["uniprot_id"]), str(r["mature_mutation_str"]))
        pk_cache[key] = run_propka_on_cif(Path(r["holo_cif"]), str(r["uniprot_id"]))

    recs = pd.read_parquet(out_dir / "f4_full_records_panel.parquet")
    propka_rows = []
    for _, r in recs.iterrows():
        uid = str(r["uniprot_id"])
        mut = str(r["mature_mutation_str"])
        mid = str(r["matrix_id"])
        ph = float(r["pH"]) if pd.notna(r["pH"]) else 7.0
        tk = 338.15 if mid == "M4_ColdPasteur" else 298.15
        dyad = CATALYTIC_DYAD[uid]
        aid, bid = dyad["acid"], dyad["base"]

        pk_m = pk_cache[(uid, mut)]
        pk_w = pk_cache[(uid, "WT")]
        dg_m = interp_prof(pk_m["profile"], ph)
        dg_m7 = interp_prof(pk_m["profile"], 7.0)
        dg_w = interp_prof(pk_w["profile"], ph)
        iso_ddg_stab = -(dg_m - dg_w)

        acid_pka = pk_m["pka_map"][aid][1] if aid in pk_m["pka_map"] else float("nan")
        base_pka = pk_m["pka_map"][bid][1] if bid in pk_m["pka_map"] else float("nan")
        dyad_ok = bool(pk_m["res_names"].get(aid) == "GLU" and pk_m["res_names"].get(bid) == "ASP")
        if dyad_ok and np.isfinite(acid_pka) and np.isfinite(base_pka):
            rt_ln10 = 0.001987204 * tk * math.log(10.0)
            prot_cost = rt_ln10 * (math.log10(1.0 + 10.0 ** (ph - acid_pka)) + math.log10(1.0 + 10.0 ** (base_pka - ph)))
        else:
            prot_cost = float("nan")
        m_pos_match = re.search(r"(\d+)", mut)
        m_pos = int(m_pos_match.group(1)) if m_pos_match else -1
        mut_pka = pk_m["pka_map"][m_pos][1] if m_pos in pk_m["pka_map"] else float("nan")
        q_mut = charge_at_ph(pk_m["res_names"], pk_m["pka_map"], pk_m["paired_cys"], ph)
        q_wt = charge_at_ph(pk_w["res_names"], pk_w["pka_map"], pk_w["paired_cys"], ph)

        propka_rows.append({
            "record_id": str(r["record_id"]),
            "uniprot_id": uid,
            "mature_mutation_str": mut,
            "matrix_id": mid,
            "pH_eval": ph,
            "temp_K_eval": tk,
            "n_disulfides_b2": pk_m["n_disulfides"],
            "catalytic_dyad_intact_pk": dyad_ok,
            "acid_pka_b2": round(acid_pka, 3) if np.isfinite(acid_pka) else float("nan"),
            "base_pka_b2": round(base_pka, 3) if np.isfinite(base_pka) else float("nan"),
            "mut_site_pka_b2": round(mut_pka, 3) if np.isfinite(mut_pka) else float("nan"),
            "propka_dg_opt_at_pH_b2": round(dg_m, 4),
            "propka_dg_opt_at_7_b2": round(dg_m7, 4),
            "wt_propka_dg_at_exact_pH_b2": round(dg_w, 4),
            "iso_pH_propka_ddg_stab_b2": round(iso_ddg_stab, 4),
            "propka_dG_prot_cost_b2": round(prot_cost, 4) if np.isfinite(prot_cost) else float("nan"),
            "net_prot_charge_at_pH_b2": q_mut,
            "delta_net_charge_vs_wt": q_mut - q_wt,
        })
    pdf = pd.DataFrame(propka_rows)
    pdf.to_parquet(out_dir / "f4_full_propka_metrics.parquet", index=False)
    pdf.to_csv(out_dir / "f4_full_propka_metrics.tsv", sep="\t", index=False)
    print(f"[05b-propka] Completed exact iso-pH PROPKA3 for {len(pdf)}/{len(recs)} records -> f4_full_propka_metrics.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prep", "eval"], required=True)
    ap.add_argument("--t4-msa", type=Path)
    ap.add_argument("--hewl-msa", type=Path)
    ap.add_argument("--hly-run", type=Path)
    ap.add_argument("--holo-root", type=Path)
    ap.add_argument("--apo-root", type=Path)
    args = ap.parse_args()
    if args.mode == "prep":
        prep_yamls(args.t4_msa, args.hewl_msa, args.hly_run)
    else:
        eval_outputs(args.holo_root, args.apo_root)
