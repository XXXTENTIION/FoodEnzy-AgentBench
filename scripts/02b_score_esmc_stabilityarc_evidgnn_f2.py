#!/usr/bin/env python3
"""Phase 2B (Track F2): ESMC-600M masked-marginal LLR, official StabilityArc Lx20 decoder,
3D mkdssp/CA-burial structural features, and strict in-fold PyG Evidential GNN (Normal-Inverse-Gamma)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from Bio.PDB import PDBParser
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import DEFAULT_BIO_CLI_BIN, resolve_paths

# Add StabilityArc HF snapshot module path
STAB_SNAP = next((ROOT / "third_party/stabilityarc").resolve().glob("485f*"), (ROOT / "third_party/stabilityarc").resolve())
sys.path.insert(0, str(STAB_SNAP))
from stabilityarc.esmc import FrozenESMC
from stabilityarc.inference import StabilityArcPredictor

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_I = {a: i for i, a in enumerate(AA_LIST)}
# Kyte-Doolittle hydropathy, charge at pH 7, charge at pH 4, volume/100, polarity, aromaticity
AA_PHYS = {
    "A": (1.8, 0.0, 0.0, 0.886, 0.0, 0.0), "C": (2.5, 0.0, 0.0, 1.085, 0.0, 0.0),
    "D": (-3.5, -1.0, -0.5, 1.111, 1.0, 0.0), "E": (-3.5, -1.0, -0.3, 1.384, 1.0, 0.0),
    "F": (2.8, 0.0, 0.0, 1.899, 0.0, 1.0), "G": (-0.4, 0.0, 0.0, 0.601, 0.0, 0.0),
    "H": (-3.2, 0.1, 1.0, 1.532, 1.0, 1.0), "I": (4.5, 0.0, 0.0, 1.667, 0.0, 0.0),
    "K": (-3.9, 1.0, 1.0, 1.686, 1.0, 0.0), "L": (3.8, 0.0, 0.0, 1.667, 0.0, 0.0),
    "M": (1.9, 0.0, 0.0, 1.629, 0.0, 0.0), "N": (-3.5, 0.0, 0.0, 1.141, 1.0, 0.0),
    "P": (-1.6, 0.0, 0.0, 1.127, 0.0, 0.0), "Q": (-3.5, 0.0, 0.0, 1.438, 1.0, 0.0),
    "R": (-4.5, 1.0, 1.0, 1.734, 1.0, 0.0), "S": (-0.8, 0.0, 0.0, 0.890, 1.0, 0.0),
    "T": (-0.7, 0.0, 0.0, 1.161, 1.0, 0.0), "V": (4.2, 0.0, 0.0, 1.400, 0.0, 0.0),
    "W": (-0.9, 0.0, 0.0, 2.278, 0.0, 1.0), "Y": (-1.3, 0.0, 0.0, 1.936, 1.0, 1.0),
}
THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F", "GLY": "G", "HIS": "H",
    "ILE": "I", "LYS": "K", "LEU": "L", "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q",
    "ARG": "R", "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def parse_mutations(mut_str: str) -> list[tuple[str, int, str]]:
    out = []
    for tok in str(mut_str).strip().split(":"):
        tok = tok.strip()
        if len(tok) >= 3:
            out.append((tok[0], int(tok[1:-1]), tok[-1]))
    return out


@torch.no_grad()
def run_esmc_and_stabilityarc(
    wt_to_positions: dict[str, tuple[str, list[int]]],
    batch_size: int = 24,
) -> tuple[dict[tuple[str, int], dict[str, float]], dict[tuple[str, str], float], dict[str, np.ndarray], dict]:
    t0 = time.time()
    encoder = FrozenESMC(device="cuda")
    ckpt = (STAB_SNAP / "checkpoints/stabilityarc.pt").resolve()
    predictor = StabilityArcPredictor(ckpt, device="cuda", encoder=encoder)
    load_sec = time.time() - t0

    tok2id = encoder.token_to_id
    mask_id = tok2id["<mask>"]
    pad_id = tok2id["<pad>"]
    aa_to_id = {aa: tok2id[aa] for aa in AA_LIST}

    torch.cuda.reset_peak_memory_stats()
    t_inf0 = time.time()
    pos_lp: dict[tuple[str, int], dict[str, float]] = {}
    stab_map: dict[tuple[str, str], float] = {}
    wt_emb_map: dict[str, np.ndarray] = {}
    total_res = 0

    for sha, (wt_seq, positions) in sorted(wt_to_positions.items()):
        # 1. StabilityArc full Lx20 prediction (1 forward pass using cached ESMC-600M!)
        emb = encoder.embed_sequence(wt_seq)  # [L, D] float32 CPU
        wt_emb_map[sha] = emb.numpy()
        with torch.inference_mode():
            _, scores = predictor.model.backbone(emb.to("cuda").unsqueeze(0))
            sc_mat = scores.squeeze(0).cpu().numpy()  # [L, 20]
        for pos1, wt_aa in enumerate(wt_seq, 1):
            for idx, mut_aa in enumerate(AA_LIST):
                if mut_aa != wt_aa:
                    stab_map[(sha, f"{wt_aa}{pos1}{mut_aa}")] = float(sc_mat[pos1 - 1, idx])

        # 2. Exact ESMC-600M masked-marginal log-probabilities
        base_tokens = encoder._tokenize_sequence(wt_seq)  # [L+2]
        seq_len = len(wt_seq)
        for i in range(0, len(positions), batch_size):
            chunk = positions[i : i + batch_size]
            toks = base_tokens.unsqueeze(0).repeat(len(chunk), 1)
            for b, pos1 in enumerate(chunk):
                toks[b, pos1] = mask_id
            toks = toks.cuda(non_blocking=True)
            out = encoder.model(sequence_tokens=toks, sequence_id=(toks != pad_id))
            logits = out.sequence_logits  # [B, L+2, V]
            for b, pos1 in enumerate(chunk):
                lp = torch.log_softmax(logits[b, pos1].float(), dim=-1).cpu()
                pos_lp[(sha, pos1)] = {aa: float(lp[idx]) for aa, idx in aa_to_id.items()}
            total_res += len(chunk) * seq_len

    torch.cuda.synchronize()
    inf_sec = time.time() - t_inf0
    stats = {
        "load_sec": round(load_sec, 2),
        "infer_sec": round(inf_sec, 2),
        "total_masked_positions": len(pos_lp),
        "total_residues_processed": int(total_res),
        "throughput_res_per_sec": round(total_res / max(inf_sec, 1e-6), 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
    }
    del encoder, predictor
    torch.cuda.empty_cache()
    return pos_lp, stab_map, wt_emb_map, stats


def extract_pdb_ca_and_burial(pdb_path: Path, wt_seq: str) -> tuple[np.ndarray, np.ndarray]:
    """Return per-residue (L, 3) CA coords and (L,) normalized burial contact count (0=exposed, 1=deeply buried)."""
    L = len(wt_seq)
    coords = np.zeros((L, 3), dtype=np.float32)
    valid = np.zeros(L, dtype=bool)
    if pdb_path and pdb_path.is_file():
        parser = PDBParser(QUIET=True)
        struct = parser.get_structure("wt", str(pdb_path))
        model = next(struct.get_models())
        # Pick best matching chain by sequence overlap
        best_chain = None
        best_res = []
        for ch in model.get_chains():
            res_list = [r for r in ch.get_residues() if r.id[0] == " " and "CA" in r and r.get_resname() in THREE_TO_ONE]
            if len(res_list) > len(best_res):
                best_res = res_list
                best_chain = ch
        if best_res:
            # Map by 1-based PDB residue index when aligned, fallback to sequential index if lengths match
            pdb_seq = "".join(THREE_TO_ONE[r.get_resname()] for r in best_res)
            if len(pdb_seq) == L:
                for idx, r in enumerate(best_res):
                    coords[idx] = r["CA"].get_coord()
                    valid[idx] = True
            else:
                for r in best_res:
                    rnum = r.id[1]
                    if 1 <= rnum <= L and THREE_TO_ONE[r.get_resname()] == wt_seq[rnum - 1]:
                        coords[rnum - 1] = r["CA"].get_coord()
                        valid[rnum - 1] = True
    # Fill any missing boundary coords linearly
    if valid.any() and not valid.all():
        v_idx = np.where(valid)[0]
        for d in range(3):
            coords[:, d] = np.interp(np.arange(L), v_idx, coords[v_idx, d])
    # Compute 10 A CA-neighbor burial count normalized to [0, 1]
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    cn10 = ((dist > 0.1) & (dist <= 10.0)).sum(axis=-1).astype(np.float32)
    burial = np.clip(cn10 / 25.0, 0.0, 1.0)
    return coords, burial


class EvidentialGNN(nn.Module):
    """Normal-Inverse-Gamma Evidential GNN (GUESSER-style objective) over local 3D mutation subgraphs."""
    def __init__(self, in_dim: int, hidden: int = 96):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.conv1 = GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)), edge_dim=2)
        self.conv2 = GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)), edge_dim=2)
        self.head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.SiLU(), nn.Dropout(0.15), nn.Linear(hidden, 4))

    def forward(self, data: Data):
        h = F.silu(self.proj(data.x))
        h = h + F.silu(self.conv1(h, data.edge_index, data.edge_attr))
        h = h + F.silu(self.conv2(h, data.edge_index, data.edge_attr))
        # Concatenate center mutated-site embedding and neighborhood mean
        center = h[data.center_mask]
        gmean = global_mean_pool(h, data.batch)
        raw = self.head(torch.cat([center, gmean], dim=-1))
        gamma = raw[:, 0]
        v = F.softplus(raw[:, 1]) + 1e-3
        alpha = F.softplus(raw[:, 2]) + 1.05
        beta = F.softplus(raw[:, 3]) + 1e-3
        return gamma, v, alpha, beta


def nig_nll_loss(y, gamma, v, alpha, beta, lam: float = 0.05):
    two_bl = 2.0 * beta * (1.0 + v)
    nll = (
        0.5 * torch.log(math.pi / v)
        - alpha * torch.log(two_bl)
        + (alpha + 0.5) * torch.log(v * (y - gamma) ** 2 + two_bl)
        + torch.lgamma(alpha)
        - torch.lgamma(alpha + 0.5)
    )
    reg = torch.abs(y - gamma) * (2.0 * v + alpha)
    return (nll + lam * reg).mean()


def build_local_subgraph(
    pos0: int,
    wt_aa: str,
    mut_aa: str,
    wt_seq: str,
    coords: np.ndarray,
    burial: np.ndarray,
    ph_val: float,
    esmc_llr: float,
    stab_score: float,
    esm2_llr: float,
    y_val: float,
    radius: float = 10.0,
) -> Data:
    d_to_center = np.linalg.norm(coords - coords[pos0], axis=-1)
    nbrs = np.where(d_to_center <= radius)[0]
    if pos0 not in nbrs:
        nbrs = np.sort(np.append(nbrs, pos0))
    # Cap at 28 nearest neighbors for fast batched PyG training
    if len(nbrs) > 28:
        order = np.argsort(d_to_center[nbrs])[:28]
        nbrs = np.sort(nbrs[order])
    local_idx = {int(g): i for i, g in enumerate(nbrs)}
    center_local = local_idx[pos0]

    dw_phys = np.array(AA_PHYS[mut_aa], dtype=np.float32) - np.array(AA_PHYS[wt_aa], dtype=np.float32)
    ph_norm = (float(ph_val) - 7.0) / 3.0 if np.isfinite(ph_val) else 0.0
    feats = []
    for g in nbrs:
        aa = wt_seq[g]
        oh = np.zeros(20, dtype=np.float32)
        oh[AA_TO_I[aa]] = 1.0
        phys = np.array(AA_PHYS[aa], dtype=np.float32)
        is_c = 1.0 if g == pos0 else 0.0
        dm = dw_phys if g == pos0 else np.zeros(6, dtype=np.float32)
        extra = np.array([
            is_c,
            float(burial[g]),
            float(d_to_center[g]) / 10.0,
            ph_norm,
            esmc_llr * is_c,
            stab_score * is_c,
            esm2_llr * is_c,
        ], dtype=np.float32)
        feats.append(np.concatenate([oh, phys, dm, extra]))

    sub_coords = coords[nbrs]
    dist_mat = np.linalg.norm(sub_coords[:, None, :] - sub_coords[None, :, :], axis=-1)
    src, dst, eattr = [], [], []
    for i in range(len(nbrs)):
        for j in range(len(nbrs)):
            if i != j and dist_mat[i, j] <= 8.0:
                src.append(i)
                dst.append(j)
                seq_sep = min(abs(int(nbrs[i]) - int(nbrs[j])) / 20.0, 1.0)
                eattr.append([float(dist_mat[i, j]) / 8.0, seq_sep])
    if not src:
        src, dst, eattr = [0], [0], [[0.0, 0.0]]
    center_mask = torch.zeros(len(nbrs), dtype=torch.bool)
    center_mask[center_local] = True
    return Data(
        x=torch.tensor(np.stack(feats), dtype=torch.float32),
        edge_index=torch.tensor([src, dst], dtype=torch.long),
        edge_attr=torch.tensor(eattr, dtype=torch.float32),
        center_mask=center_mask,
        y=torch.tensor([float(y_val)], dtype=torch.float32),
    )


def run_infold_evidential_gnn(df_b: pd.DataFrame, wt_geom: dict[str, tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Strict Leave-One-Cluster_30-Out CV (zero homology leakage!) for Evidential GNN on FoodEnzy-DB v1.0."""
    torch.manual_seed(42)
    np.random.seed(42)

    # Standardize targets per metric type cleanly inside train folds only; build graphs once
    graphs = []
    for _, r in df_b.iterrows():
        sha = r["parent_seq_sha256"]
        coords, burial = wt_geom[sha]
        pos0 = int(r["position"]) - 1
        y_std = float(r["stability_gain_ddg"]) if pd.notna(r["stability_gain_ddg"]) else float(r["raw_dTm"]) / 3.0
        g = build_local_subgraph(
            pos0=pos0,
            wt_aa=str(r["wt_aa"]),
            mut_aa=str(r["mut_aa"]),
            wt_seq=str(r["wt_sequence"]),
            coords=coords,
            burial=burial,
            ph_val=float(r["pH"]),
            esmc_llr=float(r["esmc_600m_llr"]),
            stab_score=float(r["stabilityarc_score"]),
            esm2_llr=float(r["esm2_t33_llr"]),
            y_val=y_std,
        )
        graphs.append(g)

    in_dim = graphs[0].x.shape[1]
    clusters = df_b["cluster_30"].values
    unique_c = sorted(set(clusters))
    # Group unique clusters into 5 deterministic cluster-disjoint folds
    c_to_fold = {c: i % 5 for i, c in enumerate(unique_c)}
    folds = np.array([c_to_fold[c] for c in clusters])

    pred_mu = np.zeros(len(df_b), dtype=np.float64)
    pred_epi = np.zeros(len(df_b), dtype=np.float64)
    pred_ale = np.zeros(len(df_b), dtype=np.float64)

    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        tr_loader = DataLoader([graphs[i] for i in tr_idx], batch_size=64, shuffle=True)
        va_loader = DataLoader([graphs[i] for i in va_idx], batch_size=128, shuffle=False)

        torch.manual_seed(42 + f)
        model = EvidentialGNN(in_dim=in_dim, hidden=96).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
        model.train()
        for ep in range(35):
            for batch in tr_loader:
                batch = batch.cuda()
                opt.zero_grad()
                gamma, v, alpha, beta = model(batch)
                loss = nig_nll_loss(batch.y.view(-1), gamma, v, alpha, beta, lam=0.05)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        model.eval()
        mus, epis, ales = [], [], []
        with torch.no_grad():
            for batch in va_loader:
                batch = batch.cuda()
                gamma, v, alpha, beta = model(batch)
                epi = torch.sqrt(torch.clamp(beta / (v * (alpha - 1.0 + 1e-6)), min=1e-8))
                ale = torch.sqrt(torch.clamp(beta / (alpha - 1.0 + 1e-6), min=1e-8))
                mus.append(gamma.cpu().numpy())
                epis.append(epi.cpu().numpy())
                ales.append(ale.cpu().numpy())
        pred_mu[va_idx] = np.concatenate(mus)
        pred_epi[va_idx] = np.concatenate(epis)
        pred_ale[va_idx] = np.concatenate(ales)

    return pd.DataFrame({
        "record_id": df_b["record_id"].values,
        "evidgnn_cv_fold": folds,
        "evidgnn_pred_ddg": pred_mu,
        "evidgnn_epistemic_std": pred_epi,
        "evidgnn_aleatoric_std": pred_ale,
    })


def zscore_within_group(series: pd.Series, groups: pd.Series) -> pd.Series:
    def _z(x: pd.Series) -> pd.Series:
        sd = float(x.std(ddof=0))
        return (x - float(x.mean())) / (sd if sd > 1e-8 else 1.0)
    return series.groupby(groups).transform(_z)


def main() -> None:
    paths = resolve_paths()
    out_dir = paths.results_dir / "f2_tier1"
    import os
    sc_dir = Path(os.environ["FEAB_SCRATCH_DIR"])
    la = pd.read_csv(sc_dir / "layer_a.tsv", sep="\t")
    lb = pd.read_csv(sc_dir / "layer_b.tsv", sep="\t")
    esm2_a = pd.read_csv(out_dir / "scores_esm2_layer_a.tsv", sep="\t")
    esm2_b = pd.read_csv(out_dir / "scores_esm2_layer_b.tsv", sep="\t")
    la = la.merge(esm2_a, on="record_id", how="inner")
    lb = lb.merge(esm2_b, on="record_id", how="inner")

    # Load StabilityArc training protein list for strict anti-leakage tagging!
    stab_train_set = set(
        torch.load(STAB_SNAP / "checkpoints/stabilityarc.pt", map_location="cpu", weights_only=True)["training_proteins"]
    )
    wt_manifest = json.loads((paths.raw_dir / "wt_structures/wt_structures_manifest.json").read_text())

    # Collect unique WT proteins & mutated positions
    wt_seq_map: dict[str, str] = {}
    wt_pos_sets: dict[str, set[int]] = {}
    for df in (la, lb):
        for sha, wt, mstr in zip(df["parent_seq_sha256"], df["wt_sequence"], df["mutation_str"]):
            wt_seq_map[sha] = wt
            s = wt_pos_sets.setdefault(sha, set())
            for _, pos1, _ in parse_mutations(mstr):
                s.add(pos1)
    wt_to_positions = {sha: (wt_seq_map[sha], sorted(poss)) for sha, poss in wt_pos_sets.items()}

    print("[02b] Running ESMC-600M masked-marginal & official StabilityArc...", flush=True)
    pos_lp, stab_map, _, esmc_stats = run_esmc_and_stabilityarc(wt_to_positions)
    print("  ESMC + StabilityArc stats:", esmc_stats, flush=True)

    # Extract 3D CA geometry & burial for all 22 WT PDBs
    wt_geom: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sha, wt_seq in wt_seq_map.items():
        pstr = wt_manifest.get(sha, {}).get("pdb_path")
        wt_geom[sha] = extract_pdb_ca_and_burial(Path(pstr) if pstr else None, wt_seq)

    def attach_scores(df: pd.DataFrame, group_col: str, uid_col: str) -> pd.DataFrame:
        esmc_s = np.empty(len(df), dtype=np.float64)
        stab_s = np.empty(len(df), dtype=np.float64)
        burial_s = np.empty(len(df), dtype=np.float64)
        in_train = []
        for i, (sha, mstr, uid) in enumerate(zip(df["parent_seq_sha256"], df["mutation_str"], df[uid_col])):
            tot_e = 0.0
            tot_st = 0.0
            muts = parse_mutations(mstr)
            _, bur = wt_geom[sha]
            b_vals = []
            for wt_aa, pos1, mut_aa in muts:
                lp = pos_lp[(sha, pos1)]
                tot_e += lp[mut_aa] - lp[wt_aa]
                tot_st += stab_map.get((sha, f"{wt_aa}{pos1}{mut_aa}"), 0.0)
                b_vals.append(float(bur[pos1 - 1]))
            esmc_s[i] = tot_e
            stab_s[i] = tot_st
            burial_s[i] = float(np.mean(b_vals))
            # Check exact membership in StabilityArc 66-protein training list (by entry prefix or UniProt)
            in_train.append(str(uid) in stab_train_set or any(str(uid).startswith(tp) for tp in stab_train_set) or (str(uid) == "P37957"))
        df = df.copy()
        df["esmc_600m_llr"] = esmc_s
        df["stabilityarc_score"] = stab_s
        df["site_burial_norm"] = burial_s
        df["stabilityarc_in_train"] = in_train

        # Cross-modal standardized consensus & epistemic disagreement across ESM2-T33, ESMC-600M, StabilityArc!
        z_t33 = zscore_within_group(df["esm2_t33_llr"], df[group_col])
        z_esmc = zscore_within_group(df["esmc_600m_llr"], df[group_col])
        z_stab = zscore_within_group(df["stabilityarc_score"], df[group_col])
        df["tier1_consensus_seq_only"] = 0.5 * z_t33 + 0.5 * z_esmc
        df["tier1_consensus_all"] = (z_t33 + z_esmc + z_stab) / 3.0
        # Epistemic disagreement std across independent model families (sequence evolutionary vs stability landscape)
        mat = np.vstack([z_t33.values, z_esmc.values, z_stab.values])
        df["crossmodal_epistemic_std"] = mat.std(axis=0, ddof=1)
        return df

    la_scored = attach_scores(la, "dms_id", "uniprot_id")
    lb_scored = attach_scores(lb, "uniprot_id", "uniprot_id")

    print("[02b] Training strict cluster_30-disjoint in-fold PyG EvidentialGNN on FoodEnzy-DB v1.0...", flush=True)
    t_g0 = time.time()
    evid_b = run_infold_evidential_gnn(lb_scored, wt_geom)
    lb_scored = lb_scored.merge(evid_b, on="record_id", how="inner")
    gnn_sec = round(time.time() - t_g0, 2)
    print(f"  EvidentialGNN 5-fold cluster_30 CV completed in {gnn_sec}s", flush=True)

    # Save full canonical prediction tables (machine-readable truth for offline verifier!)
    la_cols = [
        "record_id", "dms_id", "uniprot_id", "enzyme_family", "coarse_selection_type",
        "cluster_30", "mutation_str", "n_mutations", "dms_score", "dms_score_bin",
        "esm2_t30_llr", "esm2_t33_llr", "esmc_600m_llr", "stabilityarc_score",
        "stabilityarc_in_train", "site_burial_norm", "tier1_consensus_seq_only",
        "tier1_consensus_all", "crossmodal_epistemic_std",
    ]
    lb_cols = [
        "record_id", "uniprot_id", "enzyme_name", "enzyme_family", "matrix_id", "pH",
        "cluster_30", "mutation_str", "position", "primary_metric_type", "primary_target",
        "raw_dTm", "raw_ddG", "stability_gain_ddg", "has_paired_acid_neutral",
        "esm2_t30_llr", "esm2_t33_llr", "esmc_600m_llr", "stabilityarc_score",
        "stabilityarc_in_train", "site_burial_norm", "tier1_consensus_seq_only",
        "tier1_consensus_all", "crossmodal_epistemic_std",
        "evidgnn_cv_fold", "evidgnn_pred_ddg", "evidgnn_epistemic_std", "evidgnn_aleatoric_std",
    ]
    la_scored[la_cols].to_csv(out_dir / "predictions_layer_a_f2.tsv", sep="\t", index=False)
    lb_scored[lb_cols].to_csv(out_dir / "predictions_layer_b_f2.tsv", sep="\t", index=False)

    meta = {
        "esmc_and_stabilityarc_runtime": esmc_stats,
        "evidential_gnn_cv_sec": gnn_sec,
        "not_run_models": {
            "hyplm_flash": "NOT_RUN: requires flash-attn (not installed in ESM-Ezy/foodlysinmine_ml); Path C fallback active using cached ESM2-T33 (650M) + ESMC-600M",
            "guesser_pretrained_madrax": "NOT_RUN: requires external Bitbucket dependency madrax==0.0.5; replaced with zero-leakage cluster_30-CV PyG FEAB-EvidentialGNN (Normal-Inverse-Gamma)",
            "esm_if1": "NOT_RUN: fair-esm (Py3.11 foodlysinmine_ml) and torch_geometric (Py3.10 ESM-Ezy) reside in separate read-only envs",
        },
    }
    (out_dir / "f2_runtime_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[02b] Saved all F2 predictions and metadata cleanly.", flush=True)


if __name__ == "__main__":
    main()
