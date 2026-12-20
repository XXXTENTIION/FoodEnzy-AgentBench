#!/usr/bin/env python3
"""Phase 3 (Track F3): MetaPrefix (SBS-MAML + FOMAML on frozen ProtGPT2) vs Few-Shot Baselines
on zero-leakage scarce foodborne pathogens (LOPO) + Kermut-style StabilityArc GP on acidic matrix (LOMO)."""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import esm
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import DEFAULT_TORCH_CACHE, resolve_paths

SCARCE_TARGETS = ["L_monocytogenes", "B_cereus", "P_mirabilis", "B_cinerea", "C_sakazakii", "A_salmonicida"]
SOURCE_PATHOGENS = ["E_coli", "S_aureus", "P_aeruginosa", "C_albicans", "S_enterica"]
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

EISENBERG = {
    "A": 0.62, "C": 0.29, "D": -0.90, "E": -0.74, "F": 1.19, "G": 0.48, "H": -0.40,
    "I": 1.38, "K": -1.50, "L": 1.06, "M": 0.64, "N": -0.78, "P": 0.12, "Q": -0.85,
    "R": -2.53, "S": -0.18, "T": -0.05, "V": 1.08, "W": 0.81, "Y": 0.26,
}


def compute_biophys(seq: str) -> tuple[float, float, float]:
    """Return (net_charge_pH7, max_muH_18, arg_ratio)."""
    s = seq.strip().upper()
    k_cnt = s.count("K")
    r_cnt = s.count("R")
    charge = float(k_cnt + r_cnt + 0.1 * s.count("H") - s.count("D") - s.count("E"))
    arg_ratio = float(r_cnt / max(1, k_cnt + r_cnt))
    w = min(18, len(s))
    best_mu = 0.0
    if w >= 6:
        ang = np.deg2rad(100.0 * np.arange(w))
        sin_a, cos_a = np.sin(ang), np.cos(ang)
        h_all = np.array([EISENBERG.get(c, 0.0) for c in s], dtype=np.float64)
        for i in range(0, len(s) - w + 1):
            hw = h_all[i : i + w]
            mu = math.sqrt(float((hw * sin_a).sum() ** 2 + (hw * cos_a).sum() ** 2)) / w
            if mu > best_mu:
                best_mu = mu
    return charge, best_mu, arg_ratio


@torch.no_grad()
def extract_esm2_t33_embeddings(seqs: dict[str, str], batch_size: int = 64) -> dict[str, np.ndarray]:
    t0 = time.time()
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(DEFAULT_TORCH_CACHE / "esm2_t33_650M_UR50D.pt"))
    model = model.eval().to(torch.bfloat16).cuda()
    bc = alphabet.get_batch_converter()
    keys = sorted(seqs.keys())
    out: dict[str, np.ndarray] = {}
    for i in range(0, len(keys), batch_size):
        chunk = keys[i : i + batch_size]
        batch = [(k, seqs[k]) for k in chunk]
        _, _, toks = bc(batch)
        toks = toks.cuda(non_blocking=True)
        res = model(toks, repr_layers=[33])["representations"][33]  # [B, L+2, 1280]
        for b, k in enumerate(chunk):
            L = len(seqs[k])
            vec = res[b, 1 : L + 1].float().mean(dim=0).cpu().numpy()
            out[k] = vec
    del model
    torch.cuda.empty_cache()
    print(f"[03a] Extracted ESM2-T33 mean embeddings for {len(out)} peptides in {time.time()-t0:.1f}s", flush=True)
    return out


class MetaPrefixEncoder(nn.Module):
    """Lightweight MLP-reparameterized virtual prefix encoder attached to frozen ProtGPT2."""
    def __init__(self, prefix_len: int = 16, embed_dim: int = 1280, mid_dim: int = 256):
        super().__init__()
        self.prefix_len = prefix_len
        self.base_tokens = nn.Parameter(torch.randn(prefix_len, mid_dim) * 0.02)
        self.mlp = nn.Sequential(
            nn.Linear(mid_dim, mid_dim),
            nn.Tanh(),
            nn.Linear(mid_dim, embed_dim),
        )

    def forward(self, batch_size: int) -> torch.Tensor:
        p = self.mlp(self.base_tokens)  # [P, D]
        return p.unsqueeze(0).expand(batch_size, -1, -1)


def tokenize_seqs(tokenizer, seqs: list[str], max_len: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
    # ProtGPT2 expects "<|endoftext|>\nSEQUENCE" style BPE tokens
    texts = ["<|endoftext|>\n" + s for s in seqs]
    enc = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def seq_nll_per_sample(
    backbone,
    prefix_encoder: MetaPrefixEncoder | None,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-sequence mean causal LM negative log-likelihood (lower = higher likelihood)."""
    B, T = input_ids.shape
    wte = backbone.transformer.wte
    tok_emb = wte(input_ids).float()
    if prefix_encoder is not None:
        pref = prefix_encoder(B)  # [B, P, D]
        P = pref.shape[1]
        full_emb = torch.cat([pref, tok_emb], dim=1).to(torch.bfloat16)
        pref_mask = torch.ones((B, P), dtype=attn_mask.dtype, device=attn_mask.device)
        full_mask = torch.cat([pref_mask, attn_mask], dim=1)
        logits = backbone(inputs_embeds=full_emb, attention_mask=full_mask).logits.float()
        # Predict tokens 1..T-1 from positions P..P+T-2
        shift_logits = logits[:, P : P + T - 1, :]
    else:
        logits = backbone(input_ids=input_ids, attention_mask=attn_mask).logits.float()
        shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_mask = attn_mask[:, 1:].float()
    loss_tok = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="none",
    ).view(B, T - 1)
    return (loss_tok * shift_mask).sum(dim=1) / torch.clamp(shift_mask.sum(dim=1), min=1.0)


def train_stage1_sbs_maml(
    backbone,
    tokenizer,
    source_tasks: dict[str, tuple[list[str], list[str]]],
    prefix_len: int = 16,
    outer_steps: int = 80,
    inner_steps: int = 3,
    inner_lr: float = 2e-3,
    outer_lr: float = 1e-3,
    batch_k: int = 12,
    seed: int = 42,
) -> tuple[MetaPrefixEncoder, dict]:
    """Stage-1 SBS-MAML (Single-Batch Sequential First-Order MAML) on frozen ProtGPT2 across source pathogens."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    embed_dim = backbone.config.n_embd
    meta_prefix = MetaPrefixEncoder(prefix_len=prefix_len, embed_dim=embed_dim, mid_dim=256).cuda()
    meta_opt = torch.optim.AdamW(meta_prefix.parameters(), lr=outer_lr, weight_decay=1e-4)

    task_names = sorted(source_tasks.keys())
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    losses = []

    for step in range(outer_steps):
        meta_opt.zero_grad()
        # Accumulate Reptile/FOMAML meta-gradients across single-batch sequential episodes (low VRAM!)
        accum_grads = [torch.zeros_like(p) for p in meta_prefix.parameters()]
        step_q_loss = 0.0
        chosen_tasks = rng.choice(task_names, size=min(3, len(task_names)), replace=False)

        for tname in chosen_tasks:
            pos_seqs, neg_seqs = source_tasks[tname]
            sup_pos = rng.choice(pos_seqs, size=min(batch_k, len(pos_seqs)), replace=False).tolist()
            qry_pos = rng.choice(pos_seqs, size=min(batch_k, len(pos_seqs)), replace=False).tolist()
            qry_neg = rng.choice(neg_seqs, size=min(batch_k, len(neg_seqs)), replace=False).tolist()

            # Clone task prefix for inner adaptation (low VRAM: only ~660K params!)
            fast_prefix = copy.deepcopy(meta_prefix)
            inner_opt = torch.optim.SGD(fast_prefix.parameters(), lr=inner_lr)

            s_ids, s_mask = tokenize_seqs(tokenizer, sup_pos)
            s_ids, s_mask = s_ids.cuda(), s_mask.cuda()
            for _ in range(inner_steps):
                inner_opt.zero_grad()
                loss_in = seq_nll_per_sample(backbone, fast_prefix, s_ids, s_mask).mean()
                loss_in.backward()
                torch.nn.utils.clip_grad_norm_(fast_prefix.parameters(), 1.0)
                inner_opt.step()

            # Contrastive query objective: lower NLL on active positives, push margin vs inactive negatives
            qp_ids, qp_mask = tokenize_seqs(tokenizer, qry_pos)
            qn_ids, qn_mask = tokenize_seqs(tokenizer, qry_neg)
            nll_p = seq_nll_per_sample(backbone, fast_prefix, qp_ids.cuda(), qp_mask.cuda()).mean()
            nll_n = seq_nll_per_sample(backbone, fast_prefix, qn_ids.cuda(), qn_mask.cuda()).mean()
            # Margin contrastive + generative likelihood loss
            q_loss = nll_p + 0.5 * F.relu(1.0 + nll_p - nll_n)
            grads = torch.autograd.grad(q_loss, list(fast_prefix.parameters()))
            if all(torch.isfinite(g).all() for g in grads):
                for ag, g in zip(accum_grads, grads):
                    ag.add_(g.detach() / len(chosen_tasks))
            step_q_loss += float(q_loss.item()) / len(chosen_tasks)

        for p, ag in zip(meta_prefix.parameters(), accum_grads):
            p.grad = ag
        torch.nn.utils.clip_grad_norm_(meta_prefix.parameters(), 1.0)
        meta_opt.step()
        losses.append(round(step_q_loss, 4))
        if (step + 1) % 15 == 0:
            print(f"  [SBS-MAML] step {step+1}/{outer_steps} query_loss={step_q_loss:.4f}", flush=True)

    stats = {
        "outer_steps": outer_steps,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
    }
    return meta_prefix, stats


def adapt_prefix_and_score(
    backbone,
    tokenizer,
    init_prefix: MetaPrefixEncoder,
    sup_seqs: list[str],
    sup_y: np.ndarray,
    qry_seqs: list[str],
    inner_steps: int = 8,
    lr: float = 2e-3,
) -> tuple[np.ndarray, MetaPrefixEncoder]:
    """Stage-2 FOMAML adaptation on K-shot support set (ranks higher potency = lower MIC = higher score)."""
    fast_prefix = copy.deepcopy(init_prefix)
    opt = torch.optim.AdamW(fast_prefix.parameters(), lr=lr, weight_decay=1e-4)

    # Split support into higher-potency half (pos) vs lower-potency half (neg) so it works even if all MIC > 16 uM (e.g. C_sakazakii!)
    med = float(np.median(sup_y))
    pos_idx = [i for i, v in enumerate(sup_y) if v >= med]
    neg_idx = [i for i, v in enumerate(sup_y) if v < med]
    pos_s = [sup_seqs[i] for i in pos_idx] if pos_idx else sup_seqs
    neg_s = [sup_seqs[i] for i in neg_idx]

    p_ids, p_mask = tokenize_seqs(tokenizer, pos_s)
    p_ids, p_mask = p_ids.cuda(), p_mask.cuda()
    n_ids, n_mask = (tokenize_seqs(tokenizer, neg_s) if neg_s else (None, None))
    if n_ids is not None:
        n_ids, n_mask = n_ids.cuda(), n_mask.cuda()

    for _ in range(inner_steps):
        opt.zero_grad()
        nll_p = seq_nll_per_sample(backbone, fast_prefix, p_ids, p_mask).mean()
        if n_ids is not None:
            nll_n = seq_nll_per_sample(backbone, fast_prefix, n_ids, n_mask).mean()
            loss = nll_p + 0.6 * F.relu(0.8 + nll_p - nll_n)
        else:
            loss = nll_p
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fast_prefix.parameters(), 1.0)
        opt.step()

    # Score query sequences in batches: score = -(NLL_adapted - NLL_base_zeroshot) (higher = better potency!)
    fast_prefix.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(qry_seqs), 32):
            chunk = qry_seqs[i : i + 32]
            q_ids, q_mask = tokenize_seqs(tokenizer, chunk)
            q_ids, q_mask = q_ids.cuda(), q_mask.cuda()
            nll_adapt = seq_nll_per_sample(backbone, fast_prefix, q_ids, q_mask)
            nll_base = seq_nll_per_sample(backbone, None, q_ids, q_mask)
            # Log-likelihood ratio gain from target-adapted prefix!
            scores.append((nll_base - nll_adapt).cpu().numpy())
    return np.concatenate(scores), fast_prefix


@torch.no_grad()
def generate_scarce_tails(
    backbone,
    tokenizer,
    adapted_prefix: MetaPrefixEncoder,
    n_candidates: int = 30,
    seed: int = 42,
) -> list[str]:
    """Generate novel 16-32 aa antimicrobial peptide tails conditioned on Stage-2 adapted MetaPrefix."""
    torch.manual_seed(seed)
    adapted_prefix.eval()
    bos_ids = tokenizer("<|endoftext|>\n", return_tensors="pt")["input_ids"].cuda()
    wte = backbone.transformer.wte
    pref = adapted_prefix(1)  # [1, P, D]
    bos_emb = wte(bos_ids).float()
    init_emb = torch.cat([pref, bos_emb], dim=1).to(torch.bfloat16)
    init_mask = torch.ones(init_emb.shape[:2], dtype=torch.long, device=init_emb.device)

    generated = []
    attempts = 0
    while len(generated) < n_candidates and attempts < n_candidates * 4:
        attempts += 1
        out_ids = backbone.generate(
            inputs_embeds=init_emb,
            attention_mask=init_mask,
            max_new_tokens=16,
            do_sample=True,
            temperature=0.95,
            top_k=50,
            top_p=0.92,
            repetition_penalty=1.15,
            pad_token_id=tokenizer.eos_token_id,
        )
        txt = tokenizer.decode(out_ids[0], skip_special_tokens=True)
        clean = "".join(c for c in txt.upper() if c in VALID_AA)
        if 14 <= len(clean) <= 36 and clean not in generated:
            generated.append(clean)
    return generated


def run_lomo_acid_fewshot(paths) -> pd.DataFrame:
    """Kermut-style GP + StabilityArc Prior vs Ridge vs ZeroShot on 100% unseen M1_AcidJuice enzymes."""
    f2_b = pd.read_parquet(paths.results_dir / "f2_tier1/predictions_layer_b_f2.parquet")
    acid = f2_b[(f2_b["matrix_id"] == "M1_AcidJuice") & (~f2_b["stabilityarc_in_train"])].copy()
    rows = []
    for uid, grp in acid.groupby("uniprot_id"):
        if len(grp) < 40:
            continue
        grp = grp.reset_index(drop=True)
        # Features: [esm2_t30, esm2_t33, esmc_600m, stabilityarc, site_burial_norm, position/L]
        X = grp[["esm2_t30_llr", "esm2_t33_llr", "esmc_600m_llr", "stabilityarc_score", "site_burial_norm"]].values.astype(np.float64)
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
        y = grp["primary_target"].values.astype(np.float64)
        prior = grp["stabilityarc_score"].values.astype(np.float64)
        prior_z = (prior - prior.mean()) / (prior.std() + 1e-8)

        for k in (5, 10, 20):
            for seed in (42, 43, 44, 45, 46):
                rng = np.random.default_rng(seed * 100 + k)
                sup_idx = rng.choice(len(grp), size=k, replace=False)
                qry_mask = np.ones(len(grp), dtype=bool)
                qry_mask[sup_idx] = False
                qry_idx = np.where(qry_mask)[0]

                # 1. Zero-shot StabilityArc
                pred_zs = prior[qry_idx]
                # 2. Ridge on PLM+burial
                ridge = Ridge(alpha=5.0).fit(X[sup_idx], y[sup_idx])
                pred_ridge = ridge.predict(X[qry_idx])
                # 3. Kermut-style GP with StabilityArc prior residual
                # Fit linear scaling of StabilityArc prior on support, then GP on residuals!
                slope, intercept = np.polyfit(prior_z[sup_idx], y[sup_idx], 1) if np.std(prior_z[sup_idx]) > 1e-6 else (1.0, 0.0)
                slope = float(np.clip(slope, 0.0, 5.0))
                base_sup = slope * prior_z[sup_idx] + intercept
                base_qry = slope * prior_z[qry_idx] + intercept
                kernel = ConstantKernel(1.0) * RBF(length_scale=2.0) + WhiteKernel(noise_level=0.2)
                gp = GaussianProcessRegressor(kernel=kernel, random_state=seed, normalize_y=False).fit(X[sup_idx], y[sup_idx] - base_sup)
                pred_kermut = base_qry + gp.predict(X[qry_idx])

                for m_name, preds in [
                    ("LOMO_ZeroShot_StabArc", pred_zs),
                    ("LOMO_Ridge_PLM", pred_ridge),
                    ("LOMO_Kermut_StabArcGP", pred_kermut),
                ]:
                    for idx_q, sc in zip(qry_idx, preds):
                        rows.append({
                            "uniprot_id": uid,
                            "enzyme_name": str(grp.loc[idx_q, "enzyme_name"]),
                            "k_shot": k,
                            "seed": seed,
                            "model": m_name,
                            "record_id": str(grp.loc[idx_q, "record_id"]),
                            "y_true": float(y[idx_q]),
                            "y_score": float(sc),
                        })
    return pd.DataFrame(rows)


def main() -> None:
    paths = resolve_paths()
    out_dir = paths.results_dir / "f3_tier2"
    out_dir.mkdir(parents=True, exist_ok=True)
    lc = pd.read_parquet(paths.curated_dir / "layer_c_imbalanced_mic.parquet")

    # 1. Global zero-leakage cluster_40 isolation: exclude ALL clusters present in ANY of the 6 scarce targets from Stage-1!
    target_union_clusters = set(lc.loc[lc["pathogen"].isin(SCARCE_TARGETS), "cluster_40"])
    src_df = lc[(lc["pathogen"].isin(SOURCE_PATHOGENS)) & (~lc["cluster_40"].isin(target_union_clusters))].copy()
    print(f"[03a] Global cluster_40 isolation: excluded {len(target_union_clusters)} target clusters; Stage-1 source has {len(src_df)} rows across {src_df['cluster_40'].nunique()} disjoint clusters!", flush=True)

    # 2. Extract frozen ESM2-T33 embeddings for ALL unique peptides in Layer C (one fast pass!)
    unique_seqs = dict(lc[["seq_sha256", "sequence"]].drop_duplicates().values)
    emb_map = extract_esm2_t33_embeddings(unique_seqs, batch_size=64)

    # Train a clean source-domain Ridge potency predictor (used BOTH for GP prior AND independent evaluation of generated tails!)
    X_src_all = np.stack([emb_map[s] for s in src_df["seq_sha256"]])
    y_src_potency = -src_df["log10_mic_uM"].values  # Higher = more potent (lower MIC)
    src_prior_model = Ridge(alpha=100.0).fit(X_src_all, y_src_potency)

    # 3. Load frozen ProtGPT2 (offline!) & train Stage-1 SBS-MAML MetaPrefix on disjoint source pathogens
    print("[03a] Loading frozen nferruz/ProtGPT2 offline...", flush=True)
    tok = AutoTokenizer.from_pretrained("nferruz/ProtGPT2", local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    backbone = AutoModelForCausalLM.from_pretrained("nferruz/ProtGPT2", torch_dtype=torch.bfloat16, local_files_only=True).cuda()
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    source_tasks = {}
    for sp in SOURCE_PATHOGENS:
        sub = src_df[src_df["pathogen"] == sp]
        pos_s = sub.loc[sub["active_mic_le_16uM"] == 1, "sequence"].unique().tolist()
        neg_s = sub.loc[sub["active_mic_le_16uM"] == 0, "sequence"].unique().tolist()
        if len(pos_s) >= 20 and len(neg_s) >= 20:
            source_tasks[sp] = (pos_s, neg_s)
    print("[03a] Running Stage-1 SBS-MAML MetaPrefix...", flush=True)
    meta_prefix, sbs_stats = train_stage1_sbs_maml(backbone, tok, source_tasks, prefix_len=16, outer_steps=80, inner_steps=3)
    assert np.isfinite(sbs_stats["final_loss"]), f"Non-finite SBS-MAML loss: {sbs_stats}"
    print("  SBS-MAML stats:", sbs_stats, flush=True)
    ckpt_dir = paths.models_dir / "metaprefix_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(meta_prefix.state_dict(), ckpt_dir / "stage1_sbs_maml_prefix.pt")

    # Random un-pretrained prefix for DirectPrefix_FT ablation (same architecture, NO Stage-1 meta-prior!)
    torch.manual_seed(999)
    rand_prefix = MetaPrefixEncoder(prefix_len=16, embed_dim=backbone.config.n_embd, mid_dim=256).cuda()

    # Precompute Zero-shot ProtGPT2 score (-NLL) and biophysical score for all scarce target sequences
    tgt_df_all = lc[lc["pathogen"].isin(SCARCE_TARGETS)].copy()
    tgt_unique_seqs = tgt_df_all["sequence"].unique().tolist()
    zs_pgpt_map = {}
    with torch.no_grad():
        for i in range(0, len(tgt_unique_seqs), 32):
            ch = tgt_unique_seqs[i : i + 32]
            ids, msk = tokenize_seqs(tok, ch)
            nll = seq_nll_per_sample(backbone, None, ids.cuda(), msk.cuda()).cpu().numpy()
            for s, v in zip(ch, nll):
                zs_pgpt_map[s] = float(-v)
    biophys_map = {s: compute_biophys(s) for s in tgt_unique_seqs}

    # 4. Run Stage-2 FOMAML + 5 Baselines across all 6 scarce pathogens x K in {5,10,20} x 5 seeds!
    pred_rows = []
    gen_rows = []
    t_eval0 = time.time()

    for target_p in SCARCE_TARGETS:
        # Deduplicate strictly to 1 representative per cluster_40 so support & query share ZERO cluster_40!
        t_sub = (
            lc[lc["pathogen"] == target_p]
            .sort_values("record_id")
            .drop_duplicates(subset=["cluster_40"])
            .reset_index(drop=True)
        )
        t_seqs = t_sub["sequence"].tolist()
        t_shas = t_sub["seq_sha256"].tolist()
        t_X = np.stack([emb_map[sh] for sh in t_shas])
        t_potency = -t_sub["log10_mic_uM"].values  # higher = more potent
        t_active = t_sub["active_mic_le_16uM"].values
        t_prior = src_prior_model.predict(t_X)
        t_zs_pgpt = np.array([zs_pgpt_map[s] for s in t_seqs], dtype=np.float64)
        t_zs_bio = np.array([0.4 * biophys_map[s][0] + 5.0 * biophys_map[s][1] for s in t_seqs], dtype=np.float64)

        print(f"[03a] Evaluating LOPO scarce target {target_p} (unique cluster_40={len(t_sub)})...", flush=True)
        for k in (5, 10, 20):
            for seed in (42, 43, 44, 45, 46):
                rng = np.random.default_rng(seed * 100 + k)
                # Stratified support sampling if positives exist, else quantile-stratified
                pos_i = np.where(t_active == 1)[0]
                neg_i = np.where(t_active == 0)[0]
                if len(pos_i) >= 3 and len(neg_i) >= 3:
                    np_k = min(k // 2 + (k % 2), max(1, len(pos_i) - 2))
                    nn_k = min(k - np_k, max(1, len(neg_i) - 2))
                    sup_idx = np.concatenate([
                        rng.choice(pos_i, size=np_k, replace=False),
                        rng.choice(neg_i, size=nn_k, replace=False),
                    ])
                else:
                    sup_idx = rng.choice(len(t_sub), size=min(k, len(t_sub) - 10), replace=False)
                qry_mask = np.ones(len(t_sub), dtype=bool)
                qry_mask[sup_idx] = False
                qry_idx = np.where(qry_mask)[0]

                sup_seqs = [t_seqs[i] for i in sup_idx]
                qry_seqs = [t_seqs[i] for i in qry_idx]
                sup_y = t_potency[sup_idx]

                # Baselines
                sc_zs_pgpt = t_zs_pgpt[qry_idx]
                sc_zs_bio = t_zs_bio[qry_idx]
                sc_ridge = Ridge(alpha=50.0).fit(t_X[sup_idx], sup_y).predict(t_X[qry_idx])

                # GP with Source-Domain Prior (Kermut-style!)
                res_sup = sup_y - t_prior[sup_idx]
                kernel = ConstantKernel(1.0) * RBF(length_scale=10.0) + WhiteKernel(noise_level=0.3)
                gp = GaussianProcessRegressor(kernel=kernel, random_state=seed, normalize_y=False).fit(t_X[sup_idx], res_sup)
                sc_gp_prior = t_prior[qry_idx] + gp.predict(t_X[qry_idx])

                # DirectPrefix_FT (random init, NO SBS-MAML)
                sc_direct_pref, _ = adapt_prefix_and_score(backbone, tok, rand_prefix, sup_seqs, sup_y, qry_seqs, inner_steps=8, lr=2e-3)

                # Full Two-Stage MetaPrefix (SBS-MAML -> FOMAML)
                sc_metaprefix, adapted_p = adapt_prefix_and_score(backbone, tok, meta_prefix, sup_seqs, sup_y, qry_seqs, inner_steps=8, lr=2e-3)

                # Hybrid: z-scored MetaPrefix + GP_Prior (fusing generative prefix + dense PLM GP!)
                z_mp = (sc_metaprefix - sc_metaprefix.mean()) / (sc_metaprefix.std() + 1e-8)
                z_gp = (sc_gp_prior - sc_gp_prior.mean()) / (sc_gp_prior.std() + 1e-8)
                sc_hybrid = 0.5 * z_mp + 0.5 * z_gp

                for m_name, scores in [
                    ("T2_ZeroShot_ProtGPT2", sc_zs_pgpt),
                    ("T2_ZeroShot_Biophys", sc_zs_bio),
                    ("T2_RidgePLM", sc_ridge),
                    ("T2_GP_Prior", sc_gp_prior),
                    ("T2_DirectPrefix_FT", sc_direct_pref),
                    ("T2_MetaPrefix", sc_metaprefix),
                    ("T2_MetaPrefix_GP_Hybrid", sc_hybrid),
                ]:
                    for idx_q, sc in zip(qry_idx, scores):
                        pred_rows.append({
                            "target_pathogen": target_p,
                            "k_shot": k,
                            "seed": seed,
                            "model": m_name,
                            "record_id": str(t_sub.loc[idx_q, "record_id"]),
                            "cluster_40": str(t_sub.loc[idx_q, "cluster_40"]),
                            "potency_true": float(t_potency[idx_q]),
                            "active_true": int(t_active[idx_q]),
                            "score_pred": float(sc),
                        })

                # Generate 30 novel antimicrobial tails per scarce pathogen on K=10, seed=42!
                if k == 10 and seed == 42:
                    tails = generate_scarce_tails(backbone, tok, adapted_p, n_candidates=30, seed=42)
                    for ti, seq_g in enumerate(tails):
                        chg, muh, argr = compute_biophys(seq_g)
                        gen_rows.append({
                            "target_pathogen": target_p,
                            "gen_id": f"GEN_{target_p}_{ti:02d}",
                            "sequence": seq_g,
                            "length": len(seq_g),
                            "net_charge_pH7": round(chg, 3),
                            "muH_18": round(muh, 4),
                            "arg_ratio": round(argr, 4),
                        })

    eval_sec = round(time.time() - t_eval0, 2)
    print(f"[03a] Completed all 90 LOPO episodes + tail generation in {eval_sec}s", flush=True)

    # Embed generated tails with ESM2-T33 and score predicted potency via independent source Ridge oracle!
    del backbone
    torch.cuda.empty_cache()
    gen_df = pd.DataFrame(gen_rows)
    if len(gen_df) > 0:
        gen_embs = extract_esm2_t33_embeddings(dict(zip(gen_df["gen_id"], gen_df["sequence"])), batch_size=64)
        X_gen = np.stack([gen_embs[gid] for gid in gen_df["gen_id"]])
        gen_pot = src_prior_model.predict(X_gen)
        gen_df["oracle_pred_potency_neg_log10_uM"] = gen_pot
        gen_df["oracle_pred_mic_uM"] = 10.0 ** (-gen_pot)
        gen_df["oracle_active_le_16uM"] = (gen_df["oracle_pred_mic_uM"] <= 16.0).astype(int)

    # 5. Also run LOMO Acidic-Matrix Few-Shot (Kermut + StabilityArc Prior)
    print("[03a] Running LOMO Acidic-Matrix (M1_AcidJuice) few-shot Kermut+StabilityArc benchmark...", flush=True)
    lomo_df = run_lomo_acid_fewshot(paths)

    pd.DataFrame(pred_rows).to_parquet(out_dir / "f3_lopo_predictions.parquet", index=False)
    gen_df.to_parquet(out_dir / "f3_generated_tails.parquet", index=False)
    gen_df.to_csv(out_dir / "f3_generated_tails.tsv", sep="\t", index=False)
    lomo_df.to_parquet(out_dir / "f3_lomo_acid_predictions.parquet", index=False)

    meta = {
        "stage1_sbs_maml_stats": sbs_stats,
        "lopo_eval_elapsed_sec": eval_sec,
        "source_disjoint_rows": int(len(src_df)),
        "source_disjoint_cluster40": int(src_df["cluster_40"].nunique()),
        "excluded_target_union_cluster40": int(len(target_union_clusters)),
        "generated_tails_count": int(len(gen_df)),
    }
    (out_dir / "f3_runtime_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[03a] Saved all Phase 3 F3 predictions, generated tails, and metadata cleanly.", flush=True)


if __name__ == "__main__":
    main()
