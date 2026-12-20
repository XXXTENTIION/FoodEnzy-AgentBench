#!/usr/bin/env python3
"""Phase 2A (Track F2): Exact masked-marginal LLR for ESM2-T30 (150M) and ESM2-T33 (650M) on ncugpu-g1."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import esm
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foodenzy_bench.project_config import DEFAULT_TORCH_CACHE, resolve_paths


def parse_mutations(mut_str: str) -> list[tuple[str, int, str]]:
    out = []
    for tok in str(mut_str).strip().split(":"):
        tok = tok.strip()
        if len(tok) < 3:
            continue
        out.append((tok[0], int(tok[1:-1]), tok[-1]))
    return out


@torch.no_grad()
def score_model_masked_marginal(
    ckpt_path: Path,
    wt_to_positions: dict[str, tuple[str, list[int]]],
    batch_size: int = 32,
) -> tuple[dict[tuple[str, int], dict[str, float]], dict]:
    t0 = time.time()
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(ckpt_path))
    model = model.eval().half().cuda()
    batch_converter = alphabet.get_batch_converter()
    mask_idx = alphabet.mask_idx
    aa_list = list("ACDEFGHIKLMNPQRSTVWY")
    aa_to_idx = {aa: alphabet.get_idx(aa) for aa in aa_list}

    load_sec = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    t_inf0 = time.time()
    total_residues = 0
    pos_logprobs: dict[tuple[str, int], dict[str, float]] = {}

    for sha, (wt_seq, positions) in sorted(wt_to_positions.items()):
        _, _, base_tokens = batch_converter([("wt", wt_seq)])
        base_tokens = base_tokens[0]  # [L + 2]
        seq_len = len(wt_seq)
        for i in range(0, len(positions), batch_size):
            chunk = positions[i : i + batch_size]
            toks = base_tokens.unsqueeze(0).repeat(len(chunk), 1)
            for b, pos1 in enumerate(chunk):
                toks[b, pos1] = mask_idx  # 0 is <cls>, so 1-based pos1 maps directly to index pos1
            toks = toks.cuda(non_blocking=True)
            logits = model(toks)["logits"]  # [B, L+2, V]
            for b, pos1 in enumerate(chunk):
                lp = torch.log_softmax(logits[b, pos1].float(), dim=-1).cpu()
                pos_logprobs[(sha, pos1)] = {aa: float(lp[idx]) for aa, idx in aa_to_idx.items()}
            total_residues += len(chunk) * seq_len

    torch.cuda.synchronize()
    inf_sec = time.time() - t_inf0
    stats = {
        "checkpoint": str(ckpt_path),
        "load_sec": round(load_sec, 2),
        "infer_sec": round(inf_sec, 2),
        "total_masked_positions": len(pos_logprobs),
        "total_residues_processed": int(total_residues),
        "throughput_res_per_sec": round(total_residues / max(inf_sec, 1e-6), 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
    }
    del model
    torch.cuda.empty_cache()
    return pos_logprobs, stats


def eval_mutations(df: pd.DataFrame, pos_lp: dict[tuple[str, int], dict[str, float]]) -> np.ndarray:
    scores = np.empty(len(df), dtype=np.float64)
    for i, (sha, mut_str) in enumerate(zip(df["parent_seq_sha256"], df["mutation_str"])):
        total = 0.0
        for wt_aa, pos1, mut_aa in parse_mutations(mut_str):
            lp = pos_lp[(sha, pos1)]
            total += lp[mut_aa] - lp[wt_aa]
        scores[i] = total
    return scores


def main() -> None:
    paths = resolve_paths()
    la = pd.read_parquet(paths.curated_dir / "layer_a_proteingym_dms.parquet")
    lb = pd.read_parquet(paths.curated_dir / "foodenzy_db_v1.parquet")

    # Collect unique (parent_seq_sha256, 1-based mutated position) across Layer A + Layer B
    wt_seq_map: dict[str, str] = {}
    wt_pos_sets: dict[str, set[int]] = {}
    for df in (la, lb):
        for sha, wt, mstr in zip(df["parent_seq_sha256"], df["wt_sequence"], df["mutation_str"]):
            wt_seq_map[sha] = wt
            s = wt_pos_sets.setdefault(sha, set())
            for _, pos1, _ in parse_mutations(mstr):
                s.add(pos1)

    wt_to_positions = {sha: (wt_seq_map[sha], sorted(poss)) for sha, poss in wt_pos_sets.items()}
    print(f"[02a] Unique WT proteins={len(wt_to_positions)}, total unique masked positions={sum(len(v[1]) for v in wt_to_positions.values())}", flush=True)

    run_stats = {}
    out_a = pd.DataFrame({"record_id": la["record_id"]})
    out_b = pd.DataFrame({"record_id": lb["record_id"]})

    for col_name, ckpt_name, bs in [
        ("esm2_t30_llr", "esm2_t30_150M_UR50D.pt", 64),
        ("esm2_t33_llr", "esm2_t33_650M_UR50D.pt", 32),
    ]:
        print(f"[02a] Running {col_name}...", flush=True)
        pos_lp, st = score_model_masked_marginal(DEFAULT_TORCH_CACHE / ckpt_name, wt_to_positions, batch_size=bs)
        out_a[col_name] = eval_mutations(la, pos_lp)
        out_b[col_name] = eval_mutations(lb, pos_lp)
        run_stats[col_name] = st
        print(f"  {col_name}: {st}", flush=True)

    out_dir = paths.results_dir / "f2_tier1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_a.to_csv(out_dir / "scores_esm2_layer_a.tsv", sep="	", index=False)
    out_b.to_csv(out_dir / "scores_esm2_layer_b.tsv", sep="	", index=False)
    (out_dir / "esm2_runtime_stats.json").write_text(json.dumps(run_stats, indent=2), encoding="utf-8")
    print("[02a] Saved ESM2 scores cleanly.", flush=True)


if __name__ == "__main__":
    main()
