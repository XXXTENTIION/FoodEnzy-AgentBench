# Task Card — Phase 3 (Track F3): MetaPrefix Few-Shot Adaptation & Gate 2 Audit

- **Task**: Train Stage-1 SBS-MAML MetaPrefix on frozen ProtGPT2 strictly over cluster_40-disjoint source pathogens, benchmark Stage-2 FOMAML vs 5 baselines across 6 scarce foodborne pathogens (K=5,10,20 x 5 seeds) + acidic-matrix LOMO Kermut+StabilityArc GP + scarce-pathogen tail generation novelty audit, and produce Gate 2 verdict.
- **Mode**: `WRITE` (strictly read-only on frozen `data/curated/`, `data/splits/`, `results/f2_tier1/`)
- **Allowed Write Paths**: `scripts/03*.py`, `scripts/run_gpu_03_tier2_f3.sh`, `models/metaprefix_ckpts/`, `results/f3_tier2/`, `docs/phase3_gate2_report.md`
- **Owner**: Antigravity
- **Started**: 2026-12-18 CST
- **Slurm Jobs**:
  - `19868` (`feab-03-tier2f3`, `ncugpu`): submitted 2026-12-18T16:19:16+08:00
  - `19868` (`feab-03-tier2f3`, `ncugpu-g1`): `FAILED (1:0, 00:00:30)` — `ProtGPT2` FP16 gradient overflow during SBS-MAML led to NaN logits. Logs preserved; switched to native RTX 4090 `bfloat16` + finite-grad guard + explicit `attention_mask`.
  - `19869` (`feab-03-tier2f3`, `ncugpu`): submitted 2026-12-18T16:23:23+08:00 with bfloat16
- **Final Verified Slurm Outcome**:
  - `19869` (`feab-03-tier2f3`, `ncugpu-g1`): `COMPLETED (0:0, 00:02:15)` — Stage-1 SBS-MAML (`bf16`, 3.87 GB VRAM, loss 7.73 -> 6.47), 90 LOPO episodes across 6 scarce foodborne pathogens (0 cluster_40 leakage), 144 generated scarce-pathogen tails (`100%` `<40%` id novelty, `81.9%` oracle active rate), LOMO acid-matrix few-shot (`K=20` Ridge `0.6231` vs ZeroShot `0.5040`), Gate 2 = **`PASS`**.
