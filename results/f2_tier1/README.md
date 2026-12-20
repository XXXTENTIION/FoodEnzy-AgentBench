# Task Card — Phase 2 (Track F2): Tier-1 Zero-Shot, StabilityArc & Evidential Uncertainty Triage

- **Task**: Score all 26,294 Layer A (ProteinGym v1.1) and 2,190 Layer B (`FoodEnzy-DB v1.0`) mutations on `ncugpu-g1` with `ESM2-T30`, `ESM2-T33`, `ESMC-600M`, official `StabilityArc` (strictly separating unseen vs in-train), and strict cluster_30-disjoint in-fold PyG `FEAB-EvidentialGNN` (Normal-Inverse-Gamma), then verify all metrics offline.
- **Mode**: `WRITE` (strictly read-only on frozen `data/curated/` & `data/splits/`)
- **Allowed Write Paths**: `scripts/02*.py`, `scripts/verify_metrics_from_predictions.py`, `scripts/run_gpu_02_tier1_f2.sh`, `results/f2_tier1/`, `docs/phase2_f2_tier1_report.md`
- **Owner**: Antigravity
- **Started**: 2026-12-18 CST
- **Slurm Jobs**:
  - `19863` (`feab-02-tier1f2`, `ncugpu`): submitted 2026-12-18T15:59:22+08:00
  - `19863` (`feab-02-tier1f2`, `ncugpu-g1`): `FAILED (1:0, 00:00:34)` — `ESM-Ezy` read-only env lacks `pyarrow` for `read_parquet`. Logs preserved; patched pipeline to bridge via node-local `/tmp` TSV and re-run full 2A->2B->2C cleanly (no reuse of failed artifacts).
  - `19864` (`feab-02-tier1f2`, `ncugpu`): submitted 2026-12-18T16:02:21+08:00
  - `19864` (`feab-02-tier1f2`, `ncugpu-g1`): `CANCELLED` by owner immediately upon noticing incomplete patch before 02b write line.
  - `19865` (`feab-02-tier1f2`, `ncugpu`): submitted 2026-12-18T16:03:03+08:00
  - `19865` (`feab-02-tier1f2`, `ncugpu-g1`): `FAILED (1:0, 00:00:42)` — pointed StabilityArc checkpoint to truncated github dir instead of complete HF snapshot `STAB_SNAP/checkpoints/stabilityarc.pt`. Logs preserved; patched to `STAB_SNAP`.
  - `19866` (`feab-02-tier1f2`, `ncugpu`): submitted 2026-12-18T16:05:45+08:00
  - `19866` (`feab-02-tier1f2`, `ncugpu-g1`): `FAILED (1:0, 00:00:34)` — HF snapshot embeds `training_proteins` inside `stabilityarc.pt` rather than separate `pretraining_summary.json`. Logs preserved; patched to read `training_proteins` directly from checkpoint.
  - `19867` (`feab-02-tier1f2`, `ncugpu`): submitted 2026-12-18T16:08:23+08:00
- **Final Verified Slurm Outcome**:
  - `19867` (`feab-02-tier1f2`, `ncugpu-g1`): `COMPLETED (0:0, 00:01:04)` — full 26,294 Layer A + 2,190 Layer B mutations scored across ESM2-T30, ESM2-T33, ESMC-600M, official StabilityArc, and strict cluster_30-CV PyG FEAB-EvidentialGNN, verified offline.
