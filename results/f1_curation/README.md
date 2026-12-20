# Task Card — Phase 1 (Track F1): `FoodEnzy-DB v1.0` Curation & Anti-Leakage Splits (Gate 1)

- **Task**: Curate Layer A (ProteinGym v1.1 microbial/hydrolase DMS), Layer B (`FoodEnzy-DB v1.0`: FireProtDB pH/thermal antimicrobial & hydrolase mutations + verified food antimicrobial enzyme scaffolds), and Layer C (GRAMPA imbalanced foodborne-pathogen MIC panel); run `mmseqs2` clustering & construct orthogonal `S30 / LOEO / LOMO / LOPO` splits; pass independent Gate 1 zero-leakage validation.
- **Mode**: `WRITE`
- **Allowed Write Paths**: `scripts/01b_*.py`, `scripts/validate_splits.py`, `scripts/run_cpu_01_*.sh`, `data/curated/`, `data/splits/`, `results/f1_curation/`, `docs/phase1_f1_curation_report.md`, `docs/baseline_sha256_manifest.txt`, `tests/`
- **Read-Only Inputs**:
  - `data/raw/proteingym/proteingym_hydrolase_microbe.parquet`
  - `data/raw/fireprotdb/fireprotdb_results.csv`
  - `data/raw/grampa/grampa.csv`
  - `data/raw/literature/landmark_sequences.json`
  - `/public/home/zhouzc/projects/FoodLysinMine-Synergy/data/curated/iomp_gold.tsv` (read-only)
  - `/public/home/zhouzc/anti/data/curated/master_benchmark_v1.tsv` (read-only)
- **Acceptance Criteria (Gate 1)**:
  1. Slurm job `sacct COMPLETED 0:0`.
  2. `scripts/validate_splits.py` exits `0` with `cross_split_leaks == 0` (bidirectional `mmseqs search`), `0` NaN/Inf in primary targets, `100%` unique primary keys, `100%` verified provenance, and `100%` exact WT residue alignment.
  3. Freeze `data/curated/` and `data/splits/` read-only (`chmod -R a-w`) after Gate 1 PASS and record SHA-256 manifest.
- **Owner**: Antigravity
- **Started**: 2026-12-18 CST
- **Slurm Jobs**:
  - `19859` (`feab-01-curate`, `ncucpu`): submitted 2026-12-18T15:40:35+08:00
  - `19859` (`feab-01-curate`, `ncucpu-c6`): `FAILED (1:0, 00:00:01)` — pandas merge suffixed `target_seq` as `target_seq_x/y`. Logs preserved; patched `01b_curate_and_split.py`.
  - `19860` (`feab-01-curate`, `ncucpu`): submitted 2026-12-18T15:41:01+08:00
  - `19860` (`feab-01-curate`, `ncucpu-c6`): `FAILED (1:0, 00:00:02)` — nested shell quoting stripped inner quotes. Logs preserved; re-uploaded clean Python files and verified py_compile.
  - `19861` (`feab-01-curate`, `ncucpu`): submitted 2026-12-18T15:42:47+08:00
  - `19861` (`feab-01-curate`, `ncucpu-c6`): `FAILED (1:0, 00:00:28)` — Gate 1 caught greedy easy-cluster leaks (S30 fwd=22/rev=23, LOPO fwd=1/rev=1). Upgraded to all-vs-all `mmseqs easy-search -s 7.5` + Union-Find Connected Components.
  - `19862` (`feab-01-curate`, `ncucpu`): submitted 2026-12-18T15:44:55+08:00 with -s 7.5 connected components
- **Final Verified Slurm Outcome**:
  - `19862` (`feab-01-curate`, `ncucpu-c6`): `COMPLETED (0:0, 00:00:25)` — `Gate 1 = PASS` (`failure_count = 0`, 0 leaks across S30 CV/Holdout, S30 5-fold, 5 LOEO families, and LOPO Layer C under `-s 7.5` bidirectional `mmseqs`).
- **Frozen Assets**: `data/curated/*.parquet` and `data/splits/*.parquet` set `chmod 444` (read-only) with checksums in `docs/phase1_frozen_data_sha256.txt`.
