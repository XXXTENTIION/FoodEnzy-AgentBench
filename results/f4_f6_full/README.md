# Task Card — Phase 5 (Tracks F4–F6 Full: 3-Enzyme Multi-Scale Physics & Deterministic Replay Cache)

- **Date**: 2026-12-19
- **Scope**: 340 `(enzyme, mutant, matrix)` records across 3 antimicrobial muramidases (`P00698` HEWL 118/118, `P00720` T4 Endolysin 162, `P61626` Human Lysozyme 60; 2 upstream FireProtDB rows with anomalous `pH=64.9` excluded and documented).
- **Totals (Pilot + Phase 5 Merged)**:
  - `155` Boltz-2.2.1 Offline Holo + Apo + Affinity complexes (`25` Pilot + `130` Phase 5)
  - `340` exact `iso-pH PROPKA3` evaluations
  - `92` Explicit Food-Matrix Amber24 MD + MM-GBSA `igb=8` simulations (`35` × 5.0 ns Pilot + `57` × 3.0 ns Phase 5; `85` variant–matrix pairs + `7` matched WT baselines)
  - `92` `GFN2-xTB` 10-step catalytic barrier scans (`uhf=0` closed-shell)
  - `27` `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` 8-core MPI DFT barriers (`12` Pilot + `15` Phase 5)
  - `1,190` deterministic tool replay-cache entries (`results/replay_cache/index.parquet`, frozen read-only `chmod 444`)

## Slurm Job Ledger (All Runs Preserved & Verified via `sacct`)

### Succeeded (`COMPLETED 0:0`)
| JobID | Name | Partition | Node | Elapsed | MaxRSS | Role |
|---:|---|---|---|---|---|---|
| `19952` | `boltz2` | `ncugpu` | `ncugpu-g1` | `00:00:57` | `13.6 GB` | WT `P61626` Human Lysozyme Holo + ColabFold MSA seed (5,267 seqs) |
| `19969` | `feab-05b-holo` | `ncugpu` | `ncugpu-g1` | `00:26:31` | `7.6 GB` | 130 NEW offline Boltz-2.2.1 Holo + Affinity (65+65 chunks, `--num_workers 0`) |
| `19970` | `feab-05b-apo` | `ncugpu` | `ncugpu-g1` | `00:08:00` | `4.8 GB` | 130 NEW offline Boltz-2.2.1 Apo (65+65 chunks) + merge 155 + 340 exact iso-pH PROPKA3 |
| `19971` | `feab-05c-s0` | `ncugpu` | `ncugpu-g1` | `01:44:42` | `2.5 GB` | 3.0 ns explicit food-matrix MD + PROPKA3 + MM-GBSA slice `[0:19]` (19/19 OK) |
| `19972` | `feab-05c-s1` | `ncugpu` | `ncugpu-g1` | `01:51:14` | `2.6 GB` | 3.0 ns explicit food-matrix MD + PROPKA3 + MM-GBSA slice `[19:38]` (19/19 OK) |
| `19973` | `feab-05c-s2` | `ncugpu` | `ncugpu-g1` | `02:12:19` | `3.6 GB` | 3.0 ns explicit food-matrix MD + PROPKA3 + MM-GBSA slice `[38:57]` (19/19 OK) |
| `19974` | `feab-05d-x0` | `ncucpu` | `ncucpu-c6` | `00:40:36` | `0.41 GB` | `GFN2-xTB` catalytic gate `[0:12]` |
| `19975` | `feab-05d-x1` | `ncucpu` | `ncucpu-c6` | `00:36:42` | `0.41 GB` | `GFN2-xTB` catalytic gate `[12:24]` |
| `19976` | `feab-05d-x2` | `ncucpu` | `ncucpu-c6` | `00:39:56` | `0.42 GB` | `GFN2-xTB` catalytic gate `[24:36]` |
| `19977` | `feab-05d-x3` | `ncucpu` | `ncucpu-c1` | `00:42:10` | `0.42 GB` | `GFN2-xTB` catalytic gate `[36:48]` |
| `19978` | `feab-05d-x4` | `ncucpu` | `ncucpu-c1` | `00:24:55` | `0.42 GB` | `GFN2-xTB` catalytic gate `[48:57]` |
| `19979` | `feab-05d-sel` | `ncucpu` | `ncucpu-c6` | `00:00:01` | `3.4 MB` | Deterministic selection of 15 NEW ORCA finalists across 3 enzymes |
| `19980` | `feab-05d-o0` | `ncucpu` | `ncucpu-c6` | `00:28:48` | `6.9 GB` | `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` 8-core DFT `[0:3]` |
| `19981` | `feab-05d-o1` | `ncucpu` | `ncucpu-c6` | `00:27:06` | `6.7 GB` | `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` 8-core DFT `[3:6]` |
| `19982` | `feab-05d-o2` | `ncucpu` | `ncucpu-c6` | `00:27:48` | `7.3 GB` | `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` 8-core DFT `[6:9]` |
| `19983` | `feab-05d-o3` | `ncucpu` | `ncucpu-c1` | `00:31:02` | `8.8 GB` | `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` 8-core DFT `[9:12]` |
| `19984` | `feab-05d-o4` | `ncucpu` | `ncucpu-c1` | `00:31:38` | `8.3 GB` | `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` 8-core DFT `[12:15]` |
| `19985` | `feab-05e-rep` | `ncucpu` | `ncucpu-c6` | `00:00:04` | `1.2 MB` | Final merge (`92` MD + `92` xTB + `27` ORCA) + `340` master store + `1,190`-entry `replay_cache/index.parquet` |

### Failed / Cancelled Runs (Logs Preserved Untouched; Zero Artifacts Cited)
- `19953` (`FAILED 11:0` SIGSEGV at `25m29s` during Pass 2 Apo preprocessing item 40/130) & orphaned dependencies `19954–19968` (`CANCELLED`). **Fix**: Split into clean standalone `19969` (Holo 65+65) + `19970` (Apo 65+65) with `--num_workers 0`, clearing all `19953` outputs before re-running → 17/17 `COMPLETED 0:0`.
