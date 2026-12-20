# Task Card — Phase 4 (Gate 3 Pilot: Boltz-2 + Explicit Food-Matrix MD/MM-GBSA + GFN2-xTB + ORCA r2SCAN-3c)

- **Date**: 2026-12-18 to 2026-12-19
- **Verdict**: **`CONDITIONAL_GO`** (`results/pilot_gate3/gate3_summary.json`, `docs/pilot_gate3_report.md`)
- **Panel**: 30 representative variant–matrix pairs (`18` T4 Endolysin `P00720` + `12` mature 129-aa HEWL `P00698`) + `5` matched WT matrix baselines = `35` explicit-solvent 5.0 ns MD + `35 × 3 = 105` GFN2-xTB scans + `25` Boltz-2 Holo/Apo complexes + `12` ORCA 5.0.4 `r2SCAN-3c CPCM(Water)` DFT calibrations.

## Slurm Job Ledger (All Runs Preserved & Verified via `sacct`)

### Succeeded (`COMPLETED 0:0`)
| JobID | Name | Partition | Node | Elapsed | MaxRSS | Role |
|---:|---|---|---|---|---|---|
| `19870` | `feab-04a-ligpar` | `ncucpu` | `ncucpu-c6` | `00:02:29` | — | Amber24 `antechamber` (GAFF2 + AM1-BCC) + `parmchk2` for `LIG`, `HLA`, `LAC` |
| `19871` | `boltz2` | `ncugpu` | `ncugpu-g1` | `00:01:12` | `12.7 GB` | WT `P00720` Holo + ColabFold MSA seed (3,268 seqs) |
| `19872` | `boltz2` | `ncugpu` | `ncugpu-g1` | `00:00:57` | `13.6 GB` | WT `P00698` mature Holo + ColabFold MSA seed (5,504 seqs) |
| `19875` | `feab-04b-boltz2` | `ncugpu` | `ncugpu-g1` | `00:07:11` | `22.4 GB` | 100% offline Boltz-2.2.1 separated 25 Holo (+affinity) + 25 Apo batch (`--preprocessing-threads 1`) |
| `19933` | `feab-04c-smoke` | `ncugpu` | `ncugpu-g1` | `00:01:38` | `0.73 GB` | 0.1 ns dual-matrix MD smoke test (`T4L M1_AcidJuice` + `HEWL M4_ColdPasteur`, 4 `CYX`) |
| `19934` | `feab-04c-s0` | `ncugpu` | `ncugpu-g1` | `02:03:51` | `2.39 GB` | Full 5.0 ns explicit-matrix MD + PROPKA3 + MM-GBSA `igb=8`, slice `[0:12]` (12/12 OK) |
| `19935` | `feab-04c-s1` | `ncugpu` | `ncugpu-g1` | `02:04:07` | `2.51 GB` | Full 5.0 ns explicit-matrix MD + PROPKA3 + MM-GBSA `igb=8`, slice `[12:24]` (12/12 OK) |
| `19936` | `feab-04c-s2` | `ncugpu` | `ncugpu-g1` | `01:32:45` | `1.89 GB` | Full 5.0 ns explicit-matrix MD + PROPKA3 + MM-GBSA `igb=8`, slice `[24:35]` (11/11 OK) |
| `19937` | `feab-04d-smoke` | `ncucpu` | `ncucpu-c1` | `00:19:58` | `0.39 GB` | 2-case `GFN2-xTB` smoke check (artifacts cleared before production) |
| `19938` | `feab-04d-orcas` | `ncucpu` | `ncucpu-c1` | `00:10:27` | `8.90 GB` | 1-case `ORCA 5.0.4 r2SCAN-3c` 8-core MPI smoke check (artifacts cleared before production) |
| `19939` | `feab-04d-x0` | `ncucpu` | `ncucpu-c6` | `01:21:14` | `0.41 GB` | `GFN2-xTB` 10-step QM scans (3 snaps/case), slice `[0:7]` |
| `19940` | `feab-04d-x1` | `ncucpu` | `ncucpu-c6` | `01:27:06` | `0.40 GB` | `GFN2-xTB` 10-step QM scans (3 snaps/case), slice `[7:14]` |
| `19941` | `feab-04d-x2` | `ncucpu` | `ncucpu-c6` | `01:22:55` | `0.42 GB` | `GFN2-xTB` 10-step QM scans (3 snaps/case), slice `[14:21]` |
| `19942` | `feab-04d-x3` | `ncucpu` | `ncucpu-c6` | `01:49:43` | `0.41 GB` | `GFN2-xTB` 10-step QM scans (3 snaps/case), slice `[21:28]` |
| `19943` | `feab-04d-x4` | `ncucpu` | `ncucpu-c1` | `01:17:08` | `0.42 GB` | `GFN2-xTB` 10-step QM scans (3 snaps/case), slice `[28:35]` |
| `19944` | `feab-04d-o0` | `ncucpu` | `ncucpu-c6` | `00:28:10` | `8.32 GB` | `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` 8-core DFT calibration `[0:3]` |
| `19945` | `feab-04d-o1` | `ncucpu` | `ncucpu-c6` | `00:30:15` | `9.81 GB` | `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` 8-core DFT calibration `[3:6]` |
| `19946` | `feab-04d-o2` | `ncucpu` | `ncucpu-c6` | `00:30:43` | `7.49 GB` | `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` 8-core DFT calibration `[6:9]` |
| `19949` | `feab-04d-o3r` | `ncucpu` | `ncucpu-c6` | `00:27:42` | `4.66 GB` | `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` 8-core DFT calibration `[9:12]` |
| `19951` | `feab-04e-audit` | `ncucpu` | `ncucpu-c6` | `00:00:12` | `3.3 MB` | Final merge (`35` MD + `35` xTB + `12` ORCA) + iso-pH PROPKA3 + Gate 3 Stop/Go audit |

### Failed / Cancelled Runs (Logs Preserved Untouched; Zero Artifacts Cited)
- `19873` (`FAILED 1:0`): Mixed Holo (with `affinity`) + Apo (without `affinity`) YAMLs in one `boltz predict` call → affinity dataloader sought missing `pre_affinity_*_apo.npz`. **Fix**: Separated into Pass 1 Holo + Pass 2 Apo.
- `19874` (`CANCELLED`): Boltz-2 Pass 2 Apo hung in `multiprocessing.Pool` with `--preprocessing-threads 6`. **Fix**: Set `--preprocessing-threads 1` → `19875` `COMPLETED 0:0`.
- `19876` (`FAILED 1:0`): `packmol` Fortran `REWIND(5)` raised `Illegal seek` on piped stdin. **Fix**: Redirect seekable file `packmol < packmol.inp`.
- `19931` (`FAILED 1:0`): Initial NPT step hit `pmemd.cuda` box-shrink PME grid error (`density 0.82 -> 1.00`). **Fix**: Added 3-stage NPT density pre-equilibration (`equil0` 10 ps + `equil1` 20 ps Berendsen + `equil` 170 ps MC barostat) → `19933`–`19936` 100% `COMPLETED 0:0`.
- `19932` (`CANCELLED`): Unpatched smoke test cancelled before `19933`.
- `19947` (`FAILED 1:0`) & `19948` (`CANCELLED` dependency): 3 HEWL calibration IDs used mature numbering (`A31L`/`I55T`/`W108Q`) instead of UniProt `record_id` (`A49L`/`I73T`/`W126Q`). **Fix**: Corrected IDs → `19949` `COMPLETED 0:0`.
- `19950` (`FAILED 1:0`): `numpy.bool_` JSON serialization error in `04e_audit_gate3_pilot.py`. **Fix**: Explicit `bool(...)` cast → `19951` `COMPLETED 0:0`.

## Key Artifacts
- `results/pilot_gate3/pilot_f4_boltz2_metrics.{parquet,tsv}`
- `results/pilot_gate3/pilot_f5_md_metrics.{parquet,tsv}`
- `results/pilot_gate3/pilot_f6_xtb_metrics.{parquet,tsv}`
- `results/pilot_gate3/pilot_f6_orca_calibration.{parquet,tsv}` & `pilot_f6_orca_calib_summary.json`
- `results/pilot_gate3/pilot30_integrated_table.{parquet,tsv}`
- `results/pilot_gate3/gate3_summary.json`
- `docs/pilot_gate3_report.md`
- `docs/phase4_pilot_sha256_manifest.txt`
