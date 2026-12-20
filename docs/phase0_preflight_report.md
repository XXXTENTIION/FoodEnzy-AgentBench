# Phase 0 — Gate 0 基础设施与双引擎预检报告（`codex-linux`）

- **生成时间**：2026-12-18T15:16:02
- **总判定**：**`PASS`**
- **GPU 预检作业**：`19858`（节点 `ncugpu-g1`）→ `results/phase0_preflight/gpu_preflight.json`
- **CPU 预检作业**：`19857`（节点 `ncucpu-c6`）→ `results/phase0_preflight/cpu_preflight.json`
- **机器可读配置**：`configs/runtime_resolved.json`

## 1. 核心校验总表

| 组件 | 状态 | 关键实测指标 | 来源文件 |
| :--- | :---: | :--- | :--- |
| **ESM-Ezy + PyG + CUDA** | `PASS` | NVIDIA GeForce RTX 4090, 23.65 GB, PyG 2.7.0 | `gpu_preflight.json` |
| **ProtGPT2 + MetaPrefix 前缀反传** | `PASS` | 峰值显存 1.55 GB, 梯度有限=True | `gpu_preflight.json` |
| **Boltz-2 (v2.2.1)** | `PASS` | conf_ckpt=True, aff_ckpt=True | `gpu_preflight.json` |
| **Amber24 `pmemd.cuda_SPFP`** | `PASS` | 10 ps OPC 显式水烟测耗时 1.22 s | `gpu_preflight.json` |
| **OpenMM 8 便携引擎** | `PASS` | OpenMM 8.2, 平台 `CUDA`, PE=-7716.18 kcal/mol (3.15 s) | `gpu_preflight.json` |
| **`foodenzy_phys` 隔离环境** | `PASS` | RDKit 2026.09.3, MDTraj 1.11.1, MDAnalysis 2.11.0 | `cpu_preflight.json` |
| **`GFN2-xTB` 反应扫描** | `PASS` | 12 核耗时 0.24 s, `xtbscan.log`=True | `cpu_preflight.json` |
| **`ORCA 5.0.4` `r2SCAN-3c`** | `PASS` | 耗时 11.57 s, E=-266.181847885824 Eh | `cpu_preflight.json` |

## 2. 现场发现、失败首跑与 Caveat（如实记录）
- **失败首跑留痕**：`19854`（`ncucpu-c6` 无外网出站导致 conda 建环境失败）与 `19855`（Slurm 中 `BASH_SOURCE[0]` 解析至 `/var/spool/slurmd`）；日志已保留于 `results/phase0_preflight/logs/`，后续全部作业已统一改用 `SLURM_SUBMIT_DIR` 与计算节点离线模式（`HF_HUB_OFFLINE=1`）。
- **`19856` CPU 首跑**：`xtb` 与 `foodenzy_phys` 一次通过，但 ORCA 路径初配 `/public/software/orca-5.0.4/bin/orca` 标为 `NOT_RUN`；修正为真实路径 `/public/software/orca-5.0.4/orca` 后由作业 `19857` 复检全项 `PASS`。
- **权重与仓库状态**：已预缓存 `ESMC-600M`、`ESM2-T30/T33`、`ESM-IF1`、`Boltz-2.2.1`、`aaronfeller/StabilityArc`、`nferruz/ProtGPT2`；第三方仓库与任何尚未下载的模型权重详见 `docs/phase0_downloads_manifest.tsv`。

## 3. 下一步
- 进入 **Phase 1（Track F1）**：策展 `FoodEnzy-DB v1.0` + ProteinGym 溶菌酶/水解酶子集 + 致病菌不平衡库，并在 `ncucpu` 上执行 `mmseqs2` 四维防泄漏划分（`S30 / LOEO / LOMO / LOPO`）与 Gate 1 审计。
