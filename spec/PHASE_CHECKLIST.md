# FoodEnzy-AgentBench — 分阶段执行与门控验收清单（`codex-linux` Runbook）

> **用途**：供执行 agent（Codex / 流水线脚本）在 `codex-linux`（`ncu-master`）上按阶段推进、留痕与门控验收。  
> **配套硬规则**：开工前必须先读本项目 [`AGENTS.md`](./AGENTS.md)（100% 继承 `/public/home/zhouzc/anti/AGENTS.md`）与 [`AGENT_TOOL_CONTRACTS.md`](./AGENT_TOOL_CONTRACTS.md)。  
> **远端根目录**：`/public/home/zhouzc/projects/FoodEnzy-AgentBench`

---

## 0. 每次会话通用开场检查（硬性前置）

- [ ] 阅读 `AGENTS.md` + `spec/SPEC.md` + 当前阶段 `results/<topic>/README.md` 任务卡
- [ ] 在 `ncu-master` 核实节点、磁盘与队列实时状态：
  ```bash
  hostname; uptime; df -h /public/home/zhouzc /
  bash -lc 'sinfo -s; sinfo -N -o "%N|%P|%c|%m|%e|%G|%T"; squeue -u zhouzc -o "%i|%j|%P|%T|%M|%N|%b"'
  git status --short; git diff --name-only; git log -1 --oneline 2>/dev/null || true
  ```
- [ ] 明确声明本轮模式（`READ-ONLY` / `WRITE`）、`allowed_write_paths`、是否允许提交 Slurm（默认不 `git commit`/`push`），并先写好 `results/<topic>/README.md` 任务卡。

---

## Phase 0：基础设施、隔离物理环境与 Gate 0 双引擎预检

- [ ] **0.1 远端目录初始化与只读基线配置**（`ncu-master`）
  - 创建 `/public/home/zhouzc/projects/FoodEnzy-AgentBench/{configs,src/foodenzy_bench,scripts,data,models,results/phase0_preflight/logs,docs,tests,spec,third_party}`；
  - 写入 `.gitignore`（排除 `.pt`, `.pth`, `.safetensors`, `.npz`, `.parquet`, `.dcd`, `.xtc`, `.nc`, `.rst7`, `.pdb`, `.cif`, `.log`, 原始压缩包）；
  - 实现 `src/foodenzy_bench/project_config.py`（支持 `FEAB_PROJECT_ROOT`，禁硬编码路径）。
- [ ] **0.2 请示用户批准创建单一隔离物理环境 `/public/home/zhouzc/.conda/envs/foodenzy_phys`**
  - 获用户确认后安装：`xtb>=6.7.1`, `openmm>=8.1`, `pdbfixer`, `rdkit`, `propka`, `mdtraj`, `MDAnalysis`, `pyarrow`, `peft`, `einops`, `pydantic`, `jsonschema`, `pytest`；
  - 核实已有环境（`ESM-Ezy`、`boltz2`、`foodlysinmine_bio`、`foodlysinmine_ml`、`amber24`、`orca-5.0.4`）**0 改动**；未获准项按规矩记 `NOT_RUN + 原因`。
- [ ] **0.3 第三方代码与轻量模型低并发拉取**（`ncucpu` 轻量作业，`trust_env=False` / `curl --noproxy '*'`，`≤3` 并发，429 按 20/35/60s 退避，先查 `/public` 空闲 `> 500 GB`）
  - `RingAvity-Benchmarks`、`HyPLM-Flash`、`StabilityArc`（复用已缓存 `ESMC-600M`）、`GUESSER`、`MetaPrefix` + `ProtGPT2`（~3.1 GB）、可选本地 `Qwen2.5-7B-Instruct`（~15 GB）。
- [ ] **0.4 Gate 0 GPU + CPU 双引擎预检作业**
  - GPU 作业（`ncugpu`, `--gres=gpu:1 --cpus-per-task=6 --mem=32G --time=00:45:00`）：验证 CUDA、`HyPLM-Flash` Path A/B/C、`StabilityArc`、`GUESSER`、`MetaPrefix`（ProtGPT2 SBS-MAML 峰值 VRAM `< 16 GB`）、`boltz2-slurm-job.sh --check`、**1 ns T4 溶菌酶 `amber24` vs `OpenMM 8` 双引擎一致性（主链 RMSD 差 `< 0.30 Å`）**；
  - CPU 作业（`ncucpu`, `--exclude=ncucpu-c5 --cpus-per-task=12 --mem=24G --time=00:30:00`）：验证 `xtb --gfn 2 --alpb water` 150 原子簇单点与扫描 + `orca` `r2SCAN-3c` 可执行性；
  - 落盘 `configs/runtime_resolved.json` 与 `docs/phase0_preflight_report.md`（记录全部 `job_id` 与 `sacct` 耗时）。

**Phase 0 验收**：`sacct COMPLETED 0:0`，`configs/runtime_resolved.json` 中 `preflight_status == "PASS"`。

---

## Phase 1（Track F1）：`FoodEnzy-DB v1.0` 策展与四维零泄漏划分（`ncucpu`）

- [ ] **1.1 写任务卡 `results/f1_curation/README.md`**。
- [ ] **1.2 组装三层数据真源**（`ncucpu` 限速直连下载 + 只读引用 `FoodLysinMine-Synergy/data/raw/`）：
  - Layer A：ProteinGym v1.1 溶菌酶/水解酶 DMS 子集；
  - Layer B：`FoodEnzy-DB v1.0`（$\ge 350$ 条带 `PMID/DOI`、`matrix_id`、`pH/NaCl/Ca/T` 与定量表型的食品抗菌酶记录，跨内溶素/溶菌酶/几丁质酶/解聚酶/QQ 内酯酶 5 大类）；
  - Layer C：致病菌分层不平衡抗菌肽/末端破膜螺旋库（1:10–1:50 不平衡分布，供 `MetaPrefix`）。
- [ ] **1.3 执行四维划分**（使用 `/public/home/zhouzc/.conda/envs/foodlysinmine_bio/bin/mmseqs`）：
  - `S30`（`--min-seq-id 0.30 -c 0.80 --cov-mode 0`）5-Fold CV + 20% Holdout、`LOEO`、`LOMO`（`M0` → `M1/M2/M3/M4`）、`LOPO`（3 常见菌 → 4 稀缺菌 $K \in \{5,10,20\} \times 5$ seeds）。
- [ ] **1.4 Gate 1 防泄漏硬审计**：运行 `scripts/validate_splits.py`（双向 `mmseqs search` 验证跨折一致性 `≤ 30%` + 0 缺失 PMID/DOI + 0 `NaN`），产出 `docs/phase1_f1_curation_report.md` 与 `docs/baseline_sha256_manifest.txt`。

**Phase 1 验收**：`validate_splits.py` 退出码 `0`；**立即冻结 `data/curated/` 与 `data/splits/` 为只读**。

---

## Phase 2（Track F2）：Tier-1 快速零样本与不确定性门控评测（`ncugpu-g1`）

- [ ] **2.1 登录节点小样本 Smoke Test**（20 条突变，`< 2 min`，验证列名与无 `NaN`）。
- [ ] **2.2 提交 `F2` GPU 推理作业**（`ncugpu`, `--cpus-per-task=8 --mem=64G --gres=gpu:1 --time=03:00:00`）：
  - 产出 `HyPLM-Flash`（按 Gate 0 选定路径）、`ESM2-T30/T33`、`ESMC-600M`、`StabilityArc`（$L\times 20$ + 接触上位性）、`GUESSER`（$\Delta\Delta G$ + $u_{\text{epi}}/u_{\text{ale}}$）与 `ESM-IF1` 全量预测表 `results/f2_tier1/predictions_*.tsv`；记录 RTX 4090 推理吞吐（res/s）。
- [ ] **2.3 离线指标复算**：运行 `scripts/verify_metrics_from_predictions.py` 验证 Spearman、NDCG@10、不确定性-误差相关与 Top-30% 剪枝 FPR 降幅。

**Phase 2 验收**：`sacct COMPLETED 0:0`，ProteinGym 子集 Spearman $\ge 0.65$，离线复算误差 $< 10^{-6}$。

---

## Phase 3（Track F3）：Tier-2 `MetaPrefix` 小样本适配与 Gate 2 审计（`ncugpu-g1`）

- [ ] **3.1 Stage-1 共享先验 SBS-MAML 训练**（`ncugpu`, `--cpus-per-task=8 --mem=64G --gres=gpu:1 --time=04:00:00`）：仅在 `LOPO`/`LOMO` 源域训练冻结 `ProtGPT2` 上的共享前缀（严禁接触留出菌/目标基质）。
- [ ] **3.2 Stage-2 FOMAML $K$-shot ($K \in \{5,10,20\} \times 5$ seeds) 适应与基线横评**（`ncugpu`, `--time=04:00:00`）：
  - 同步在相同支持集运行 `T2_ZeroShot`、`T2_RidgePLM`、`T2_KermutPrior`、`T2_LoRA_FT` 与 `T2_MetaPrefix`（含条件似然排序 + 稀缺菌抗菌肽尾生成）；
  - 对生成候选调用 Boltz-2 核验 pLDDT $\ge 80$ 与 `mmseqs` 新颖度 `< 40%` id。
- [ ] **3.3 Gate 2 只读汇总**：产出 `results/f3_tier2/gate2_summary.json` 与 `docs/phase3_gate2_report.md`（cluster-bootstrap $B=2000$ 95% CI 与配对 $p$ 值）。

**Phase 3 验收**：`Gate 2 PASS`（`MetaPrefix` 在 $K=10$ 显著胜出零样本与直接 LoRA）方进入 Phase 4 Pilot！

---

## Phase 4（Gate 3 Pilot）：30 组代表变体物理层闭环与 ORCA DFT 校准（Stop/Go 关口！）

> **严禁跳过 Pilot 直接放量百条 MD！**

- [ ] **4.1 锁定 30 组跨基质代表对**（覆盖 `M0_Buffer`, `M1_AcidJuice`, `M2_HighSalt`, `M3_DairyCa`, `M4_ColdPasteur` 与至少 3 类抗菌酶，均有明确实验保留率标签）。
- [ ] **4.2 Pilot F4 — `Boltz-2 (v2.2.1)` Holo vs Apo 共折叠**（`ncugpu`, 2 批 × 15 对，调用 `/public/home/zhouzc/bin/boltz2-slurm-job.sh`），提取 `ipTM`/`ligand_pLDDT`/`boltz2_aff`/NAC 几何。
- [ ] **4.3 Pilot F5 — 显式食品基质 MD**（`ncugpu`, `module load amber24`, `pmemd.cuda_SPFP`, 7–8 个切片作业 × 4 条 15 ns 轨迹，单作业 `--time=05:00:00`，原始轨迹写 `/tmp` 并在结束前去水压缩 + `trap` 清理）：
  - 全量执行 `PROPKA3` 矩阵定态质子化 + `packmol` 显式溶质（乳酸/乳酸根、1 M NaCl、30 mM Li-Merz $\text{CaCl}_2$、277/338 K）+ `MM-GBSA` + 导出 3–5 帧完整溶剂 NAC 快照。
- [ ] **4.4 Pilot F6 — `GFN2-xTB` 反应能垒扫描 + `ORCA 5.0.4` DFT 校准**（`ncucpu`, `--exclude=ncucpu-c5`, 12 CPU/作业）：
  - 对 30 组 × 3 帧切割 120–220 原子活性簇跑 `xtb --gfn 2 --alpb water` 扫描，核验电荷/偶数电子守恒与相对能垒差 $\Delta\Delta E^\ddagger_{\text{xTB}}$；
  - 抽样 12 组 RS/TS 几何结构跑 `ORCA 5.0.4` `r2SCAN-3c CPCM(Water)` 单点校准，计算 xTB vs DFT Spearman $\rho$。
- [ ] **4.5 Gate 3 只读裁定**：输出 `results/pilot_gate3/gate3_summary.json` 与 `docs/pilot_gate3_report.md`。

**Phase 4 验收**：跨基质 `LOMO` 上物理层带来 $\Delta\text{Recall@10} \ge +0.10$ 或 $\Delta\text{Spearman} \ge +0.12$（$p < 0.05$）且 xTB–DFT 校准 $\rho \ge 0.65$ → **`GO` 放量 Phase 5**；否则 **`NO-GO` 停下修正质子化/力场/QM 簇定义**。

---

## Phase 5（Tracks F4–F6 Full）：全黄金集物理精筛扩展与工具回放缓存构建

- [ ] **5.1 全量 F4 Boltz-2 Holo/Apo 批处理**（`ncugpu`, 200–250 复合物，按 20 个/批切片，断点续跑）。
- [ ] **5.2 全量 F5 显式食品基质 MD 批处理**（`ncugpu`, 90–120 条 15 ns 轨迹，仅对 F4 NAC 合格体触发；每批 4 条 `--time=05:00:00`；监控 `df -h /public/home/zhouzc` 确保总磁盘 `< 60 GB`）。
- [ ] **5.3 全量 F6 `GFN2-xTB` 能垒扫描**（`ncucpu`, `--exclude=ncucpu-c5`，与 GPU 作业并行推进）。
- [ ] **5.4 构建确定性工具回放缓存索引 `results/replay_cache/index.parquet`**（含 `cache_key`, `gpu_hours_charged`, `cpu_hours_charged`, `artifact_sha256`, `job_id`）。

**Phase 5 验收**：全部批处理作业 `sacct COMPLETED 0:0`，0 失败产物混入缓存索引，所有 `/tmp` 残留为 0。

---

## Phase 6（Track F7）：固定算力预算智能体横评与 Gate 4 只读终审

- [ ] **6.1 声明 `READ-ONLY` 审计模式**（冻结 `data/curated/`、`data/splits/`、`results/replay_cache/`；仅允许写入 `results/f7_agent/`、`docs/foodenzy_agentbench_gate_report.md`）。
- [ ] **6.2 同预算横评 `A0_SeqPLM` / `A1_PureLLM`（本地开源 NF4 LLM，零数据外泄）/ `A2_StaticPipe` / `A3_FoodEnzyAgent`（+ `A3_DetPolicy` 确定性对照）**：
  - 严格执行单任务硬账本（`max_boltz2=20, max_md=15, max_xtb=15, max_gpu_h=20`）；
  - 记录每个智能体的 `budget_ledger.json`、工具调用轨迹与机理报告。
- [ ] **6.3 离线指标复算 + 零幻觉证据审计**：
  - 运行 `scripts/verify_metrics_from_predictions.py`（误差 `< 10^{-6}`）与 `scripts/audit_agent_claims.py`（核查 `Schema >= 98%`, `Hallucination == 0%`）；
  - 输出 `docs/foodenzy_agentbench_gate_report.md`（含阴性案例、失败首跑追溯、`NOT_RUN` 项与物理近似 caveat）。

**Phase 6 验收**：`Gate 4 PASS`，`git diff --name-only` 在只读路径上为空，`pytest tests/ -v` 全绿。

---

## Phase 7（Track F8）：三大食品抗菌酶零湿实验精筛示范与开源归档

- [ ] **7.1 端到端运行冻结 `A3_FoodEnzyAgent`**：
  - Case 1：`LysGPK`（`M1_AcidJuice` pH 4.0 免 EDTA 耐酸，保护 Arg62/Arg132）；
  - Case 2：`MLE-19` / `Lys6`（`M3_DairyCa` 30 mM $\text{CaCl}_2$ 乳品抗钙；可选只读复核 `FoodLysinMine-Synergy` 候选）；
  - Case 3：`CBI4` / `PbChi-BsCBD`（`M4_ColdPasteur` 277 K vs 338 K 双温冷链防霉）。
- [ ] **7.2 打包开源发布包与 SHA-256 清单**：导出 `docs/phase7_f8_showcase_report.md`、完整 `docs/release_sha256_manifest.txt` 与 OpenMM 便携复现 smoke 验证脚本（默认不自动 `git commit`/`push`）。

---

## 附录：五类标准 Slurm 作业脚本模板（严格对齐 `AGENTS.md`）

### A. GPU ML 模板（`scripts/run_gpu_ml_<task>.sh` — PLM / StabilityArc / GUESSER / MetaPrefix）
```bash
#!/usr/bin/env bash
#SBATCH --job-name=feab-ml-<task>
#SBATCH --partition=ncugpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=results/<topic>/logs/<task>_%j.out
#SBATCH --error=results/<topic>/logs/<task>_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHON_BIN="${PYTHON_BIN:-/public/software/anaconda3/envs/ESM-Ezy/bin/python}"
export PYTHONUNBUFFERED=1
# 严禁设置 PYTHONNOUSERSITE=1；严禁清空 PYTHONPATH / LD_LIBRARY_PATH
echo "[feab-ml] job=${SLURM_JOB_ID:-none} host=$(hostname) node=${SLURM_NODELIST:-none}"
"$PYTHON_BIN" -c "import torch; assert torch.cuda.is_available(); print('[feab-ml] GPU=', torch.cuda.get_device_name(0))"
"$PYTHON_BIN" scripts/<task>.py "$@"
echo "[feab-ml] DONE"
```

### B. GPU Boltz-2 (v2.2.1) 批处理模板（`scripts/run_gpu_boltz2_batch.sh`）
```bash
#!/usr/bin/env bash
#SBATCH --job-name=feab-boltz2
#SBATCH --partition=ncugpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/f4_boltz2/logs/boltz2_%j.out
#SBATCH --error=results/f4_boltz2/logs/boltz2_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
# 直接复用集群已验证的 Boltz-2.2.1 隔离环境；需联网 MSA 时请从 ncu-master 调 /public/home/zhouzc/bin/submit-boltz2
INPUT_DIR="${1:?Usage: sbatch run_gpu_boltz2_batch.sh <yaml_batch_dir> <out_dir>}"
OUT_DIR="${2:?Usage: sbatch run_gpu_boltz2_batch.sh <yaml_batch_dir> <out_dir>}"
mkdir -p "$OUT_DIR"
bash /public/home/zhouzc/bin/boltz2-slurm-job.sh "$INPUT_DIR" "$OUT_DIR"
echo "[feab-boltz2] DONE"
```

### C. GPU 显式食品基质 MD 模板（`scripts/run_gpu_md_amber24.sh` — 节点 `/tmp` 演算 + 去水回写 + `trap` 清理）
```bash
#!/usr/bin/env bash
#SBATCH --job-name=feab-md-slice
#SBATCH --partition=ncugpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=results/f5_md/logs/md_%j.out
#SBATCH --error=results/f5_md/logs/md_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
source /etc/profile.d/modules.sh 2>/dev/null || true
module load amber24
export PATH="/public/software/anaconda3/envs/gmxMMPBSA/bin:/public/home/zhouzc/.conda/envs/foodenzy_phys/bin:$PATH"
export PYTHON_BIN="/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python"
export PYTHONUNBUFFERED=1

JOB_TMP="/tmp/feab_md_${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT

echo "[feab-md] job=${SLURM_JOB_ID:-none} host=$(hostname) tmp=$JOB_TMP"
command -v pmemd.cuda_SPFP packmol tleap antechamber cpptraj
"$PYTHON_BIN" scripts/06_run_food_matrix_md.py --scratch-dir "$JOB_TMP" "$@"
echo "[feab-md] DONE"
```

### D. CPU `GFN2-xTB` 反应能垒扫描模板（`scripts/run_cpu_xtb_scan.sh` — 排除 `ncucpu-c5` + `/tmp` 清理）
```bash
#!/usr/bin/env bash
#SBATCH --job-name=feab-xtb-scan
#SBATCH --partition=ncucpu
#SBATCH --exclude=ncucpu-c5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=results/f6_xtb/logs/xtb_%j.out
#SBATCH --error=results/f6_xtb/logs/xtb_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
export PATH="/public/home/zhouzc/.conda/envs/foodenzy_phys/bin:$PATH"
export PYTHON_BIN="/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export OMP_STACKSIZE="4G"
ulimit -s unlimited || true

JOB_TMP="/tmp/feab_xtb_${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT

echo "[feab-xtb] job=${SLURM_JOB_ID:-none} host=$(hostname) threads=$OMP_NUM_THREADS"
xtb --version
"$PYTHON_BIN" scripts/07_run_xtb_barrier_scan.py --scratch-dir "$JOB_TMP" "$@"
echo "[feab-xtb] DONE"
```

### E. CPU `ORCA 5.0.4` DFT 校准模板（`scripts/run_cpu_orca_calib.sh`）
```bash
#!/usr/bin/env bash
#SBATCH --job-name=feab-orca-cal
#SBATCH --partition=ncucpu
#SBATCH --exclude=ncucpu-c5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/pilot_gate3/logs/orca_%j.out
#SBATCH --error=results/pilot_gate3/logs/orca_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
source /etc/profile.d/modules.sh 2>/dev/null || true
module load orca-5.0.4
export PYTHON_BIN="/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python"

JOB_TMP="/tmp/feab_orca_${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT

echo "[feab-orca] job=${SLURM_JOB_ID:-none} host=$(hostname) orca=$(command -v orca)"
"$PYTHON_BIN" scripts/08_run_orca_calibration.py --scratch-dir "$JOB_TMP" --nprocs "${SLURM_CPUS_PER_TASK:-12}" "$@"
echo "[feab-orca] DONE"
```

### F. 标准提交与验收命令（一律经 `bash -lc`）
```bash
mkdir -p results/<topic>/logs
bash -lc 'squeue -u zhouzc -o "%i|%j|%P|%T|%M|%N|%b"'
bash -lc 'cd /public/home/zhouzc/projects/FoodEnzy-AgentBench && sbatch --export=ALL scripts/run_gpu_ml_<task>.sh'
bash -lc 'sacct -j <JOBID> --format=JobID%12,JobName%24,Partition%10,State%12,ExitCode,Elapsed,NodeList%15 -X'
```
