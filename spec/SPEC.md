# FoodEnzy-AgentBench — 技术与评测总规格书（Master Specification）

> **课题编号**：`IDEA-20261218-05`（用户简称 `DEA-20261218-05`｜推荐星级：★★★★☆｜纯计算基准 / Agentic 多尺度精筛平台）  
> **规格版本**：`v1.0.0`（2026-12-18，已按当日 `codex-linux` 实测快照与 `/public/home/zhouzc/anti/AGENTS.md` 工作站硬规矩完全对齐）  
> **目标计算工作站**：`codex-linux`（`ncu-master` Slurm 集群｜GPU 独占分区 `ncugpu`: `ncugpu-g1` 1×RTX 4090 25.4 GB｜CPU 分区 `ncucpu`: `c1..c4,c6`，`c5` DOWN｜共享 `/public` 剩余 **1.6 TB / 89% used**）  
> **远端项目根目录**：`/public/home/zhouzc/projects/FoodEnzy-AgentBench`（脚本经 `project_config.py` 动态解析，严禁硬编码）  
> **本地规格归档**：`/Volumes/PS2000/anti/课题探索2/specs/FoodEnzy-AgentBench/`  
> **配套文件**：[`AGENTS.md`](./AGENTS.md) · [`workstation_codex_linux.yaml`](./workstation_codex_linux.yaml) · [`PHASE_CHECKLIST.md`](./PHASE_CHECKLIST.md) · [`AGENT_TOOL_CONTRACTS.md`](./AGENT_TOOL_CONTRACTS.md)

---

## 1. 课题定位与科学问题（Executive Summary & Problem Statement）

### 1.1 一句话定义
构建首个面向**食品抗菌酶（内溶素、溶菌酶、抗真菌几丁质酶、抗生物膜解聚酶、群体感应淬灭内酯酶）**的纯计算开源智能体评测基准与多尺度精筛平台 **`FoodEnzy-AgentBench`**。平台复用并升级 **RingAvity** 的 `E1–E8` 容器化工具编排范式，建立 **`F1–F8` 八轨标准基准**：前端以 **`HyPLM-Flash` + `StabilityArc` + `GUESSER`（证据 GNN 不确定性量化）** 毫秒级初筛，中端以 **`MetaPrefix`（SBS-MAML + FOMAML）** 攻克稀缺食源致病菌与极端基质的小样本极度不平衡适应，后端在固定算力预算下由智能体按不确定性自适应调度 **`Boltz-2 (v2.2.1)` 全原子底物共折叠（Holo vs Apo）→ 五类显式食品基质溶液分子动力学（MD: 酸性有机酸 / 高盐 / 乳品高 $\text{Ca}^{2+}$ / 冷链–巴氏双温 / 多酚）→ 活性中心截断簇 `GFN2-xTB` 质子转移与断键能垒核验**，在**零湿实验门槛**下系统评测“序列模型 vs 通用大模型 vs 物理增强自适应智能体”的跨基质排序一致性与真实物理可解释性。

### 1.2 核心产业与科学痛点
食品抗菌酶从实验室中性缓冲液走向真实食品加工与冷链货架，面临计算端长期未解的三重鸿沟：
1. **静态真空与中性缓冲液盲区（Food-Matrix Domain Shift）**：现有突变效应预测器（ESM-2、ESMC、HyPLM-Flash、ProteinGym 零样本/监督基线）均默认静态结构或 pH 7.0 稀盐条件，无法感知真实食品基质的物理化学扰动：
   - **酸性果汁/酸奶/发酵品（pH 3.8–4.5，50–150 mM 乳酸/柠檬酸）**：直接改变催化 Asp/Glu 残基 $\text{p}K_a$ 引发质子传递链失稳、酸变性或等电点聚沉；
   - **高盐腌制/发酵/水产基质（0.5–1.5 M NaCl）**：强静电屏蔽破坏阳离子抗菌酶向带负电细菌细胞壁的静电导向，并削弱表面盐桥；
   - **乳品高钙基质（pH 6.6，约 2–30 mM $\text{Ca}^{2+}$）**：二价阳离子与两亲破膜螺旋竞争 LPS 结合位点（如 *J. Dairy Sci.*, 2026, MLE-19 在复杂基质/生物膜中所需剂量跃升 16 倍）；
   - **冷链 4 °C（277 K）与巴氏杀菌 63–72 °C（336–345 K）双温张力**：冷适酶依赖催化环高局部柔性（高 RMSF，如冰鲜虾 GH18 几丁质酶 CBI4/CBI12），而热加工要求远端骨架高刚性；
   - **食品多酚与色素干扰（儿茶素、绿原酸等）**：非共价疏水/氢键结合引起活性裂口堵塞或酶聚沉。
2. **长尾食源致病菌极度小样本与类别不平衡（Low-N Imbalance）**：除 *E. coli* / *S. aureus* 溶菌酶外，针对 *Listeria monocytogenes*、*Bacillus cereus*、*Campylobacter jejuni*、*Cronobacter sakazakii*、冷链 *Pseudomonas* 及采后 *Penicillium expansum* 的实测定量突变/活性标签往往仅有 **5–30 条**，常规微调严重过拟合。
3. **缺乏可审计、固定预算的多尺度智能体评测标准**：现有“LLM + 生物工具”原型多为展示型脚本，缺乏防同源泄漏划分（`R30/S30` + 跨基质 `LOMO` + 跨致病菌 `LOPO`）、缺乏与通用大模型少样本推理（`arXiv:2612.07874` / MutaBench）的同预算横向对照，也缺乏对“物理层精筛究竟带来多少统计显著的 Recall@10 增益”的严格消融审计。

### 1.3 核心科学假设（Scientific Hypotheses）
- **H1（不确定性门控初筛假设）**：融合高速单序列主干 **`HyPLM-Flash`**、跨蛋白 $L\times 20$ 稳定性先验 **`StabilityArc`**（基于已缓存 `ESMC-600M`）与证据图网络 **`GUESSER`**，通过剔除高认知不确定性（epistemic uncertainty）的折叠陷阱变体，可在进入昂贵 3D 模拟前将高假阳性率削减 $\ge 20\%$，且不损失真阳性召回。
- **H2（双阶段元学习小样本迁移假设）**：针对仅含 $K \in \{5, 10, 20\}$ 条正例标签的冷门食源致病菌或恶劣基质任务，采用 **`MetaPrefix`（Stage-1 SBS-MAML 共享先验 + Stage-2 FOMAML 少样本快速适配）** 在冻结生成式主干上学习任务前缀，其在跨致病菌（`LOPO`）与极度不平衡设置下的条件似然排序与候选生成阳性率均显著优于零样本 PLM 与常规单任务微调。
- **H3（显式食品基质 MD + GFN2-xTB 物理重排假设）**：对前端精简后的 Top 15–20 候选执行 **`Boltz-2` Holo/Apo 共折叠 → `PROPKA3` 矩阵定态质子化 + 显式食品溶质盒子（乳酸/乳酸根、1 M NaCl、30 mM $\text{CaCl}_2$、277 K/338 K、多酚）MD → 活性中心截断簇 `GFN2-xTB` 质子转移/断键相对能垒差 $\Delta\Delta E^\ddagger_{\text{xTB}}$**，能够捕捉静态模型盲区内的“近攻击构象（NAC）解体、催化残基错误质子化、$\text{Ca}^{2+}$/溶质入侵与能垒飙升”，在跨基质域偏移任务（`LOMO`）上带来统计显著的 `Recall@10` 与 `Spearman` 提升。
- **H4（自适应预算分配假设）**：在**相同 GPU/CPU 算力预算**约束下，依据 `GUESSER` 不确定性与 `Boltz-2` 几何诊断动态分配显式 MD 与 xTB 调用次数的智能体（`A3: FoodEnzy-Agent`），其“单位 GPU 小时真阳性命中率”与 `NDCG@10` 显著高于纯序列 PLM（`A0`）、纯通用 LLM 推理（`A1`）以及无门控固定流水线（`A2`）。

### 1.4 差异化定位矩阵（Novelty Matrix）

| 维度 | 现有标杆工作 | 本课题 `FoodEnzy-AgentBench` 增量突破 |
| :--- | :--- | :--- |
| **应用领域与物理保真度** | **RingAvity**（植物苯丙素/芳香族小分子酶，中性 TIP3P 水盒子） | 专攻**食品抗菌酶（大分子肽聚糖/几丁质/EPS/AHL 底物）**，首次标准化 **5 类显式食品基质溶液盒子（`M0–M5`）**、矩阵 pH 专属性 `PROPKA3` 质子化与 Li-Merz $\text{Ca}^{2+}$ 离子参数 |
| **小样本与类别不平衡** | 常规零样本 PLM 或大样本监督微调（ProteinGym / Kermut） | 引入 **`MetaPrefix`（SBS-MAML + FOMAML）** 专解冷门食源致病菌 $K \in \{5,10,20\}$ 少样本与 1:50 极度不平衡，并与 `Kermut+StabilityArc`、LoRA 及通用 LLM 少样本同台盲测 |
| **不确定性与跨尺度联动** | 点估计打分 + 事后人工挑几个突变体跑 MD | 用 **`GUESSER` 认知不确定性** 与 **`Boltz-2` Holo/Apo NAC 几何检查** 充当硬门控，实现智能体**固定算力预算下的自适应多尺度调度** |
| **量子化学核验校准** | 单帧静态 xTB 或完全无 QM 层 | 从显式食品基质 MD 的 **3–5 帧独立 NAC 快照** 自动切割 QM 活性簇做 **相对能垒偏移 $\Delta\Delta E^\ddagger_{\text{xTB}}$**，并用集群预装 **ORCA 5.0.4 (`r2SCAN-3c`)** 做 DFT 抽样校准，彻底规避“单帧绝对值误导” |
| **评测严谨度与开源交付** | 缺乏统一工具契约与幻觉审计 | 完整 **`F1–F8` 基准 + `S30 / LOEO / LOMO / LOPO` 防泄漏划分 + 离线复算 + 零外部隐私上传 + 工具调用回放缓存 + 0 幻觉证据链审计**，纯计算 100% 开源可复现 |

---

## 2. 工作站硬件、软件栈与治理红线（`codex-linux` Infrastructure Contract）

> 本节基于 **2026-12-18 14:00 CST** 对 `codex-linux`（`ncu-master`）的现场只读探查，并与 `/public/home/zhouzc/anti/AGENTS.md` 100% 对齐；所有执行 agent 须同步遵守本项目 [`AGENTS.md`](./AGENTS.md)。

### 2.1 实测集群拓扑与分区红线

| 分区 / 资源 | 2026-12-18 14:00 实测状态 | 允许用途与硬限制 |
| :--- | :--- | :--- |
| **登录节点 `ncu-master`** | 28 CPU / 125 GiB / **无 GPU** / load 0.08 | **仅限**：读文件、写代码、`<2 min` smoke/validate、`bash -lc` 提交与监控 Slurm、写轻量报告。**严禁**：GPU 推理/训练、MD、xTB、大批量下载解压、`nohup`/`&` 跑重活、直接 `ssh` 计算节点 |
| **GPU 独占分区 `ncugpu`** | 唯一节点 `ncugpu-g1`（32 CPU / 128 GB / **1× RTX 4090 25.4 GB `S:0` 独占**，当前 `idle`） | **所有 GPU 任务唯一首选**：PLM/StabilityArc/GUESSER/MetaPrefix、Boltz-2 共折叠、**Amber24 `pmemd.cuda` / OpenMM 显式食品基质 MD**。单卡排队为常态，作业按 **2–6 h 切片 + 断点续跑**，严禁盲提 24h 或重复并发提交 |
| **CPU 主力分区 `ncucpu`** | `ncucpu-c1..c4,c6`（**`ncucpu-c5` 当前 `down*`，必须 `--exclude=ncucpu-c5`**）；每节点 48 CPU / 191 GB | **所有 CPU 重任务首选**：**`GFN2-xTB` 反应能垒扫描**、**`ORCA 5.0.4` DFT 校准**、`mmseqs2` 聚类、数据限速下载、`tleap`/`antechamber`/`packmol`/`cpptraj`/`MM-GBSA` 轨迹分析。禁止假设 c 系列 GPU 可独占；提交前须复核 `sinfo -N` 空闲内存（快照时 `c2` 116 GB 空闲、`c3` 39 GB、`c4` 10 GB、`c6` <1 GB） |
| **默认分区 `batch`** | 混池（`c1..c6 + g1`） | **禁止裸提交**：一律显式指定 `-p ncugpu` 或 `-p ncucpu`，且必须显式声明 `--time` 和 `--mem` |
| **共享存储 `/public` & 节点 `/tmp`** | `/public` 15 TB，**剩余 1.6 TB（89% used）**；根盘 `/` 460 GB（417 GB free） | **总项目磁盘预算严控 $\le 120\text{ GB}$**（目标 25–45 GB）。显式 MD 原始全原子轨迹**一律写入计算节点局部 `/tmp/feab_${SLURM_JOB_ID}`**，作业结束前用 `cpptraj`/脚本剥离远端水分子压缩为 15–30 MB 的 `.xtc`/`.dcd` 写回 `/public`，并通过 `trap` 自动清空 `/tmp`！ |

### 2.2 现有预装软件与最小增量环境矩阵（不破坏任何已有环境！）

本次实测发现 `codex-linux` 已预装极强的分子模拟与深度学习底座，本课题采取**“零改动复用现有环境 + 单一隔离物理环境（须用户批准）”**策略：

| 角色 | 精确路径 / 加载方式 | 2026-12-18 实测状态 | 纪律与边界 |
| :--- | :--- | :--- | :--- |
| **主 ML / GNN / PLM 环境 A** | `/public/software/anaconda3/envs/ESM-Ezy/bin/python` | **已就绪**：Py 3.10.14, `torch 2.3.1`, `esm 3.2.1`, `transformers 4.48.1`, `torch_geometric 2.7.0`, `Bio 1.87`, `sklearn 1.7.2` | **0 改动**；严禁设 `PYTHONNOUSERSITE=1`；严禁清空 `PYTHONPATH`/`LD_LIBRARY_PATH` |
| **ML 扩展环境 B（量化/Py3.11）** | `/public/home/zhouzc/.conda/envs/foodlysinmine_ml/bin/python` | **已就绪**：Py 3.11.18, `torch 2.4.1+cu121`, `transformers 4.49.0`, `bitsandbytes 0.50.2`, `xgboost 3.2.0`, `lightgbm 4.7.0` | 只读复用（如需 `peft`/`einops`/`pyarrow` 不修改他人 env，装入本项目隔离 env） |
| **生信 CLI 隔离环境** | `/public/home/zhouzc/.conda/envs/foodlysinmine_bio/bin/` | **已就绪**：`mmseqs`, `hmmsearch`, `diamond`, `foldseek`, `mkdssp`, `cd-hit` | 只读复用（`PATH` 追加即可，直接支撑 `R30/S30` 防泄漏与结构二级结构审计） |
| **Boltz-2 (v2.2.1) 隔离包装** | `/public/home/zhouzc/bin/boltz2-slurm-job.sh`（底层 `/public/software/anaconda3/envs/boltz2`，**`boltz 2.2.1`**） | **已就绪**：7.6 GB 缓存含 `boltz2_conf.ckpt` + `boltz2_aff.ckpt` | **0 改动**直接调用；注意其内部在计算节点走 `127.0.0.1:17891` 连 ColabFold MSA 服务，且带 `--no_kernels` |
| **原生 GPU MD 与前处理引擎** | `module load amber24`（`/public/software/amber24/bin/`）+ `/public/software/anaconda3/envs/gmxMMPBSA/bin/` | **已就绪**：`pmemd.cuda_SPFP`, `tleap`, `antechamber`, `parmchk2`, `cpptraj.cuda`, `pdb4amber`, `sqm`, `packmol`, `gmx_MMPBSA`；另有 `gromacs-2025.1`、`gromacs-2023.2-gpu`、`plumed294` | **零安装首选集群 MD 引擎**（RTX 4090 上 15 ns 约 45–75 min） |
| **量子化学 DFT 校准引擎** | `module load orca-5.0.4`（`/public/software/orca-5.0.4/bin/orca`） | **已就绪**（另有 `g16` 与 `Multiwfn`） | 仅用于 F6 抽样 10–15 组反应势垒的 `r2SCAN-3c` DFT 校准锚点 |
| **本项目专属隔离物理/Agent 环境（新建，须用户先批准）** | `/public/home/zhouzc/.conda/envs/foodenzy_phys` | **待 Phase 0 请示用户后创建**（预估 4–6 GB） | 专装集群当前缺失的：**`xtb` (≥6.7.1)**、`openmm` (≥8.1 CUDA 12，供 GitHub 开源便携复现与双引擎校验)、`pdbfixer`、`rdkit`、`propka`、`mdtraj`、`MDAnalysis`、`pyarrow`、`peft`、`jsonschema`、`pydantic`。未获准前严格报 `NOT_RUN + 原因`，绝不伪造 |

### 2.3 已预缓存权重与新增权重磁盘预算
- **免下载直接复用（`/public/home/zhouzc/.cache/`）**：
  - `ESMC-600M`（`models--EvolutionaryScale--esmc-600m-2024-12`，直接驱动 **StabilityArc**！）
  - `ESM2-T30 (150M)`（593 MB）、`ESM2-T33 (650M)`（2.6 GB）、`ESM-IF1 (142M)`（1.7 GB）
  - `Boltz-2`（`boltz2_conf.ckpt` + `boltz2_aff.ckpt` + `mols`，7.6 GB）
- **Phase 0 按需轻量缓存（总增量 `< 22 GB`，先校验 `/public` 可用 `> 500 GB`）**：
  - `HyPLM-Flash (650M)`（`Tencent-Hunyuan/Hyra-results/AI4Science/hyplm_flash`，~1.3 GB）
  - `StabilityArc` RoPE Decoder（`aaronfeller/StabilityArc`，~0.2 GB）
  - `GUESSER` 代码与权重（`davsjob/guesser`，~0.3 GB）
  - `ProtGPT2`（`nferruz/ProtGPT2`，支撑 `MetaPrefix`，~3.1 GB）
  - 本地开源大语言模型（支撑零外泄 `A1` 通用 LLM 基线，如 `Qwen/Qwen2.5-7B-Instruct` 4-bit NF4，~15 GB，可选；仅用于公开基准评测）

### 2.4 网络、代理与数据隐私硬规则
1. **登录节点网络旁路**：`ncu-master` 默认 `127.0.0.1:17890` 对多个 HTTPS 科研站点报 `SSL UNEXPECTED_EOF`，直连可用。**禁止改 `.bashrc`**；所有下载代码默认 `requests.Session(); s.trust_env = False` 或 `curl --noproxy '*'`，并发 $\le 3$，遇 HTTP 429 执行 **20s / 35s / 60s** 退避并按哈希跳过已下文件。仅在直连受阻（如 HF/GitHub 超时）时单次按白名单回退代理并写日志。
2. **数据零外泄原则**：`A1` 通用 LLM 基线与 `A3` 智能体推理涉及未发表/内部候选序列时，**一律使用本地开源模型或确定性规则策略，严禁向任何外部商业 API 上传私有/未发表序列**；仅对 100% 公开已发表基准（ProteinGym / 已发表文献酶）才允许记录可选外部模型对比，且须用户显式授权。

---

## 3. 总体架构与 `F1–F8` 八轨评测蓝图（End-to-End Architecture）

```mermaid
flowchart TD
    P0["Phase 0 (Gate 0): 环境核验、foodenzy_phys 审批搭建、权重缓存、双引擎 1ns 校验"]
    F1["Phase 1 (F1 / Gate 1): FoodEnzy-DB v1.0 策展 + ProteinGym 水解酶子集 + S30/LOEO/LOMO/LOPO 零泄漏划分"]
    F2["Phase 2 (F2): Tier-1 快速初筛 — HyPLM-Flash / ESMC / StabilityArc / GUESSER (ncugpu-g1)"]
    F3["Phase 3 (F3 / Gate 2): Tier-2 稀缺菌小样本适配 — MetaPrefix (SBS-MAML+FOMAML) vs Kermut/LoRA/Zero-Shot"]
    PILOT{"Phase 4 (Gate 3 Pilot Stop/Go): 30 组跨基质代表对全跑 Boltz-2 → 15ns 食品基质 MD → GFN2-xTB + ORCA DFT 校准"}
    F456["Phase 5 (F4–F6 Full): 全基准 Boltz-2 Holo/Apo 共折叠 → M0–M4 显式食品基质 MD (ncugpu-g1) → GFN2-xTB 能垒扫描 (ncucpu)"]
    F7["Phase 6 (F7 / Gate 4 只读审计): 固定算力预算智能体横评 A0 (PLM) vs A1 (纯LLM) vs A2 (静态流水线) vs A3 (FoodEnzy-Agent)"]
    F8["Phase 7 (F8): 3 大食品抗菌酶零湿实验前景精筛示范 (LysGPK / MLE-19-Lys6 / 冷链 GH18) 与开源发布包"]

    P0 --> F1
    F1 --> F2
    F2 --> F3
    F3 -- "Gate 2 PASS" --> PILOT
    F3 -- "Gate 2 NO-GO: 诊断迭代" --> F2
    PILOT -- "Gate 3 PASS: 物理层显著增益" --> F456
    PILOT -- "Gate 3 NO-GO: 修正质子化/力场/QM簇定义" --> PILOT
    F456 --> F7
    F7 -- "Gate 4 PASS" --> F8
```

---

## 4. 八轨基准与分阶段详细技术规范（Phase 0 – Phase 7 / `F1–F8`）

### Phase 0：基础设施、隔离物理环境与 Gate 0 预检（预估：0.5–1 天）

1. **目录与规则初始化**（`ncu-master`）：
   - 建立远端项目根目录 `/public/home/zhouzc/projects/FoodEnzy-AgentBench` 及 `.gitignore`（严格排除 `.pt`, `.pth`, `.npz`, `.parquet`, `.dcd`, `.xtc`, `.nc`, `.rst7`, `.pdb`, `.cif`, `.log`, 原始压缩包）；
   - 将本目录 [`AGENTS.md`](./AGENTS.md)、[`SPEC.md`](./SPEC.md)、[`workstation_codex_linux.yaml`](./workstation_codex_linux.yaml)、[`PHASE_CHECKLIST.md`](./PHASE_CHECKLIST.md)、[`AGENT_TOOL_CONTRACTS.md`](./AGENT_TOOL_CONTRACTS.md) 同步至远端 `spec/` 与根目录 `AGENTS.md`；
   - 实现 `src/foodenzy_bench/project_config.py`（支持 `FEAB_PROJECT_ROOT` 环境变量动态解析，严禁硬编码路径）。
2. **用户审批创建隔离环境 `/public/home/zhouzc/.conda/envs/foodenzy_phys`**：
   - 安装 `xtb>=6.7.1`, `openmm>=8.1`（匹配 CUDA 12）, `pdbfixer`, `rdkit`, `propka`, `mdtraj`, `MDAnalysis`, `pyarrow`, `peft`, `einops`, `pydantic`, `jsonschema`, `pytest`；
   - 核实现有 `ESM-Ezy`、`boltz2`、`foodlysinmine_bio`、`foodlysinmine_ml`、`amber24`、`orca-5.0.4` **0 改动**。
3. **第三方参考源码与权重低并发获取**（`ncucpu` 作业，`trust_env=False` 直连，`≤3` 并发，429 退避）：
   - `RingAvity` 参考基准清单（Zenodo `10.5281/zenodo.24897746` + `github.com/RingAvity/RingAvity-Benchmarks`）→ `third_party/ringavity/`（学习并对齐其容器/工具 JSON 接口与评测指标口径）；
   - `HyPLM-Flash`（`Tencent-Hunyuan/Hyra-results` `AI4Science/hyplm_flash`）→ `third_party/hyplm_flash/`；
   - `StabilityArc`（`AaronFeller/StabilityArc` + HF `aaronfeller/StabilityArc`）→ `third_party/stabilityarc/`；
   - `GUESSER`（`davsjob/guesser`）→ `third_party/guesser/`；
   - `MetaPrefix`（`huangls419/MetaPrefix`）→ `third_party/metaprefix/` + HF `nferruz/ProtGPT2`。
4. **Gate 0 硬件与双引擎一致性预检**（1 次 `ncugpu-g1` 30 min 作业 + 1 次 `ncucpu` 20 min 作业）：
   - 逐项核验 `HyPLM-Flash`（**路径 A**: 官方 INT8/fused → **路径 B**: fp16/bf16 eager → **路径 C**: 复用已缓存 `ESMC-600M` + `ESM2-T33` 主干）、`StabilityArc`（复用已缓存 `ESMC-600M`）、`GUESSER`、`MetaPrefix`（ProtGPT2 SBS-MAML 显存峰值 `< 16 GB`）、`boltz2-slurm-job.sh --check`；
   - 实测 **1 ns T4 溶菌酶–肽聚糖片段双引擎校验**：对比原生 **`amber24` (`pmemd.cuda_SPFP`)** 与便携 **`OpenMM 8`** 在 `M0_Buffer` 下的骨架 RMSD、密度与能量漂移（要求主链 RMSD 差 $< 0.3\ \text{Å}$、无 NaN/原子爆炸），同时验证 `xtb --gfn 2 --alpb water` 150 原子活性簇单点/优化在 `ncucpu` 12 核上耗时 `< 3 min`；
   - 落盘 `configs/runtime_resolved.json` 与 `docs/phase0_preflight_report.md`（记录每个引擎实测路径、版本与 `job_id`）。

---

### Phase 1（Track F1）：`FoodEnzy-DB v1.0` 多维度基准策展与严格防泄漏划分（预估：1.5–2 天，`ncucpu`）

#### 1.1 三层零虚构公开数据源（每条记录强制绑定可验证来源）
严禁使用无来源合成伪标签；所有实验记录必须含 `source_id`（`PMID` / `DOI` / `ProteinGym_ID` / `PhaLP_ID`）：

| 数据层 | 覆盖范围与典型基准蛋白 | 表型与基质字段 | 用途与切分角色 |
| :--- | :--- | :--- | :--- |
| **Layer A：ProteinGym 抗菌/水解酶 DMS 骨架** | ProteinGym v1.1 中溶菌酶与水解酶深突变扫描集（如 T4 Lysozyme `LYSO_BPT4` / `P00720`、GH 家族水解酶、热稳定/pH 突变参考蛋白，合计 ~10,000–18,000 条单/双突变） | 连续适应度 / 热稳定 $\Delta\Delta G$ / 表达与催化活性（标注 `matrix_id = M0_Buffer`） | F2（Tier-1 精度与不确定性校准主考场）+ F3 Stage-1 元学习预训练源域 |
| **Layer B：`FoodEnzy-DB v1.0` 文献实测食品抗菌酶定量面板** | 从开放数据库（只读复用 `/public/home/zhouzc/projects/FoodLysinMine-Synergy/data/raw/` 的 `PhaLP 2.0`、`PhageLysData`、`DepoScope` 序列元数据 + `BRENDA`/UniProt）与经人工/脚本交叉审计的实证文献策展 **5 大类食品抗菌酶**（目标 $\ge 350$ 个有定量表型与明确基质条件的 WT/突变体条目，跨 $\ge 25$ 个独立蛋白骨架）：<br>1. **内溶素**：LysGPK（`PMID:42956452`, 70 °C/pH 9/生菜）、MLE-19（`PMID:42547016`, 牛奶/生物膜）、Lys6（`PMID:43138860`, 乳品免 EDTA）、PlyP100、LysK、LysAB2、LysECD7、PlyF307、Cpl-1/Cpl-7 及其定向进化突变体；<br>2. **溶菌酶/溶葡萄球菌素**：HEWL、T4L、Lysostaphin 及其耐酸/耐热/去糖基化变体；<br>3. **抗真菌几丁质酶（GH18/19）**：CBI4/CBI12（`PMID:43044463`, 冷链 4 °C）、PbChi/PbChi-BsCBD（`PMID:42844818`, pH 5.5/55 °C）、ChiA/ChiB/Chi40；<br>4. **抗生物膜解聚酶**：DepPM75（`DOI:10.3390/ijms272411426`, 4–70 °C/pH 4–10）及已测热/酸稳解聚酶；<br>5. **冷链 QQ 内酯酶**：AiiA、MomL、SsoPox 突变体 | 强制标准化字段：`enzyme_id`, `seq_sha256`, `parent_seq_sha256`, `mutation_str`, `enzyme_class`, `catalytic_mechanism`, `canonical_substrate_id`, `target_pathogen`, `matrix_id` (`M0–M5`), `pH`, `salt_mM`, `Ca_mM`, `organic_acid_mM`, `temp_C`, `edta_mM`, `assay_type` (`MIC`, `log_CFU`, `residual_act_pct`, `kcat_Km`, `Tm_C`, `ddG`), `value`, `unit`, `wt_reference_value`, `retention_ratio`, `evidence_tier` (`E1`/`E2`), `pmid_or_doi` | F2–F7 跨基质域偏移（`LOMO`）与跨家族（`LOEO`）核心评测集；其中挑选 **60–100 个具明确单/多点突变与基质保留率对照的条目** 构成 `F4–F6` 物理精筛黄金集 |
| **Layer C：致病菌分层抗菌序列/破膜肽尾不平衡库** | 整合 `DBAASP` / `CAMP` / `PhageLysData` 中带定量 MIC 的抗食源菌序列（*E. coli*, *S. enterica*, *S. aureus* 为大类；*L. monocytogenes*, *B. cereus*, *C. sakazakii*, *P. fluorescens*, *Campylobacter* 为稀缺类，构建 **1:10 至 1:50** 真实不平衡分布） | `target_pathogen`, `MIC_uM`, `hemolysis_flag`, `length`, `net_charge`, `muH` | F3（`MetaPrefix` Stage-1 SBS-MAML 源域 + Stage-2 FOMAML 稀缺致病菌 $K \in \{5,10,20\}$ 少样本与生成评测） |

#### 1.2 四维正交防泄漏划分与硬审计（Gate 1）
1. **`S30_HomologySplit`**：使用 `/public/home/zhouzc/.conda/envs/foodlysinmine_bio/bin/mmseqs easy-cluster --min-seq-id 0.30 -c 0.80 --cov-mode 0` 生成 `cluster_30`，整簇 5-Fold CV（80%）+ 冻结 20% Holdout；
2. **`LOEO`（Leave-One-Enzyme-Family-Out）**：轮流整家族留出 `Endolysin-GH24/Amidase`、`Chitinase-GH18`、`QQ-Lactonase`；
3. **`LOMO`（Leave-One-Matrix-Out，核心食品域偏移考题）**：仅在中性缓冲液 `M0_Buffer` 训练/验证，严禁接触目标基质标签，直接评测向 **`M1_AcidJuice`（pH $\le 4.5$）**、**`M2_HighSalt`（$\ge 0.5\text{ M}$ NaCl）**、**`M3_DairyCa`（乳品/高 $\text{Ca}^{2+}$）** 与 **`M4_ColdPasteur`（4 °C / $\ge 60\ ^\circ\text{C}$）** 的零/少样本迁移排序能力；
4. **`LOPO`（Leave-One-Pathogen-Out，稀缺菌考题）**：Stage-1 元训练仅用 3 种常见菌（*E. coli*, *S. aureus*, *S. enterica*），Stage-2 在留出的 4 种冷门/高危食源菌（*L. monocytogenes*, *B. cereus*, *C. sakazakii*, *P. fluorescens*）上分别执行 $K \in \{5, 10, 20\}$（各 5 个随机种子）少样本适应；
5. **Gate 1 防泄漏脚本 `scripts/validate_splits.py`**：双向 `mmseqs search --min-seq-id 0.30 -c 0.80` 校验所有跨折/训练-测试对，发现任意 1 条泄漏、缺失 `pmid_or_doi` 或 `NaN` 立即非零退出。过审后冻结 `data/curated/` 与 `data/splits/` 为只读，落盘 SHA-256 manifest。

---

### Phase 2（Track F2）：Tier-1 快速零样本初筛与不确定性门控评测（预估：1 天，`ncugpu-g1`）

在 `Layer A + Layer B` 全量变体上评估 5 个前沿零样本/跨蛋白初筛组件，输出标准化预测表 `results/f2_tier1/predictions_{model}.tsv`：
1. **`HyPLM-Flash (650M)`**：计算边际掩码对数似然比 $\Delta\text{LLR}_{\text{HyPLM}}(x_{\text{mut}}, x_{\text{wt}})$，实测 RTX 4090 推理吞吐（残基/秒）及显存峰值（与已缓存 `ESM2-T30 (150M)`、`ESM2-T33 (650M)`、`ESMC-600M` 同台对比）；
2. **`StabilityArc`**：基于已缓存冻结 **`ESMC-600M`** 残基嵌入，单次前向解码全长 $L\times 20$ 稳定性效应矩阵及对称接触残差项（双突变上位性），产出 $\widehat{\Delta\Delta G}_{\text{StabArc}}$；
3. **`GUESSER`（证据 GNN）**：以野生型 3D 结构（实验 PDB 或 Boltz-2/AFDB 模型）为输入，输出单/双突变热稳定性预测 $\widehat{\Delta\Delta G}_{\text{GUESSER}}$ 以及分解后的**认知不确定性（Epistemic Uncertainty $u_{\text{epi}}$）**与**偶然不确定性（Aleatoric Uncertainty $u_{\text{ale}}$）**；
4. **物理先验特征快筛（`ncucpu`，零 GPU 开销）**：序列等电点与目标食品基质 pH 裕度（$\text{pI} - \text{pH}_{\text{matrix}}$）、末端两亲性螺旋疏水矩 $\mu_H$ 与精氨酸比例 `R/(K+R)`（抗乳品 $\text{Ca}^{2+}$ 指标）、`ESM-IF1`（已缓存）反向折叠对数似然；
5. **Tier-1 不确定性门控公式**：
   - 将高风险折叠陷阱定义为 $u_{\text{epi}} > Q_{0.70}(u_{\text{epi}})$ 或 $\widehat{\Delta\Delta G}_{\text{StabArc}} < -1.5\ \text{kcal/mol}$（不稳定方向按符号约定统一标准化为“越大越稳定”），评估剔除 Top 30% 高不确定性变体后对假阳性率（FPR）与 `Recall@10` 的净影响。

---

### Phase 3（Track F3）：Tier-2 稀缺食源菌与极端基质小样本适配评测（预估：1.5–2 天，`ncugpu-g1`）

在 `LOPO`（稀缺致病菌）与 `LOMO`（极端基质 few-shot）划分上，严格固定支持集 $K \in \{5, 10, 20\}$（5 个随机种子，验证集零重叠），系统对比 5 种小样本策略：

| 模型代号 | 架构与训练机制 | 评测模式 |
| :--- | :--- | :--- |
| **`T2_ZeroShot`** | 冻结 `HyPLM-Flash` + `StabilityArc` 零样本无适配基线 | 排序 |
| **`T2_RidgePLM`** | 冻结 `ESMC-600M` / `HyPLM-Flash` 嵌入 + L2 正则岭回归 / GP | $K$-shot 排序 |
| **`T2_KermutPrior`** | `StabilityArc` 先验注入高斯过程（对齐 `arXiv:2610.00742` 方案） | $K$-shot 排序 |
| **`T2_LoRA_FT`** | 单任务直接 LoRA 微调（对照组，检验小样本过拟合与灾难遗忘） | $K$-shot 排序 |
| **`T2_MetaPrefix`** | **核心创新主线（复现并适配 `huangls419/MetaPrefix`）**：冻结 `ProtGPT2`（738M）挂载轻量可训练前缀编码器 $P_\theta \in \mathbb{R}^{L_p \times d}$；**Stage 1（SBS-MAML）** 单批序贯低显存元学习跨源域致病菌/酶共享前缀初始化；**Stage 2（FOMAML）** 在目标稀缺食源菌/极端基质的 $K$ 条支持样本上执行 3–5 步内环快速适配 | ① $K$-shot 条件似然比排序；② 稀缺菌抗菌肽尾/局域环区生成（测新颖度 `<40%` id、Boltz-2 pLDDT $\ge 80$、独立分类器阳性率） |

**Gate 2（ML 层就绪门控）**：
- `F2`：ProteinGym 溶菌酶/水解酶 Spearman $\ge 0.65$，`GUESSER` $u_{\text{epi}}$ 与绝对误差呈显著正相关（$\rho \ge 0.25, p < 0.01$），高不确定性过滤削减 FPR $\ge 20\%$；
- `F3`：`T2_MetaPrefix`（或 `T2_MetaPrefix + StabilityArc` 融合）在 $K=10$ 稀缺致病菌/极端基质任务上显著超越 `T2_ZeroShot` 与 `T2_LoRA_FT`（$\Delta\text{Spearman} \ge +0.08$ 或 $\Delta\text{AUPRC} \ge +0.10$，cluster-bootstrap $p < 0.05$）。
- **门控流向**：通过 Gate 2 方进入 Phase 4 物理层 Pilot；若某子项不达标则先诊断回退，严禁盲目进入高耗能 MD 阶段。

---

### Phase 4 & Phase 5（Tracks F4–F6）：三阶物理精筛管线与 Gate 3 Pilot 停走审计

> **算力防浪费铁律**：**先在 Phase 4 执行 30 组代表性“酶–突变体–食品基质”对的 Pilot 全链路（约 24 GPU 小时 + 8 CPU 小时），严格通过 Gate 3 后，再在 Phase 5 扩展至全量黄金集（90–120 组）！**

#### 4.1 Track F4（Tier-3A）：`Boltz-2 (v2.2.1)` Holo vs Apo 全原子共折叠与近攻击构象（NAC）评分
- **调用规范**：封装批处理脚本调用集群现有 `/public/home/zhouzc/bin/boltz2-slurm-job.sh`（每批 15–25 个复合物，单作业 `--time=04:00:00`，支持断点续跑；严禁修改原脚本）。
- **标准化底物探针库（Canonical Substrate Mimics，YAML `smiles` + `properties: [affinity]`）**：
  1. **内溶素 / 溶菌酶（糖苷酶/胞壁质酶类，如 LysGPK、T4L、HEWL、Cpl-1）**：肽聚糖二糖–三肽核心片段 `GlcNAc-β(1,4)-MurNAc-L-Ala-D-iGln-mDAP`（或缩短可折叠核心 `NAG-NAM-L-Ala-D-iGln`，防止长柔性尾拖垮共折叠收敛）；
  2. **内溶素（酰胺酶/内肽酶 CHAP 类，如 LysK、PlyP100、Lysostaphin）**：`MurNAc-L-Ala-D-iGln-L-Lys`（酰胺酶裂解 MurNAc–L-Ala 键）或 `Pentaglycine (Gly5)`（溶葡萄球菌素裂解 Gly–Gly 键）；
  3. **抗真菌几丁质酶（GH18/19，如 CBI4/CBI12、PbChi）**：几丁四糖 `(GlcNAc)4`（Chitotetraose）；
  4. **抗生物膜解聚酶（如 DepPM75）**：对应宿主 EPS 核心三糖重复单元（如聚半乳糖醛酸/PNAG 三糖片段）；
  5. **冷链 QQ 内酯酶（AiiA/MomL/SsoPox）**：典型腐败菌信号分子 `N-octanoyl-L-homoserine lactone (C8-HSL)` 及催化双金属离子（`2 × Zn2+` 或 `Co2+/Fe2+` 显式写入 Boltz-2 YAML）。
- **Holo vs Apo 核心诊断指标**：
  - 复合物置信度：`pTM`, `ipTM`, `ligand_pLDDT`, `complex_pLDDT`；
  - 结合亲和力预测：`boltz2_aff` 输出的 `affinity_pred_value` 与 `affinity_probability_binary`；
  - **构象重排与近攻击构象（NAC）几何判据**：Holo 相对 Apo 的活性口袋 $\text{C}_\alpha$ RMSD、亲核残基/催化水到被裂解键原子的距离 $d_{\text{Nu}}$（理想 $\le 3.8\ \text{Å}$）、质子给体（通用酸 Glu/Asp/His）到离去基团氧/氮的距离 $d_{\text{Acid}}$（理想 $\le 3.5\ \text{Å}$）及攻击角 $\theta_{\text{attack}}$。未形成有效催化口袋或严重位阻冲突的变体直接淘汰，不浪费显式 MD 算力！

#### 4.2 Track F5（Tier-3B）：五类显式食品基质溶液分子动力学（Explicit Food-Matrix MD）

**双引擎架构**：
- **集群生产主力引擎**：`module load amber24`（`pmemd.cuda_SPFP` + `ff19SB` 蛋白力场 + `OPC` 水模型（或 `ff14SB + TIP3P` 用于快速对比）+ `GAFF2 / AM1-BCC` 底物与食品溶质力场 + **Li-Merz 12-6-4 / HFE 二价 $\text{Ca}^{2+}$ 参数**防钙离子人工过结合 + `packmol` 显式溶质装箱）；单张 RTX 4090 上 15 ns 显式体系约 **45–75 分钟**；
- **开源便携复现引擎**：`/public/home/zhouzc/.conda/envs/foodenzy_phys` 内 **`OpenMM 8` + `PDBFixer` + `RDKit`**，在 Gate 0 与 `amber24` 做 1 ns 物理一致性校验，确保无 Amber 商业许可的外部 GitHub 学者亦可 100% 复现。

**五类标准化食品基质显式溶液配方表（所有体系先经 `PROPKA3` 在目标 pH 下重新指派 `ASP/ASH`、`GLU/GLH`、`HIS/HIP/HIE/HID` 质子化状态！）**：

| 基质 ID | 模拟食品体系 | pH | 温度 | 显式溶质与电解质组成（`packmol` + `tleap`） | 核心物理失败观测指标 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`M0_Buffer`** | 标准中性实验缓冲液（基线对照） | 7.0 | 298 K (25 °C) | 150 mM NaCl + OPC/TIP3P 显式水（12 Å 截断盒） | 基线 NAC 保持率 $f_{\text{NAC}}(M_0)$、基线 RMSD/RMSF、基线 MM-GBSA |
| **`M1_AcidJuice`** | 酸性果汁 / 酸奶 / 泡菜发酵液 | 4.0 | 298 K (25 °C) | **PROPKA3 pH 4.0 质子化** + **100 mM 显式 L-乳酸/L-乳酸根**（按 $\text{p}K_a=3.86$ 设 Henderson-Hasselbalch 比例 $[\text{LAC}^-]/[\text{HLA}] \approx 1.38$）+ 50 mM NaCl | 催化 Asp/Glu 异常质子化标志、乳酸分子入侵活性裂口频次、pH 4.0 下骨架展开与 NAC 崩溃率 |
| **`M2_HighSalt`** | 高盐腌制 / 酱卤 / 冷链水产盐水 | 6.0 | 298 K (25 °C) | **1.0 M NaCl**（高离子强度显式 $\text{Na}^+/\text{Cl}^-$）+ PROPKA3 pH 6.0 质子化 | 活性裂口表面 $\text{Cl}^-$ 屏蔽密度、关键盐桥断裂率、底物静电脱附率 |
| **`M3_DairyCa`** | 鲜奶 / 乳品高钙基质 | 6.6 | 277 K & 298 K | **30 mM $\text{CaCl}_2$（Li-Merz 参数）** + 150 mM NaCl + PROPKA3 pH 6.6 质子化 | $\text{Ca}^{2+}$ 竞争螯合催化羧基/干扰两亲螺旋暴露度（SASA 变化）、MM-GBSA 结合能衰减 |
| **`M4_ColdPasteur`** | 冷链低温 vs 巴氏热加工双温应力 | 6.5 | **277 K (4 °C)** vs **338 K (65 °C)** | 150 mM NaCl + 显式水，平行跑冷链 277 K 与热应力 338 K | 低温催化环柔性保持度 $\text{RMSF}_{\text{loop}}(277\text{K})$ vs 高温核心骨架稳定度 $\text{RMSD}_{\text{core}}(338\text{K})$ |
| **`M5_Polyphenol`** *(可选压力轨)* | 果蔬多酚 / 食品色素共存体系 | 4.5 | 298 K (25 °C) | 100 mM 乳酸/乳酸根 + **10 mM 显式儿茶素/绿原酸**（GAFF2） | 多酚非特异性占据活性口袋比例、疏水补丁诱导聚集倾向 |

**统一 MD 协议与存储瘦身规则（保护 `/public` 1.6 TB 空间）**：
1. 极小化（2,500 步 steepest descent + 2,500 步 conjugate gradient，重原子 $10\ \text{kcal/(mol}\cdot\text{Å}^2\text{)}$ 约束）→ 100 ps NVT 升温至目标温度 → 500 ps NPT 密度平衡（1 atm, Monte Carlo barostat, Langevin thermostat）→ **15 ns 生产采样**（2 fs 步长，SHAKE 约束氢键；Pilot 通过且关键争议变体可延长至 30 ns）；
2. **节点局部 `/tmp` 演算 + 瘦身回写**：完整原始溶剂轨迹仅存计算节点 `/tmp/feab_${SLURM_JOB_ID}/`，`cpptraj` 实时计算核心指标 JSON、抽取 **5 帧独立均衡 NAC 全溶剂快照**（供 F6 切割 QM 簇），随后**剥离 6 Å 以外水分子**保存紧凑 `.xtc`/`.dcd`（~15–30 MB/条）至 `data/md_trajectories/`，脚本 `trap` 保证无论成功或异常退出均清空 `/tmp`；
3. 计算 **MM-GBSA 结合自由能**（`MMPBSA.py` / `gmx_MMPBSA`，后 10 ns 抽取 100 帧），提取 **食品基质保留指数**：
   $$S_{\text{MD}}(v, M_i) = w_1 f_{\text{NAC}}(v, M_i) - w_2 \frac{\Delta G_{\text{MMGBSA}}(v, M_i) - \Delta G_{\text{MMGBSA}}(\text{wt}, M_0)}{\sigma_{\Delta G}} - w_3 \text{Pen}_{\text{RMSD/intru}}(v, M_i)$$

#### 4.3 Track F6（Tier-3C）：活性中心截断簇 `GFN2-xTB` 反应能垒核验与 `ORCA` DFT 校准（`ncucpu` 并行）
1. **自动 QM 活性簇切割器（`src/foodenzy_bench/qm/cluster_carver.py`）**：
   - 从 F5 后 10 ns 中按几何判据挑选 **3–5 帧独立 NAC 快照**；
   - 以被裂解底物化学键（如 $\beta\text{-}(1,4)$ 糖苷键 C1–O4、MurNAc–L-Ala 酰胺键或 AHL 内酯环 C=O–O）为中心，自动切割 **120–220 原子** 的电中性/明确总电荷活性簇：包含催化二联体/三联体（侧链至 $\text{C}_\alpha$，断键处用 H 原子按标准键长封端）、第一壳层氢键残基、底物活性核心片段、距离反应中心 $\le 4.0\ \text{Å}$ 的催化水分子及**侵入的显式 $\text{Ca}^{2+}$ / 乳酸分子**；
   - 冻结外围锚定 $\text{C}_\alpha$ 坐标（保留蛋白骨架几何约束），严格校验总电荷与自旋多重度（闭壳层单重态或配位金属明确自旋态），绝不静默容忍奇电子报错。
2. **`GFN2-xTB` 隐式水微环境约束扫描（`ncucpu`, `--exclude=ncucpu-c5`, 12 CPU/作业）**：
   - 调用 `/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/xtb`（`--gfn 2 --alpb water --chrg Q --uhf S --opt tight`）：
     - 先优化反应物复合物 $E_{\text{RS}}$；
     - 沿关键**质子转移 + 亲核进攻/断键反应坐标**（例如组合距离坐标 $q = d(\text{O}_{\text{acid}}-\text{H}) - d(\text{H}-\text{O}_{\text{leaving}})$ 及亲核进攻距离 $d(\text{Nu}-\text{C}_{\text{scissile}})$，12–16 步约束扫描 `xcontrol` `$scan`）寻找拟过渡态峰值 $E_{\text{TS}}^\ddagger$ 与产物态 $E_{\text{PS}}$；
     - 输出帧平均相对激活能垒差与基质偏移量：
       $$\Delta\Delta E^\ddagger_{\text{xTB}}(v, M_i) = \left\langle E_{\text{TS}}^\ddagger - E_{\text{RS}} \right\rangle_{v, M_i} - \left\langle E_{\text{TS}}^\ddagger - E_{\text{RS}} \right\rangle_{\text{wt}, M_0}$$
     - 若 `M1_AcidJuice` 下因催化残基错误质子化导致质子给体/亲核体缺失（物理不可反应），直接标记 `catalytic_state_intact = false` 并赋予明确物理惩罚，**杜绝强行扫描无意义路径**！
3. **`ORCA 5.0.4` DFT 校准抽检（审稿防线）**：
   - 在 Gate 3 Pilot 阶段，随机抽取 10–15 组覆盖不同能垒区间的 RS/TS 几何结构，使用集群预装 `module load orca-5.0.4` 在 `ncucpu` 上运行 **`r2SCAN-3c CPCM(Water)` 单点能校正**（单点约 10–25 min/12 CPU），计算 `GFN2-xTB` 与 `r2SCAN-3c` 相对能垒差 $\Delta\Delta E^\ddagger$ 的 Spearman $\rho$ 与 MAE，作为半经验物理层的可信度校准证据写入正式报告。

#### 4.4 Gate 3（Pilot 物理层增值审计 — 决定是否放量全跑！）
- 在 30 组跨基质代表变体上完成 `F4 → F5 → F6 + ORCA 校准` 后强制执行只读审计：
  - **`PASS`**：叠加物理精筛层后，在跨基质 `LOMO` 任务上相对纯序列 Tier-1/2 取得 **$\Delta\text{Recall@10} \ge +0.10$** 或 **$\Delta\text{Spearman} \ge +0.12$**（cluster-bootstrap $p < 0.05$），且 `GFN2-xTB` vs `ORCA r2SCAN-3c` 相对能垒差 Spearman $\rho \ge 0.65$；
  - **`CONDITIONAL`**：物理层在特定基质（如 `M1_AcidJuice` / `M3_DairyCa`）显著有效但在另一些基质增益较弱 → 细化该基质反应坐标或仅对有效基质放量，并在报告诚实披露边界；
  - **`NO-GO`**：若物理层无任何排序增益或出现大面积 MD/xTB 发散 → **立即暂停放量**，诊断 `PROPKA3` 质子化、底物拓扑或 QM 簇边界并迭代后重测 Pilot。

---

### Phase 6（Track F7）：固定算力预算智能体横评与 Gate 4 只读审计（预估：1.5–2 天）

> 本阶段构建 **确定性工具回放层（Deterministic Tool Replay Cache）**，使多组智能体在完全一致的数据库、工具版本与严格算力账本（`budget_ledger.json`）下公平对决。

#### 6.1 四类评测智能体架构（`A0`–`A3`）
所有工具调用均遵守 [`AGENT_TOOL_CONTRACTS.md`](./AGENT_TOOL_CONTRACTS.md) 定义的严格 JSON Schema；固定单任务预算上限示例：**`max_boltz2 = 20`, `max_md_15ns = 15`, `max_xtb_scans = 15`（总折合预算 $\le 20$ GPU-h + $6$ CPU-h / 酶任务）**：
- **`A0_SeqPLM`**：仅允许调用 `Tier-1` 零样本（`HyPLM-Flash` / `ESMC` / `StabilityArc`），零少样本、零物理工具；
- **`A1_PureLLM`**：对齐 `arXiv:2612.07874`（MutaBench），仅用通用大语言模型（本地部署开源 `Qwen2.5-7B/14B-Instruct` NF4，零外泄；公开集可选记录外部模型对照）做零/少样本及多轮文本反馈排序，**禁止调用 Boltz-2 / MD / xTB**；
- **`A2_StaticPipe`**：固定流水线（无不确定性门控、无动态预算分配），机械地将 Tier-1/2 Top-K 全部依次送入 Boltz-2 → MD → xTB；
- **`A3_FoodEnzyAgent`（本平台核心智能体）**：不确定性感知自适应规划器（支持开源本地 LLM 驱动 + 确定性规则对照变体 `A3_DetPolicy`）：
  1. 先以 `HyPLM-Flash + StabilityArc + GUESSER` 筛去高认知不确定性折叠陷阱；
  2. 检测到稀缺致病菌/新基质支持集（$N \le 30$）时自动触发 `MetaPrefix` 少样本前缀适配；
  3. 对高分且处于“边界争议区”的候选调用 `Boltz-2` Holo/Apo，仅放行 NAC 合格体进入对应目标食品基质（而非盲跑全部 5 种基质）的 15 ns 显式 MD；
  4. 仅对 MD 中发现催化微环境扰动或高潜 Top 候选触发 `GFN2-xTB` 反应能垒最终裁决，并输出**逐条绑定 JSON 产物路径、SHA-256 与 Slurm `job_id` 的机制解释报告**。

#### 6.2 Gate 4 只读终审指标（`READ-ONLY` 模式，绝不改写基准真源）
- 统计口径：整 `cluster_30` 簇分层 Bootstrap（`B = 2000`, `seed = 42`），95% percentile CI 与配对双侧 $p$ 值；离线脚本 `scripts/verify_metrics_from_predictions.py` 复算误差 $< 10^{-6}$；
- **核心门槛**：
  1. **`A3` 排序与命中率**：在跨基质 `LOMO` 与稀缺菌 `LOPO` 总榜上，`A3` 的 `NDCG@10` / `Recall@10` 显著优于 `A0`、`A1`（$p < 0.01$），且相比 `A2` 在同等命中率下节省 GPU 小时 $\ge 30\%$（或在同预算下 `Recall@10` 提升 $\ge +0.08$）；
  2. **工程可靠性与零幻觉**：工具调用 JSON Schema 合法率 $\ge 98\%$；自动证据审计器检查智能体输出文本中每一个数值与结论是否精确匹配底层 JSON 工件，**无证据幻觉率 $= 0\%$**；
  3. **阴性结果与局限透明披露**：报告 `docs/foodenzy_agentbench_gate_report.md` 必须单列一节如实汇报物理层未带来收益的案例、失败首跑日志、`NOT_RUN` 工具项与力场/半经验近似局限。

---

### Phase 7（Track F8）：三大食品抗菌酶零湿实验精筛示范与开源发布包（预估：2–3 天）

将冻结过审的 **`A3_FoodEnzyAgent`** 应用于 3 个紧扣 2026-12 最新文献的真实食品抗菌酶再设计任务（完全零数据泄漏、端到端实跑出完整物理证据包，供社区直接下载基因合成或进一步评测）：
1. **Case 1 — 耐热内溶素 `LysGPK`（`PMID:42956452`）**：以生鲜生菜与酸性洗液（`M1_AcidJuice` pH 4.0）抗 *E. coli* O157:H7 为目标，**保护关键锚定位点 Arg62 / Arg132**，结合 MetaPrefix 设计末端阳离子破膜优化与耐酸突变体，经 Boltz-2 + 显式乳酸盒子 MD + GFN2-xTB 能垒筛出 Top 5 **免 EDTA 耐酸候选**；
2. **Case 2 — 乳品抗沙门氏菌内溶素 `MLE-19` / `Lys6`（`PMID:42547016` / `PMID:43138860`）**：针对全脂奶高钙（`M3_DairyCa`, 30 mM $\text{CaCl}_2$, pH 6.6），精筛抗 $\text{Ca}^{2+}$ 竞争的高 Arg 表面与催化口袋稳定突变体 Top 5（并可只读交叉审计 `FoodLysinMine-Synergy` 产出的 Top 候选对，绝不改动对方仓库！）；
3. **Case 3 — 冷链抗真菌 GH18 几丁质酶 `CBI4` / `PbChi-BsCBD`（`PMID:43044463` / `PMID:42844818`）**：在双温显式 MD（`M4_ColdPasteur`: 277 K vs 338 K）下，保护低温高 RMSF 柔性催化环的同时加固远端脆弱骨架，精筛“4 °C 高活 + 65 °C 耐热”双适抗青霉突变体 Top 5。

**开源发布包结构（GitHub + Zenodo 归档标准）**：
- `foodenzy-agentbench` 完整 Python 包 + 容器化/Conda 复现配置（双 MD 引擎：`amber24` 与 100% 开源 `OpenMM 8`）
- `FoodEnzy-DB v1.0` 基准表（TSV/Parquet + PMID/DOI 溯源 + `S30/LOEO/LOMO/LOPO` 冻结切分）
- 全部工具回放缓存元数据、精筛 3D Holo 结构、压缩 MD 轨迹指标、xTB 反应势能曲线与 `verify_metrics_from_predictions.py` 一键复现脚本。

---

## 5. 标准仓库结构与权限隔离表

远端根目录（`codex-linux`）：`/public/home/zhouzc/projects/FoodEnzy-AgentBench/`

| 路径 | 职责 | Agent 写入规则（严格对齐 `AGENTS.md`） |
| :--- | :--- | :--- |
| `AGENTS.md`、`README.md`、`spec/` | 工作站硬规矩、项目 DAG、规格书与工具契约 | 规则文件，未经用户明确要求禁改；默认不 commit |
| `configs/` | `runtime_resolved.json`、`workstation_codex_linux.yaml`、`matrices.yaml`、`gate_thresholds.yaml` | Phase 0 生成后冻结，变更须版本化 |
| `src/foodenzy_bench/` | `project_config.py`（动态解析根目录，禁硬编码）+ `data/`、`tier1/`、`tier2_metaprefix/`、`boltz2/`、`md/`、`qm/`、`agent/`、`eval/` | 仅 `WRITE` 模式修改，须配 `tests/` 单元测试 |
| `scripts/` | 编号脚本 `00_`–`12_`、`validate_splits.py`、`verify_metrics_from_predictions.py`、`run_gpu_*.sh`、`run_cpu_*.sh` | 新脚本放此目录；所有 Slurm 脚本 `set -euo pipefail` + `/tmp` `trap` 清理 |
| `data/curated/`、`data/splits/` | 冻结 `FoodEnzy-DB v1.0`、ProteinGym 子集、`S30/LOEO/LOMO/LOPO` 划分 | Phase 1 Gate 1 过审后**只读冻结**，严禁手改标签 |
| `data/raw/`、`data/features/`、`data/boltz2/`、`data/md_trajectories/`、`data/xtb/` | 原始下载、嵌入、Boltz-2 结构、压缩 MD 轨迹、xTB 簇坐标与曲线 | 仅对应生成器可写；`.gitignore` 全部排除不入 Git；记入 SHA-256 manifest |
| `models/` | `metaprefix_ckpts/`、`baselines/`、`smoke_test/` | 训练脚本写入；审计阶段只读；`.gitignore` 忽略 `.pt`/`.safetensors` |
| `results/<topic>/` | 按主题隔离产出（必含 `README.md` 任务卡 + `logs/` + JSON/TSV + `budget_ledger.json`） | 永不覆盖旧基线；保留失败首跑日志并标注原因，绝不引用失败产物 |
| `docs/` | 阶段报告、`pilot_gate3_report.md`、`foodenzy_agentbench_gate_report.md`、`baseline_sha256_manifest.txt` | 所有数字必须直指机器可读 JSON/TSV、Slurm `job_id` 与 commit |
| `tests/` | Schema 契约测试、防泄漏测试、QM 电荷守恒测试、指标复算回归测试 | 不可为过测试而修改冻结基准 |

---

## 6. 风险矩阵与确定性回退策略（Risk & Fallback Register）

| 风险项 | 概率 | 严重度 | 预防与确定性回退机制 |
| :--- | :---: | :---: | :--- |
| **R1. `HyPLM-Flash` 融合/INT8 算子与 RTX 4090 / PyTorch 版本不兼容** | 中高 | 中 | Gate 0 实测确定性三级降级：**Path A（官方 INT8/fused）→ Path B（fp16/bf16 eager 权重）→ Path C（复用已缓存 `ESMC-600M` + `ESM2-T33` 主干，`HyPLM-Flash` 标 `FALLBACK` 或 `NOT_RUN + 原因`）** |
| **R2. 显式 MD 算力超载或 `/public` 1.6 TB 磁盘被轨迹打爆** | 高 | 极高 | ① 强制 **Phase 4 Pilot 30 组 Gate 3 停走审核**后再放量；② 所有 GPU 作业按 4–6 h 切片断点续跑；③ 全溶剂原始轨迹只放节点 `/tmp`（417 GB 空闲），回写前剥离 6 Å 外水分子压至 ~20 MB/条 + `trap` 强清 `/tmp` |
| **R3. `foodenzy_phys` (`xtb`/`openmm`/`propka`) 尚未获批安装** | 高 | 高 | Phase 0 先请示用户批准后建独立 env `/public/home/zhouzc/.conda/envs/foodenzy_phys`；若暂未批准，MD 先行用集群预装 `amber24`，`xtb`/`propka` 按规矩诚实标 `NOT_RUN + 原因`，严禁伪造数据 |
| **R4. `Boltz-2` 计算节点连 ColabFold MSA 服务器波动或长聚糖配体折叠偏差** | 中 | 高 | 复现 `boltz2-slurm-job.sh` 既有重试与 `17891` 代理逻辑；长链肽聚糖/EPS 统一裁取催化裂口核心二糖/三糖/四糖探针，且在 F4 严格检查 `ligand_pLDDT` 与 NAC 几何，不合格者不进 MD |
| **R5. `M3_DairyCa` 中二价 $\text{Ca}^{2+}$ 人工过结合羧基或 `M1_AcidJuice` 质子化失真** | 中高 | 高 | 强制 `PROPKA3` 矩阵 pH 指派质子化 + `amber24` **Li-Merz $\text{Ca}^{2+}$ 参数** + Henderson-Hasselbalch 显式乳酸/乳酸根比例；Gate 3 Pilot 核验野生型在 `M0` 与 `M1/M3` 下的实验保留趋势 |
| **R6. `GFN2-xTB` 截断簇电荷/自旋错误或绝对能垒偏差** | 中高 | 高 | `cluster_carver.py` 强制自动化氢封端、偶数电子与电荷守恒单元测试；评测**仅使用同骨架相对能垒差 $\Delta\Delta E^\ddagger_{\text{xTB}}$**（3–5 帧均值）并用集群 `ORCA 5.0.4` `r2SCAN-3c` 做 10–15 组 DFT 校准 |
| **R7. `MetaPrefix` 在少样本 $K=5$ 下方差大或生成序列不可折叠** | 中 | 中 | 固定 5 个随机种子报告 cluster-bootstrap CI；严格限制生成候选须通过 Boltz-2 pLDDT $\ge 80$ 与新颖度 `<40%` id 双重审计；与 `Kermut+StabilityArc` 形成互补对照 |
| **R8. `ncu-master` 代理 `127.0.0.1:17890` SSL 断连或外部 LLM API 数据外泄** | 高 | 高 | 全下载脚本默认 `trust_env=False` / `--noproxy '*'` 旁路直连，`≤3` 并发 + `20/35/60s` 退避；`A1`/`A3` 默认采用本地开源 LLM（NF4 4-bit），严禁上传任何私有/未发表序列 |
| **R9. `ncucpu-c5` 宕机或 `c1/c4/c6` 空闲内存不足导致 xTB/ORCA 被杀** | 中 | 中 | 所有 `ncucpu` 模板强制 `--exclude=ncucpu-c5`，显式声明 `--mem=24G`–`32G` 与 `--time`，提交前用 `sinfo -N` 复核节点 `FREE_MEM` |

---

## 7. 算力预算、里程碑与目标期刊

| 里程碑 | 核心交付物 | 预计算力与周期（单卡 `ncugpu-g1` + `ncucpu`） | 验收标志 |
| :--- | :--- | :---: | :--- |
| **M0（基础设施就绪）** | `AGENTS.md`、`foodenzy_phys`（经批）、权重缓存、双引擎 1 ns 校验、`runtime_resolved.json` | 0.5 GPU-h + 1 CPU-h（Day 1） | `Gate 0 PASS` + `sacct COMPLETED 0:0` |
| **M1（`F1` 零泄漏基准冻结）** | `FoodEnzy-DB v1.0` + ProteinGym 子集 + `S30/LOEO/LOMO/LOPO` 冻结划分 | 4 CPU-h（Day 2–3） | `validate_splits.py` 0 泄漏（`Gate 1 PASS`） |
| **M2（`F2–F3` ML 层与门控）** | Tier-1（HyPLM/StabilityArc/GUESSER）+ Tier-2（MetaPrefix vs 基线）全量预测与复算 | 10–14 GPU-h（Day 4–5） | `Gate 2 PASS` + 离线复算误差 `< 1e-6` |
| **M3（Pilot 物理层验证）** | 30 组代表变体 `Boltz-2 → 15 ns 食品基质 MD → GFN2-xTB + ORCA DFT 校准` | 28 GPU-h + 12 CPU-h（Day 6–7） | **`Gate 3 PASS`**（物理层显著增益 + DFT 校准达标） |
| **M4（`F4–F6` 全基准物理精筛）** | 全黄金集 200+ Boltz-2 复合物、90–120 条显式食品基质 MD、xTB 能垒库 | 80–110 GPU-h + 40 CPU-h（Day 8–12） | 全作业 `sacct COMPLETED 0:0` + 磁盘占用 `< 60 GB` |
| **M5（`F7–F8` 智能体审计与开源发布）** | `A0–A3` 同预算横评、0 幻觉审计报告、3 大食品酶精筛示范包与开源仓库 | 12 GPU-h + 8 CPU-h（Day 13–14） | `Gate 4 PASS`；目标期刊 ***Briefings in Bioinformatics*** / ***JCIM*** / ***Bioinformatics*** / ***Nature Machine Intelligence*** |

---

## 8. 核心可验证参考文献锚点（Verified References）

1. Wu Y, Xu Y, Jia S. *RingAvity: An open-source agentic harness platform for plant benzenoid/phenylpropanoid enzyme discovery and rational design — Benchmark Archive & Supplementary Data*. Zenodo / GitHub (2026-12-14). `DOI:10.5281/zenodo.24897746` | `github.com/RingAvity/RingAvity-Benchmarks`.
2. Lin H, Zhou C, Zhou X. *HyPLM Technical Report* (HyPLM-Flash). *arXiv* (2026-11-09). `arXiv:2611.12000` | `github.com/Tencent-Hunyuan/Hyra-results/tree/main/AI4Science/hyplm_flash`.
3. Feller AL, Ellington AD, Wilke CO. *StabilityArc: Decoding Protein Sequence Embeddings into Generalizable Stability Landscapes*. *arXiv (NeurIPS 2026 Workshop)* (2026-09-30). `arXiv:2610.00742` | `github.com/AaronFeller/StabilityArc` | `huggingface.co/aaronfeller/StabilityArc`.
4. Sjoeberg D, Koenekoop L, Åqvist J. *Evidential Graph Neural Networks for Explainable and Uncertainty-Aware Thermostability Prediction (GUESSER)*. *bioRxiv* (2026-12-14). `DOI:10.64898/2026.12.09.771351` | `github.com/davsjob/guesser`.
5. Huang L, Yang Y, Wang Y. *MetaPrefix: Two-Stage Meta-Learning for Anticancer Peptide Generation Under Data Imbalance*. *IJMS* (2026-12-16). `DOI:10.3390/ijms272411428` | `github.com/huangls419/MetaPrefix`.
6. Huang Y, Chen M, Xia Y, et al. *General-purpose language models predict variant effects across molecular systems (MutaBench)*. *arXiv* (2026-12-04). `arXiv:2612.07874`.
7. Li L, Ma Y, Cui R, Ma D, Li F. *Characterization and application of lysGPK against Escherichia coli O157:H7 on fresh lettuce, with molecular insights into its lytic activity*. *IJFM* (2027/2026-12). `PMID:42956452` | `DOI:10.1016/j.ijfoodmicro.2026.112138`.
8. Morozova VV, Ivanov NA, et al. *Biofilm Disruption and In Vivo Efficacy of the Recombinant Phage Depolymerase DepPM75 Against Proteus mirabilis*. *IJMS* (2026-12-16). `DOI:10.3390/ijms272411426`.
9. Vangsgaard S, Schiøtt M, et al. *Discovery and characterization of microbial GH18 chitinases exhibiting activity at low temperature from raw chilled prawns (CBI4/CBI12)*. *Enzyme and Microbial Technology* (2027/2026-12). `PMID:43044463` | `DOI:10.1016/j.enzmictec.2026.110998`.
10. Zhu X, Han J, Ullah M, et al. *Engineering the substrate-binding domain of chitinase for enhanced bioconversion of crustacean shell waste in probiotic feed fermentation (PbChi-BsCBD)*. *JSFA* (2027/2026-12). `PMID:42844818` | `DOI:10.1002/jsfa.71133`.
11. Kocot AM, et al. *Effects of food matrix on the activity of a phage-derived thermostable modular lytic enzyme against Salmonella in dairy products (MLE-19)*. *J. Dairy Sci.* (2026). `PMID:42547016` | `DOI:10.3168/jds.2026-28538`.
12. Bai J, et al. *Metagenomic mining of bacteriophage endolysins identifies a broad-spectrum antimicrobial for dairy preservation (Lys6)*. *IJFM* (2026). `PMID:43138860` | `DOI:10.1016/j.ijfoodmicro.2026.112170`.
