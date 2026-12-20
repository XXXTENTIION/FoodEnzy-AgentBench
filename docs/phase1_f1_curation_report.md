# Phase 1（Track F1）— `FoodEnzy-DB v1.0` 策展与 Gate 1 零泄漏审计报告

- **生成时间**：2026-12-18T15:45:19
- **Slurm Job ID**：`19862`
- **Gate 1 终审裁定**：**`PASS`**（`failure_count = 0`）
- **真源与审计 JSON**：`results/f1_curation/curation_summary.json`、`results/f1_curation/gate1_validation.json`

## 1. 三层基准规模总表（100% 实测开源溯源，零虚构）

| 数据层 | 文件路径 | 记录数 | 核心组成与分布 |
| :--- | :--- | ---: | :--- |
| **Layer A（ProteinGym v1.1 酶学/食源菌 DMS）** | `data/curated/layer_a_proteingym_dms.parquet` | 26,294 | 10 组官方 DMS（GH1 糖苷酶、*B. subtilis* EstA T50、*P. aeruginosa* 酰胺酶/VIM-2、*L. monocytogenes*、*E. coli* TEM-1、噬菌体 P22/T7 等） |
| **Layer B1（`FoodEnzy-DB v1.0` 实测基质突变）** | `data/curated/foodenzy_db_v1.parquet` | 2,190 | 16 个抗菌/水解酶骨架；按基质分布：{'M0_Buffer': 1002, 'M4_ColdPasteur': 545, 'M1_AcidJuice': 423, 'M1b_MildAcid': 220}；**同位点酸/中性配对突变体 173 个** |
| **Layer B2（食品抗菌酶骨架与破膜面板）** | `data/curated/foodenzy_scaffolds_v1.parquet` | 468 | {'scaffold_iomp': 250, 'scaffold_chitinase': 207, 'scaffold_landmark': 11}（含 252 条 iOMP 内溶素、208 条 GH18/19 抗真菌几丁质酶、11 条 UniProt 标杆酶） |
| **Layer C（GRAMPA 食源菌不平衡定量 MIC）** | `data/curated/layer_c_imbalanced_mic.parquet` | 10,379 | 5 大源域菌 + 6 大稀缺食源靶标菌 + *L. lactis* 益生菌安全对照；按菌种分布：{'E_coli': 3208, 'S_aureus': 2815, 'P_aeruginosa': 1562, 'C_albicans': 1198, 'S_enterica': 677, 'B_cereus': 281, 'L_monocytogenes': 236, 'P_mirabilis': 125, 'B_cinerea': 83, 'L_lactis': 71, 'C_sakazakii': 63, 'A_salmonicida': 60} |

## 2. Gate 1 独立防泄漏与完整性核验结果

- **主键唯一 / 目标无 NaN / 100% 文献溯源**：全部 4 张表 `PASS`
- **野生型残基 1-based 精确对齐错配数**：`0`（剔除 FireProtDB 原始错配 6 条、缺文献 0 条）
- **FireProtDB `ddG`–`dTm` 符号实证校验**：配对样本 `n=19`，Pearson `r=-0.9619`，统一标准化为越大越稳定（multiplier=`-1.0`）
- **S30 CV vs Holdout 双向 `mmseqs`（30% id / 80% cov）泄漏数**：`fwd=0, rev=0`
- **S30 5-Fold 跨折泄漏数**：`{'fold_0': 0, 'fold_1': 0, 'fold_2': 0, 'fold_3': 0, 'fold_4': 0}`
- **LOEO 5 大家族留出跨集泄漏数**：`{'LOEO_hide_Amidase_Hydrolase': 0, 'LOEO_hide_Endolysin_GH24': 0, 'LOEO_hide_Esterase_Lipase': 0, 'LOEO_hide_Glycosidase_GH1_GH18': 0, 'LOEO_hide_Lysozyme_GH22': 0}`
- **LOPO Layer C 源域 vs 稀缺食源菌（40% id / 80% cov）泄漏数**：`{'fwd': 0, 'rev': 0, 'support_query_cluster_overlap': 0}`

## 3. 已知局限与 Caveat
- `FireProtDB` 实测 `pH <= 4.5` 与 `pH >= 6.0` 配对集中于 **T4 噬菌体内溶素（`P00720`）**、**鸡蛋清溶菌酶（`P00698`）** 与 **人溶菌酶（`P61626`）**；高钙乳品（`M3_DairyCa`）与多酚（`M5_Polyphenol`）缺乏公开大规模单点实测突变表，将在 `F4–F6` 与 `F8` 中采用酸/热定量实测评测 + 乳品/生菜/冷链 2026 标杆酶前景精筛双轨验证，绝不虚构标签。
- `GRAMPA` 中 22,244 条非天然化学修饰肽已严格剔除，仅保留标准 20 氨基酸可基因编码序列以适配蛋白语言模型与 `MetaPrefix`。
