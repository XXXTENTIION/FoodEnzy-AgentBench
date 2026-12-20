#!/usr/bin/env python3
"""Merge Gate 0 GPU + CPU preflight JSONs into configs/runtime_resolved.json and docs/phase0_preflight_report.md."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foodenzy_bench.project_config import resolve_paths


def main() -> None:
    paths = resolve_paths()
    gpu_path = paths.results_dir / "phase0_preflight" / "gpu_preflight.json"
    cpu_path = paths.results_dir / "phase0_preflight" / "cpu_preflight.json"
    assert gpu_path.is_file(), f"Missing {gpu_path}"
    assert cpu_path.is_file(), f"Missing {cpu_path}"

    gpu = json.loads(gpu_path.read_text(encoding="utf-8"))
    cpu = json.loads(cpu_path.read_text(encoding="utf-8"))

    g = gpu["checks"]
    c = cpu["checks"]

    critical_ok = all([
        g.get("esm_ezy_pyg_cuda", {}).get("status") == "PASS",
        g.get("ml_models_and_metaprefix", {}).get("status") == "PASS",
        g.get("ml_models_and_metaprefix", {}).get("protgpt2_metaprefix_smoke", {}).get("status") == "PASS",
        g.get("boltz2", {}).get("status") == "PASS",
        g.get("amber24_pmemd_cuda", {}).get("status") == "PASS",
        g.get("openmm8_gpu_smoke", {}).get("status") == "PASS",
        c.get("foodenzy_phys_imports", {}).get("status") == "PASS",
        c.get("gfn2_xtb_scan_smoke", {}).get("status") == "PASS",
        c.get("orca_r2scan3c_smoke", {}).get("status") == "PASS",
    ])

    runtime = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "preflight_status": "PASS" if critical_ok else "CONDITIONAL_OR_FAIL",
        "gpu_job_id": gpu.get("slurm_job_id"),
        "gpu_hostname": gpu.get("hostname"),
        "cpu_job_id": cpu.get("slurm_job_id"),
        "cpu_hostname": cpu.get("hostname"),
        "gpu_checks": g,
        "cpu_checks": c,
        "resolved_paths": {
            "primary_md_engine": "amber24_pmemd_cuda_SPFP",
            "portable_md_engine": f"openmm_{c.get('foodenzy_phys_imports', {}).get('openmm', 'unknown')}_platform_{g.get('openmm8_gpu_smoke', {}).get('used_platform', 'unknown')}",
            "xtb_bin": "/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/xtb",
            "orca_bin": "/public/software/orca-5.0.4/orca",
            "boltz2_submit": "/public/home/zhouzc/bin/submit-boltz2",
            "boltz2_job_script": "/public/home/zhouzc/bin/boltz2-slurm-job.sh",
            "compute_nodes_offline": True,
        },
    }

    rt_path = paths.configs_dir / "runtime_resolved.json"
    rt_path.write_text(json.dumps(runtime, indent=2), encoding="utf-8")

    # Write concise human-readable report
    lines = [
        "# Phase 0 — Gate 0 基础设施与双引擎预检报告（`codex-linux`）",
        "",
        f"- **生成时间**：{runtime['generated_at']}",
        f"- **总判定**：**`{runtime['preflight_status']}`**",
        f"- **GPU 预检作业**：`{gpu.get('slurm_job_id')}`（节点 `{gpu.get('hostname')}`）→ `results/phase0_preflight/gpu_preflight.json`",
        f"- **CPU 预检作业**：`{cpu.get('slurm_job_id')}`（节点 `{cpu.get('hostname')}`）→ `results/phase0_preflight/cpu_preflight.json`",
        f"- **机器可读配置**：`configs/runtime_resolved.json`",
        "",
        "## 1. 核心校验总表",
        "",
        "| 组件 | 状态 | 关键实测指标 | 来源文件 |",
        "| :--- | :---: | :--- | :--- |",
        f"| **ESM-Ezy + PyG + CUDA** | `{g['esm_ezy_pyg_cuda']['status']}` | {g['esm_ezy_pyg_cuda'].get('gpu_name')}, {g['esm_ezy_pyg_cuda'].get('gpu_vram_gb')} GB, PyG {g['esm_ezy_pyg_cuda'].get('torch_geometric')} | `gpu_preflight.json` |",
        f"| **ProtGPT2 + MetaPrefix 前缀反传** | `{g['ml_models_and_metaprefix']['protgpt2_metaprefix_smoke']['status']}` | 峰值显存 {g['ml_models_and_metaprefix']['protgpt2_metaprefix_smoke'].get('peak_vram_gb')} GB, 梯度有限={g['ml_models_and_metaprefix']['protgpt2_metaprefix_smoke'].get('prefix_grad_ok')} | `gpu_preflight.json` |",
        f"| **Boltz-2 (v2.2.1)** | `{g['boltz2']['status']}` | conf_ckpt={g['boltz2']['conf_ckpt']}, aff_ckpt={g['boltz2']['aff_ckpt']} | `gpu_preflight.json` |",
        f"| **Amber24 `pmemd.cuda_SPFP`** | `{g['amber24_pmemd_cuda']['status']}` | 10 ps OPC 显式水烟测耗时 {g['amber24_pmemd_cuda'].get('elapsed_sec')} s | `gpu_preflight.json` |",
        f"| **OpenMM 8 便携引擎** | `{g['openmm8_gpu_smoke']['status']}` | OpenMM {g['openmm8_gpu_smoke'].get('openmm_version')}, 平台 `{g['openmm8_gpu_smoke'].get('used_platform')}`, PE={g['openmm8_gpu_smoke'].get('potential_energy_kcal_mol')} kcal/mol ({g['openmm8_gpu_smoke'].get('elapsed_sec')} s) | `gpu_preflight.json` |",
        f"| **`foodenzy_phys` 隔离环境** | `{c['foodenzy_phys_imports']['status']}` | RDKit {c['foodenzy_phys_imports'].get('rdkit')}, MDTraj {c['foodenzy_phys_imports'].get('mdtraj')}, MDAnalysis {c['foodenzy_phys_imports'].get('MDAnalysis')} | `cpu_preflight.json` |",
        f"| **`GFN2-xTB` 反应扫描** | `{c['gfn2_xtb_scan_smoke']['status']}` | 12 核耗时 {c['gfn2_xtb_scan_smoke'].get('elapsed_sec')} s, `xtbscan.log`={c['gfn2_xtb_scan_smoke'].get('xtbscan_log_exists')} | `cpu_preflight.json` |",
        f"| **`ORCA 5.0.4` `r2SCAN-3c`** | `{c['orca_r2scan3c_smoke']['status']}` | 耗时 {c['orca_r2scan3c_smoke'].get('elapsed_sec')} s, E={c['orca_r2scan3c_smoke'].get('final_sp_energy_Eh')} Eh | `cpu_preflight.json` |",
        "",
        "## 2. 现场发现、失败首跑与 Caveat（如实记录）",
        "- **失败首跑留痕**：`19854`（`ncucpu-c6` 无外网出站导致 conda 建环境失败）与 `19855`（Slurm 中 `BASH_SOURCE[0]` 解析至 `/var/spool/slurmd`）；日志已保留于 `results/phase0_preflight/logs/`，后续全部作业已统一改用 `SLURM_SUBMIT_DIR` 与计算节点离线模式（`HF_HUB_OFFLINE=1`）。",
        "- **`19856` CPU 首跑**：`xtb` 与 `foodenzy_phys` 一次通过，但 ORCA 路径初配 `/public/software/orca-5.0.4/bin/orca` 标为 `NOT_RUN`；修正为真实路径 `/public/software/orca-5.0.4/orca` 后由作业 `19857` 复检全项 `PASS`。",
        "- **权重与仓库状态**：已预缓存 `ESMC-600M`、`ESM2-T30/T33`、`ESM-IF1`、`Boltz-2.2.1`、`aaronfeller/StabilityArc`、`nferruz/ProtGPT2`；第三方仓库与任何尚未下载的模型权重详见 `docs/phase0_downloads_manifest.tsv`。",
        "",
        "## 3. 下一步",
        "- 进入 **Phase 1（Track F1）**：策展 `FoodEnzy-DB v1.0` + ProteinGym 溶菌酶/水解酶子集 + 致病菌不平衡库，并在 `ncucpu` 上执行 `mmseqs2` 四维防泄漏划分（`S30 / LOEO / LOMO / LOPO`）与 Gate 1 审计。",
    ]
    rep = paths.docs_dir / "phase0_preflight_report.md"
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[00e] Wrote {rt_path} & {rep} (status={runtime['preflight_status']})", flush=True)


if __name__ == "__main__":
    main()
