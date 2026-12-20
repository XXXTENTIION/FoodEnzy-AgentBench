"""Dynamic path & environment resolver for FoodEnzy-AgentBench (no hardcoded paths)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ESM_EZY_PY = Path("/public/software/anaconda3/envs/ESM-Ezy/bin/python")
DEFAULT_FLM_ML_PY = Path("/public/home/zhouzc/.conda/envs/foodlysinmine_ml/bin/python")
DEFAULT_PHYS_PY = Path("/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python")
DEFAULT_BIO_CLI_BIN = Path("/public/home/zhouzc/.conda/envs/foodlysinmine_bio/bin")
DEFAULT_BOLTZ2_WRAPPER = Path("/public/home/zhouzc/bin/boltz2-slurm-job.sh")
DEFAULT_AMBER24_BIN = Path("/public/software/amber24/bin")
DEFAULT_ORCA_BIN = Path("/public/software/orca-5.0.4/orca")
DEFAULT_PACKMOL_BIN = Path("/public/software/anaconda3/envs/gmxMMPBSA/bin/packmol")
DEFAULT_HF_CACHE = Path("/public/home/zhouzc/.cache/huggingface/hub")
DEFAULT_TORCH_CACHE = Path("/public/home/zhouzc/.cache/torch/hub/checkpoints")
DEFAULT_BOLTZ_CACHE = Path("/public/home/zhouzc/.cache/boltz")


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    spec_dir: Path
    configs_dir: Path
    data_dir: Path
    raw_dir: Path
    curated_dir: Path
    splits_dir: Path
    features_dir: Path
    boltz2_dir: Path
    md_dir: Path
    xtb_dir: Path
    models_dir: Path
    results_dir: Path
    docs_dir: Path
    scripts_dir: Path
    third_party_dir: Path


def resolve_project_root() -> Path:
    env_root = os.environ.get("FEAB_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def resolve_paths(root: Path | None = None) -> ProjectPaths:
    base = (root or resolve_project_root()).resolve()
    data = base / "data"
    return ProjectPaths(
        root=base,
        spec_dir=base / "spec",
        configs_dir=base / "configs",
        data_dir=data,
        raw_dir=data / "raw",
        curated_dir=data / "curated",
        splits_dir=data / "splits",
        features_dir=data / "features",
        boltz2_dir=data / "boltz2",
        md_dir=data / "md_trajectories",
        xtb_dir=data / "xtb",
        models_dir=base / "models",
        results_dir=base / "results",
        docs_dir=base / "docs",
        scripts_dir=base / "scripts",
        third_party_dir=base / "third_party",
    )
