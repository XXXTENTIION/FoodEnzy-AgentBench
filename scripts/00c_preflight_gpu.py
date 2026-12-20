#!/usr/bin/env python3
"""Gate 0 GPU Preflight on ncugpu-g1 (100% offline)."""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foodenzy_bench.project_config import (
    DEFAULT_AMBER24_BIN,
    DEFAULT_BOLTZ2_WRAPPER,
    DEFAULT_BOLTZ_CACHE,
    DEFAULT_ESM_EZY_PY,
    DEFAULT_FLM_ML_PY,
    DEFAULT_HF_CACHE,
    DEFAULT_PHYS_PY,
    DEFAULT_TORCH_CACHE,
    resolve_paths,
)


def run_sub(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 300) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        return {
            "returncode": p.returncode,
            "elapsed_sec": round(time.time() - t0, 2),
            "stdout": p.stdout[-1500:],
            "stderr": p.stderr[-1500:],
        }
    except Exception as exc:
        return {
            "returncode": -1,
            "elapsed_sec": round(time.time() - t0, 2),
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
        }


def main() -> None:
    paths = resolve_paths()
    scratch = Path(os.environ.get("FEAB_SCRATCH_DIR", tempfile.gettempdir()))
    scratch.mkdir(parents=True, exist_ok=True)
    out: dict = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "checks": {},
    }

    # 1. ESM-Ezy + PyG + CUDA check (NO -s, NO PYTHONNOUSERSITE=1!)
    esm_code = r"""
import json, torch, torch_geometric, transformers, esm
assert torch.cuda.is_available()
props = torch.cuda.get_device_properties(0)
print(json.dumps({
    "python": __import__("sys").version.split()[0],
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "torch_geometric": torch_geometric.__version__,
    "transformers": transformers.__version__,
    "esm": getattr(esm, "__version__", "ok"),
    "gpu_name": props.name,
    "gpu_vram_gb": round(props.total_memory / (1024**3), 2),
}))
"""
    r = run_sub([str(DEFAULT_ESM_EZY_PY), "-c", esm_code], timeout=60)
    out["checks"]["esm_ezy_pyg_cuda"] = (
        {"status": "PASS", **json.loads(r["stdout"].strip().splitlines()[-1])}
        if r["returncode"] == 0 else {"status": "FAIL", **r}
    )

    # 2. Cached ESMC-600M + ProtGPT2 VRAM smoke via foodlysinmine_ml (-s)
    offline_env = dict(os.environ)
    offline_env["HF_HUB_OFFLINE"] = "1"
    offline_env["TRANSFORMERS_OFFLINE"] = "1"
    ml_code = r"""
import json, time, torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

res = {}
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
try:
    tok = AutoTokenizer.from_pretrained("nferruz/ProtGPT2", local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained("nferruz/ProtGPT2", torch_dtype=torch.float16, local_files_only=True).cuda()
    mdl.eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    # Simulate lightweight trainable prefix (20 virtual tokens) backward pass for SBS-MAML VRAM check
    prefix = torch.nn.Parameter(torch.randn(1, 20, mdl.config.n_embd, device="cuda", dtype=torch.float16) * 0.02)
    inp = tok("<|endoftext|>MKTAYIAKQRQISFVKSHFSRQ", return_tensors="pt").to("cuda")
    tok_emb = mdl.transformer.wte(inp["input_ids"])
    full_emb = torch.cat([prefix, tok_emb], dim=1)
    logits = mdl(inputs_embeds=full_emb).logits
    loss = logits[:, 20:, :].float().mean()
    loss.backward()
    torch.cuda.synchronize()
    res["protgpt2_metaprefix_smoke"] = {
        "status": "PASS",
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "prefix_grad_ok": bool(prefix.grad is not None and torch.isfinite(prefix.grad).all()),
    }
    del mdl, prefix, logits, loss
    torch.cuda.empty_cache()
except Exception as exc:
    res["protgpt2_metaprefix_smoke"] = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}

# Check StabilityArc & ESMC cache presence
hf_hub = Path("/public/home/zhouzc/.cache/huggingface/hub")
res["esmc_600m_cache"] = {"exists": (hf_hub / "models--EvolutionaryScale--esmc-600m-2024-12").exists()}
res["stability_arc_cache"] = {"exists": (hf_hub / "models--aaronfeller--StabilityArc").exists()}
res["esm2_t33_cache"] = {"exists": Path("/public/home/zhouzc/.cache/torch/hub/checkpoints/esm2_t33_650M_UR50D.pt").exists()}
res["esm_if1_cache"] = {"exists": Path("/public/home/zhouzc/.cache/torch/hub/checkpoints/esm_if1_gvp4_t16_142M_UR50.pt").exists()}
print(json.dumps(res))
"""
    r = run_sub([str(DEFAULT_FLM_ML_PY), "-s", "-c", ml_code], env=offline_env, timeout=180)
    out["checks"]["ml_models_and_metaprefix"] = (
        {"status": "PASS", **json.loads(r["stdout"].strip().splitlines()[-1])}
        if r["returncode"] == 0 else {"status": "FAIL", **r}
    )

    # 3. Boltz-2 cache & offline CLI help check
    boltz_py = Path("/public/software/anaconda3/envs/boltz2/bin/python")
    boltz_bin = Path("/public/software/anaconda3/envs/boltz2/bin/boltz")
    rb = run_sub([str(boltz_py), "-I", str(boltz_bin), "predict", "--help"], timeout=60)
    out["checks"]["boltz2"] = {
        "status": "PASS" if (rb["returncode"] == 0 and (DEFAULT_BOLTZ_CACHE / "boltz2_conf.ckpt").exists() and (DEFAULT_BOLTZ_CACHE / "boltz2_aff.ckpt").exists()) else "FAIL",
        "wrapper_exists": DEFAULT_BOLTZ2_WRAPPER.exists(),
        "submit_script_exists": Path("/public/home/zhouzc/bin/submit-boltz2").exists(),
        "conf_ckpt": (DEFAULT_BOLTZ_CACHE / "boltz2_conf.ckpt").exists(),
        "aff_ckpt": (DEFAULT_BOLTZ_CACHE / "boltz2_aff.ckpt").exists(),
        "cli_help_rc": rb["returncode"],
    }

    # 4. Dual-engine GPU MD smoke test (Amber24 pmemd.cuda_SPFP + OpenMM 8 CUDA) on solvated ACE-ALA-NME
    md_dir = scratch / "md_parity_smoke"
    md_dir.mkdir(parents=True, exist_ok=True)
    tleap_in = md_dir / "build.in"
    tleap_in.write_text(
        "source leaprc.protein.ff19SB\n"
        "source leaprc.water.opc\n"
        "mol = sequence { ACE ALA NME }\n"
        "solvatebox mol OPCBOX 10.0\n"
        "saveamberparm mol sys.prmtop sys.inpcrd\n"
        "quit\n",
        encoding="utf-8",
    )
    amber_env = dict(os.environ)
    amber_env["AMBERHOME"] = "/public/software/amber24"
    amber_env["PATH"] = f"{DEFAULT_AMBER24_BIN}:{amber_env.get('PATH', '')}"
    amber_env["LD_LIBRARY_PATH"] = f"/public/software/amber24/lib:/usr/local/cuda-12.3/lib64:{amber_env.get('LD_LIBRARY_PATH', '')}"
    r_leap = run_sub([str(DEFAULT_AMBER24_BIN / "tleap"), "-f", str(tleap_in)], env=amber_env, timeout=90)
    # tleap writes relative to cwd -> run in md_dir
    t0 = time.time()
    p_leap = subprocess.run([str(DEFAULT_AMBER24_BIN / "tleap"), "-f", "build.in"], cwd=md_dir, env=amber_env, capture_output=True, text=True, timeout=90)
    if p_leap.returncode == 0 and (md_dir / "sys.prmtop").exists():
        # Amber24 min + short 10 ps GPU dynamics (5000 steps x 2 fs)
        (md_dir / "min.in").write_text("Min\n &cntrl\n  imin=1, maxcyc=200, ncyc=100, cut=8.0,\n /\n", encoding="utf-8")
        (md_dir / "md.in").write_text("Short NVT GPU smoke\n &cntrl\n  imin=0, nstlim=5000, dt=0.002, ntc=2, ntf=2, ntt=3, gamma_ln=2.0, temp0=298.15, cut=8.0, ntpr=1000, ntwx=1000, ioutfm=1,\n /\n", encoding="utf-8")
        t_a0 = time.time()
        p_min = subprocess.run(
            [str(DEFAULT_AMBER24_BIN / "pmemd.cuda_SPFP"), "-O", "-i", "min.in", "-o", "min.out", "-p", "sys.prmtop", "-c", "sys.inpcrd", "-r", "min.rst7"],
            cwd=md_dir, env=amber_env, capture_output=True, text=True, timeout=180,
        )
        p_md = subprocess.run(
            [str(DEFAULT_AMBER24_BIN / "pmemd.cuda_SPFP"), "-O", "-i", "md.in", "-o", "md.out", "-p", "sys.prmtop", "-c", "min.rst7", "-r", "md.rst7", "-x", "md.nc"],
            cwd=md_dir, env=amber_env, capture_output=True, text=True, timeout=180,
        ) if p_min.returncode == 0 else p_min
        out["checks"]["amber24_pmemd_cuda"] = {
            "status": "PASS" if (p_min.returncode == 0 and p_md.returncode == 0 and (md_dir / "md.rst7").exists()) else "FAIL",
            "elapsed_sec": round(time.time() - t_a0, 2),
            "min_rc": p_min.returncode,
            "md_rc": p_md.returncode,
            "stderr_tail": (p_md.stderr or p_min.stderr)[-400:],
        }

        # OpenMM 8 CUDA test on the exact same sys.prmtop / sys.inpcrd!
        if DEFAULT_PHYS_PY.exists():
            omm_code = r"""
import json, sys, time
import openmm as mm
from openmm import app, unit
prmtop_path, inpcrd_path = sys.argv[1], sys.argv[2]
t0 = time.time()
prmtop = app.AmberPrmtopFile(prmtop_path)
inpcrd = app.AmberInpcrdFile(inpcrd_path)
system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.8*unit.nanometer, constraints=app.HBonds)
integrator = mm.LangevinMiddleIntegrator(298.15*unit.kelvin, 2.0/unit.picosecond, 0.002*unit.picosecond)
platforms = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
plat_name = "CUDA" if "CUDA" in platforms else "CPU"
plat = mm.Platform.getPlatformByName(plat_name)
sim = app.Simulation(prmtop.topology, system, integrator, plat)
sim.context.setPositions(inpcrd.positions)
if inpcrd.boxVectors is not None:
    sim.context.setPeriodicBoxVectors(*inpcrd.boxVectors)
sim.minimizeEnergy(maxIterations=200)
sim.step(5000)
st = sim.context.getState(getEnergy=True)
pe = st.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
assert pe == pe  # finite check
print(json.dumps({
    "status": "PASS",
    "openmm_version": mm.__version__,
    "available_platforms": platforms,
    "used_platform": plat_name,
    "potential_energy_kcal_mol": round(pe, 2),
    "elapsed_sec": round(time.time() - t0, 2),
}))
"""
            r_omm = run_sub([str(DEFAULT_PHYS_PY), "-s", "-c", omm_code, str(md_dir / "sys.prmtop"), str(md_dir / "sys.inpcrd")], timeout=240)
            out["checks"]["openmm8_gpu_smoke"] = (
                json.loads(r_omm["stdout"].strip().splitlines()[-1])
                if r_omm["returncode"] == 0 else {"status": "FAIL", **r_omm}
            )
        else:
            out["checks"]["openmm8_gpu_smoke"] = {"status": "NOT_RUN", "reason": f"{DEFAULT_PHYS_PY} missing"}
    else:
        out["checks"]["amber24_pmemd_cuda"] = {"status": "FAIL", "tleap_rc": p_leap.returncode, "stderr": p_leap.stderr[-500:]}

    # 5. Third-party repo status check
    out["checks"]["third_party_repos"] = {
        name: (paths.third_party_dir / name).exists()
        for name in ("ringavity", "hyplm_flash", "stabilityarc", "guesser", "metaprefix")
    }

    dest = paths.results_dir / "phase0_preflight" / "gpu_preflight.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[00c] Wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
