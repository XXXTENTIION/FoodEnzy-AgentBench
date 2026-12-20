#!/usr/bin/env python3
"""Phase 0 low-concurrency fetcher for third-party reference repos & lightweight HF weights.

Complies with AGENTS.md network rules:
- Direct-first (trust_env=False / unset proxy env), whitelist single-call fallback if direct fails.
- Polite serial/<=3 concurrency, HTTP 429 exponential backoff (20/35/60s), skip if cached.
- Records every item truthfully to docs/phase0_downloads_manifest.tsv.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foodenzy_bench.project_config import resolve_paths

BACKOFF = [20, 35, 60]
FALLBACK_PROXIES = [None, "http://127.0.0.1:17891", "http://127.0.0.1:17890"]


def clean_env(proxy: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(k, None)
    if proxy:
        env["HTTP_PROXY"] = proxy
        env["HTTPS_PROXY"] = proxy
        env["http_proxy"] = proxy
        env["https_proxy"] = proxy
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def git_clone_with_fallback(url: str, dest: Path, sparse_subpath: str | None = None) -> tuple[str, str, str]:
    if (dest / ".git").exists():
        rev = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "--short", "HEAD"], text=True).strip()
        return "SKIPPED_CACHED", "local", f"head={rev}"
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for proxy in FALLBACK_PROXIES:
        route = "direct" if proxy is None else f"proxy:{proxy}"
        env = clean_env(proxy)
        try:
            if sparse_subpath:
                cmd = ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(dest)]
                subprocess.run(cmd, env=env, check=True, timeout=240, capture_output=True, text=True)
                subprocess.run(
                    ["git", "-C", str(dest), "sparse-checkout", "set", sparse_subpath],
                    env=env, check=True, timeout=240, capture_output=True, text=True,
                )
            else:
                cmd = ["git", "clone", "--depth", "1", url, str(dest)]
                subprocess.run(cmd, env=env, check=True, timeout=240, capture_output=True, text=True)
            rev = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "--short", "HEAD"], text=True).strip()
            return "OK", route, f"head={rev}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {getattr(exc, 'stderr', str(exc))[-200:]}"
            if dest.exists():
                shutil.rmtree(dest)
    return "FAILED", "all_failed", last_err.replace("\n", " ")


def fetch_json_with_fallback(url: str, dest: Path) -> tuple[str, str, str]:
    if dest.exists() and dest.stat().st_size > 10:
        h = hashlib.sha256(dest.read_bytes()).hexdigest()[:16]
        return "SKIPPED_CACHED", "local", f"sha256={h}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for proxy in FALLBACK_PROXIES:
        route = "direct" if proxy is None else f"proxy:{proxy}"
        s = requests.Session()
        s.trust_env = False
        s.headers.update({"User-Agent": "FoodEnzyAgentBench/1.0 (academic research)"})
        proxies = {"http": proxy, "https": proxy} if proxy else None
        for attempt, wait in enumerate([0] + BACKOFF):
            if wait:
                time.sleep(wait)
            try:
                r = s.get(url, timeout=30, proxies=proxies)
                if r.status_code == 429:
                    last_err = "HTTP 429"
                    continue
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                tmp.write_bytes(r.content)
                tmp.replace(dest)
                h = hashlib.sha256(r.content).hexdigest()[:16]
                return "OK", route, f"bytes={len(r.content)} sha256={h}"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
                break
    return "FAILED", "all_failed", last_err.replace("\n", " ")


def fetch_hf_snapshot(repo_id: str) -> tuple[str, str, str]:
    # Check disk > 500 GB free on /public before downloading weights
    usage = shutil.disk_usage("/public")
    free_gb = usage.free / (1024 ** 3)
    if free_gb < 500.0:
        return "SKIPPED_LOW_DISK", "local", f"free_gb={free_gb:.1f}"
    from huggingface_hub import snapshot_download
    last_err = ""
    for proxy in FALLBACK_PROXIES:
        route = "direct" if proxy is None else f"proxy:{proxy}"
        old_env = {k: os.environ.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")}
        try:
            for k in old_env:
                os.environ.pop(k, None)
            if proxy:
                os.environ["HTTP_PROXY"] = proxy
                os.environ["HTTPS_PROXY"] = proxy
                os.environ["http_proxy"] = proxy
                os.environ["https_proxy"] = proxy
            local_path = snapshot_download(repo_id=repo_id, max_workers=2)
            return "OK", route, f"path={local_path}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return "FAILED", "all_failed", last_err.replace("\n", " ")


def main() -> None:
    paths = resolve_paths()
    rows: list[tuple[str, str, str, str, str, str]] = []
    ts = datetime.now().isoformat(timespec="seconds")

    repos = [
        ("RingAvity-Benchmarks", "https://github.com/RingAvity/RingAvity-Benchmarks.git", paths.third_party_dir / "ringavity", None),
        ("HyPLM-Flash", "https://github.com/Tencent-Hunyuan/Hyra-results.git", paths.third_party_dir / "hyplm_flash", "AI4Science/hyplm_flash"),
        ("StabilityArc_repo", "https://github.com/AaronFeller/StabilityArc.git", paths.third_party_dir / "stabilityarc", None),
        ("GUESSER_repo", "https://github.com/davsjob/guesser.git", paths.third_party_dir / "guesser", None),
        ("MetaPrefix_repo", "https://github.com/huangls419/MetaPrefix.git", paths.third_party_dir / "metaprefix", None),
    ]
    for name, url, dest, sparse in repos:
        print(f"[00b] Fetching repo {name} -> {dest}", flush=True)
        status, route, detail = git_clone_with_fallback(url, dest, sparse)
        print(f"[00b]   {name}: {status} ({route}) {detail}", flush=True)
        rows.append((ts, name, url, status, route, detail))

    # RingAvity Zenodo metadata
    zen_url = "https://zenodo.org/api/records/24897746"
    zen_dest = paths.raw_dir / "ringavity_zenodo_24897746.json"
    print(f"[00b] Fetching Zenodo metadata {zen_url}", flush=True)
    status, route, detail = fetch_json_with_fallback(zen_url, zen_dest)
    print(f"[00b]   RingAvity_Zenodo_Meta: {status} ({route}) {detail}", flush=True)
    rows.append((ts, "RingAvity_Zenodo_Meta", zen_url, status, route, detail))

    # Lightweight HF weights (StabilityArc + ProtGPT2)
    for name, repo_id in [
        ("HF_StabilityArc", "aaronfeller/StabilityArc"),
        ("HF_ProtGPT2", "nferruz/ProtGPT2"),
    ]:
        print(f"[00b] Fetching HF snapshot {repo_id}", flush=True)
        status, route, detail = fetch_hf_snapshot(repo_id)
        print(f"[00b]   {name}: {status} ({route}) {detail}", flush=True)
        rows.append((ts, name, f"hf://{repo_id}", status, route, detail))

    manifest = paths.docs_dir / "phase0_downloads_manifest.tsv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8") as fh:
        fh.write("timestamp\titem\tsource\tstatus\troute\tdetail\n")
        for r in rows:
            fh.write("\t".join(r) + "\n")
    print(f"[00b] Wrote manifest: {manifest}", flush=True)


if __name__ == "__main__":
    main()
