"""Standardized tool-call envelope, deterministic cache key, and budget ledger."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_STATUSES = {"OK", "NOT_RUN", "BUDGET_EXCEEDED", "PHYSICS_REJECTED", "FAILED"}


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_cache_key(tool_name: str, tool_version: str, inputs: dict[str, Any]) -> str:
    raw = f"{tool_name}||{tool_version}||{canonical_json(inputs)}".encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


@dataclass
class BudgetLedger:
    max_boltz2_calls: int = 20
    max_md_15ns_runs: int = 15
    max_xtb_scans: int = 15
    max_gpu_hours: float = 20.0
    max_cpu_hours: float = 6.0
    used_boltz2_calls: int = 0
    used_md_15ns_runs: int = 0
    used_xtb_scans: int = 0
    used_gpu_hours: float = 0.0
    used_cpu_hours: float = 0.0
    calls: list[dict[str, Any]] = field(default_factory=list)

    def can_afford(
        self,
        tool_name: str,
        est_gpu_hours: float = 0.0,
        est_cpu_hours: float = 0.0,
    ) -> tuple[bool, str]:
        if tool_name == "tool_boltz2_cofold" and self.used_boltz2_calls + 1 > self.max_boltz2_calls:
            return False, "max_boltz2_calls exceeded"
        if tool_name == "tool_matrix_md_sim" and self.used_md_15ns_runs + 1 > self.max_md_15ns_runs:
            return False, "max_md_15ns_runs exceeded"
        if tool_name == "tool_xtb_barrier_scan" and self.used_xtb_scans + 1 > self.max_xtb_scans:
            return False, "max_xtb_scans exceeded"
        if self.used_gpu_hours + est_gpu_hours > self.max_gpu_hours + 1e-9:
            return False, "max_gpu_hours exceeded"
        if self.used_cpu_hours + est_cpu_hours > self.max_cpu_hours + 1e-9:
            return False, "max_cpu_hours exceeded"
        return True, "ok"

    def charge(
        self,
        call_id: str,
        tool_name: str,
        gpu_hours: float = 0.0,
        cpu_hours: float = 0.0,
        status: str = "OK",
    ) -> None:
        if status == "OK":
            if tool_name == "tool_boltz2_cofold":
                self.used_boltz2_calls += 1
            elif tool_name == "tool_matrix_md_sim":
                self.used_md_15ns_runs += 1
            elif tool_name == "tool_xtb_barrier_scan":
                self.used_xtb_scans += 1
            self.used_gpu_hours += float(gpu_hours)
            self.used_cpu_hours += float(cpu_hours)
        self.calls.append(
            {
                "call_id": call_id,
                "tool_name": tool_name,
                "status": status,
                "gpu_hours_charged": float(gpu_hours),
                "cpu_hours_charged": float(cpu_hours),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_envelope(
    *,
    tool_name: str,
    tool_version: str,
    call_id: str,
    inputs: dict[str, Any],
    status: str,
    payload: dict[str, Any] | None = None,
    not_run_reason: str | None = None,
    cache_hit: bool = False,
    execution_backend: dict[str, Any] | None = None,
    artifact_paths: list[str] | None = None,
    artifact_sha256: dict[str, str] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status: {status}")
    if status == "NOT_RUN":
        if not not_run_reason:
            raise ValueError("NOT_RUN requires explicit not_run_reason")
        if payload is not None:
            raise ValueError("NOT_RUN must have payload=None (never fabricate values)")
    return {
        "tool_name": tool_name,
        "tool_version": tool_version,
        "call_id": call_id,
        "cache_key": compute_cache_key(tool_name, tool_version, inputs),
        "cache_hit": cache_hit,
        "status": status,
        "not_run_reason": not_run_reason,
        "execution_backend": execution_backend or {},
        "provenance": {
            "artifact_paths": artifact_paths or [],
            "artifact_sha256": artifact_sha256 or {},
        },
        "payload": payload,
        "warnings": warnings or [],
    }
