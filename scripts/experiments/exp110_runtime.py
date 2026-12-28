#!/usr/bin/env python3
"""SPADE-EXP-110 runtime resource probing, worker recommendation, and atomic I/O.

Pure stdlib helper module (also sets single-thread BLAS/OMP env vars defensively).
"""
from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import csv
import io
import json
import resource
import shutil
from pathlib import Path
from typing import Any, Callable


def get_self_rss_mb() -> float:
    """Return peak RSS of the current process in MiB (Linux ru_maxrss is in KiB)."""
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _read_physical_cores() -> int:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            phys_id: str | None = None
            core_id: str | None = None
            pairs: set[tuple[str, str]] = set()
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    if phys_id is not None and core_id is not None:
                        pairs.add((phys_id, core_id))
                    phys_id = None
                    core_id = None
                    continue
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                k = k.strip()
                v = v.strip()
                if k == "physical id":
                    phys_id = v
                elif k == "core id":
                    core_id = v
            if phys_id is not None and core_id is not None:
                pairs.add((phys_id, core_id))
            if pairs:
                return len(pairs)
        except OSError:
            pass
    return int(os.cpu_count() or 1)


def _read_cgroup_cpu_quota() -> tuple[float | None, str | None]:
    p = Path("/sys/fs/cgroup/cpu.max")
    if not p.is_file():
        return None, None
    try:
        raw = p.read_text(encoding="utf-8").strip()
        parts = raw.split()
        if len(parts) >= 2 and parts[0] != "max":
            quota = float(parts[0])
            period = float(parts[1])
            if period > 0:
                return round(quota / period, 3), raw
        return None, raw
    except (OSError, ValueError):
        return None, None


def _read_meminfo_mb() -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "total_ram_mb": None,
        "avail_ram_mb": None,
        "swap_total_mb": None,
        "swap_free_mb": None,
        "swap_used_mb": None,
    }
    p = Path("/proc/meminfo")
    if not p.is_file():
        return out
    try:
        vals_kb: dict[str, float] = {}
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ":" not in line:
                continue
            k, rest = line.split(":", 1)
            toks = rest.strip().split()
            if toks:
                try:
                    vals_kb[k.strip()] = float(toks[0])
                except ValueError:
                    continue
        if "MemTotal" in vals_kb:
            out["total_ram_mb"] = round(vals_kb["MemTotal"] / 1024.0, 2)
        if "MemAvailable" in vals_kb:
            out["avail_ram_mb"] = round(vals_kb["MemAvailable"] / 1024.0, 2)
        if "SwapTotal" in vals_kb:
            out["swap_total_mb"] = round(vals_kb["SwapTotal"] / 1024.0, 2)
        if "SwapFree" in vals_kb:
            out["swap_free_mb"] = round(vals_kb["SwapFree"] / 1024.0, 2)
        if out["swap_total_mb"] is not None and out["swap_free_mb"] is not None:
            out["swap_used_mb"] = round(max(0.0, out["swap_total_mb"] - out["swap_free_mb"]), 2)
    except OSError:
        pass
    return out


def _read_cgroup_mem_limit_mb() -> float | None:
    p = Path("/sys/fs/cgroup/memory.max")
    if not p.is_file():
        return None
    try:
        raw = p.read_text(encoding="utf-8").strip()
        if raw == "max" or not raw:
            return None
        return round(int(raw) / (1024.0 * 1024.0), 2)
    except (OSError, ValueError):
        return None


def probe_system_resources(disk_path: Path | str | None = None) -> dict[str, Any]:
    """Probe CPU, cgroup, RAM, swap, disk free, and self RSS."""
    phys_cores = _read_physical_cores()
    logical_cores = int(os.cpu_count() or 1)
    cgroup_cpu_quota, cgroup_cpu_raw = _read_cgroup_cpu_quota()
    mem = _read_meminfo_mb()
    cgroup_mem_limit_mb = _read_cgroup_mem_limit_mb()

    target = Path(disk_path) if disk_path is not None else Path.cwd()
    while not target.exists() and target != target.parent:
        target = target.parent
    du = shutil.disk_usage(target)

    return {
        "phys_cores": phys_cores,
        "logical_cores": logical_cores,
        "cgroup_cpu_quota": cgroup_cpu_quota,
        "cgroup_cpu_max_raw": cgroup_cpu_raw,
        "total_ram_mb": mem["total_ram_mb"],
        "avail_ram_mb": mem["avail_ram_mb"],
        "cgroup_mem_limit_mb": cgroup_mem_limit_mb,
        "swap_total_mb": mem["swap_total_mb"],
        "swap_free_mb": mem["swap_free_mb"],
        "swap_used_mb": mem["swap_used_mb"],
        "disk_path": str(target),
        "disk_total_gb": round(du.total / (1024.0 ** 3), 2),
        "disk_free_gb": round(du.free / (1024.0 ** 3), 2),
        "self_rss_mb": round(get_self_rss_mb(), 2),
    }


def recommend_workers(
    phys_cores: int,
    avail_ram_mb: float,
    est_worker_ram_mb: float = 1800.0,
    max_workers: int = 11,
) -> int:
    """Recommend safe parallel worker count from physical cores and available RAM."""
    if est_worker_ram_mb <= 0:
        raise ValueError(f"est_worker_ram_mb must be positive, got {est_worker_ram_mb}")
    ram_cap = int((0.70 * float(avail_ram_mb)) // float(est_worker_ram_mb))
    return max(1, min(int(phys_cores) - 1, ram_cap, int(max_workers)))


def _sanitize_for_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if (obj == obj and obj not in (float("inf"), float("-inf"))) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _sanitize_for_json(obj.tolist())
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _sanitize_for_json(obj.item())
        except Exception:
            pass
    return str(obj)


def _default_json_serializer(obj: Any) -> Any:
    if hasattr(obj, "item") and callable(obj.item):
        try:
            val = obj.item()
            if isinstance(val, float) and (val != val or val in (float("inf"), float("-inf"))):
                return None
            return val
        except Exception:
            pass
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return obj.tolist()
    return str(obj)


def atomic_write_text(path: Path | str, text: str, encoding: str = "utf-8") -> Path:
    """Atomically write text via a same-directory temp file, fsync, and os.replace."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    try:
        with tmp.open("w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return dst


def atomic_write_json(
    path: Path | str,
    data: Any,
    *,
    indent: int = 2,
    default: Callable[[Any], Any] | None = None,
) -> Path:
    """Atomically write strict JSON data (NaN/Inf -> null) via temp file + os.replace."""
    ser = _default_json_serializer if default is None else default
    clean = _sanitize_for_json(data) if default is None else data
    payload = json.dumps(clean, indent=indent, allow_nan=False, default=ser)
    return atomic_write_text(path, payload, encoding="utf-8")


def atomic_write_csv(
    path: Path | str,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> Path:
    """Atomically write list-of-dicts CSV via temp file + os.replace."""
    buf = io.StringIO()
    if not rows:
        if fieldnames:
            csv.DictWriter(buf, fieldnames=fieldnames).writeheader()
    else:
        if fieldnames is None:
            cols: list[str] = []
            seen: set[str] = set()
            for r in rows:
                for k in r.keys():
                    if k not in seen:
                        seen.add(k)
                        cols.append(k)
            fieldnames = cols
        wr = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    return atomic_write_text(path, buf.getvalue(), encoding="utf-8")


def read_json_safe(path: Path | str) -> dict[str, Any] | None:
    """Load JSON file if present and valid; return None on missing or corrupt JSON."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None
