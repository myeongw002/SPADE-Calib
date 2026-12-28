#!/usr/bin/env python3
"""SPADE-EXP-112 single reproducible runner for DT Refinement Pipeline Audit.

Supports:
  --pilot                  Run fast pilot on Seq 02 & Seq 04 (skip natural X_c3 pool)
  --only-part edge,corr,calib,obj,sens
  --workers N              Worker budget (total <= 4 across concurrent runs)
  --resume                 Reuse existing per-part JSON timings / skip completed CSVs when valid
  --out-dir PATH           Override output directory (default OUT_DIR)
  --skip-pool              Skip EXP-109/110/111 natural X_c3 pool replay inside calib

Note: Sets single-thread BLAS/OMP env vars prior to NumPy/SciPy imports.
Strictly diagnostic-only; zero figures/plots; zero edits to src/ or prior results.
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

import argparse
import concurrent.futures as cf
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp112_common import (
    ALL_SEQS,
    CACHE_DIR,
    CONFIG_HASH,
    CONFIG_VERSION,
    OUT_DIR,
    PRIORITY_SEQS,
)

ALL_PARTS: tuple[str, ...] = ("edge", "corr", "calib", "obj", "sens")


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _read_swap_mb() -> dict[str, float]:
    out = {"swap_total_mb": 0.0, "swap_free_mb": 0.0, "swap_used_mb": 0.0}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("SwapTotal:"):
                out["swap_total_mb"] = round(int(line.split()[1]) / 1024.0, 2)
            elif line.startswith("SwapFree:"):
                out["swap_free_mb"] = round(int(line.split()[1]) / 1024.0, 2)
        out["swap_used_mb"] = round(out["swap_total_mb"] - out["swap_free_mb"], 2)
    except OSError:
        pass
    return out


def _run_edge(seqs: list[str], out_dir: Path, resume: bool, save_meta: bool = True) -> dict[str, Any]:
    meta_p = CACHE_DIR / "part_edge_meta.json"
    if save_meta and resume and (out_dir / "edge_extraction_per_seq.csv").is_file() and (out_dir / "frame_inventory.csv").is_file() and meta_p.is_file():
        return json.loads(meta_p.read_text(encoding="utf-8"))
    from exp112_edge_audit import run_edge_audit

    t0 = time.perf_counter()
    res = run_edge_audit(seqs=seqs, out_dir=out_dir)
    dt = time.perf_counter() - t0
    meta = {"part": "edge", "wall_s": round(dt, 3), "peak_rss_mb": round(_peak_rss_mb(), 2), "detail": res}
    if save_meta:
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        meta_p.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta


def _run_corr(seqs: list[str], out_dir: Path, resume: bool, save_meta: bool = True) -> dict[str, Any]:
    meta_p = CACHE_DIR / "part_corr_meta.json"
    if save_meta and resume and (out_dir / "correspondence_quality.csv").is_file() and (out_dir / "correspondence_breakdown_summary.json").is_file() and meta_p.is_file():
        return json.loads(meta_p.read_text(encoding="utf-8"))
    from exp112_correspondence_audit import run_correspondence_audit

    t0 = time.perf_counter()
    res = run_correspondence_audit(seqs=seqs, out_dir=out_dir)
    dt = time.perf_counter() - t0
    slim = {k: v for k, v in res.items() if k != "breakdowns"} if isinstance(res, dict) else str(res)
    meta = {"part": "corr", "wall_s": round(dt, 3), "peak_rss_mb": round(_peak_rss_mb(), 2), "detail": slim}
    if save_meta:
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        meta_p.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta


def _run_calib(seqs: list[str], out_dir: Path, resume: bool, include_pool: bool, save_meta: bool = True) -> dict[str, Any]:
    meta_p = CACHE_DIR / "part_calib_meta.json"
    req_files = ["calibration_per_seq.csv", "dt_iteration_trace.csv", "hard_discard_analysis.csv"]
    if "02" in seqs:
        req_files.append("seq02_ty_contribution.csv")
    if save_meta and resume and all((out_dir / f).is_file() for f in req_files) and meta_p.is_file():
        return json.loads(meta_p.read_text(encoding="utf-8"))
    from exp112_calib_and_failures import run_calib_and_failures

    t0 = time.perf_counter()
    res = run_calib_and_failures(seqs=seqs, include_natural_pool=include_pool, out_dir=out_dir)
    dt = time.perf_counter() - t0
    slim = {k: v for k, v in res.items() if k not in ("rows", "traces")} if isinstance(res, dict) else str(res)
    meta = {"part": "calib", "wall_s": round(dt, 3), "peak_rss_mb": round(_peak_rss_mb(), 2), "detail": slim}
    if save_meta:
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        meta_p.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta


def _run_obj(seqs: list[str], profile_seqs: list[str], out_dir: Path, resume: bool, save_meta: bool = True) -> dict[str, Any]:
    meta_p = CACHE_DIR / "part_obj_meta.json"
    req_files = ["jacobian_validation.csv", "observability_analysis.csv", "gt_objective_analysis.csv", "objective_profile.csv"]
    if save_meta and resume and all((out_dir / f).is_file() for f in req_files) and meta_p.is_file():
        return json.loads(meta_p.read_text(encoding="utf-8"))
    from exp112_objective_and_num import (
        run_gt_objective_analysis,
        run_jacobian_validation,
        run_objective_profile,
        run_observability_analysis,
    )

    t0 = time.perf_counter()
    tj = time.perf_counter()
    rj = run_jacobian_validation(seqs=seqs, out_path=out_dir / "jacobian_validation.csv")
    jac_s = time.perf_counter() - tj

    to = time.perf_counter()
    ro = run_observability_analysis(seqs=seqs, out_path=out_dir / "observability_analysis.csv")
    obs_s = time.perf_counter() - to

    tg = time.perf_counter()
    rg = run_gt_objective_analysis(seqs=seqs, out_path=out_dir / "gt_objective_analysis.csv")
    gt_s = time.perf_counter() - tg

    tp = time.perf_counter()
    rp = run_objective_profile(seqs=profile_seqs, out_path=out_dir / "objective_profile.csv")
    prof_s = time.perf_counter() - tp

    dt = time.perf_counter() - t0
    meta = {
        "part": "obj",
        "wall_s": round(dt, 3),
        "jacobian_validation_s": round(jac_s, 3),
        "observability_s": round(obs_s, 3),
        "gt_objective_s": round(gt_s, 3),
        "objective_profile_s": round(prof_s, 3),
        "peak_rss_mb": round(_peak_rss_mb(), 2),
        "detail": {
            "jacobian": rj if isinstance(rj, dict) else {"n": len(rj) if hasattr(rj, "__len__") else -1},
            "observability": ro if isinstance(ro, dict) else {"n": len(ro) if hasattr(ro, "__len__") else -1},
            "gt_objective": rg if isinstance(rg, dict) else {"n": len(rg) if hasattr(rg, "__len__") else -1},
            "profile": rp if isinstance(rp, dict) else {"n": len(rp) if hasattr(rp, "__len__") else -1},
        },
    }
    if save_meta:
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        meta_p.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta


def _run_sens(out_dir: Path, resume: bool, save_meta: bool = True) -> dict[str, Any]:
    meta_p = CACHE_DIR / "part_sens_meta.json"
    if save_meta and resume and (out_dir / "seq04_numerical_sensitivity.csv").is_file() and meta_p.is_file():
        return json.loads(meta_p.read_text(encoding="utf-8"))
    from exp112_objective_and_num import run_seq04_numerical_sensitivity

    t0 = time.perf_counter()
    rs = run_seq04_numerical_sensitivity(out_path=out_dir / "seq04_numerical_sensitivity.csv")
    dt = time.perf_counter() - t0
    meta = {
        "part": "sens",
        "wall_s": round(dt, 3),
        "peak_rss_mb": round(_peak_rss_mb(), 2),
        "detail": rs if isinstance(rs, dict) else {"n": len(rs) if hasattr(rs, "__len__") else -1},
    }
    if save_meta:
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        meta_p.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta


def _dispatch_part(part: str, seqs: list[str], profile_seqs: list[str], out_dir: Path, resume: bool, include_pool: bool, save_meta: bool = True) -> dict[str, Any]:
    if part == "edge":
        return _run_edge(seqs, out_dir, resume, save_meta=save_meta)
    if part == "corr":
        return _run_corr(seqs, out_dir, resume, save_meta=save_meta)
    if part == "calib":
        return _run_calib(seqs, out_dir, resume, include_pool, save_meta=save_meta)
    if part == "obj":
        return _run_obj(seqs, profile_seqs, out_dir, resume, save_meta=save_meta)
    if part == "sens":
        return _run_sens(out_dir, resume, save_meta=save_meta)
    raise ValueError(f"Unknown part: {part!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description="SPADE-EXP-112 reproducible runner")
    ap.add_argument("--pilot", action="store_true", help="Run pilot on Seq 02 and Seq 04 (skip natural pool)")
    ap.add_argument("--only-part", type=str, default=",".join(ALL_PARTS), help="Comma-separated subset of edge,corr,calib,obj,sens")
    ap.add_argument("--seqs", type=str, default="", help="Comma-separated sequence IDs (default: all 11, or 02,04 in --pilot)")
    ap.add_argument("--workers", type=int, default=1, help="Parallel worker processes across parts (1..4)")
    ap.add_argument("--resume", action="store_true", help="Skip parts whose outputs and cache meta already exist")
    ap.add_argument("--skip-pool", action="store_true", help="Skip EXP-109/110/111 natural X_c3 pool replay")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR), help="Output directory")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    parts = [p.strip() for p in args.only_part.split(",") if p.strip()]
    for p in parts:
        if p not in ALL_PARTS:
            ap.error(f"Invalid part {p!r}; expected subset of {ALL_PARTS}")

    if args.pilot:
        seqs = ["02", "04"] if not args.seqs else [s.strip() for s in args.seqs.split(",") if s.strip()]
        profile_seqs = [s for s in ("02", "04") if s in seqs]
        include_pool = False
    else:
        seqs = list(ALL_SEQS) if not args.seqs else [s.strip() for s in args.seqs.split(",") if s.strip()]
        profile_seqs = [s for s in PRIORITY_SEQS if s in seqs]
        include_pool = not args.skip_pool

    swap_start = _read_swap_mb()
    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    n_workers = max(1, min(int(args.workers), 4, len(parts)))

    save_meta = (not args.pilot) and (out_dir == OUT_DIR) and (not args.seqs)
    if n_workers == 1 or len(parts) == 1:
        for p in parts:
            print(f"[EXP-112] Running part={p} seqs={seqs} ...", flush=True)
            results[p] = _dispatch_part(p, seqs, profile_seqs, out_dir, args.resume, include_pool, save_meta=save_meta)
            print(f"[EXP-112] Finished part={p} in {results[p]['wall_s']:.2f}s (rss={results[p]['peak_rss_mb']:.1f} MB)", flush=True)
    else:
        with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = {
                ex.submit(_dispatch_part, p, seqs, profile_seqs, out_dir, args.resume, include_pool, save_meta): p
                for p in parts
            }
            for fut in cf.as_completed(futs):
                p = futs[fut]
                results[p] = fut.result()
                print(f"[EXP-112] Finished part={p} in {results[p]['wall_s']:.2f}s (rss={results[p]['peak_rss_mb']:.1f} MB)", flush=True)

    wall_s = time.perf_counter() - t0
    swap_end = _read_swap_mb()
    peak_rss_mb = max([_peak_rss_mb()] + [float(r.get("peak_rss_mb", 0.0)) for r in results.values()])

    # Write per-invocation runtime metadata
    tag = "pilot" if args.pilot else "_".join(parts)
    rt_payload = {
        "experiment": "SPADE-EXP-112",
        "config_version": CONFIG_VERSION,
        "config_hash": CONFIG_HASH,
        "tag": tag,
        "pilot": bool(args.pilot),
        "parts": parts,
        "seqs": seqs,
        "profile_seqs": profile_seqs,
        "include_pool": include_pool,
        "workers": n_workers,
        "resume": bool(args.resume),
        "wall_s": round(wall_s, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "swap_start": swap_start,
        "swap_end": swap_end,
        "part_results": results,
    }
    rt_cache_p = CACHE_DIR / f"runtime_{tag}.json"
    rt_cache_p.write_text(json.dumps(rt_payload, indent=2, default=str), encoding="utf-8")

    # Merge runtime_summary.json across completed full (non-pilot) parts
    if not args.pilot and out_dir == OUT_DIR:
        merged_parts: dict[str, Any] = {}
        for p in ALL_PARTS:
            mp = CACHE_DIR / f"part_{p}_meta.json"
            if mp.is_file():
                merged_parts[p] = json.loads(mp.read_text(encoding="utf-8"))
        summary_peak = max([float(v.get("peak_rss_mb", 0.0)) for v in merged_parts.values()] + [0.0])
        summary_wall_sum = round(sum(float(v.get("wall_s", 0.0)) for v in merged_parts.values()), 3)
        rs_payload = {
            "experiment": "SPADE-EXP-112",
            "config_version": CONFIG_VERSION,
            "config_hash": CONFIG_HASH,
            "all_parts_present": all(p in merged_parts for p in ALL_PARTS),
            "total_part_wall_sum_s": summary_wall_sum,
            "max_part_peak_rss_mb": round(summary_peak, 2),
            "swap_end": swap_end,
            "parts": merged_parts,
        }
        (out_dir / "runtime_summary.json").write_text(
            json.dumps(rs_payload, indent=2, default=str) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
