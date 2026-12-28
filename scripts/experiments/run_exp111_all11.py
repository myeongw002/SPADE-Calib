#!/usr/bin/env python3
"""SPADE-EXP-111 parallel experiment runner.

Default matrix: 13 (seq, cond, matcher) bundles x 5 robust methods (R0..R4) = 65 runs:
  - 11 x E2_PGO_WIN / M0_LEGACY (LPT_SEQ_ORDER)
  - 04 E2_PGO_WIN / M3_FINITE_PATCH
  - 04 E3_PGO_SEG / M0_LEGACY

Pilot matrix (--pilot): 7 bundles x 5 robust methods (R0..R4) = 35 runs:
  - 01, 02, 04, 06, 07 E2_PGO_WIN / M0_LEGACY
  - 04 E2_PGO_WIN / M3_FINITE_PATCH
  - 04 E3_PGO_SEG / M0_LEGACY

Features:
  - Single-thread BLAS/OMP env vars set prior to importing NumPy/SciPy.
  - Lazy import of solve_p2plane_robust (exp111_robust_solver) so --dry-run and
    unit tests run standalone.
  - Strict GT-free solver contract: X_gt is NEVER passed into solve_p2plane_robust.
  - Atomic per-(seq, cond, matcher, method) JSON checkpoints with config_hash and
    config_version validation for safe --resume / --overwrite.
  - Zero concurrent CSV appends: parent merges all tables atomically at the end.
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
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp110_runtime import (
    atomic_write_csv,
    atomic_write_json,
    get_self_rss_mb,
    probe_system_resources,
    read_json_safe,
    recommend_workers,
)
from exp111_common import (
    CACHE_DIR,
    CONFIG_VERSION,
    LPT_SEQ_ORDER,
    OUT_DIR,
    REGRESSION_TARGETS,
    ROBUST_METHODS,
    get_config_dict,
    get_config_hash,
)
from exp111_evaluation import (
    compute_dt_init_median_px,
    compute_overall_table,
    compute_paired_comparisons,
    pack_dt_audit,
)

PILOT_BUNDLES: tuple[tuple[str, str, str], ...] = (
    ("01", "E2_PGO_WIN", "M0_LEGACY"),
    ("02", "E2_PGO_WIN", "M0_LEGACY"),
    ("04", "E2_PGO_WIN", "M0_LEGACY"),
    ("06", "E2_PGO_WIN", "M0_LEGACY"),
    ("07", "E2_PGO_WIN", "M0_LEGACY"),
    ("04", "E2_PGO_WIN", "M3_FINITE_PATCH"),
    ("04", "E3_PGO_SEG", "M0_LEGACY"),
)

STRESS_BUNDLES: tuple[tuple[str, str, str], ...] = (
    ("04", "E2_PGO_WIN", "M0_LEGACY"),
    ("04", "E2_PGO_WIN", "M3_FINITE_PATCH"),
    ("04", "E3_PGO_SEG", "M0_LEGACY"),
)
STRESS_BUNDLE_SET: set[tuple[str, str, str]] = set(STRESS_BUNDLES)


def ckpt_dir_path(cache_dir: Path = CACHE_DIR) -> Path:
    return cache_dir / "ckpt"


def run_ckpt_path(ckpt_dir: Path, seq: str, cond: str, matcher: str, method: str) -> Path:
    return ckpt_dir / f"run_seq_{seq}_{cond}_{matcher}_{method}.json"


def is_valid_run_checkpoint(
    data: dict[str, Any] | None,
    expected_hash: str,
    expected_version: str = CONFIG_VERSION,
    *,
    expected_key: tuple[str, str, str, str] | None = None,
) -> bool:
    """Validate checkpoint schema, config_hash, config_version, and optional bundle/method key."""
    if not isinstance(data, dict):
        return False
    if data.get("config_hash") != expected_hash or data.get("config_version") != expected_version:
        return False
    if expected_key is not None:
        exp_seq, exp_cond, exp_matcher, exp_method = expected_key
        if (
            str(data.get("seq")) != exp_seq
            or str(data.get("cond")) != exp_cond
            or str(data.get("matcher")) != exp_matcher
            or str(data.get("method")) != exp_method
        ):
            return False
    return (
        isinstance(data.get("calib_row"), dict)
        and isinstance(data.get("iter_rows"), list)
        and isinstance(data.get("obs_rows"), list)
        and isinstance(data.get("rt_row"), dict)
        and isinstance(data.get("X_c3_4x4"), list)
        and isinstance(data.get("X_dt_4x4"), list)
        and isinstance(data.get("X_he_4x4"), list)
        and isinstance(data.get("X_pre_4x4"), list)
        and isinstance(data.get("pid_set_counts"), dict)
    )


def _lpt_sort_bundles(bundles: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    seq_rank = {s: i for i, s in enumerate(LPT_SEQ_ORDER)}
    cond_rank = {"E2_PGO_WIN": 0, "E3_PGO_SEG": 1}
    matcher_rank = {"M0_LEGACY": 0, "M3_FINITE_PATCH": 1, "M4_OBS_RAY": 2}
    return sorted(
        bundles,
        key=lambda scm: (
            seq_rank.get(scm[0], 999),
            scm[0],
            cond_rank.get(scm[1], 9),
            matcher_rank.get(scm[2], 9),
        ),
    )


def build_bundle_list(
    *,
    seqs: list[str] | None,
    pilot: bool,
) -> list[tuple[str, str, str]]:
    if pilot:
        return _lpt_sort_bundles(list(PILOT_BUNDLES))
    if seqs:
        uniq = list(dict.fromkeys(str(s).zfill(2) for s in seqs))
        bundles = [(s, "E2_PGO_WIN", "M0_LEGACY") for s in uniq]
        return _lpt_sort_bundles(bundles)
    # Default: 11 E2_PGO_WIN/M0_LEGACY + 04 E2_PGO_WIN/M3_FINITE_PATCH + 04 E3_PGO_SEG/M0_LEGACY
    bundles = [(s, "E2_PGO_WIN", "M0_LEGACY") for s in LPT_SEQ_ORDER]
    bundles.append(("04", "E2_PGO_WIN", "M3_FINITE_PATCH"))
    bundles.append(("04", "E3_PGO_SEG", "M0_LEGACY"))
    return _lpt_sort_bundles(bundles)


def _mat4_to_compact_json(M: np.ndarray) -> str:
    return json.dumps([[round(float(v), 6) for v in row] for row in M], separators=(",", ":"))


def _normalize_pid_sets(raw_pid_sets: Any) -> dict[int, set[Any]]:
    """Normalize solver pid_sets (dict[iter, iterable] or list[iterable]) to dict[int, set]."""
    out: dict[int, set[Any]] = {}
    if raw_pid_sets is None:
        return out
    items_iter: list[tuple[Any, Any]]
    if isinstance(raw_pid_sets, dict):
        items_iter = list(raw_pid_sets.items())
    elif isinstance(raw_pid_sets, (list, tuple)):
        items_iter = list(enumerate(raw_pid_sets))
    else:
        return out
    for k, vals in items_iter:
        try:
            it_idx = int(k)
        except (TypeError, ValueError):
            continue
        if vals is None:
            out[it_idx] = set()
        else:
            out[it_idx] = {tuple(x) if isinstance(x, (list, tuple)) else x for x in vals}
    return out


def _compute_pid_overlap_vs_r0(
    iter_rows: list[dict[str, Any]],
    pid_sets_m: dict[int, set[Any]],
    pid_sets_r0: dict[int, set[Any]] | None,
    method: str,
) -> None:
    """Attach per-iteration pid_overlap_with_r0 count/fraction fields in-place."""
    for row in iter_rows:
        it_val = int(row.get("iter", row.get("it", -1)))
        s_m = pid_sets_m.get(it_val)
        if method == "R0_BASELINE" and s_m is not None:
            n_m = len(s_m)
            row["pid_set_count"] = n_m
            row["pid_overlap_r0_cnt"] = n_m
            row["pid_overlap_r0_frac"] = 1.0 if n_m > 0 else 0.0
            row["pid_jaccard_r0"] = 1.0 if n_m > 0 else 0.0
            continue
        if s_m is None:
            row["pid_set_count"] = ""
            row["pid_overlap_r0_cnt"] = ""
            row["pid_overlap_r0_frac"] = ""
            row["pid_jaccard_r0"] = ""
            continue
        row["pid_set_count"] = len(s_m)
        if pid_sets_r0 is None or it_val not in pid_sets_r0:
            row["pid_overlap_r0_cnt"] = ""
            row["pid_overlap_r0_frac"] = ""
            row["pid_jaccard_r0"] = ""
            continue
        s_0 = pid_sets_r0[it_val]
        inter = len(s_m & s_0)
        union = len(s_m | s_0)
        row["pid_overlap_r0_cnt"] = inter
        row["pid_overlap_r0_frac"] = round(float(inter / len(s_0)), 5) if len(s_0) > 0 else 0.0
        row["pid_jaccard_r0"] = round(float(inter / union), 5) if union > 0 else 0.0


def _check_r0_regression(
    *,
    seq: str,
    cond: str,
    matcher: str,
    method: str,
    c3_t_cm: float,
    dt_t_cm: float,
    c3_n_final: int,
    c3_deg: int,
    assert_reg: bool,
) -> dict[str, Any]:
    ref = REGRESSION_TARGETS.get((seq, cond, matcher))
    if method != "R0_BASELINE" or ref is None:
        return {
            "r0_d_c3_cm": "",
            "r0_d_dt_cm": "",
            "r0_n_match": "",
            "r0_deg_match": "",
        }
    dc3 = abs(float(c3_t_cm) - float(ref["c3_t_cm"]))
    ddt = abs(float(dt_t_cm) - float(ref["dt_t_cm"]))
    n_match = int(c3_n_final) == int(ref["c3_n_final"])
    deg_match = int(c3_deg) == int(ref["c3_deg"])
    if assert_reg:
        assert dc3 <= 0.02 and ddt <= 0.10 and n_match and deg_match, (
            f"R0_BASELINE REGRESSION FAIL ({seq}, {cond}, {matcher}): "
            f"dc3={dc3:.5f} (<=0.02), ddt={ddt:.5f} (<=0.10), "
            f"n={c3_n_final} vs {ref['c3_n_final']} (match={n_match}), "
            f"deg={c3_deg} vs {ref['c3_deg']} (match={deg_match})"
        )
    return {
        "r0_d_c3_cm": round(dc3, 5),
        "r0_d_dt_cm": round(ddt, 5),
        "r0_n_match": int(n_match),
        "r0_deg_match": int(deg_match),
    }


def _enrich_iter_rows_with_gt(
    iter_rows: list[dict[str, Any]],
    X_gt: np.ndarray,
    pack_eval_fn: Any,
) -> None:
    """Post-hoc GT evaluation for any iter row that exposes an X_after pose."""
    for row in iter_rows:
        x_raw = row.pop("X_after_4x4", None)
        if x_raw is None:
            x_raw = row.pop("X_after", None)
        if x_raw is not None and (row.get("t_cm", "") == "" or row.get("r_deg", "") == ""):
            ev = pack_eval_fn(np.asarray(x_raw, dtype=np.float64), X_gt)
            row["t_cm"] = ev["t_cm"]
            row["r_deg"] = ev["r_deg"]
            row["tx_cm"] = ev["xyz_cm"][0]
            row["ty_cm"] = ev["xyz_cm"][1]
            row["tz_cm"] = ev["xyz_cm"][2]


def _run_bundle_worker(spec: dict[str, Any]) -> dict[str, Any]:
    """Worker: load one (seq, cond, matcher) bundle once, execute missing methods from fresh X_pre."""
    seq: str = spec["seq"]
    cond: str = spec["cond"]
    matcher: str = spec["matcher"]
    methods: tuple[str, ...] = tuple(spec["methods"])
    cfg_hash: str = spec["config_hash"]
    cfg_ver: str = spec["config_version"]
    ckpt_dir = Path(spec["ckpt_dir"])
    resume: bool = bool(spec["resume"])
    overwrite: bool = bool(spec["overwrite"])
    assert_r0_reg: bool = bool(spec["assert_r0_reg"])

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    use_cache = resume and (not overwrite)

    cached_runs: dict[str, dict[str, Any]] = {}
    missing_methods: list[str] = []
    for m in methods:
        cp = run_ckpt_path(ckpt_dir, seq, cond, matcher, m)
        data = read_json_safe(cp) if use_cache else None
        if use_cache and is_valid_run_checkpoint(
            data, cfg_hash, cfg_ver, expected_key=(seq, cond, matcher, m)
        ):
            if assert_r0_reg and m == "R0_BASELINE":
                cr = data["calib_row"]  # type: ignore[index]
                _check_r0_regression(
                    seq=seq,
                    cond=cond,
                    matcher=matcher,
                    method=m,
                    c3_t_cm=float(cr["c3_t_cm"]),
                    dt_t_cm=float(cr["dt_t_cm"]),
                    c3_n_final=int(cr["c3_n_final"]),
                    c3_deg=int(cr["c3_deg"]),
                    assert_reg=True,
                )
            cached_runs[m] = data  # type: ignore[assignment]
        else:
            missing_methods.append(m)

    if not missing_methods:
        return {
            "seq": seq,
            "cond": cond,
            "matcher": matcher,
            "from_cache_methods": list(methods),
            "runs": [cached_runs[m] for m in methods],
            "worker_peak_rss_mb": round(get_self_rss_mb(), 2),
        }

    # Heavy & lazy imports strictly inside worker when work is actually needed
    from eval_p1_ablation_all11 import pack_eval, solve_dt_refine_v2
    from exp111_common import load_exp111_bundle
    from exp111_robust_solver import solve_p2plane_robust

    t_load0 = time.perf_counter()
    bundle = load_exp111_bundle(seq, cond, matcher, attach_dt=True)
    t_prep_s = time.perf_counter() - t_load0

    X_he = np.asarray(bundle["X_he"], dtype=np.float64)
    X_pre = np.asarray(bundle["X_pre"], dtype=np.float64)
    X_gt = np.asarray(bundle["X_gt"], dtype=np.float64)
    active = bundle["active"]
    cl_per_win = bundle["cl_per_win"]
    K_dt = bundle["K_dt"]
    dt_frames = bundle["dt_frames"]

    ev_he = pack_eval(X_he, X_gt)
    ev_pre = pack_eval(X_pre, X_gt)
    x_he_json = _mat4_to_compact_json(X_he)
    x_pre_json = _mat4_to_compact_json(X_pre)

    # Keep R0 pid_sets in memory for overlap audit across methods on the same bundle
    r0_pid_sets: dict[int, set[Any]] | None = None
    runs_out: list[dict[str, Any]] = []
    # Run R0_BASELINE first if present in missing_methods so r0_pid_sets is populated
    exec_order = sorted(missing_methods, key=lambda mm: (0 if mm == "R0_BASELINE" else 1, methods.index(mm)))
    new_runs: dict[str, dict[str, Any]] = {}

    for m in exec_order:
        tm0 = time.perf_counter()
        # Strict GT-free contract: NEVER pass X_gt into solve_p2plane_robust
        X_c3, c3_res = solve_p2plane_robust(
            X_pre.copy(),
            active,
            cl_per_win,
            robust_method=m,
            matcher=matcher,
        )
        t_c3_wall = time.perf_counter() - tm0

        dt_init_med_px = compute_dt_init_median_px(X_c3, dt_frames, K_dt)

        td0 = time.perf_counter()
        X_dt, dt_dg = solve_dt_refine_v2(
            X_c3,
            dt_frames,
            K_dt,
            rot_prior_deg=None,
            oob_penalty=True,
        )
        t_dt = time.perf_counter() - td0

        ev_c3 = pack_eval(X_c3, X_gt)
        ev_dt = pack_eval(X_dt, X_gt)
        dt_audit = pack_dt_audit(X_c3, X_dt, dt_dg, dt_init_med_px)
        c3_dg = c3_res["c3_diag"]
        c3_deg_int = int(bool(c3_dg["degenerate"]))
        c3_n_final = int(c3_dg["n_total"])

        reg_fields = _check_r0_regression(
            seq=seq,
            cond=cond,
            matcher=matcher,
            method=m,
            c3_t_cm=float(ev_c3["t_cm"]),
            dt_t_cm=float(ev_dt["t_cm"]),
            c3_n_final=c3_n_final,
            c3_deg=c3_deg_int,
            assert_reg=assert_r0_reg,
        )

        pid_sets_m = _normalize_pid_sets(c3_res.get("pid_sets"))
        if m == "R0_BASELINE" and pid_sets_m:
            r0_pid_sets = pid_sets_m
        pid_set_counts = {str(it): int(len(s)) for it, s in sorted(pid_sets_m.items())}

        raw_iter_rows = [dict(r) for r in c3_res.get("iter_trace", [])]
        _enrich_iter_rows_with_gt(raw_iter_rows, X_gt, pack_eval)
        _compute_pid_overlap_vs_r0(raw_iter_rows, pid_sets_m, r0_pid_sets, m)
        iter_rows = [
            {"seq": seq, "cond": cond, "matcher": matcher, "method": m, **r}
            for r in raw_iter_rows
        ]
        obs_rows = [
            {"seq": seq, "cond": cond, "matcher": matcher, "method": m, **dict(r)}
            for r in c3_res.get("obs_summary", c3_res.get("obs_rows", []))
        ]

        calib_row: dict[str, Any] = {
            "seq": seq,
            "cond": cond,
            "matcher": matcher,
            "method": m,
            "n_win_active": len(active),
            "n_clusters": int(bundle["n_clusters"]),
            "he_t_cm": ev_he["t_cm"],
            "he_r_deg": ev_he["r_deg"],
            "pre_t_cm": ev_pre["t_cm"],
            "pre_r_deg": ev_pre["r_deg"],
            "c3_t_cm": ev_c3["t_cm"],
            "c3_r_deg": ev_c3["r_deg"],
            "c3_tx_cm": ev_c3["xyz_cm"][0],
            "c3_ty_cm": ev_c3["xyz_cm"][1],
            "c3_tz_cm": ev_c3["xyz_cm"][2],
            "c3_status": str(c3_dg.get("status", "")),
            "c3_deg": c3_deg_int,
            "c3_obs_dim": int(c3_dg["obs_dim"]),
            "c3_n_final": c3_n_final,
            "dt_t_cm": ev_dt["t_cm"],
            "dt_r_deg": ev_dt["r_deg"],
            "dt_tx_cm": ev_dt["xyz_cm"][0],
            "dt_ty_cm": ev_dt["xyz_cm"][1],
            "dt_tz_cm": ev_dt["xyz_cm"][2],
            "joint_ok": int(float(ev_dt["t_cm"]) < 5.0 and float(ev_dt["r_deg"]) < 0.2),
            **dt_audit,
            **reg_fields,
            "X_he": x_he_json,
            "X_pre": x_pre_json,
        }

        rt_row = {
            "seq": seq,
            "cond": cond,
            "matcher": matcher,
            "method": m,
            "t_cache_prep_s": round(t_prep_s, 3),
            "t_cand_search_s": c3_res.get("t_cand_search_s", 0.0),
            "t_match_select_s": c3_res.get("t_match_select_s", 0.0),
            "t_opt_solve_s": c3_res.get("t_opt_solve_s", 0.0),
            "t_c3_total_s": round(t_c3_wall, 3),
            "t_dt6_s": round(t_dt, 3),
            "worker_peak_rss_mb": round(get_self_rss_mb(), 2),
        }

        payload = {
            "config_hash": cfg_hash,
            "config_version": cfg_ver,
            "seq": seq,
            "cond": cond,
            "matcher": matcher,
            "method": m,
            "calib_row": calib_row,
            "iter_rows": iter_rows,
            "obs_rows": obs_rows,
            "rt_row": rt_row,
            "X_c3_4x4": np.asarray(X_c3, dtype=np.float64).tolist(),
            "X_dt_4x4": np.asarray(X_dt, dtype=np.float64).tolist(),
            "X_he_4x4": X_he.tolist(),
            "X_pre_4x4": X_pre.tolist(),
            "pid_set_counts": pid_set_counts,
            "c3_diag": c3_dg,
            "dt_diag": dt_dg,
        }
        atomic_write_json(run_ckpt_path(ckpt_dir, seq, cond, matcher, m), payload)
        new_runs[m] = payload

    # Reconstruct runs in requested method order
    for m in methods:
        runs_out.append(cached_runs[m] if m in cached_runs else new_runs[m])

    parts = [
        f"{r['method'][:2]}:{r['calib_row']['c3_t_cm']:.2f}->{r['calib_row']['dt_t_cm']:.2f}cm"
        f"({r['calib_row']['dt_r_deg']:.3f}d)"
        for r in runs_out
    ]
    print(
        f"[Seq {seq} {cond} {matcher}] " + " | ".join(parts)
        + f" (prep={t_prep_s:.1f}s, rss={get_self_rss_mb():.0f}MB, cached={len(cached_runs)})",
        flush=True,
    )

    return {
        "seq": seq,
        "cond": cond,
        "matcher": matcher,
        "from_cache_methods": sorted(cached_runs.keys()),
        "runs": runs_out,
        "worker_peak_rss_mb": round(get_self_rss_mb(), 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SPADE-EXP-111 parallel experiment runner")
    parser.add_argument("--seqs", nargs="+", default=None, help="Sequence IDs (e.g. 00 04 06)")
    parser.add_argument("--methods", nargs="+", default=list(ROBUST_METHODS), help="Robust methods to run")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run pilot (01,02,04,06,07 E2 M0 + 04 E2 M3 + 04 E3 M0 x R0..R4 = 35 runs)",
    )
    parser.add_argument("--workers", type=int, default=0, help="Worker count (0 = auto recommend)")
    parser.add_argument("--resume", action="store_true", help="Resume from valid matching checkpoints")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing checkpoints")
    parser.add_argument("--dry-run", action="store_true", help="Print planned tasks and exit 0")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    methods = tuple(args.methods)
    for m in methods:
        if m not in ROBUST_METHODS:
            raise ValueError(f"Unknown method={m!r}; valid={ROBUST_METHODS}")

    bundles = build_bundle_list(seqs=args.seqs, pilot=bool(args.pilot))
    cfg_hash = get_config_hash()
    cfg_dict = get_config_dict()
    ckpt_dir = ckpt_dir_path(CACHE_DIR)
    res_start = probe_system_resources(CACHE_DIR)

    if args.workers and args.workers > 0:
        workers = min(int(args.workers), max(1, len(bundles)))
    else:
        avail_mb = float(res_start["avail_ram_mb"] or 4096.0)
        rec = recommend_workers(int(res_start["phys_cores"]), avail_mb, max_workers=11)
        workers = min(rec, max(1, len(bundles)))

    total_runs = len(bundles) * len(methods)

    if args.dry_run:
        print(
            f"[DRY-RUN] SPADE-EXP-111 | config_version={CONFIG_VERSION} config_hash={cfg_hash} "
            f"| bundles={len(bundles)} methods={len(methods)} total_runs={total_runs} "
            f"| workers={workers} (phys={res_start['phys_cores']}, avail_ram_mb={res_start['avail_ram_mb']})"
        )
        print(f"  ckpt_dir={ckpt_dir}")
        print(f"  out_dir={OUT_DIR}")
        idx = 1
        for seq, cond, matcher in bundles:
            for m in methods:
                print(f"  [{idx:02d}/{total_runs:02d}] seq={seq} cond={cond} matcher={matcher} method={m}")
                idx += 1
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        {
            "seq": seq,
            "cond": cond,
            "matcher": matcher,
            "methods": list(methods),
            "config_hash": cfg_hash,
            "config_version": CONFIG_VERSION,
            "ckpt_dir": str(ckpt_dir),
            "resume": bool(args.resume),
            "overwrite": bool(args.overwrite),
            "assert_r0_reg": bool(args.pilot),
        }
        for seq, cond, matcher in bundles
    ]

    if workers <= 1 or len(specs) <= 1:
        results = [_run_bundle_worker(sp) for sp in specs]
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_bundle_worker, sp) for sp in specs]
            results = [fut.result() for fut in futs]

    # Deterministic merge order: E2/M0 by seq, E2/M3 by seq, E3/M0 by seq
    cond_order = {"E2_PGO_WIN": 0, "E3_PGO_SEG": 1}
    matcher_order = {"M0_LEGACY": 0, "M3_FINITE_PATCH": 1, "M4_OBS_RAY": 2}
    results_sorted = sorted(
        results,
        key=lambda r: (cond_order.get(r["cond"], 9), matcher_order.get(r["matcher"], 9), r["seq"]),
    )

    calib_all: list[dict[str, Any]] = []
    iter_all: list[dict[str, Any]] = []
    obs_all: list[dict[str, Any]] = []
    rt_all: list[dict[str, Any]] = []

    for r in results_sorted:
        for run in r["runs"]:
            calib_all.append(run["calib_row"])
            iter_all.extend(run["iter_rows"])
            obs_all.extend(run["obs_rows"])
            rt_all.append(run["rt_row"])

    # Only E2_PGO_WIN / M0_LEGACY feeds All-11 overall & paired tables (avoid 04 M3 double-count)
    calib_e2_m0 = [
        r for r in calib_all if r["cond"] == "E2_PGO_WIN" and r["matcher"] == "M0_LEGACY"
    ]
    stress_rows = [
        r for r in calib_all if (r["seq"], r["cond"], r["matcher"]) in STRESS_BUNDLE_SET
    ]
    overall = compute_overall_table(calib_e2_m0, methods=methods) if calib_e2_m0 else []
    paired = compute_paired_comparisons(calib_e2_m0) if calib_e2_m0 else []

    atomic_write_csv(OUT_DIR / "calibration_per_condition.csv", calib_all)
    atomic_write_csv(OUT_DIR / "iteration_trace.csv", iter_all)
    atomic_write_csv(OUT_DIR / "stress_test.csv", stress_rows)
    atomic_write_csv(OUT_DIR / "paired_comparison.csv", paired)
    atomic_write_csv(OUT_DIR / "runtime.csv", rt_all)
    if obs_all:
        atomic_write_csv(OUT_DIR / "observability_summary.csv", obs_all)

    r0_reg = [
        {
            "seq": r["seq"],
            "cond": r["cond"],
            "matcher": r["matcher"],
            "r0_d_c3_cm": r["r0_d_c3_cm"],
            "r0_d_dt_cm": r["r0_d_dt_cm"],
            "r0_n_match": r["r0_n_match"],
            "r0_deg_match": r["r0_deg_match"],
        }
        for r in calib_all
        if r["method"] == "R0_BASELINE"
    ]
    res_end = probe_system_resources(CACHE_DIR)
    elapsed_s = round(time.perf_counter() - t0, 2)

    meta = {
        "experiment": "SPADE-EXP-111",
        "config_version": CONFIG_VERSION,
        "config_hash": cfg_hash,
        "config": cfg_dict,
        "pilot": bool(args.pilot),
        "resume": bool(args.resume),
        "overwrite": bool(args.overwrite),
        "workers_used": workers,
        "n_bundles": len(bundles),
        "n_runs": total_runs,
        "n_stress_rows": len(stress_rows),
        "n_iter_rows": len(iter_all),
        "methods": list(methods),
        "bundles": [{"seq": s, "cond": c, "matcher": mt} for s, c, mt in bundles],
        "elapsed_s": elapsed_s,
        "resources_start": res_start,
        "resources_end": res_end,
        "r0_regression_summary": r0_reg,
        "overall_table": overall,
    }
    atomic_write_json(OUT_DIR / "runner_meta.json", meta)

    tag = "PILOT" if args.pilot else "ALL11"
    print(f"\n[EXP-111 {tag} DONE] {len(calib_all)} runs in {elapsed_s:.1f}s | out={OUT_DIR}", flush=True)
    for r in overall:
        if r["subset"] == "All_11":
            print(
                f"  {r['method']:16s} | C3={r['c3_mean_t_cm']:.3f}cm | "
                f"DT={r['dt_mean_t_cm']:.3f} (med {r['dt_med_t_cm']:.3f}, max {r['dt_max_t_cm']:.2f}) / "
                f"{r['dt_mean_r_deg']:.4f}d | <5={r['dt_lt_5cm']} J={r['dt_joint_ok']} deg={r['n_deg']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
