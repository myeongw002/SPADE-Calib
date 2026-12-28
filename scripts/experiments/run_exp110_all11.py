#!/usr/bin/env python3
"""SPADE-EXP-110 parallel experiment runner (All-11 E2_PGO_WIN + Seq 04 E3_PGO_SEG).

Features:
  - LPT bundle ordering (longest sequences first); each worker loads one (seq, cond)
    bundle once and runs requested methods sequentially from identical X_pre.
  - Atomic per-(seq, cond, method) JSON checkpoints with config_hash + config_version
    validation for safe --resume / --overwrite.
  - Zero concurrent CSV appends: parent merges all results atomically at the end.
  - Dynamic worker recommendation from physical cores and available RAM.
  - Single-thread BLAS/OMP env vars set prior to importing NumPy/SciPy.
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
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp110_common import (
    CACHE_DIR,
    CONFIG_VERSION,
    EXP107_CACHE,
    LPT_SEQ_ORDER,
    METHODS,
    OUT_DIR,
    get_config_dict,
    get_config_hash,
)
from exp110_evaluation import (
    compute_overall_table,
    compute_paired_comparisons,
    extract_dt6_diag_fields,
)
from exp110_runtime import (
    atomic_write_csv,
    atomic_write_json,
    get_self_rss_mb,
    probe_system_resources,
    read_json_safe,
    recommend_workers,
)

EXP106_CALIB_CSV = ROOT / "results/exp106_pgo_segment_planes_20261228/calibration_per_seq.csv"
PILOT_BUNDLES: tuple[tuple[str, str], ...] = (
    ("04", "E2_PGO_WIN"),
    ("06", "E2_PGO_WIN"),
    ("04", "E3_PGO_SEG"),
)


def _find_exp106_calib_csv() -> Path | None:
    if EXP106_CALIB_CSV.is_file():
        return EXP106_CALIB_CSV
    matches = sorted(ROOT.glob("results/exp106*/calibration_per_seq.csv"))
    return matches[0] if matches else None


def load_exp106_reference() -> dict[tuple[str, str], dict[str, str]]:
    p = _find_exp106_calib_csv()
    if p is None:
        return {}
    with p.open("r", encoding="utf-8", newline="") as f:
        return {(r["seq"], r["cond"]): r for r in csv.DictReader(f)}


def ckpt_dir_path(cache_dir: Path = CACHE_DIR) -> Path:
    return cache_dir / "ckpt"


def run_ckpt_path(ckpt_dir: Path, seq: str, cond: str, method: str) -> Path:
    return ckpt_dir / f"run_seq_{seq}_{cond}_{method}.json"


def fixed_ckpt_path(ckpt_dir: Path, seq: str, cond: str) -> Path:
    return ckpt_dir / f"fixed_seq_{seq}_{cond}.json"


def is_valid_run_checkpoint(
    data: dict[str, Any] | None,
    expected_hash: str,
    expected_version: str = CONFIG_VERSION,
) -> bool:
    if not isinstance(data, dict):
        return False
    return (
        data.get("config_hash") == expected_hash
        and data.get("config_version") == expected_version
        and isinstance(data.get("calib_row"), dict)
        and isinstance(data.get("iter_rows"), list)
        and isinstance(data.get("obs_rows"), list)
        and isinstance(data.get("corr_rows"), list)
        and isinstance(data.get("rt_row"), dict)
    )


def is_valid_fixed_checkpoint(
    data: dict[str, Any] | None,
    expected_hash: str,
    required_methods: tuple[str, ...] | list[str],
    expected_version: str = CONFIG_VERSION,
) -> bool:
    if not isinstance(data, dict):
        return False
    if data.get("config_hash") != expected_hash or data.get("config_version") != expected_version:
        return False
    if not isinstance(data.get("fixed_rows"), list) or not isinstance(data.get("seq04_group_rows"), list):
        return False
    cached_methods = set(data.get("methods", []))
    return set(required_methods).issubset(cached_methods)


def _lpt_sort_bundles(bundles: list[tuple[str, str]]) -> list[tuple[str, str]]:
    rank = {s: i for i, s in enumerate(LPT_SEQ_ORDER)}
    cond_rank = {"E2_PGO_WIN": 0, "E3_PGO_SEG": 1}
    return sorted(bundles, key=lambda sc: (rank.get(sc[0], 999), sc[0], cond_rank.get(sc[1], 9)))


def build_bundle_list(
    *,
    seqs: list[str] | None,
    include_04_e3: bool,
    pilot: bool,
) -> list[tuple[str, str]]:
    if pilot:
        return _lpt_sort_bundles(list(PILOT_BUNDLES))
    if seqs:
        uniq = list(dict.fromkeys(str(s).zfill(2) for s in seqs))
        bundles = [(s, "E2_PGO_WIN") for s in uniq]
        if include_04_e3 and ("04", "E3_PGO_SEG") not in bundles:
            bundles.append(("04", "E3_PGO_SEG"))
        return _lpt_sort_bundles(bundles)
    # Default: all 11 E2_PGO_WIN + Seq 04 E3_PGO_SEG (12 bundles × 5 methods = 60 runs)
    bundles = [(s, "E2_PGO_WIN") for s in LPT_SEQ_ORDER]
    bundles.append(("04", "E3_PGO_SEG"))
    return _lpt_sort_bundles(bundles)


def _mat4_to_compact_json(M: np.ndarray) -> str:
    return json.dumps([[round(float(v), 6) for v in row] for row in M], separators=(",", ":"))


def _run_bundle_worker(spec: dict[str, Any]) -> dict[str, Any]:
    """Worker: load one (seq, cond) bundle once, execute missing methods + fixed-state audit."""
    seq: str = spec["seq"]
    cond: str = spec["cond"]
    methods: tuple[str, ...] = tuple(spec["methods"])
    cfg_hash: str = spec["config_hash"]
    cfg_ver: str = spec["config_version"]
    ckpt_dir = Path(spec["ckpt_dir"])
    resume: bool = bool(spec["resume"])
    overwrite: bool = bool(spec["overwrite"])
    skip_fixed_state: bool = bool(spec["skip_fixed_state"])
    assert_m0_reg: bool = bool(spec["assert_m0_reg"])
    exp106_ref: dict[str, str] | None = spec.get("exp106_ref")

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    use_cache = resume and (not overwrite)

    cached_runs: dict[str, dict[str, Any]] = {}
    missing_methods: list[str] = []
    for m in methods:
        cp = run_ckpt_path(ckpt_dir, seq, cond, m)
        data = read_json_safe(cp) if use_cache else None
        if use_cache and is_valid_run_checkpoint(data, cfg_hash, cfg_ver):
            cached_runs[m] = data  # type: ignore[assignment]
        else:
            missing_methods.append(m)

    fp = fixed_ckpt_path(ckpt_dir, seq, cond)
    need_fixed = not skip_fixed_state
    cached_fixed: dict[str, Any] | None = None
    if need_fixed and use_cache:
        fdata = read_json_safe(fp)
        if is_valid_fixed_checkpoint(fdata, cfg_hash, methods, cfg_ver):
            cached_fixed = fdata
            need_fixed = False

    if not missing_methods and not need_fixed:
        return {
            "seq": seq,
            "cond": cond,
            "from_cache_methods": list(methods),
            "runs": [cached_runs[m] for m in methods],
            "fixed_rows": cached_fixed["fixed_rows"] if cached_fixed else [],
            "seq04_group_rows": cached_fixed["seq04_group_rows"] if cached_fixed else [],
            "worker_peak_rss_mb": round(get_self_rss_mb(), 2),
        }

    # Heavy imports strictly inside worker when work is actually needed
    from eval_p1_ablation_all11 import pack_eval, solve_dt_refine_v2
    from exp110_common import load_sequence_bundle
    from exp110_solver import run_fixed_state_audit, solve_p2plane_exp110

    t_load0 = time.perf_counter()
    bundle = load_sequence_bundle(
        seq,
        cond,
        attach_patches=True,
        attach_obs_rays=True,
        attach_dt=bool(missing_methods),
    )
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

    runs_out: list[dict[str, Any]] = []
    for m in methods:
        if m in cached_runs:
            runs_out.append(cached_runs[m])
            continue

        tm0 = time.perf_counter()
        X_c3, c3_res = solve_p2plane_exp110(
            X_pre.copy(),
            active,
            cl_per_win,
            method=m,
            X_gt=X_gt,
        )
        t_c3_wall = time.perf_counter() - tm0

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
        dt_fields = extract_dt6_diag_fields(dt_dg)
        c3_dg = c3_res["c3_diag"]

        dc3_ref: float | str = ""
        ddt_ref: float | str = ""
        deg_ok: int | str = ""
        if m == "M0_LEGACY" and exp106_ref:
            dc3_val = abs(float(ev_c3["t_cm"]) - float(exp106_ref["c3_t_cm"]))
            ddt_val = abs(float(ev_dt["t_cm"]) - float(exp106_ref["dt_t_cm"]))
            deg_match = str(bool(c3_dg["degenerate"])) == str(exp106_ref["c3_deg"])
            dc3_ref = round(dc3_val, 5)
            ddt_ref = round(ddt_val, 5)
            deg_ok = int(deg_match)
            if assert_m0_reg:
                assert dc3_val <= 0.02 and ddt_val <= 0.10 and deg_match, (
                    f"M0_LEGACY REGRESSION FAIL Seq {seq} {cond}: "
                    f"dc3={dc3_val:.5f} ddt={ddt_val:.5f} deg_match={deg_match}"
                )

        calib_row: dict[str, Any] = {
            "seq": seq,
            "cond": cond,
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
            "c3_deg": int(bool(c3_dg["degenerate"])),
            "c3_obs_dim": int(c3_dg["obs_dim"]),
            "c3_n_final": int(c3_dg["n_total"]),
            "dt_t_cm": ev_dt["t_cm"],
            "dt_r_deg": ev_dt["r_deg"],
            "dt_tx_cm": ev_dt["xyz_cm"][0],
            "dt_ty_cm": ev_dt["xyz_cm"][1],
            "dt_tz_cm": ev_dt["xyz_cm"][2],
            "joint_ok": int(float(ev_dt["t_cm"]) < 5.0 and float(ev_dt["r_deg"]) < 0.2),
            **dt_fields,
            "a0_d_c3_vs_106_cm": dc3_ref,
            "a0_d_dt_vs_106_cm": ddt_ref,
            "a0_deg_match": deg_ok,
            "X_he": x_he_json,
            "X_pre": x_pre_json,
        }

        iter_rows = [{"seq": seq, "cond": cond, **r} for r in c3_res["iter_trace"]]
        obs_rows = [{"seq": seq, "cond": cond, **r} for r in c3_res["obs_summary"]]
        corr_rows = [{"seq": seq, "cond": cond, **r} for r in c3_res["corr_per_iter"]]
        rt_row = {
            "seq": seq,
            "cond": cond,
            "method": m,
            "t_cache_prep_s": round(t_prep_s, 3),
            "t_cand_search_s": c3_res["t_cand_search_s"],
            "t_match_select_s": c3_res["t_match_select_s"],
            "t_opt_solve_s": c3_res["t_opt_solve_s"],
            "t_c3_total_s": round(t_c3_wall, 3),
            "t_dt6_s": round(t_dt, 3),
            "worker_peak_rss_mb": round(get_self_rss_mb(), 2),
        }

        payload = {
            "config_hash": cfg_hash,
            "config_version": cfg_ver,
            "seq": seq,
            "cond": cond,
            "method": m,
            "calib_row": calib_row,
            "iter_rows": iter_rows,
            "obs_rows": obs_rows,
            "corr_rows": corr_rows,
            "rt_row": rt_row,
            "X_he_4x4": X_he.tolist(),
            "X_pre_4x4": X_pre.tolist(),
            "X_c3_4x4": X_c3.tolist(),
            "X_dt_4x4": X_dt.tolist(),
            "c3_diag": c3_dg,
            "dt_diag": dt_dg,
        }
        atomic_write_json(run_ckpt_path(ckpt_dir, seq, cond, m), payload)
        runs_out.append(payload)

    fixed_rows: list[dict[str, Any]] = []
    seq04_group_rows: list[dict[str, Any]] = []
    if cached_fixed is not None:
        fixed_rows = cached_fixed["fixed_rows"]
        seq04_group_rows = cached_fixed["seq04_group_rows"]
    elif need_fixed:
        z107_path = EXP107_CACHE / f"diag_seq_{seq}_{cond}.npz"
        if z107_path.is_file():
            z107 = np.load(z107_path)
            fixed_rows, seq04_group_rows = run_fixed_state_audit(
                seq,
                cond,
                active,
                cl_per_win,
                z107,
                X_gt,
                iters=(0, 1, 3, 5),
                methods=methods,
            )
            atomic_write_json(
                fp,
                {
                    "config_hash": cfg_hash,
                    "config_version": cfg_ver,
                    "seq": seq,
                    "cond": cond,
                    "methods": list(methods),
                    "fixed_rows": fixed_rows,
                    "seq04_group_rows": seq04_group_rows,
                },
            )

    parts = [
        f"{r['method'][:2]}:{r['calib_row']['c3_t_cm']:.2f}->{r['calib_row']['dt_t_cm']:.2f}cm"
        f"({r['calib_row']['dt_r_deg']:.3f}d)"
        for r in runs_out
    ]
    print(
        f"[Seq {seq} {cond}] " + " | ".join(parts)
        + f" (prep={t_prep_s:.1f}s, rss={get_self_rss_mb():.0f}MB, cached={len(cached_runs)})",
        flush=True,
    )

    return {
        "seq": seq,
        "cond": cond,
        "from_cache_methods": sorted(cached_runs.keys()),
        "runs": runs_out,
        "fixed_rows": fixed_rows,
        "seq04_group_rows": seq04_group_rows,
        "worker_peak_rss_mb": round(get_self_rss_mb(), 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SPADE-EXP-110 parallel experiment runner")
    parser.add_argument("--seqs", nargs="+", default=None, help="Sequence IDs (e.g. 00 04 06)")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), help="Matcher methods to run")
    parser.add_argument("--include-04-e3", action="store_true", help="Include Seq 04 E3_PGO_SEG with --seqs")
    parser.add_argument("--pilot", action="store_true", help="Run pilot (04 E2, 06 E2, 04 E3 × M0..M4)")
    parser.add_argument("--workers", type=int, default=0, help="Worker count (0 = auto recommend)")
    parser.add_argument("--resume", action="store_true", help="Resume from valid matching checkpoints")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing checkpoints")
    parser.add_argument("--dry-run", action="store_true", help="Print planned tasks and exit 0")
    parser.add_argument("--skip-fixed-state", action="store_true", help="Skip fixed-state audit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    methods = tuple(args.methods)
    for m in methods:
        if m not in METHODS:
            raise ValueError(f"Unknown method={m!r}; valid={METHODS}")

    bundles = build_bundle_list(
        seqs=args.seqs,
        include_04_e3=bool(args.include_04_e3),
        pilot=bool(args.pilot),
    )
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
            f"[DRY-RUN] SPADE-EXP-110 | config_version={CONFIG_VERSION} config_hash={cfg_hash} "
            f"| bundles={len(bundles)} methods={len(methods)} total_runs={total_runs} "
            f"| workers={workers} (phys={res_start['phys_cores']}, avail_ram_mb={res_start['avail_ram_mb']})"
        )
        print(f"  ckpt_dir={ckpt_dir}")
        print(f"  out_dir={OUT_DIR}")
        idx = 1
        for seq, cond in bundles:
            for m in methods:
                print(f"  [{idx:02d}/{total_runs:02d}] seq={seq} cond={cond} method={m}")
                idx += 1
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp106_ref_map = load_exp106_reference()

    specs = [
        {
            "seq": seq,
            "cond": cond,
            "methods": list(methods),
            "config_hash": cfg_hash,
            "config_version": CONFIG_VERSION,
            "ckpt_dir": str(ckpt_dir),
            "resume": bool(args.resume),
            "overwrite": bool(args.overwrite),
            "skip_fixed_state": bool(args.skip_fixed_state),
            "assert_m0_reg": bool(args.pilot),
            "exp106_ref": exp106_ref_map.get((seq, cond)),
        }
        for seq, cond in bundles
    ]

    if workers <= 1 or len(specs) <= 1:
        results = [_run_bundle_worker(sp) for sp in specs]
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_bundle_worker, sp) for sp in specs]
            results = [fut.result() for fut in futs]

    # Deterministic merge ordering (E2_PGO_WIN by seq, then E3_PGO_SEG by seq)
    cond_order = {"E2_PGO_WIN": 0, "E3_PGO_SEG": 1}
    results_sorted = sorted(results, key=lambda r: (cond_order.get(r["cond"], 9), r["seq"]))

    calib_all: list[dict[str, Any]] = []
    iter_all: list[dict[str, Any]] = []
    obs_all: list[dict[str, Any]] = []
    corr_all: list[dict[str, Any]] = []
    rt_all: list[dict[str, Any]] = []
    fixed_all: list[dict[str, Any]] = []
    seq04_all: list[dict[str, Any]] = []

    for r in results_sorted:
        for run in r["runs"]:
            calib_all.append(run["calib_row"])
            iter_all.extend(run["iter_rows"])
            obs_all.extend(run["obs_rows"])
            corr_all.extend(run["corr_rows"])
            rt_all.append(run["rt_row"])
        fixed_all.extend(r["fixed_rows"])
        seq04_all.extend(r["seq04_group_rows"])

    calib_e2 = [r for r in calib_all if r["cond"] == "E2_PGO_WIN"]
    overall = compute_overall_table(calib_e2, methods=methods) if calib_e2 else []
    paired = compute_paired_comparisons(calib_e2) if calib_e2 else []

    atomic_write_csv(OUT_DIR / "calibration_per_condition.csv", calib_all)
    atomic_write_csv(OUT_DIR / "iteration_trace.csv", iter_all)
    atomic_write_csv(OUT_DIR / "observability_summary.csv", obs_all)
    atomic_write_csv(OUT_DIR / "correspondence_per_iteration.csv", corr_all)
    atomic_write_csv(OUT_DIR / "fixed_state_correspondence.csv", fixed_all)
    atomic_write_csv(OUT_DIR / "seq04_e3_stress_test.csv", seq04_all)
    atomic_write_csv(OUT_DIR / "paired_comparison.csv", paired)
    atomic_write_csv(OUT_DIR / "runtime.csv", rt_all)

    m0_reg = [
        {
            "seq": r["seq"],
            "cond": r["cond"],
            "a0_d_c3_vs_106_cm": r["a0_d_c3_vs_106_cm"],
            "a0_d_dt_vs_106_cm": r["a0_d_dt_vs_106_cm"],
            "a0_deg_match": r["a0_deg_match"],
        }
        for r in calib_all
        if r["method"] == "M0_LEGACY"
    ]
    res_end = probe_system_resources(CACHE_DIR)
    elapsed_s = round(time.perf_counter() - t0, 2)

    meta = {
        "experiment": "SPADE-EXP-110",
        "config_version": CONFIG_VERSION,
        "config_hash": cfg_hash,
        "config": cfg_dict,
        "pilot": bool(args.pilot),
        "resume": bool(args.resume),
        "overwrite": bool(args.overwrite),
        "skip_fixed_state": bool(args.skip_fixed_state),
        "workers_used": workers,
        "n_bundles": len(bundles),
        "n_runs": total_runs,
        "methods": list(methods),
        "bundles": [{"seq": s, "cond": c} for s, c in bundles],
        "elapsed_s": elapsed_s,
        "resources_start": res_start,
        "resources_end": res_end,
        "m0_regression_summary": m0_reg,
        "overall_table": overall,
    }
    atomic_write_json(OUT_DIR / "runner_meta.json", meta)

    tag = "PILOT" if args.pilot else "ALL11"
    print(f"\n[EXP-110 {tag} DONE] {len(calib_all)} runs in {elapsed_s:.1f}s | out={OUT_DIR}", flush=True)
    for r in overall:
        if r["subset"] == "All_11":
            print(
                f"  {r['method']:16s} | C3={r['c3_mean_t_cm']:.3f}cm | "
                f"DT={r['dt_mean_t_cm']:.3f} (med {r['dt_med_t_cm']:.3f}, max {r['dt_max_t_cm']:.2f}) / "
                f"{r['dt_mean_r_deg']:.4f}d | <5={r['lt_5cm']} J={r['joint_ok']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
