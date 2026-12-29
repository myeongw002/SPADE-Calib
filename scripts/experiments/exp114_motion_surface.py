#!/usr/bin/env python3
"""SPADE-EXP-114 Agent A: Motion & Surface Ablation Initialization Builder.

Builds all 11 core EXP-114A initializations per KITTI sequence:
  - Fair Global HE (K=1) vs Multi-scale HE (K=adaptive) using identical metric pairs,
    ev, X0_t0, d.ss, d.hs, and w.model(...) (never reuses stale handeye.json).
  - 2x2 Surface Factorial on fixed E2_PGO_WIN LiDAR planes & windows:
      A4a_GLOBAL_SCALE_FIXED_WINDOWS (X_he_glob  + glob_items)
      A4b_GLOBAL_INIT_MULTI_SCALE    (X_he_glob  + multi_items)
      A5b_MULTI_INIT_GLOBAL_SCALE    (X_he_multi + glob_items)
      A5_MULTI_HE_SURFACE_DT         (X_he_multi + multi_items)
  - Additional required initializations:
      A0_GT_DT, A1_NOMINAL_N0_DT, A1b_NOMINAL_N0_SURFACE_DT,
      A2_GLOBAL_HE_DT, A3_MULTI_HE_DT, A6_MULTI_HE_GROUND_DT, A7_ROT_HE_ZERO_T_DT.

Saves atomically to INITS_CACHE_DIR / f"seq_{seq}_inits.json".
GT is strictly post-hoc (except explicit Oracle init A0_GT_DT).
Sets single-thread BLAS/OMP env vars prior to importing NumPy/SciPy.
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
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_normal_c2f_calib import attach_sfm_normals
from exp110_common import load_sequence_bundle
from exp111_robust_solver import solve_p2plane_robust
from exp114_common import (
    ALL_SEQS,
    CONFIG_HASH,
    CONFIG_VERSION,
    CORE_CONDITIONS,
    EXPERIMENT_ID,
    INITS_CACHE_DIR,
    KITTI_ROOT,
    N0_POSE,
    N1_STATUS,
    eval_pose_vs_gt,
    load_seq_base_meta,
    pose_distance_se3,
    pose_fingerprint,
    write_json_atomic,
)
from run_balm2_p2plane_calib import G64_PATTERN
from spade_calib.selection.metric_normalization import (
    estimate_pair_scales_mode,
    estimate_reference_scale,
    exact_within_dp_partition_with_ev,
    normalize_motion_pairs,
)
from spade_calib.selection.scale_segmentation import ScalePartition

FIXED_WINDOW_NOTE: str = "Retains Multi-scale segment window boundaries; not full segmentation removal"


def make_a7_rot_zero_t(X_he_multi: np.ndarray) -> np.ndarray:
    """Return 4x4 SE(3) with exact rotation from X_he_multi and zero translation."""
    X = np.asarray(X_he_multi, dtype=np.float64)
    if X.shape != (4, 4):
        raise ValueError(f"Expected 4x4 pose matrix, got {X.shape}")
    R = X[:3, :3].copy()
    det_r = float(np.linalg.det(R))
    if abs(det_r - 1.0) > 1e-6:
        raise ValueError(f"Expected proper rotation matrix (det=+1), got det={det_r:.6f}")
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R
    out[:3, 3] = 0.0
    return out


def rescale_items_to_global(
    items: list[dict[str, Any]],
    alpha_k: np.ndarray,
    s_glob: float,
) -> list[dict[str, Any]]:
    """Copy per-window items, rescale sfm_c from alpha_k[seg] to s_glob, and recompute normals.

    Preserves LiDAR geometry and KD-trees (`plane_c`, `plane_n`, `plane_grp`, `tree`,
    `raw_g_*`, `raw_obs_*`, `sfm_pid`) by reference without mutating input items.
    `sfm_w` is intentionally left untouched because M0_LEGACY consumes only `sfm_c`,
    `sfm_n`, and `sfm_has_n`.
    """
    alphas = np.asarray(alpha_k, dtype=np.float64)
    s_g = float(s_glob)
    if not np.isfinite(s_g) or s_g <= 0.0:
        raise ValueError(f"Invalid s_glob={s_glob!r}; expected finite positive float")

    out: list[dict[str, Any]] = []
    for it in items:
        seg_idx = int(it["seg"])
        a_seg = float(alphas[seg_idx])
        if not np.isfinite(a_seg) or a_seg <= 0.0:
            raise ValueError(f"Invalid alpha_k[{seg_idx}]={a_seg!r}")
        factor = s_g / a_seg
        new_it = dict(it)
        new_it["sfm_c"] = np.asarray(it["sfm_c"], dtype=np.float64).copy() * factor
        out.append(new_it)

    # Recompute local PCA normals/planarity on the rescaled SfM geometry.
    attach_sfm_normals(out)
    return out


def compact_c3_diag(c3_res: dict[str, Any] | None) -> dict[str, Any] | None:
    """Extract compact diagnostics from solve_p2plane_robust output."""
    if c3_res is None:
        return None
    cd = c3_res.get("c3_diag", {})
    trace = c3_res.get("iter_trace", [])
    opt_status: int | None = None
    if trace:
        raw_st = trace[-1].get("opt_status")
        if isinstance(raw_st, (int, np.integer)):
            opt_status = int(raw_st)
        elif isinstance(raw_st, str) and raw_st.lstrip("-").isdigit():
            opt_status = int(raw_st)
    return {
        "degenerate": bool(cd.get("degenerate", True)),
        "obs_dim": int(cd.get("obs_dim", 0)),
        "n_final": int(cd.get("n_total", 0)),
        "opt_status": opt_status,
        "status": str(cd.get("status", "UNKNOWN")),
        "opt_success": bool(cd.get("opt_success", False)),
        "used_6dof": bool(cd.get("used_6dof", False)),
        "iteration": int(cd.get("iteration", -1)),
    }


def _compute_global_and_multi_he(seq: str) -> dict[str, Any]:
    """Compute fair Global (K=1) and Multi-scale (K=adaptive) HE from identical metric inputs."""
    t_prep0 = time.perf_counter()
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI_ROOT,
        sfm=None,
        g16=None,
        g64=G64_PATTERN,
        only64=True,
        allow_clock_difference=True,
        lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64_raw = d.pairs["64"]
    n_frames = len(d.ids)
    max_k_cap = max(12, n_frames // 100)

    X0_nat = np.asarray(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"], dtype=np.float64)
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0

    ref = estimate_reference_scale(p64_raw, lidar_min_baseline_m=0.5)
    if not ref.valid:
        raise RuntimeError(f"s_ref failed on seq {seq}: {ref.failure_reason}")
    p64_metric = normalize_motion_pairs(p64_raw, ref.s_ref).pairs

    ev = estimate_pair_scales_mode(
        p64_metric,
        X0_t0,
        d.ss,
        mode="N3_METRIC_RELATIVE",
        s_ref=ref.s_ref,
        lidar_min_baseline_m=0.5,
    )
    he_prep_s = time.perf_counter() - t_prep0

    # Global HE (K=1)
    t_hg0 = time.perf_counter()
    part_glob = ScalePartition(boundaries=(0, n_frames))
    groups_glob = part_glob.groups(p64_metric)
    mask_glob = ev.valid & (groups_glob >= 0)
    fit_glob, _, _, _, _ = w.model(p64_metric, part_glob, mask_glob, mask_glob, mask_glob, X0_t0, ev, d.ss, d.hs)
    X_he_glob = np.asarray(fit_glob.T_camera_lidar, dtype=np.float64)
    s_glob = float(np.asarray(fit_glob.scales, dtype=np.float64)[0])
    he_glob_s = time.perf_counter() - t_hg0

    # Multi-scale HE (K=adaptive)
    t_hm0 = time.perf_counter()
    part_multi, _ = exact_within_dp_partition_with_ev(
        p64_metric,
        ev,
        n_frames,
        d.ss,
        lag=10,
        max_k_cap=max_k_cap,
        use_eff_bic=True,
    )
    groups_multi = part_multi.groups(p64_metric)
    mask_multi = ev.valid & (groups_multi >= 0)
    fit_multi, _, _, _, _ = w.model(p64_metric, part_multi, mask_multi, mask_multi, mask_multi, X0_t0, ev, d.ss, d.hs)
    X_he_multi = np.asarray(fit_multi.T_camera_lidar, dtype=np.float64)
    alpha_k = np.asarray(fit_multi.scales, dtype=np.float64)
    he_multi_s = time.perf_counter() - t_hm0

    return {
        "n_frames": int(n_frames),
        "s_ref": float(ref.s_ref),
        "X_he_glob": X_he_glob,
        "s_glob": s_glob,
        "n_pairs_glob": int(np.sum(mask_glob)),
        "X_he_multi": X_he_multi,
        "alpha_k": alpha_k,
        "boundaries": [int(b) for b in part_multi.boundaries],
        "n_segs": int(len(part_multi.boundaries) - 1),
        "n_pairs_multi": int(np.sum(mask_multi)),
        "he_prep_s": float(he_prep_s),
        "he_glob_s": float(he_glob_s),
        "he_multi_s": float(he_multi_s),
    }


def _pack_condition_entry(
    condition: str,
    *,
    init_ok: bool,
    X_init: np.ndarray | None,
    X_he: np.ndarray | None,
    X_pre: np.ndarray | None,
    X_gt: np.ndarray,
    runtime_s: dict[str, float],
    scale_info: dict[str, Any],
    c3_diag: dict[str, Any] | None = None,
    gnd_pre_meta: dict[str, Any] | None = None,
    is_oracle: bool = False,
    uses_multiscale_sfm: bool = False,
    uses_surface: bool = False,
    diagnostic_only: bool = False,
    fixed_window_note: str | None = None,
    n1_status: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    finite_ok = init_ok and (X_init is not None) and bool(np.all(np.isfinite(X_init)))
    entry: dict[str, Any] = {
        "condition": condition,
        "init_ok": bool(finite_ok),
        "is_oracle": bool(is_oracle),
        "uses_multiscale_sfm": bool(uses_multiscale_sfm),
        "uses_surface": bool(uses_surface),
        "diagnostic_only": bool(diagnostic_only),
        "fixed_window_note": fixed_window_note,
        "X_init_4x4": X_init.tolist() if finite_ok and X_init is not None else None,
        "X_he_4x4": X_he.tolist() if X_he is not None and np.all(np.isfinite(X_he)) else None,
        "X_pre_4x4": X_pre.tolist() if X_pre is not None and np.all(np.isfinite(X_pre)) else None,
        "runtime_s": {k: round(float(v), 5) for k, v in runtime_s.items()},
        "scale_info": scale_info,
        "gnd_pre_meta": gnd_pre_meta,
        "c3_diag": c3_diag,
        "eval_init": eval_pose_vs_gt(X_init, X_gt) if finite_ok and X_init is not None else None,
        "fp": pose_fingerprint(X_init) if finite_ok and X_init is not None else None,
        "error": error,
    }
    if n1_status is not None:
        entry["n1_status"] = n1_status
    return entry


def _run_surface_pipeline(
    X_he_in: np.ndarray,
    items: list[dict[str, Any]],
    cl_per_win: list[np.ndarray],
) -> tuple[bool, np.ndarray | None, np.ndarray | None, dict[str, Any] | None, dict[str, Any] | None, float, float, str | None]:
    """Run estimate_ground_offset_prealign -> solve_p2plane_robust(M0_LEGACY, R0_BASELINE).

    Catches runtime/numerical failures cleanly without GT repair.
    """
    gnd_pre_s = 0.0
    surface_s = 0.0
    X_pre: np.ndarray | None = None
    gnd_meta: dict[str, Any] | None = None
    try:
        t0 = time.perf_counter()
        X_pre_arr, gnd_meta = estimate_ground_offset_prealign(X_he_in, items)
        gnd_pre_s = time.perf_counter() - t0
        X_pre = np.asarray(X_pre_arr, dtype=np.float64)
        if not np.all(np.isfinite(X_pre)):
            return False, None, None, None, gnd_meta, gnd_pre_s, surface_s, "non_finite_X_pre"

        t1 = time.perf_counter()
        X_c3_arr, c3_res = solve_p2plane_robust(
            X_pre.copy(),
            items,
            cl_per_win,
            matcher="M0_LEGACY",
            robust_method="R0_BASELINE",
        )
        surface_s = time.perf_counter() - t1
        X_c3 = np.asarray(X_c3_arr, dtype=np.float64)
        c3_diag = compact_c3_diag(c3_res)
        if not np.all(np.isfinite(X_c3)):
            return False, X_pre, None, c3_diag, gnd_meta, gnd_pre_s, surface_s, "non_finite_X_c3"
        return True, X_pre, X_c3, c3_diag, gnd_meta, gnd_pre_s, surface_s, None
    except Exception as exc:
        return False, X_pre, None, None, gnd_meta, gnd_pre_s, surface_s, f"{type(exc).__name__}: {exc}"


def build_seq_inits(seq: str, *, resume: bool = True) -> dict[str, Any]:
    """Build and atomically cache all 11 EXP-114A initializations for one KITTI sequence."""
    out_path = INITS_CACHE_DIR / f"seq_{seq}_inits.json"
    if resume and out_path.is_file():
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        if cached.get("config_hash") == CONFIG_HASH and cached.get("seq") == seq:
            conds = cached.get("conditions", {})
            if all(c in conds for c in CORE_CONDITIONS):
                return cached

    t_all0 = time.perf_counter()
    meta = load_seq_base_meta(seq)
    X_gt = np.asarray(meta["X_gt"], dtype=np.float64)

    # 1. Fair Global (K=1) vs Multi-scale (K=adaptive) HE
    he = _compute_global_and_multi_he(seq)
    X_he_glob = he["X_he_glob"]
    X_he_multi = he["X_he_multi"]
    s_glob = float(he["s_glob"])
    alpha_k = np.asarray(he["alpha_k"], dtype=np.float64)
    boundaries = he["boundaries"]
    n_segs = he["n_segs"]
    he_glob_s = he["he_glob_s"]
    he_multi_s = he["he_multi_s"]
    he_prep_s = he["he_prep_s"]

    scale_info: dict[str, Any] = {
        "s_ref": float(he["s_ref"]),
        "s_glob": s_glob,
        "alpha_k": [float(a) for a in alpha_k],
        "n_segs": int(n_segs),
        "boundaries": [int(b) for b in boundaries],
        "n_pairs_glob": int(he["n_pairs_glob"]),
        "n_pairs_multi": int(he["n_pairs_multi"]),
    }

    # Parity check: X_he_multi vs all11_cache/seq_{seq}_base.npz["X_he"]
    he_multi_diff = float(np.max(np.abs(X_he_multi - meta["X_he_multi_cached"])))
    if he_multi_diff >= 1e-10:
        raise AssertionError(
            f"Seq {seq}: X_he_multi parity failed vs base.npz (max_abs_diff={he_multi_diff:.3e} >= 1e-10)"
        )
    alpha_diff = float(np.max(np.abs(alpha_k - meta["alpha_k"])))
    boundaries_match = boundaries == [int(b) for b in meta["boundaries"]]
    s_ref_diff = float(abs(he["s_ref"] - meta["s_ref"]))

    # 2. Load fixed E2_PGO_WIN LiDAR planes & windows and build global-rescaled copy
    bundle = load_sequence_bundle(seq, "E2_PGO_WIN", attach_patches=False, attach_obs_rays=False, attach_dt=False)
    multi_items = bundle["active"]
    cl_per_win = bundle["cl_per_win"]
    glob_items = rescale_items_to_global(multi_items, alpha_k, s_glob)

    def _base_rt(
        *,
        hg: float = 0.0,
        hm: float = 0.0,
        gp: float = 0.0,
        sf: float = 0.0,
    ) -> dict[str, float]:
        return {
            "he_glob_s": hg,
            "he_multi_s": hm,
            "gnd_pre_s": gp,
            "surface_s": sf,
        }

    conditions: dict[str, dict[str, Any]] = {}

    # A0_GT_DT (explicit Oracle)
    conditions["A0_GT_DT"] = _pack_condition_entry(
        "A0_GT_DT",
        init_ok=True,
        X_init=X_gt,
        X_he=None,
        X_pre=None,
        X_gt=X_gt,
        runtime_s=_base_rt(),
        scale_info=scale_info,
        is_oracle=True,
    )

    # A1_NOMINAL_N0_DT
    conditions["A1_NOMINAL_N0_DT"] = _pack_condition_entry(
        "A1_NOMINAL_N0_DT",
        init_ok=True,
        X_init=N0_POSE.copy(),
        X_he=None,
        X_pre=None,
        X_gt=X_gt,
        runtime_s=_base_rt(),
        scale_info=scale_info,
        n1_status=N1_STATUS,
    )

    # A1b_NOMINAL_N0_SURFACE_DT (multi_items, tagged uses_multiscale_sfm=True)
    ok_a1b, X_pre_a1b, X_c3_a1b, cd_a1b, gm_a1b, gp_a1b, sf_a1b, err_a1b = _run_surface_pipeline(
        N0_POSE.copy(), multi_items, cl_per_win
    )
    conditions["A1b_NOMINAL_N0_SURFACE_DT"] = _pack_condition_entry(
        "A1b_NOMINAL_N0_SURFACE_DT",
        init_ok=ok_a1b,
        X_init=X_c3_a1b,
        X_he=N0_POSE.copy(),
        X_pre=X_pre_a1b,
        X_gt=X_gt,
        runtime_s=_base_rt(gp=gp_a1b, sf=sf_a1b),
        scale_info=scale_info,
        c3_diag=cd_a1b,
        gnd_pre_meta=gm_a1b,
        uses_multiscale_sfm=True,
        uses_surface=True,
        fixed_window_note=FIXED_WINDOW_NOTE,
        n1_status=N1_STATUS,
        error=err_a1b,
    )

    # A2_GLOBAL_HE_DT
    conditions["A2_GLOBAL_HE_DT"] = _pack_condition_entry(
        "A2_GLOBAL_HE_DT",
        init_ok=True,
        X_init=X_he_glob,
        X_he=X_he_glob,
        X_pre=None,
        X_gt=X_gt,
        runtime_s=_base_rt(hg=he_glob_s),
        scale_info=scale_info,
    )

    # A3_MULTI_HE_DT
    conditions["A3_MULTI_HE_DT"] = _pack_condition_entry(
        "A3_MULTI_HE_DT",
        init_ok=True,
        X_init=X_he_multi,
        X_he=X_he_multi,
        X_pre=None,
        X_gt=X_gt,
        runtime_s=_base_rt(hm=he_multi_s),
        scale_info=scale_info,
    )

    # 2x2 Surface Factorial on fixed E2_PGO_WIN LiDAR planes & windows
    # A4a_GLOBAL_SCALE_FIXED_WINDOWS: X_he_glob + glob_items
    ok_a4a, X_pre_a4a, X_c3_a4a, cd_a4a, gm_a4a, gp_a4a, sf_a4a, err_a4a = _run_surface_pipeline(
        X_he_glob, glob_items, cl_per_win
    )
    conditions["A4a_GLOBAL_SCALE_FIXED_WINDOWS"] = _pack_condition_entry(
        "A4a_GLOBAL_SCALE_FIXED_WINDOWS",
        init_ok=ok_a4a,
        X_init=X_c3_a4a,
        X_he=X_he_glob,
        X_pre=X_pre_a4a,
        X_gt=X_gt,
        runtime_s=_base_rt(hg=he_glob_s, gp=gp_a4a, sf=sf_a4a),
        scale_info=scale_info,
        c3_diag=cd_a4a,
        gnd_pre_meta=gm_a4a,
        uses_multiscale_sfm=False,
        uses_surface=True,
        fixed_window_note=FIXED_WINDOW_NOTE,
        error=err_a4a,
    )

    # A4b_GLOBAL_INIT_MULTI_SCALE: X_he_glob + multi_items
    ok_a4b, X_pre_a4b, X_c3_a4b, cd_a4b, gm_a4b, gp_a4b, sf_a4b, err_a4b = _run_surface_pipeline(
        X_he_glob, multi_items, cl_per_win
    )
    conditions["A4b_GLOBAL_INIT_MULTI_SCALE"] = _pack_condition_entry(
        "A4b_GLOBAL_INIT_MULTI_SCALE",
        init_ok=ok_a4b,
        X_init=X_c3_a4b,
        X_he=X_he_glob,
        X_pre=X_pre_a4b,
        X_gt=X_gt,
        runtime_s=_base_rt(hg=he_glob_s, gp=gp_a4b, sf=sf_a4b),
        scale_info=scale_info,
        c3_diag=cd_a4b,
        gnd_pre_meta=gm_a4b,
        uses_multiscale_sfm=True,
        uses_surface=True,
        fixed_window_note=FIXED_WINDOW_NOTE,
        error=err_a4b,
    )

    # A5b_MULTI_INIT_GLOBAL_SCALE: X_he_multi + glob_items
    ok_a5b, X_pre_a5b, X_c3_a5b, cd_a5b, gm_a5b, gp_a5b, sf_a5b, err_a5b = _run_surface_pipeline(
        X_he_multi, glob_items, cl_per_win
    )
    conditions["A5b_MULTI_INIT_GLOBAL_SCALE"] = _pack_condition_entry(
        "A5b_MULTI_INIT_GLOBAL_SCALE",
        init_ok=ok_a5b,
        X_init=X_c3_a5b,
        X_he=X_he_multi,
        X_pre=X_pre_a5b,
        X_gt=X_gt,
        runtime_s=_base_rt(hm=he_multi_s, gp=gp_a5b, sf=sf_a5b),
        scale_info=scale_info,
        c3_diag=cd_a5b,
        gnd_pre_meta=gm_a5b,
        uses_multiscale_sfm=False,
        uses_surface=True,
        fixed_window_note=FIXED_WINDOW_NOTE,
        error=err_a5b,
    )

    # A5_MULTI_HE_SURFACE_DT: X_he_multi + multi_items
    ok_a5, X_pre_a5, X_c3_a5, cd_a5, gm_a5, gp_a5, sf_a5, err_a5 = _run_surface_pipeline(
        X_he_multi, multi_items, cl_per_win
    )
    conditions["A5_MULTI_HE_SURFACE_DT"] = _pack_condition_entry(
        "A5_MULTI_HE_SURFACE_DT",
        init_ok=ok_a5,
        X_init=X_c3_a5,
        X_he=X_he_multi,
        X_pre=X_pre_a5,
        X_gt=X_gt,
        runtime_s=_base_rt(hm=he_multi_s, gp=gp_a5, sf=sf_a5),
        scale_info=scale_info,
        c3_diag=cd_a5,
        gnd_pre_meta=gm_a5,
        uses_multiscale_sfm=True,
        uses_surface=True,
        fixed_window_note=FIXED_WINDOW_NOTE,
        error=err_a5,
    )

    # A6_MULTI_HE_GROUND_DT: X_pre_multi
    conditions["A6_MULTI_HE_GROUND_DT"] = _pack_condition_entry(
        "A6_MULTI_HE_GROUND_DT",
        init_ok=X_pre_a5 is not None,
        X_init=X_pre_a5,
        X_he=X_he_multi,
        X_pre=X_pre_a5,
        X_gt=X_gt,
        runtime_s=_base_rt(hm=he_multi_s, gp=gp_a5),
        scale_info=scale_info,
        gnd_pre_meta=gm_a5,
        uses_multiscale_sfm=True,
        uses_surface=False,
    )

    # A7_ROT_HE_ZERO_T_DT: R = X_he_multi[:3,:3], t = [0, 0, 0] (diagnostic only)
    X_a7 = make_a7_rot_zero_t(X_he_multi)
    conditions["A7_ROT_HE_ZERO_T_DT"] = _pack_condition_entry(
        "A7_ROT_HE_ZERO_T_DT",
        init_ok=True,
        X_init=X_a7,
        X_he=X_he_multi,
        X_pre=None,
        X_gt=X_gt,
        runtime_s=_base_rt(hm=he_multi_s),
        scale_info=scale_info,
        diagnostic_only=True,
    )

    # Parity check: A5 X_c3 vs EXP-111 X_c3_4x4
    if not ok_a5 or X_c3_a5 is None or X_pre_a5 is None:
        raise AssertionError(f"Seq {seq}: A5_MULTI_HE_SURFACE_DT failed: {err_a5}")
    a5_pre_dist = pose_distance_se3(X_pre_a5, meta["X_pre_cached"])
    a5_c3_dist = pose_distance_se3(X_c3_a5, meta["X_c3_cached"])
    if a5_c3_dist["max_abs_diff"] >= 1e-10:
        raise AssertionError(
            f"Seq {seq}: A5 X_c3 parity failed vs EXP-111 (max_abs_diff={a5_c3_dist['max_abs_diff']:.3e})"
        )

    parity_checks = {
        "he_multi_vs_base_max_abs_diff": he_multi_diff,
        "he_multi_vs_base_ok": bool(he_multi_diff < 1e-10),
        "he_multi_vs_bundle_max_abs_diff": float(np.max(np.abs(X_he_multi - bundle["X_he"]))),
        "alpha_k_vs_base_max_abs_diff": alpha_diff,
        "s_ref_vs_base_abs_diff": s_ref_diff,
        "boundaries_match_base": bool(boundaries_match),
        "a5_pre_vs_exp111_max_abs_diff": float(a5_pre_dist["max_abs_diff"]),
        "a5_c3_vs_exp111_max_abs_diff": float(a5_c3_dist["max_abs_diff"]),
        "a5_c3_exact_zero": bool(a5_c3_dist["max_abs_diff"] == 0.0),
        "a5_c3_vs_exp111_dT_cm": float(a5_c3_dist["dT_cm"]),
        "a5_c3_vs_exp111_dR_deg": float(a5_c3_dist["dR_deg"]),
    }

    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "config_version": CONFIG_VERSION,
        "config_hash": CONFIG_HASH,
        "seq": seq,
        "n_frames": int(he["n_frames"]),
        "n_active_windows": int(len(multi_items)),
        "fixed_window_note": FIXED_WINDOW_NOTE,
        "n1_status": N1_STATUS,
        "scale_info": scale_info,
        "runtime_s": {
            "he_prep_s": round(float(he_prep_s), 5),
            "he_glob_s": round(float(he_glob_s), 5),
            "he_multi_s": round(float(he_multi_s), 5),
            "total_s": round(float(time.perf_counter() - t_all0), 5),
        },
        "parity_checks": parity_checks,
        "conditions": conditions,
    }
    write_json_atomic(out_path, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SPADE-EXP-114A Motion & Surface init builder")
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS), help="KITTI sequence IDs (e.g. 04)")
    parser.add_argument("--resume", action="store_true", help="Reuse cached seq_{seq}_inits.json if hash matches")
    args = parser.parse_args(argv)

    for seq in args.seqs:
        res = build_seq_inits(seq, resume=args.resume)
        pc = res["parity_checks"]
        si = res["scale_info"]
        print(
            f"[Seq {seq}] n_segs={si['n_segs']} s_glob={si['s_glob']:.6f} "
            f"alpha_k={[round(a, 6) for a in si['alpha_k']]} | "
            f"HE_diff={pc['he_multi_vs_base_max_abs_diff']:.2e} "
            f"A5_diff={pc['a5_c3_vs_exp111_max_abs_diff']:.2e} "
            f"(zero={pc['a5_c3_exact_zero']})",
            flush=True,
        )
        for cname in CORE_CONDITIONS:
            ce = res["conditions"][cname]
            ev = ce["eval_init"]
            if ev is not None:
                print(
                    f"  {cname:32s} ok={int(ce['init_ok'])} "
                    f"t={ev['t_cm']:8.3f} cm  r={ev['r_deg']:7.4f} deg  fp={ce['fp']}",
                    flush=True,
                )
            else:
                print(
                    f"  {cname:32s} ok={int(ce['init_ok'])} err={ce.get('error')}",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
