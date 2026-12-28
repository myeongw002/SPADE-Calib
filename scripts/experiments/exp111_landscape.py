#!/usr/bin/env python3
"""SPADE-EXP-111 Agent A: Fixed-correspondence objective landscape & basin audit.

Strictly read-only on src/, exp111_common.py, prior experiment scripts, and prior results/*.
Sets single-thread BLAS/OMP env vars prior to importing NumPy/SciPy.
GT is strictly post-hoc only (never passed into optimization or DegGuard).

Outputs (when invoked via CLI):
  - objective_landscape.csv : A3 1D tz objective scan (0.005 m + 0.0005 m refinement)
  - profile_objective.csv   : A4 3D profile objective E(tz) = min_{tx,ty} E(tx,ty,tz)
  - stationary_points.csv   : A5 stationary points, local minima & A-F taxonomy
  - landscape_meta.json     : A2 4 curvature matrices (before/after), parity checks & summary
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
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq, least_squares, minimize
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp101_cluster_guard import evaluate_cluster_observability
from exp109_weighted_solver import (
    combine_confidence,
    compute_pca_confidence,
    make_weighted_cauchy_loss,
    normalize_confidence,
    weighted_6dof_info,
)
from exp110_common import (
    EIG_THRESH,
    EXP108_CACHE,
    F_SCALE,
    FINE_START_IT,
    MAX_PERP_GND,
    MAX_PERP_WALL,
    MIN_CORRESPONDENCES,
    NORMAL_COS_THRESH,
    RADII,
    RAY_COS_THRESH,
    ROT_EIG_THRESH,
    get_matcher_registry,
    load_sequence_bundle,
    prepare_window_candidates,
)
from exp111_common import (
    OUT_DIR,
    compute_coarse_linear_system,
    compute_coarse_matrices,
    eval_loss_terms,
)
from m3_ground_filter import filter_ground_correspondences

# ---------------------------------------------------------------------------
# Priority Cases & Constants
# ---------------------------------------------------------------------------
PRIORITY_CASES: tuple[tuple[str, str, str], ...] = (
    ("04", "E2_PGO_WIN", "M0_LEGACY"),
    ("04", "E2_PGO_WIN", "M3_FINITE_PATCH"),
    ("04", "E2_PGO_WIN", "M4_OBS_RAY"),
    ("04", "E2_PGO_WIN", "A1_DISTANCE"),
    ("04", "E2_PGO_WIN", "A2_PCA"),
    ("04", "E3_PGO_SEG", "M0_LEGACY"),
    ("01", "E2_PGO_WIN", "M0_LEGACY"),
    ("02", "E2_PGO_WIN", "M0_LEGACY"),
    ("06", "E2_PGO_WIN", "M0_LEGACY"),
    ("07", "E2_PGO_WIN", "M0_LEGACY"),
)

PROFILE_CASES: frozenset[tuple[str, str, str]] = frozenset({
    ("04", "E2_PGO_WIN", "M0_LEGACY"),
    ("04", "E2_PGO_WIN", "M3_FINITE_PATCH"),
    ("04", "E3_PGO_SEG", "M0_LEGACY"),
})

WEIGHTED_VARIANTS: frozenset[str] = frozenset({"A1_DISTANCE", "A2_PCA"})
MATCHER_VARIANTS: frozenset[str] = frozenset({"M0_LEGACY", "M3_FINITE_PATCH", "M4_OBS_RAY"})

DEFAULT_ITERS: tuple[int, ...] = (0, 1, 2)
COST_PARITY_TOL: float = 1e-10
DEFAULT_COARSE_STEP_M: float = 0.005
DEFAULT_REFINE_STEP_M: float = 0.0005
DEFAULT_PROFILE_STEP_M: float = 0.02

# Deterministic 26-direction cube stencil (normalized to unit length) for 1 cm sphere check
def _build_sphere_stencil() -> np.ndarray:
    dirs = []
    for dx in (-1.0, 0.0, 1.0):
        for dy in (-1.0, 0.0, 1.0):
            for dz in (-1.0, 0.0, 1.0):
                if dx == 0.0 and dy == 0.0 and dz == 0.0:
                    continue
                v = np.array([dx, dy, dz], dtype=np.float64)
                dirs.append(v / np.linalg.norm(v))
    return np.vstack(dirs)


SPHERE_STENCIL_26 = _build_sphere_stencil()

OBJECTIVE_CSV_FIELDS: tuple[str, ...] = (
    "case",
    "seq",
    "cond",
    "variant",
    "iter",
    "stage",
    "is_refined",
    "tz_m",
    "tz_err_cm",
    "total_cost",
    "gnd_cost",
    "wx_cost",
    "wy_cost",
    "grad_z",
    "exact_curv_z",
    "irls_info_z",
    "n_res",
    "n_pos_curv",
    "n_neg_curv",
)

PROFILE_CSV_FIELDS: tuple[str, ...] = (
    "case",
    "seq",
    "cond",
    "variant",
    "iter",
    "stage",
    "tz_m",
    "tz_err_cm",
    "best_cost",
    "slice_cost",
    "tx_opt_m",
    "ty_opt_m",
    "grad_xy_norm",
    "n_distinct_xy_optima",
    "n_starts",
    "is_profile_min",
)

STATIONARY_CSV_FIELDS: tuple[str, ...] = (
    "case",
    "seq",
    "cond",
    "variant",
    "iter",
    "stage",
    "point_id",
    "n_seeds_converged",
    "tx_m",
    "ty_m",
    "tz_m",
    "t_l2_gt_cm",
    "tz_err_gt_cm",
    "cost",
    "grad_norm",
    "eig_exact_0",
    "eig_exact_1",
    "eig_exact_2",
    "eig_exact_obs_min",
    "eig_irls_0",
    "eig_irls_1",
    "eig_irls_2",
    "solver_success",
    "delta_cost_1cm",
    "n_pos_curv",
    "n_neg_curv",
    "is_local_min",
    "obs_dim",
    "taxonomy_class",
    "taxonomy_flags",
)


def format_case_id(seq: str, cond: str, variant: str) -> str:
    return f"{seq}_{cond}_{variant}"


def _case_lookup() -> dict[str, tuple[str, str, str]]:
    lut: dict[str, tuple[str, str, str]] = {}
    for triple in PRIORITY_CASES:
        seq, cond, var = triple
        lut[format_case_id(seq, cond, var)] = triple
        cond_short = "E2" if cond == "E2_PGO_WIN" else "E3"
        var_short = var.split("_", 1)[0]
        lut[f"{seq}:{cond_short}:{var_short}"] = triple
        lut[f"{seq}_{cond_short}_{var_short}"] = triple
        lut[f"{seq}:{cond}:{var}"] = triple
    return lut


CASE_LOOKUP = _case_lookup()


def parse_case_arg(raw: str) -> tuple[str, str, str]:
    key = raw.strip()
    if key in CASE_LOOKUP:
        return CASE_LOOKUP[key]
    raise ValueError(
        f"Unknown case={raw!r}. Valid full IDs: {[format_case_id(*c) for c in PRIORITY_CASES]}"
    )


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _dedup_points(pts: list[np.ndarray], tol: float) -> list[np.ndarray]:
    unique: list[np.ndarray] = []
    for p in pts:
        arr = np.asarray(p, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            continue
        if all(float(np.linalg.norm(arr - u)) > tol for u in unique):
            unique.append(arr.copy())
    return unique


# ---------------------------------------------------------------------------
# PCA confidence attachment (exact mirror of run_exp109_ablation.py)
# ---------------------------------------------------------------------------
def attach_pca_conf_to_items(items: list[dict[str, Any]], z_sfm: Any) -> None:
    """Attach exact PCA confidence arrays from exp108 sfm_cache with strict parity checks."""
    lm_seg = z_sfm["lm_seg_id"]
    lm_anc = z_sfm["lm_anc_fid"]
    lm_pid = z_sfm["lm_pid"]
    lm_eig = z_sfm["lm_pca_eig_asc"]
    lm_has_n = z_sfm["lm_has_n"]
    lm_nbr = z_sfm["lm_pca_nbr_idx"]
    lm_xyz_anc = z_sfm["lm_xyz_anchor"]
    lm_w_dist = z_sfm["lm_sfm_w"]
    nbr_cnt = np.where(lm_nbr[:, 0] >= 0, 15, 0)
    lm_w_pca, lm_q, lm_pst = compute_pca_confidence(lm_eig, lm_has_n, nbr_counts=nbr_cnt)
    sap = {(int(lm_seg[i]), int(lm_anc[i]), int(lm_pid[i])): i for i in range(len(lm_pid))}

    for it in items:
        s = int(it["seg"])
        a = int(it["anchor_frame"])
        pids = it["sfm_pid"]
        if len(pids) == 0:
            it["sfm_w_pca"] = np.empty(0, dtype=np.float64)
            it["sfm_pca_q"] = np.empty(0, dtype=np.float64)
            it["sfm_pca_status"] = np.empty(0, dtype=np.int8)
            continue
        idxs = np.array([sap[(s, a, int(p))] for p in pids], dtype=np.int64)
        assert float(np.max(np.abs(lm_xyz_anc[idxs] - it["sfm_c"]))) < 1e-12, "sfm_c parity mismatch!"
        assert float(np.max(np.abs(lm_w_dist[idxs] - it["sfm_w"]))) < 1e-12, "sfm_w parity mismatch!"
        it["sfm_w_pca"] = lm_w_pca[idxs]
        it["sfm_pca_q"] = lm_q[idxs]
        it["sfm_pca_status"] = lm_pst[idxs]


# ---------------------------------------------------------------------------
# Exact Replay of Fixed-Correspondence Coarse States
# ---------------------------------------------------------------------------
def _eval_scipy_initial_cost(fun_sub, obs_dim: int, loss_arg: Any, f_scale: float) -> float:
    """Ask SciPy least_squares for the exact objective cost at x0=0 (no accepted step)."""
    res0 = least_squares(
        fun_sub,
        np.zeros(obs_dim, dtype=np.float64),
        method="trf",
        loss=loss_arg,
        f_scale=f_scale,
        max_nfev=1,
    )
    if not np.allclose(res0.x, 0.0, atol=0.0, rtol=0.0):
        raise RuntimeError(f"Expected x0=0 with max_nfev=1, got x={res0.x}")
    return float(res0.cost)


def _load_bundle_for_variant(seq: str, cond: str, variant: str) -> dict[str, Any]:
    """Load sequence bundle with exact attachments required by M0/M3/M4/A1/A2."""
    # M4_OBS_RAY delegates candidate selection to M3's patch distance helper, so it needs patches too.
    need_patches = variant in ("M3_FINITE_PATCH", "M4_OBS_RAY")
    need_obs_rays = variant == "M4_OBS_RAY"
    return load_sequence_bundle(
        seq,
        cond,
        attach_patches=need_patches,
        attach_obs_rays=need_obs_rays,
        attach_dt=False,
    )


def _bundle_cache_key(seq: str, cond: str, variant: str) -> tuple[str, str, bool, bool]:
    need_patches = variant in ("M3_FINITE_PATCH", "M4_OBS_RAY")
    need_obs_rays = variant == "M4_OBS_RAY"
    return (seq, cond, need_patches, need_obs_rays)


def replay_case_states(
    seq: str,
    cond: str,
    variant: str,
    *,
    iters: tuple[int, ...] = DEFAULT_ITERS,
    bundle: dict[str, Any] | None = None,
    z_sfm: Any | None = None,
    full_run: bool = False,
    matcher_registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay exact EXP-110 (M0/M3/M4) or EXP-109 (A1/A2) outer iterations and record Coarse states.

    Asserts exact cost parity |E_reconstructed(t_before) - scipy_cost_before| < 1e-10
    (and likewise for t_after) on every recorded Coarse state.
    """
    is_weighted = variant in WEIGHTED_VARIANTS
    is_matcher = variant in MATCHER_VARIANTS
    if not (is_weighted or is_matcher):
        raise ValueError(f"Unsupported variant={variant!r}")

    case_id = format_case_id(seq, cond, variant)
    if bundle is None:
        bundle = _load_bundle_for_variant(seq, cond, variant)

    seg_items = bundle["active"]
    cl_ids_per_win = bundle["cl_per_win"]
    X_pre = np.asarray(bundle["X_pre"], dtype=np.float64).copy()
    X_gt = np.asarray(bundle["X_gt"], dtype=np.float64).copy()
    X = X_pre.copy()

    if is_weighted:
        if "sfm_w_pca" not in seg_items[0]:
            z_loaded = np.load(EXP108_CACHE / f"sfm_cache_seq_{seq}.npz") if z_sfm is None else z_sfm
            attach_pca_conf_to_items(bundle["items_all"], z_loaded)
        match_fn = None
    else:
        reg = get_matcher_registry() if matcher_registry is None else matcher_registry
        match_fn = reg[variant]

    want_iters = set(int(i) for i in iters)
    max_it = (len(RADII) - 1) if full_run else max(want_iters)

    states: dict[int, dict[str, Any]] = {}
    opt_ok_last = True

    for it in range(max_it + 1):
        rad = float(RADII[it])
        mp_g = float(MAX_PERP_GND[it])
        mp_w = float(MAX_PERP_WALL[it])
        is_fine = it >= FINE_START_IT
        use_m3 = is_fine
        stage = f"{'Fine' if is_fine else 'Coarse'}_it{it}"

        all_pc: list[np.ndarray] = []
        all_c: list[np.ndarray] = []
        all_n: list[np.ndarray] = []
        all_grp: list[np.ndarray] = []
        all_cid: list[np.ndarray] = []
        all_pid: list[np.ndarray] = []
        all_wd: list[np.ndarray] = []
        all_wp: list[np.ndarray] = []

        if is_weighted:
            T_lc = np.linalg.inv(X)
            R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
            R_cl = X[:3, :3]
            for wi, item in enumerate(seg_items):
                if item.get("tree") is None or len(item["sfm_c"]) == 0:
                    continue
                pc = item["sfm_c"]
                pl = pc @ R_lc.T + t_lc
                n_planes = len(item["plane_c"])
                k_cand = min(8, n_planes)
                dists, nn = item["tree"].query(pl, k=k_cand, distance_upper_bound=rad)
                if k_cand == 1:
                    dists = dists[:, None]
                    nn = nn[:, None]
                valid_cand = np.isfinite(dists) & (nn < n_planes)
                if not np.any(valid_cand):
                    continue
                n_sfm_l = item["sfm_n"] @ R_cl
                has_n = item["sfm_has_n"]
                ray_c = pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-9)
                ray_l = ray_c @ R_cl
                nn_safe = np.where(valid_cand, nn, 0)
                cand_n = item["plane_n"][nn_safe]
                ndot = np.abs(np.einsum("ni,nki->nk", n_sfm_l, cand_n))
                rdot = np.einsum("ni,nki->nk", ray_l, cand_n)
                if not is_fine:
                    cand_ok = valid_cand & has_n[:, None] & (ndot >= NORMAL_COS_THRESH)
                else:
                    cand_ok = valid_cand & np.where(
                        has_n[:, None], ndot >= NORMAL_COS_THRESH, rdot <= -RAY_COS_THRESH
                    )
                any_ok = np.any(cand_ok, axis=1)
                if not np.any(any_ok):
                    continue
                first_k = np.argmax(cand_ok[any_ok], axis=1)
                sel_pts = np.flatnonzero(any_ok)
                sel_pln = nn[sel_pts, first_k]
                c_m = item["plane_c"][sel_pln]
                n_m = item["plane_n"][sel_pln]
                g_m = item["plane_grp"][sel_pln]
                pl_m = pl[sel_pts]
                perp = np.abs(np.einsum("ij,ij->i", pl_m - c_m, n_m))
                is_gnd = g_m == 0
                keep = np.where(is_gnd, perp <= mp_g, perp <= mp_w)
                if use_m3 and np.any(keep & is_gnd):
                    keep, _ = filter_ground_correspondences(
                        pl_m,
                        c_m,
                        g_m,
                        keep,
                        raw_g_tree2d=item.get("raw_g_tree2d"),
                        raw_g_xyz=item.get("raw_g_xyz"),
                        raw_obs_tree2d=item.get("raw_obs_tree2d"),
                        raw_obs_xyz=item.get("raw_obs_xyz"),
                    )
                if np.any(keep):
                    sp_k = sel_pts[keep]
                    all_pc.append(np.asarray(pc[sp_k], dtype=np.float64))
                    all_c.append(np.asarray(c_m[keep], dtype=np.float64))
                    all_n.append(np.asarray(n_m[keep], dtype=np.float64))
                    all_grp.append(np.asarray(g_m[keep], dtype=np.int64))
                    all_cid.append(np.asarray(cl_ids_per_win[wi][sel_pln[keep]], dtype=np.int64))
                    all_pid.append(np.asarray(item["sfm_pid"][sp_k], dtype=np.int64))
                    all_wd.append(np.asarray(item["sfm_w"][sp_k], dtype=np.float64))
                    all_wp.append(np.asarray(item["sfm_w_pca"][sp_k], dtype=np.float64))
        else:
            assert match_fn is not None
            for wi, item in enumerate(seg_items):
                if item.get("tree") is None or len(item["sfm_c"]) == 0:
                    continue
                cand = prepare_window_candidates(
                    item,
                    X,
                    rad=rad,
                    mp_g=mp_g,
                    mp_w=mp_w,
                    is_fine=is_fine,
                )
                mres = match_fn(
                    item,
                    X,
                    it=it,
                    rad=rad,
                    mp_g=mp_g,
                    mp_w=mp_w,
                    is_fine=is_fine,
                    use_m3=use_m3,
                    cand=cand,
                )
                sp = np.asarray(mres["sel_pts"], dtype=np.int64)
                if len(sp) > 0:
                    plidx = np.asarray(mres["sel_pln"], dtype=np.int64)
                    all_pc.append(np.asarray(item["sfm_c"], dtype=np.float64)[sp])
                    all_c.append(np.asarray(item["plane_c"], dtype=np.float64)[plidx])
                    all_n.append(np.asarray(item["plane_n"], dtype=np.float64)[plidx])
                    all_grp.append(np.asarray(item["plane_grp"], dtype=np.int64)[plidx])
                    all_cid.append(np.asarray(cl_ids_per_win[wi], dtype=np.int64)[plidx])
                    all_pid.append(np.asarray(item["sfm_pid"], dtype=np.int64)[sp])

        n_total = int(sum(len(a) for a in all_pc))
        if n_total < MIN_CORRESPONDENCES:
            opt_ok_last = False
            break

        P_c = np.vstack(all_pc)
        C_p = np.vstack(all_c)
        N_p = np.vstack(all_n)
        G_id = np.concatenate(all_grp)
        cid_a = np.concatenate(all_cid)
        pid_a = np.concatenate(all_pid)

        X_before = X.copy()
        R0 = X_before[:3, :3].copy()
        t0 = X_before[:3, 3].copy()

        if is_weighted:
            w_dist = np.concatenate(all_wd)
            w_pca = np.concatenate(all_wp)
            c_raw = combine_confidence(variant, w_dist, w_pca)
            r0_pre = np.einsum("ij,ij->i", (P_c - t0) @ R0 - C_p, N_p)
            a_irls = 1.0 / (1.0 + (r0_pre / F_SCALE) ** 2)
            c_tilde, norm_factor, norm_fb = normalize_confidence(c_raw, a_irls)
            info = weighted_6dof_info(
                P_c,
                C_p,
                N_p,
                R0,
                t0,
                c_tilde,
                f_scale=F_SCALE,
                eig_thresh=EIG_THRESH,
                rot_eig_thresh=ROT_EIG_THRESH,
                is_fine=is_fine,
            )
            weights_arr: np.ndarray | None = c_tilde.copy()
            loss_arg: Any = make_weighted_cauchy_loss(c_tilde)
            obs_dim_d1 = int(info["obs_dim_d1"])
            obs_dim = int(info["obs_dim"])
            V_obs = np.asarray(info["V_obs"], dtype=np.float64).copy()
            schur_deg = bool(info["schur_deg"])
            H_degguard = np.asarray(info["H_tt"], dtype=np.float64).copy()
        else:
            info = evaluate_cluster_observability(
                P_c,
                C_p,
                N_p,
                cid_a,
                R0,
                t0,
                F_SCALE,
                mode="B0",
                eig_thresh=EIG_THRESH,
                rot_eig_thresh=ROT_EIG_THRESH,
                use_schur_target=is_fine,
                compute_schur_loo=is_fine,
            )
            weights_arr = None
            loss_arg = "cauchy"
            norm_factor = 1.0
            norm_fb = False
            obs_dim_d1 = int(info["obs_dim_d1"])
            obs_dim = int(info["obs_dim"])
            V_obs = np.asarray(info["V_obs"], dtype=np.float64).copy()
            schur_deg = bool(info["schur_deg"])
            H_degguard = np.asarray(info["H_tt"], dtype=np.float64).copy() if "H_tt" in info else None

        b0_is_deg = (obs_dim_d1 < 3) or (is_fine and schur_deg)
        allow_rot = bool(is_fine and (not b0_is_deg))
        if obs_dim == 0:
            opt_ok_last = False
            break

        X_prop = X_before.copy()
        scipy_cost_before = float("nan")
        scipy_cost_after = float("nan")

        if allow_rot:
            if obs_dim == 3:
                def fun_6dof(xi: np.ndarray) -> np.ndarray:
                    R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                    t = t0 + xi[3:6]
                    return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)

                res = least_squares(
                    fun_6dof,
                    np.zeros(6),
                    method="trf",
                    loss=loss_arg,
                    f_scale=F_SCALE,
                    x_scale="jac",
                    max_nfev=80,
                    ftol=1e-9,
                    xtol=1e-9,
                )
                X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
                X_prop[:3, 3] = t0 + res.x[3:6]
            else:
                def fun_red(xi: np.ndarray) -> np.ndarray:
                    R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                    t = t0 + V_obs @ xi[3:]
                    return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)

                res = least_squares(
                    fun_red,
                    np.zeros(3 + obs_dim),
                    method="trf",
                    loss=loss_arg,
                    f_scale=F_SCALE,
                    x_scale="jac",
                    max_nfev=80,
                    ftol=1e-9,
                    xtol=1e-9,
                )
                X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
                X_prop[:3, 3] = t0 + V_obs @ res.x[3:]
            opt_ok = bool(res.success) and bool(np.all(np.isfinite(X_prop)))
            opt_status = int(res.status)
            opt_nfev = int(res.nfev)
            scipy_cost_after = float(res.cost)
        else:
            const_term = np.einsum("ij,ij->i", P_c @ R0 - C_p, N_p)
            U_c = N_p @ R0.T
            U_sub = U_c @ V_obs
            r_base = const_term - U_c @ t0

            def fun_sub(beta: np.ndarray) -> np.ndarray:
                return r_base - U_sub @ beta

            if it in want_iters:
                scipy_cost_before = _eval_scipy_initial_cost(fun_sub, obs_dim, loss_arg, F_SCALE)

            res = least_squares(
                fun_sub,
                np.zeros(obs_dim),
                method="trf",
                loss=loss_arg,
                f_scale=F_SCALE,
                x_scale="jac",
                max_nfev=60,
                ftol=1e-9,
                xtol=1e-9,
            )
            X_prop[:3, 3] = t0 + V_obs @ res.x
            opt_ok = bool(res.success) and bool(np.all(np.isfinite(X_prop)))
            opt_status = int(res.status)
            opt_nfev = int(res.nfev)
            scipy_cost_after = float(res.cost)

        X_after = X_prop.copy() if opt_ok else X_before.copy()
        X = X_after.copy()
        opt_ok_last = opt_ok

        if it in want_iters:
            if is_fine:
                raise ValueError(f"exp111_landscape only replays Coarse fixed-R states, got {stage}")
            A, b = compute_coarse_linear_system(P_c, C_p, N_p, R0)
            r_bef = A @ t0 + b
            r_aft = A @ X_after[:3, 3] + b
            cost_bef_rec = eval_loss_terms(r_bef, "cauchy", f_scale=F_SCALE, weights=weights_arr)["cost"]
            cost_aft_rec = eval_loss_terms(r_aft, "cauchy", f_scale=F_SCALE, weights=weights_arr)["cost"]
            parity_bef = abs(cost_bef_rec - scipy_cost_before)
            if opt_ok:
                parity_aft = abs(cost_aft_rec - scipy_cost_after)
            else:
                parity_aft = abs(cost_aft_rec - scipy_cost_before)
            assert parity_bef < COST_PARITY_TOL, (
                f"Cost parity mismatch (before) on {case_id} {stage}: "
                f"|{cost_bef_rec} - {scipy_cost_before}| = {parity_bef}"
            )
            assert parity_aft < COST_PARITY_TOL, (
                f"Cost parity mismatch (after) on {case_id} {stage}: "
                f"|{cost_aft_rec} - {scipy_cost_after}| = {parity_aft}"
            )

            states[it] = {
                "case": case_id,
                "seq": seq,
                "cond": cond,
                "variant": variant,
                "iter": it,
                "stage": stage,
                "X_before": X_before.copy(),
                "X_after": X_after.copy(),
                "X_pre": X_pre.copy(),
                "X_gt": X_gt.copy(),
                "P_c": P_c,
                "C_p": C_p,
                "N_p": N_p,
                "G_id": G_id,
                "cid": cid_a,
                "pid": pid_a,
                "weights": weights_arr,
                "loss_name": "cauchy",
                "f_scale": F_SCALE,
                "norm_factor": float(norm_factor),
                "norm_fallback": bool(norm_fb),
                "obs_dim": obs_dim,
                "obs_dim_d1": obs_dim_d1,
                "V_obs": V_obs,
                "H_degguard_before": H_degguard,
                "opt_ok": opt_ok,
                "opt_status": opt_status,
                "opt_nfev": opt_nfev,
                "solver_cost_before": scipy_cost_before,
                "solver_cost_after": scipy_cost_after if opt_ok else scipy_cost_before,
                "cost_before_reconstructed": cost_bef_rec,
                "cost_after_reconstructed": cost_aft_rec,
                "cost_parity_err_before": parity_bef,
                "cost_parity_err_after": parity_aft,
            }

        if not opt_ok:
            break

    dt_final = (X[:3, 3] - X_gt[:3, 3]) * 100.0
    return {
        "case": case_id,
        "seq": seq,
        "cond": cond,
        "variant": variant,
        "states": states,
        "X_final": X,
        "final_t_cm": float(np.linalg.norm(dt_final)),
        "opt_ok_last": opt_ok_last,
    }


# ---------------------------------------------------------------------------
# A2: 4 Curvature / Information Matrices
# ---------------------------------------------------------------------------
def _serialize_matrix_block(mat: np.ndarray) -> dict[str, Any]:
    mat_sym = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    eigs, vecs = np.linalg.eigh(mat_sym)
    return {
        "matrix": [[float(x) for x in row] for row in mat_sym],
        "eigvals": [float(x) for x in eigs],
        "weak_eigvec": [float(x) for x in vecs[:, 0]],
    }


def compute_four_curvature_matrices(
    A: np.ndarray,
    b: np.ndarray,
    t: np.ndarray,
    *,
    loss_name: str = "cauchy",
    f_scale: float = F_SCALE,
    weights: np.ndarray | None = None,
    H_degguard_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute H_exact, H_irls, H_scipy_mod, and H_degguard (= H_irls for R0) at translation t."""
    m = compute_coarse_matrices(A, b, t, loss_name, f_scale=f_scale, weights=weights)
    H_dg = m["H_irls"] if H_degguard_override is None else np.asarray(H_degguard_override, dtype=np.float64)
    H_dg = 0.5 * (H_dg + H_dg.T)
    degguard_vs_irls_max_abs = float(np.max(np.abs(H_dg - m["H_irls"])))
    return {
        "cost": float(m["cost"]),
        "grad": [float(x) for x in m["grad"]],
        "grad_norm": float(m["grad_norm"]),
        "n_res": int(len(b)),
        "n_pos_curv": int(m["n_pos_curv"]),
        "n_neg_curv": int(m["n_neg_curv"]),
        "n_zero_curv": int(m["n_zero_curv"]),
        "H_exact": _serialize_matrix_block(m["H_exact"]),
        "H_irls": _serialize_matrix_block(m["H_irls"]),
        "H_scipy_mod": _serialize_matrix_block(m["H_scipy_mod"]),
        "H_degguard": _serialize_matrix_block(H_dg),
        "degguard_vs_irls_max_abs": degguard_vs_irls_max_abs,
    }


# ---------------------------------------------------------------------------
# A3: 1D tz Objective Scan
# ---------------------------------------------------------------------------
def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ivs = sorted(intervals)
    merged = [ivs[0]]
    for lo, hi in ivs[1:]:
        plo, phi = merged[-1]
        if lo <= phi:
            merged[-1] = (plo, max(phi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _eval_1d_tz_point(
    c_xy: np.ndarray,
    az: np.ndarray,
    az2: np.ndarray,
    mask_g: np.ndarray,
    mask_wx: np.ndarray,
    mask_wy: np.ndarray,
    tz: float,
    *,
    loss_name: str,
    f_scale: float,
    weights: np.ndarray | None,
) -> dict[str, Any]:
    r = c_xy + az * tz
    lt = eval_loss_terms(r, loss_name, f_scale=f_scale, weights=weights)
    prc = lt["per_res_cost"]
    return {
        "total_cost": float(lt["cost"]),
        "gnd_cost": float(np.sum(prc[mask_g])),
        "wx_cost": float(np.sum(prc[mask_wx])),
        "wy_cost": float(np.sum(prc[mask_wy])),
        "grad_z": float(np.dot(az, lt["d1"])),
        "exact_curv_z": float(np.dot(az2, lt["d2"])),
        "irls_info_z": float(np.dot(az2, lt["w_irls"])),
        "n_pos_curv": int(np.sum(lt["d2"] > 0.0)),
        "n_neg_curv": int(np.sum(lt["d2"] < 0.0)),
    }


def scan_1d_tz_landscape(
    A: np.ndarray,
    b: np.ndarray,
    G_id: np.ndarray,
    t_before: np.ndarray,
    t_after: np.ndarray,
    t_gt: np.ndarray,
    *,
    loss_name: str = "cauchy",
    f_scale: float = F_SCALE,
    weights: np.ndarray | None = None,
    coarse_step: float = DEFAULT_COARSE_STEP_M,
    refine_step: float = DEFAULT_REFINE_STEP_M,
    half_span: float = 1.0,
    ext_margin: float = 0.10,
    meta: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """Scan 1D slice tz -> E(tx_before, ty_before, tz) with refinement at grad_z sign changes."""
    t_before = np.asarray(t_before, dtype=np.float64)
    t_after = np.asarray(t_after, dtype=np.float64)
    t_gt = np.asarray(t_gt, dtype=np.float64)

    tx0, ty0, tz_start = float(t_before[0]), float(t_before[1]), float(t_before[2])
    tz_after, tz_gt = float(t_after[2]), float(t_gt[2])

    z_lo = min(tz_start - half_span, min(tz_start, tz_after, tz_gt) - ext_margin)
    z_hi = max(tz_start + half_span, max(tz_start, tz_after, tz_gt) + ext_margin)

    n_coarse = int(np.floor((z_hi - z_lo) / coarse_step)) + 1
    z_coarse = z_lo + coarse_step * np.arange(n_coarse, dtype=np.float64)
    if z_coarse[-1] < z_hi - 1e-12:
        z_coarse = np.append(z_coarse, z_hi)

    c_xy = A[:, 0] * tx0 + A[:, 1] * ty0 + b
    az = A[:, 2]
    az2 = az * az
    mask_g = G_id == 0
    mask_wx = G_id == 1
    mask_wy = G_id == 2
    n_res = int(len(b))
    base_meta = {} if meta is None else dict(meta)

    def _pack_row(tz_val: float, vals: dict[str, Any], is_ref: int) -> dict[str, Any]:
        return {
            **base_meta,
            "is_refined": is_ref,
            "tz_m": round(float(tz_val), 6),
            "tz_err_cm": round((float(tz_val) - tz_gt) * 100.0, 4),
            "total_cost": vals["total_cost"],
            "gnd_cost": vals["gnd_cost"],
            "wx_cost": vals["wx_cost"],
            "wy_cost": vals["wy_cost"],
            "grad_z": vals["grad_z"],
            "exact_curv_z": vals["exact_curv_z"],
            "irls_info_z": vals["irls_info_z"],
            "n_res": n_res,
            "n_pos_curv": vals["n_pos_curv"],
            "n_neg_curv": vals["n_neg_curv"],
        }

    coarse_vals = [
        _eval_1d_tz_point(
            c_xy, az, az2, mask_g, mask_wx, mask_wy, float(z),
            loss_name=loss_name, f_scale=f_scale, weights=weights,
        )
        for z in z_coarse
    ]
    rows: list[dict[str, Any]] = [
        _pack_row(float(z), v, 0) for z, v in zip(z_coarse, coarse_vals)
    ]

    # Detect grad_z sign changes for refinement and local-min seed extraction
    ref_intervals: list[tuple[float, float]] = []
    tz_min_vals: list[float] = []

    def _grad_z_scalar(z: float) -> float:
        r = c_xy + az * z
        lt = eval_loss_terms(r, loss_name, f_scale=f_scale, weights=weights)
        return float(np.dot(az, lt["d1"]))

    grads = np.array([v["grad_z"] for v in coarse_vals], dtype=np.float64)
    for i in range(len(z_coarse) - 1):
        g0, g1 = float(grads[i]), float(grads[i + 1])
        if g0 == 0.0:
            ref_intervals.append((max(z_lo, float(z_coarse[i]) - coarse_step), min(z_hi, float(z_coarse[i]) + coarse_step)))
            if i > 0 and float(grads[i - 1]) < 0.0 and g1 > 0.0:
                tz_min_vals.append(float(z_coarse[i]))
        elif g0 * g1 < 0.0:
            ref_intervals.append((max(z_lo, float(z_coarse[i]) - coarse_step), min(z_hi, float(z_coarse[i + 1]) + coarse_step)))
            if g0 < 0.0 and g1 > 0.0:
                try:
                    z_root = float(brentq(_grad_z_scalar, float(z_coarse[i]), float(z_coarse[i + 1]), xtol=1e-12))
                    tz_min_vals.append(z_root)
                except ValueError:
                    tz_min_vals.append(0.5 * (float(z_coarse[i]) + float(z_coarse[i + 1])))

    merged = _merge_intervals(ref_intervals)
    for lo, hi in merged:
        n_ref = int(np.floor((hi - lo) / refine_step)) + 1
        z_ref = lo + refine_step * np.arange(n_ref, dtype=np.float64)
        for zr in z_ref:
            # Skip points already coincident with a coarse sample
            if np.min(np.abs(z_coarse - float(zr))) < 1e-9:
                continue
            vals = _eval_1d_tz_point(
                c_xy, az, az2, mask_g, mask_wx, mask_wy, float(zr),
                loss_name=loss_name, f_scale=f_scale, weights=weights,
            )
            rows.append(_pack_row(float(zr), vals, 1))

    rows.sort(key=lambda r: (float(r["tz_m"]), int(r["is_refined"])))
    seeds_3d = [np.array([tx0, ty0, z], dtype=np.float64) for z in tz_min_vals]
    return rows, seeds_3d


# ---------------------------------------------------------------------------
# A4: 3D Profile Objective E_profile(tz) = min_{tx, ty} E(tx, ty, tz)
# ---------------------------------------------------------------------------
def scan_3d_profile_tz(
    A: np.ndarray,
    b: np.ndarray,
    t_before: np.ndarray,
    t_after: np.ndarray,
    t_gt: np.ndarray,
    real_xy_starts: list[np.ndarray],
    *,
    loss_name: str = "cauchy",
    f_scale: float = F_SCALE,
    weights: np.ndarray | None = None,
    step: float = DEFAULT_PROFILE_STEP_M,
    half_span: float = 1.0,
    ext_margin: float = 0.15,
    dedup_tol: float = 1e-3,
    meta: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """Compute 3D profile objective over tz using deterministic real (tx, ty) starts."""
    t_before = np.asarray(t_before, dtype=np.float64)
    t_after = np.asarray(t_after, dtype=np.float64)
    t_gt = np.asarray(t_gt, dtype=np.float64)

    tx_bef, ty_bef, tz_start = float(t_before[0]), float(t_before[1]), float(t_before[2])
    tz_after, tz_gt = float(t_after[2]), float(t_gt[2])

    z_lo = min(tz_start - half_span, min(tz_start, tz_after, tz_gt) - ext_margin)
    z_hi = max(tz_start + half_span, max(tz_start, tz_after, tz_gt) + ext_margin)

    n_grid = int(np.floor((z_hi - z_lo) / step)) + 1
    z_grid = z_lo + step * np.arange(n_grid, dtype=np.float64)
    if z_grid[-1] < z_hi - 1e-12:
        z_grid = np.append(z_grid, z_hi)

    xy_starts = _dedup_points(
        [t_before[:2], t_after[:2], *[np.asarray(p, dtype=np.float64)[:2] for p in real_xy_starts]],
        tol=1e-4,
    )
    if not xy_starts:
        xy_starts = [t_before[:2].copy()]

    A_xy = A[:, :2]
    az = A[:, 2]
    loss_arg: Any = loss_name if weights is None else make_weighted_cauchy_loss(weights)
    base_meta = {} if meta is None else dict(meta)

    rows: list[dict[str, Any]] = []
    best_costs = np.empty(len(z_grid), dtype=np.float64)
    best_xys: list[np.ndarray] = []

    for zi, tz in enumerate(z_grid):
        b_z = b + az * float(tz)
        r_slice = A_xy @ t_before[:2] + b_z
        slice_cost = eval_loss_terms(r_slice, loss_name, f_scale=f_scale, weights=weights)["cost"]

        def _obj_grad_xy(xy: np.ndarray) -> tuple[float, np.ndarray]:
            r = A_xy @ xy + b_z
            lt = eval_loss_terms(r, loss_name, f_scale=f_scale, weights=weights)
            g = A_xy.T @ lt["d1"]
            return float(lt["cost"]), g

        def _res_xy(xy: np.ndarray) -> np.ndarray:
            return A_xy @ xy + b_z

        best_cost = slice_cost
        best_xy = t_before[:2].copy()
        best_gnorm = float(np.linalg.norm(_obj_grad_xy(best_xy)[1]))
        optima: list[tuple[np.ndarray, float]] = []

        for xy0 in xy_starts:
            res_l = minimize(
                _obj_grad_xy,
                xy0,
                method="L-BFGS-B",
                jac=True,
                options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 200},
            )
            cand_xy = np.asarray(res_l.x, dtype=np.float64)
            cand_cost, cand_g = _obj_grad_xy(cand_xy)
            cand_gnorm = float(np.linalg.norm(cand_g))

            if cand_gnorm > 1e-9 or not bool(res_l.success):
                res_t = least_squares(
                    _res_xy,
                    cand_xy,
                    method="trf",
                    loss=loss_arg,
                    f_scale=f_scale,
                    x_scale="jac",
                    ftol=1e-12,
                    xtol=1e-12,
                    gtol=1e-12,
                    max_nfev=100,
                )
                t_xy = np.asarray(res_t.x, dtype=np.float64)
                t_cost, t_g = _obj_grad_xy(t_xy)
                t_gnorm = float(np.linalg.norm(t_g))
                if t_cost < cand_cost - 1e-12 or (t_cost <= cand_cost + 1e-12 and t_gnorm < cand_gnorm):
                    cand_xy, cand_cost, cand_gnorm = t_xy, t_cost, t_gnorm

            if np.all(np.isfinite(cand_xy)) and np.isfinite(cand_cost):
                if cand_cost < best_cost - 1e-15 or (abs(cand_cost - best_cost) <= 1e-15 and cand_gnorm < best_gnorm):
                    best_cost, best_xy, best_gnorm = cand_cost, cand_xy.copy(), cand_gnorm
                if cand_gnorm <= 1e-3:
                    merged_opt = False
                    for idx_o, (ox, oc) in enumerate(optima):
                        if float(np.linalg.norm(cand_xy - ox)) <= dedup_tol:
                            if cand_cost < oc:
                                optima[idx_o] = (cand_xy.copy(), cand_cost)
                            merged_opt = True
                            break
                    if not merged_opt:
                        optima.append((cand_xy.copy(), cand_cost))

        best_costs[zi] = best_cost
        best_xys.append(best_xy)
        rows.append({
            **base_meta,
            "tz_m": round(float(tz), 6),
            "tz_err_cm": round((float(tz) - tz_gt) * 100.0, 4),
            "best_cost": best_cost,
            "slice_cost": slice_cost,
            "tx_opt_m": float(best_xy[0]),
            "ty_opt_m": float(best_xy[1]),
            "grad_xy_norm": best_gnorm,
            "n_distinct_xy_optima": int(len(optima)),
            "n_starts": int(len(xy_starts)),
            "is_profile_min": 0,
        })

    # Identify discrete local minima along the profile curve
    profile_min_seeds: list[np.ndarray] = []
    for zi in range(1, len(z_grid) - 1):
        if best_costs[zi] <= best_costs[zi - 1] and best_costs[zi] <= best_costs[zi + 1]:
            if best_costs[zi] < best_costs[zi - 1] or best_costs[zi] < best_costs[zi + 1]:
                rows[zi]["is_profile_min"] = 1
                xy = best_xys[zi]
                profile_min_seeds.append(np.array([xy[0], xy[1], float(z_grid[zi])], dtype=np.float64))

    return rows, profile_min_seeds


# ---------------------------------------------------------------------------
# A5: Stationary Points & Taxonomy Classification (A-F)
# ---------------------------------------------------------------------------
def _sphere_delta_cost_min(
    A: np.ndarray,
    b: np.ndarray,
    t: np.ndarray,
    cost0: float,
    vec_exact: np.ndarray,
    *,
    loss_name: str,
    f_scale: float,
    weights: np.ndarray | None,
    probe_radius: float = 0.01,
) -> float:
    dirs = [SPHERE_STENCIL_26]
    for k in range(3):
        v = np.asarray(vec_exact[:, k], dtype=np.float64)
        vn = float(np.linalg.norm(v))
        if vn > 1e-12:
            v = v / vn
            dirs.append(v[None, :])
            dirs.append((-v)[None, :])
    all_dirs = np.vstack(dirs)
    min_delta = float("inf")
    for d in all_dirs:
        tp = t + probe_radius * d
        c_p = eval_loss_terms(A @ tp + b, loss_name, f_scale=f_scale, weights=weights)["cost"]
        delta = float(c_p - cost0)
        if delta < min_delta:
            min_delta = delta
    return min_delta


def find_and_classify_stationary_points(
    A: np.ndarray,
    b: np.ndarray,
    t_gt: np.ndarray,
    seeds: list[np.ndarray],
    *,
    V_obs: np.ndarray,
    obs_dim: int,
    loss_name: str = "cauchy",
    f_scale: float = F_SCALE,
    weights: np.ndarray | None = None,
    dedup_tol: float = 1e-3,
    grad_tol: float = 1e-4,
    probe_radius: float = 0.01,
    meta: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run deterministic multi-start 3D optimizations, deduplicate, verify curvature & classify A-F."""
    t_gt = np.asarray(t_gt, dtype=np.float64)
    V_obs = np.asarray(V_obs, dtype=np.float64)
    loss_arg: Any = loss_name if weights is None else make_weighted_cauchy_loss(weights)
    base_meta = {} if meta is None else dict(meta)

    uniq_seeds = _dedup_points(seeds, tol=1e-5)

    def _obj_grad(t: np.ndarray) -> tuple[float, np.ndarray]:
        r = A @ t + b
        lt = eval_loss_terms(r, loss_name, f_scale=f_scale, weights=weights)
        return float(lt["cost"]), A.T @ lt["d1"]

    def _res_fn(t: np.ndarray) -> np.ndarray:
        return A @ t + b

    raw_results: list[dict[str, Any]] = []
    for s in uniq_seeds:
        res_l = minimize(
            _obj_grad,
            s,
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 300},
        )
        t_cur = np.asarray(res_l.x, dtype=np.float64)
        c_cur, g_cur = _obj_grad(t_cur)
        gnorm_cur = float(np.linalg.norm(g_cur))
        ok_cur = bool(res_l.success) and bool(np.all(np.isfinite(t_cur))) and np.isfinite(c_cur)

        if gnorm_cur > 1e-9 or not ok_cur:
            res_t = least_squares(
                _res_fn,
                t_cur if np.all(np.isfinite(t_cur)) else s,
                method="trf",
                loss=loss_arg,
                f_scale=f_scale,
                x_scale="jac",
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
                max_nfev=150,
            )
            t_trf = np.asarray(res_t.x, dtype=np.float64)
            c_trf, g_trf = _obj_grad(t_trf)
            gnorm_trf = float(np.linalg.norm(g_trf))
            ok_trf = bool(res_t.success) and bool(np.all(np.isfinite(t_trf))) and np.isfinite(c_trf)
            if ok_trf and (
                (not ok_cur)
                or c_trf < c_cur - 1e-12
                or (c_trf <= c_cur + 1e-12 and gnorm_trf < gnorm_cur)
            ):
                t_cur, c_cur, gnorm_cur, ok_cur = t_trf, c_trf, gnorm_trf, ok_trf

        raw_results.append({
            "t": t_cur,
            "cost": float(c_cur),
            "grad_norm": float(gnorm_cur),
            "solver_success": bool(ok_cur),
        })

    # Deduplicate within dedup_tol (prefer lower cost, then lower grad_norm)
    clusters: list[dict[str, Any]] = []
    for rec in raw_results:
        if not np.all(np.isfinite(rec["t"])):
            continue
        matched = False
        for cl in clusters:
            if float(np.linalg.norm(rec["t"] - cl["t"])) <= dedup_tol:
                cl["n_seeds_converged"] += 1
                if (
                    rec["cost"] < cl["cost"] - 1e-12
                    or (abs(rec["cost"] - cl["cost"]) <= 1e-12 and rec["grad_norm"] < cl["grad_norm"])
                ):
                    cl["t"] = rec["t"].copy()
                    cl["cost"] = rec["cost"]
                    cl["grad_norm"] = rec["grad_norm"]
                    cl["solver_success"] = rec["solver_success"] or cl["solver_success"]
                matched = True
                break
        if not matched:
            clusters.append({
                "t": rec["t"].copy(),
                "cost": rec["cost"],
                "grad_norm": rec["grad_norm"],
                "solver_success": rec["solver_success"],
                "n_seeds_converged": 1,
            })

    clusters.sort(key=lambda cl: cl["cost"])

    rows: list[dict[str, Any]] = []
    for pid, cl in enumerate(clusters):
        t_pt = cl["t"]
        m = compute_coarse_matrices(A, b, t_pt, loss_name, f_scale=f_scale, weights=weights)
        eig_ex = m["eig_exact"]
        eig_ir = m["eig_irls"]
        if V_obs.ndim == 2 and V_obs.shape[1] > 0:
            H_obs = V_obs.T @ m["H_exact"] @ V_obs
            H_obs = 0.5 * (H_obs + H_obs.T)
            eig_obs_min = float(np.linalg.eigvalsh(H_obs)[0])
        else:
            eig_obs_min = float("nan")

        delta_1cm = _sphere_delta_cost_min(
            A, b, t_pt, float(m["cost"]), m["vec_exact"],
            loss_name=loss_name, f_scale=f_scale, weights=weights, probe_radius=probe_radius,
        )
        is_loc_min = bool(
            cl["solver_success"]
            and m["grad_norm"] <= grad_tol
            and float(eig_ex[0]) > 0.0
            and delta_1cm >= 0.0
        )
        t_l2_gt_cm = float(np.linalg.norm(t_pt - t_gt) * 100.0)
        tz_err_gt_cm = float((t_pt[2] - t_gt[2]) * 100.0)

        rows.append({
            **base_meta,
            "point_id": pid,
            "n_seeds_converged": int(cl["n_seeds_converged"]),
            "tx_m": float(t_pt[0]),
            "ty_m": float(t_pt[1]),
            "tz_m": float(t_pt[2]),
            "t_l2_gt_cm": round(t_l2_gt_cm, 4),
            "tz_err_gt_cm": round(tz_err_gt_cm, 4),
            "cost": float(m["cost"]),
            "grad_norm": float(m["grad_norm"]),
            "eig_exact_0": float(eig_ex[0]),
            "eig_exact_1": float(eig_ex[1]),
            "eig_exact_2": float(eig_ex[2]),
            "eig_exact_obs_min": eig_obs_min,
            "eig_irls_0": float(eig_ir[0]),
            "eig_irls_1": float(eig_ir[1]),
            "eig_irls_2": float(eig_ir[2]),
            "solver_success": int(bool(cl["solver_success"])),
            "delta_cost_1cm": float(delta_1cm),
            "n_pos_curv": int(m["n_pos_curv"]),
            "n_neg_curv": int(m["n_neg_curv"]),
            "is_local_min": int(is_loc_min),
            "obs_dim": int(obs_dim),
            "taxonomy_class": "",
            "taxonomy_flags": "",
        })

    # Assign taxonomy A-F at the (case, iter) level
    local_mins = [r for r in rows if r["is_local_min"] == 1]
    non_stat = [r for r in rows if r["grad_norm"] > grad_tol or r["solver_success"] == 0]
    ref_for_rank = local_mins if local_mins else rows
    rank_def = (
        int(obs_dim) < 3
        or any(
            (not np.isfinite(r["eig_exact_obs_min"])) or abs(float(r["eig_exact_obs_min"])) < 1e-6
            for r in ref_for_rank
        )
    )
    flags: list[str] = []
    if len(local_mins) >= 2:
        flags.append("B")
    elif len(local_mins) == 1:
        flags.append("A")
    if local_mins and float(local_mins[0]["t_l2_gt_cm"]) > 20.0:
        flags.append("C")
    if non_stat:
        flags.append("D")
    if rank_def:
        flags.append("E")

    if len(local_mins) >= 2:
        primary = "B"
    elif rank_def:
        primary = "E"
    elif len(local_mins) == 1:
        primary = "C" if float(local_mins[0]["t_l2_gt_cm"]) > 20.0 else "A"
    elif non_stat:
        primary = "D"
    else:
        primary = "F"
        flags.append("F")

    flags_str = "|".join(flags)
    for r in rows:
        r["taxonomy_class"] = primary
        r["taxonomy_flags"] = flags_str

    summary = {
        "n_seeds": len(uniq_seeds),
        "n_unique_points": len(rows),
        "n_local_mins": len(local_mins),
        "n_non_stationary": len(non_stat),
        "rank_deficient": bool(rank_def),
        "taxonomy_class": primary,
        "taxonomy_flags": flags_str,
        "best_local_min_cost": float(local_mins[0]["cost"]) if local_mins else float("nan"),
        "best_local_min_t_l2_gt_cm": float(local_mins[0]["t_l2_gt_cm"]) if local_mins else float("nan"),
        "best_local_min_tz_err_gt_cm": float(local_mins[0]["tz_err_gt_cm"]) if local_mins else float("nan"),
    }
    return rows, summary


# ---------------------------------------------------------------------------
# End-to-End Runner
# ---------------------------------------------------------------------------
def _collect_real_xy_starts_for_seq(
    seq: str,
    replays: dict[tuple[str, str, str], dict[str, Any]],
    bundle_cache: dict[tuple[str, str, bool, bool], dict[str, Any]],
    matcher_registry: dict[str, Any],
) -> list[np.ndarray]:
    """Gather deterministic real M0/M3/M4 it0/it1/it2 (tx, ty) states on the same sequence."""
    target_triples = [
        (seq, "E2_PGO_WIN", "M0_LEGACY"),
        (seq, "E2_PGO_WIN", "M3_FINITE_PATCH"),
        (seq, "E2_PGO_WIN", "M4_OBS_RAY"),
        (seq, "E3_PGO_SEG", "M0_LEGACY"),
    ]
    xy_list: list[np.ndarray] = []
    for triple in target_triples:
        if triple not in replays:
            s, c, v = triple
            bkey = _bundle_cache_key(s, c, v)
            if bkey not in bundle_cache:
                bundle_cache[bkey] = _load_bundle_for_variant(s, c, v)
            replays[triple] = replay_case_states(
                s, c, v, iters=DEFAULT_ITERS, bundle=bundle_cache[bkey], matcher_registry=matcher_registry
            )
        rep = replays[triple]
        for st in rep["states"].values():
            xy_list.append(st["X_before"][:2, 3].copy())
            xy_list.append(st["X_after"][:2, 3].copy())
    return _dedup_points(xy_list, tol=1e-4)


def run_landscape_audit(
    cases: list[tuple[str, str, str]],
    *,
    iters: tuple[int, ...] = DEFAULT_ITERS,
    out_dir: Path = OUT_DIR,
    skip_profile: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    matcher_registry = get_matcher_registry()
    bundle_cache: dict[tuple[str, str, bool, bool], dict[str, Any]] = {}
    z_sfm_cache: dict[str, Any] = {}
    replays: dict[tuple[str, str, str], dict[str, Any]] = {}

    obj_rows: list[dict[str, Any]] = []
    prof_rows: list[dict[str, Any]] = []
    stat_rows: list[dict[str, Any]] = []
    meta_cases: dict[str, Any] = {}

    for seq, cond, variant in cases:
        case_id = format_case_id(seq, cond, variant)
        tc0 = time.perf_counter()
        bkey = _bundle_cache_key(seq, cond, variant)
        if bkey not in bundle_cache:
            bundle_cache[bkey] = _load_bundle_for_variant(seq, cond, variant)
        z_sfm = None
        if variant in WEIGHTED_VARIANTS:
            if seq not in z_sfm_cache:
                z_sfm_cache[seq] = np.load(EXP108_CACHE / f"sfm_cache_seq_{seq}.npz")
            z_sfm = z_sfm_cache[seq]

        triple = (seq, cond, variant)
        if triple not in replays:
            replays[triple] = replay_case_states(
                seq,
                cond,
                variant,
                iters=iters,
                bundle=bundle_cache[bkey],
                z_sfm=z_sfm,
                matcher_registry=matcher_registry,
            )
        rep = replays[triple]
        case_meta: dict[str, Any] = {
            "seq": seq,
            "cond": cond,
            "variant": variant,
            "iters": {},
        }

        for it in iters:
            if it not in rep["states"]:
                continue
            st = rep["states"][it]
            R0 = st["X_before"][:3, :3]
            t_bef = st["X_before"][:3, 3]
            t_aft = st["X_after"][:3, 3]
            t_pre = st["X_pre"][:3, 3]
            t_gt = st["X_gt"][:3, 3]
            weights = st["weights"]
            loss_name = str(st["loss_name"])
            f_scale = float(st["f_scale"])

            A, b = compute_coarse_linear_system(st["P_c"], st["C_p"], st["N_p"], R0)

            # A2: 4 curvature matrices at t_before and t_after
            curv_before = compute_four_curvature_matrices(
                A, b, t_bef,
                loss_name=loss_name, f_scale=f_scale, weights=weights,
                H_degguard_override=st.get("H_degguard_before"),
            )
            curv_after = compute_four_curvature_matrices(
                A, b, t_aft,
                loss_name=loss_name, f_scale=f_scale, weights=weights,
            )

            base_meta = {
                "case": case_id,
                "seq": seq,
                "cond": cond,
                "variant": variant,
                "iter": it,
                "stage": st["stage"],
            }

            # A3: 1D tz scan
            scan_rows, tz_min_seeds = scan_1d_tz_landscape(
                A, b, st["G_id"], t_bef, t_aft, t_gt,
                loss_name=loss_name, f_scale=f_scale, weights=weights,
                meta=base_meta,
            )
            obj_rows.extend(scan_rows)

            # A4: 3D profile objective (designated 3 cases at Coarse_it1)
            prof_seeds: list[np.ndarray] = []
            did_profile = False
            if (not skip_profile) and (triple in PROFILE_CASES) and it == 1:
                real_xy_starts = _collect_real_xy_starts_for_seq(
                    seq, replays, bundle_cache, matcher_registry
                )
                p_rows, prof_seeds = scan_3d_profile_tz(
                    A, b, t_bef, t_aft, t_gt, real_xy_starts,
                    loss_name=loss_name, f_scale=f_scale, weights=weights,
                    meta=base_meta,
                )
                prof_rows.extend(p_rows)
                did_profile = True

            # A5: Stationary points & A-F taxonomy
            seeds = [t_bef, t_aft, t_pre, *tz_min_seeds, *prof_seeds]
            sp_rows, tax_sum = find_and_classify_stationary_points(
                A, b, t_gt, seeds,
                V_obs=st["V_obs"], obs_dim=int(st["obs_dim"]),
                loss_name=loss_name, f_scale=f_scale, weights=weights,
                meta=base_meta,
            )
            stat_rows.extend(sp_rows)

            case_meta["iters"][st["stage"]] = {
                "iter": it,
                "n_res": int(len(b)),
                "obs_dim": int(st["obs_dim"]),
                "obs_dim_d1": int(st["obs_dim_d1"]),
                "opt_ok": bool(st["opt_ok"]),
                "opt_status": int(st["opt_status"]),
                "opt_nfev": int(st["opt_nfev"]),
                "norm_factor": float(st["norm_factor"]),
                "norm_fallback": bool(st["norm_fallback"]),
                "solver_cost_before": float(st["solver_cost_before"]),
                "solver_cost_after": float(st["solver_cost_after"]),
                "cost_parity_err_before": float(st["cost_parity_err_before"]),
                "cost_parity_err_after": float(st["cost_parity_err_after"]),
                "t_before_m": [float(x) for x in t_bef],
                "t_after_m": [float(x) for x in t_aft],
                "t_pre_m": [float(x) for x in t_pre],
                "t_gt_m": [float(x) for x in t_gt],
                "curv_before": curv_before,
                "curv_after": curv_after,
                "n_1d_scan_pts": len(scan_rows),
                "n_1d_tz_local_min_seeds": len(tz_min_seeds),
                "did_profile": did_profile,
                "n_profile_min_seeds": len(prof_seeds),
                "stationary_summary": tax_sum,
            }

        case_meta["wall_s"] = round(time.perf_counter() - tc0, 3)
        meta_cases[case_id] = case_meta
        print(
            f"[exp111_landscape] {case_id}: iters={list(case_meta['iters'].keys())} "
            f"wall={case_meta['wall_s']:.2f}s"
        )

    _write_csv(out_dir / "objective_landscape.csv", OBJECTIVE_CSV_FIELDS, obj_rows)
    if prof_rows:
        _write_csv(out_dir / "profile_objective.csv", PROFILE_CSV_FIELDS, prof_rows)
    _write_csv(out_dir / "stationary_points.csv", STATIONARY_CSV_FIELDS, stat_rows)

    meta_out = {
        "schema_version": "exp111_landscape_v1",
        "smoke": bool(smoke),
        "skip_profile": bool(skip_profile),
        "requested_iters": [int(i) for i in iters],
        "n_cases": len(meta_cases),
        "max_cost_parity_err": float(
            max(
                (
                    max(it_d["cost_parity_err_before"], it_d["cost_parity_err_after"])
                    for cm in meta_cases.values()
                    for it_d in cm["iters"].values()
                ),
                default=0.0,
            )
        ),
        "total_wall_s": round(time.perf_counter() - t0_wall, 3),
        "cases": meta_cases,
    }
    (out_dir / "landscape_meta.json").write_text(json.dumps(meta_out, indent=2))
    return meta_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SPADE-EXP-111 Agent A: Fixed-correspondence objective landscape & basin audit."
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=None,
        help="Case IDs to run (default: all 10 priority cases).",
    )
    parser.add_argument(
        "--iters",
        nargs="+",
        type=int,
        default=list(DEFAULT_ITERS),
        help="Coarse outer iterations to inspect (default: 0 1 2).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Output directory (default: exp111_common.OUT_DIR).",
    )
    parser.add_argument(
        "--skip-profile",
        action="store_true",
        help="Skip A4 3D profile objective computation.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run only 04 E2_PGO_WIN M0_LEGACY Coarse_it1.",
    )
    args = parser.parse_args(argv)

    if args.smoke:
        cases = [("04", "E2_PGO_WIN", "M0_LEGACY")]
        iters = (1,)
    else:
        cases = list(PRIORITY_CASES) if args.cases is None else [parse_case_arg(c) for c in args.cases]
        iters = tuple(args.iters)

    for it in iters:
        if it < 0 or it >= FINE_START_IT:
            raise ValueError(f"Only Coarse iterations (0..{FINE_START_IT - 1}) are supported, got {it}")

    meta = run_landscape_audit(
        cases,
        iters=iters,
        out_dir=args.out_dir,
        skip_profile=args.skip_profile,
        smoke=args.smoke,
    )
    print(
        f"[exp111_landscape] DONE cases={meta['n_cases']} "
        f"max_parity_err={meta['max_cost_parity_err']:.3e} "
        f"wall={meta['total_wall_s']:.2f}s out={args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
