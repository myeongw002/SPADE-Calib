#!/usr/bin/env python3
"""SPADE-EXP-111 statistical evaluation and post-hoc DT audit helpers.

Strictly read-only on src/, prior results/*, and frozen DT solver logic.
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

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import wilcoxon

from exp111_common import ROBUST_METHODS, SUBSETS, TIE_R_DEG, TIE_T_CM

PAIRED_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("R1-R0", "R1_CAUCHY_C2F", "R0_BASELINE"),
    ("R2-R0", "R2_HUBER", "R0_BASELINE"),
    ("R3-R0", "R3_SOFT_L1", "R0_BASELINE"),
    ("R4-R0", "R4_LINEAR", "R0_BASELINE"),
)


def _row_method(row: dict[str, Any]) -> str:
    return str(row.get("method", row.get("robust_method", row.get("mode", ""))))


def _parse_int_flag(val: Any) -> int:
    """Explicitly parse flag values (e.g. CSV '0'/'1') as 0/1 ints.

    Avoids the Python CSV trap where bool('0') evaluates to True.
    """
    if val is None or val == "":
        return 0
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "false"):
            return int(s == "true")
        return int(float(s)) if ("." in s or "e" in s) else int(s)
    return int(val)


def _bilinear_sample_dt(dt_map: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Pure read-only mirror of eval_joint_3way_dt.bilinear_sample_dt."""
    H, W = dt_map.shape
    u_c = np.clip(u, 0.0, W - 1.001)
    v_c = np.clip(v, 0.0, H - 1.001)
    x0 = u_c.astype(np.int32)
    y0 = v_c.astype(np.int32)
    dx = u_c - x0
    dy = v_c - y0
    v00 = dt_map[y0, x0]
    v10 = dt_map[y0, x0 + 1]
    v01 = dt_map[y0 + 1, x0]
    v11 = dt_map[y0 + 1, x0 + 1]
    return (
        (1.0 - dx) * (1.0 - dy) * v00
        + dx * (1.0 - dy) * v10
        + (1.0 - dx) * dy * v01
        + dx * dy * v11
    )


def compute_dt_init_median_px(
    X_c3: np.ndarray,
    dt_frames: list[dict[str, Any]],
    K_dt: np.ndarray,
    *,
    dt_gate_px: float = 15.0,
) -> float:
    """Pure post-hoc read-only helper evaluating initial median DT pixel residual at X_c3.

    Matches solve_dt_refine_v2's exact projection and gating (z >= 2.0, 2px image border,
    d_vals <= dt_gate_px) without modifying solve_dt_refine_v2 or mutating inputs.
    """
    X = np.asarray(X_c3, dtype=np.float64)
    R_cur = X[:3, :3]
    t_cur = X[:3, 3]
    K = np.asarray(K_dt, dtype=np.float64)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    kept: list[np.ndarray] = []
    for df in dt_frames:
        pts = np.asarray(df["pts"], dtype=np.float64)
        if pts.size == 0:
            continue
        pc = pts @ R_cur.T + t_cur
        ok = pc[:, 2] >= 2.0
        if not np.any(ok):
            continue
        pc_ok = pc[ok]
        u = fx * pc_ok[:, 0] / pc_ok[:, 2] + cx
        v = fy * pc_ok[:, 1] / pc_ok[:, 2] + cy
        W_im = float(df["W"])
        H_im = float(df["H"])
        in_b = (u >= 2.0) & (u < W_im - 2.0) & (v >= 2.0) & (v < H_im - 2.0)
        if not np.any(in_b):
            continue
        d_vals = _bilinear_sample_dt(df["dt"], u[in_b], v[in_b])
        keep_dt = d_vals <= float(dt_gate_px)
        if np.any(keep_dt):
            kept.append(d_vals[keep_dt])

    if not kept:
        return float("nan")
    return round(float(np.median(np.concatenate(kept))), 4)


def pack_dt_audit(
    X_c3: np.ndarray,
    X_dt: np.ndarray,
    dt_dg: dict[str, Any],
    dt_init_med_px: float | None,
) -> dict[str, Any]:
    """Pack post-hoc DT6 update magnitudes and solver diagnostic audit fields."""
    Xa = np.asarray(X_c3, dtype=np.float64)
    Xb = np.asarray(X_dt, dtype=np.float64)
    t_update_cm = float(np.linalg.norm(Xb[:3, 3] - Xa[:3, 3]) * 100.0)
    dR = Xb[:3, :3] @ Xa[:3, :3].T
    r_update_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(dR).as_rotvec())))

    opt_success = bool(dt_dg.get("opt_success", False))
    opt_status = dt_dg.get("opt_status")
    final_med_px = dt_dg.get("med_dt_px")

    if dt_init_med_px is None or not np.isfinite(float(dt_init_med_px)):
        init_med_out = float("nan")
    else:
        init_med_out = round(float(dt_init_med_px), 4)

    if final_med_px is None or not np.isfinite(float(final_med_px)):
        final_med_out = float("nan")
    else:
        final_med_out = round(float(final_med_px), 4)

    return {
        "dt_t_update_cm": round(t_update_cm, 4),
        "dt_r_update_deg": round(r_update_deg, 4),
        "dt_init_med_px": init_med_out,
        "dt_final_med_px": final_med_out,
        "dt_opt_status": "" if opt_status is None else int(opt_status),
        "dt_opt_ok": int(opt_success),
        "dt_hard_discard": int(not opt_success),
        "dt_oob_ratio": round(float(dt_dg.get("oob_ratio", 0.0)), 4),
        "dt_n_pts": int(dt_dg.get("n_dt", 0)),
        "dt_nfev": -1,  # unexposed by frozen solve_dt_refine_v2
    }


def compute_overall_table(
    calib_e2: list[dict[str, Any]],
    subsets: dict[str, tuple[str, ...]] = SUBSETS,
    methods: tuple[str, ...] = ROBUST_METHODS,
) -> list[dict[str, Any]]:
    """Compute per-(subset, method) aggregate metrics on E2_PGO_WIN / M0_LEGACY rows.

    Explicitly casts int(r['c3_deg']) (via _parse_int_flag) to avoid bool('0') == True.
    """
    rows: list[dict[str, Any]] = []
    for sub_name, seqs in subsets.items():
        seq_set = set(seqs)
        for method in methods:
            sub = [
                r
                for r in calib_e2
                if str(r.get("seq")) in seq_set and _row_method(r) == method
            ]
            if not sub:
                continue
            c3_t = np.asarray([float(r["c3_t_cm"]) for r in sub], dtype=np.float64)
            c3_r = np.asarray([float(r["c3_r_deg"]) for r in sub], dtype=np.float64)
            dt_t = np.asarray([float(r["dt_t_cm"]) for r in sub], dtype=np.float64)
            dt_r = np.asarray([float(r["dt_r_deg"]) for r in sub], dtype=np.float64)
            n_deg = int(sum(_parse_int_flag(r.get("c3_deg", 0)) for r in sub))

            c3_lt5 = int(np.sum(c3_t < 5.0))
            c3_lt10 = int(np.sum(c3_t < 10.0))
            c3_lt02 = int(np.sum(c3_r < 0.2))
            c3_joint = int(np.sum((c3_t < 5.0) & (c3_r < 0.2)))

            dt_lt5 = int(np.sum(dt_t < 5.0))
            dt_lt10 = int(np.sum(dt_t < 10.0))
            dt_lt02 = int(np.sum(dt_r < 0.2))
            dt_joint = int(np.sum((dt_t < 5.0) & (dt_r < 0.2)))

            rows.append({
                "subset": sub_name,
                "method": method,
                "n": len(sub),
                "c3_mean_t_cm": round(float(np.mean(c3_t)), 4),
                "c3_med_t_cm": round(float(np.median(c3_t)), 4),
                "c3_rmse_t_cm": round(float(np.sqrt(np.mean(c3_t ** 2))), 4),
                "c3_max_t_cm": round(float(np.max(c3_t)), 4),
                "c3_mean_r_deg": round(float(np.mean(c3_r)), 4),
                "c3_med_r_deg": round(float(np.median(c3_r)), 4),
                "c3_lt_5cm": c3_lt5,
                "c3_lt_10cm": c3_lt10,
                "c3_lt_02deg": c3_lt02,
                "c3_joint_ok": c3_joint,
                "dt_mean_t_cm": round(float(np.mean(dt_t)), 4),
                "dt_med_t_cm": round(float(np.median(dt_t)), 4),
                "dt_rmse_t_cm": round(float(np.sqrt(np.mean(dt_t ** 2))), 4),
                "dt_max_t_cm": round(float(np.max(dt_t)), 4),
                "dt_mean_r_deg": round(float(np.mean(dt_r)), 4),
                "dt_med_r_deg": round(float(np.median(dt_r)), 4),
                "dt_lt_5cm": dt_lt5,
                "dt_lt_10cm": dt_lt10,
                "dt_lt_02deg": dt_lt02,
                "dt_joint_ok": dt_joint,
                "lt_5cm": dt_lt5,
                "lt_10cm": dt_lt10,
                "lt_02deg": dt_lt02,
                "joint_ok": dt_joint,
                "n_deg": n_deg,
            })
    return rows


def _paired_stats(
    paired_seqs: list[str],
    vals: list[float],
    tie_tol: float,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    mean_v = float(np.mean(a))
    med_v = float(np.median(a))
    imp = int(np.sum(a < -tie_tol))
    deg = int(np.sum(a > tie_tol))
    tie = int(n - imp - deg)
    b_idx = rng.integers(0, n, size=(int(n_boot), n))
    bm = np.mean(a[b_idx], axis=1)
    ci_lo, ci_hi = np.percentile(bm, [2.5, 97.5])
    nz = a[np.abs(a) > 1e-12]
    p_wil = float(wilcoxon(nz).pvalue) if len(nz) >= 1 else 1.0

    if n >= 2:
        total = float(np.sum(a))
        loo_means = np.asarray([(total - float(a[i])) / (n - 1) for i in range(n)], dtype=np.float64)
        loso_min = round(float(np.min(loo_means)), 4)
        loso_max = round(float(np.max(loo_means)), 4)
        most_idx = int(np.argmax(np.abs(loo_means - mean_v)))
        most_seq = str(paired_seqs[most_idx])
    else:
        loso_min = float("nan")
        loso_max = float("nan")
        most_seq = ""

    return {
        "n": n,
        "mean": round(mean_v, 4),
        "median": round(med_v, 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "wilcoxon_p": round(p_wil, 6),
        "n_imp": imp,
        "n_deg": deg,
        "n_tie": tie,
        "worst_deg": round(float(np.max(a)), 4),
        "best_imp": round(float(np.min(a)), 4),
        "loso_min_mean": loso_min,
        "loso_max_mean": loso_max,
        "loso_most_influential_seq": most_seq,
    }


def compute_paired_comparisons(
    calib_e2: list[dict[str, Any]],
    subsets: dict[str, tuple[str, ...]] = SUBSETS,
    n_boot: int = 10000,
    seed: int = 0,
    comparisons: tuple[tuple[str, str, str], ...] = PAIRED_COMPARISONS,
) -> list[dict[str, Any]]:
    """Compute sequence-level paired bootstrap 95% CI, Wilcoxon p, tie counts, and LOSO sensitivity.

    Negative delta (new - old < -tie_tol) counts as an improvement.
    """
    idx = {(str(r["seq"]), _row_method(r)): r for r in calib_e2}
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for sub_name, seqs in subsets.items():
        for metric_col, tie_tol in (
            ("c3_t_cm", TIE_T_CM),
            ("dt_t_cm", TIE_T_CM),
            ("dt_r_deg", TIE_R_DEG),
        ):
            for cname, m_new, m_old in comparisons:
                p_seqs: list[str] = []
                ds: list[float] = []
                for s in seqs:
                    ss = str(s)
                    if (ss, m_new) in idx and (ss, m_old) in idx:
                        p_seqs.append(ss)
                        ds.append(float(idx[(ss, m_new)][metric_col]) - float(idx[(ss, m_old)][metric_col]))
                if not ds:
                    continue
                st = _paired_stats(p_seqs, ds, tie_tol, rng, n_boot)
                rows.append({
                    "subset": sub_name,
                    "metric": metric_col,
                    "comparison": cname,
                    "new_method": m_new,
                    "ref_method": m_old,
                    "tie_tol": tie_tol,
                    **st,
                })
    return rows
