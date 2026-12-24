#!/usr/bin/env python3
"""SPADE-EXP-104B core geometry and trajectory evaluation metrics (SE(3) rigid, scale=1).

Pure evaluation module: never modifies poses, never uses GT for selection, and never
touches any production solver under src/.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp104_window_and_pgo import se3_inv, so3_log

RPE_LAGS: tuple[int, ...] = (2, 10, 20, 30, 40, 60)
FRAME_DIST_BINS: tuple[tuple[str, int, int], ...] = (
    ("1-10", 1, 10),
    ("11-20", 11, 20),
    ("21-30", 21, 30),
    ("31-40", 31, 40),
)
PATH_DIST_BINS: tuple[tuple[str, float, float], ...] = (
    ("0-10m", 0.0, 10.0),
    ("10-20m", 10.0, 20.0),
    ("20-40m", 20.0, 40.0),
    ("40-60m", 40.0, 60.0),
    (">=60m", 60.0, float("inf")),
)


def _stats_dict(vals: NDArray[np.float64], prefix: str, unit_suffix: str) -> dict[str, float]:
    if len(vals) == 0:
        return {
            f"{prefix}_rmse_{unit_suffix}": float("nan"),
            f"{prefix}_mean_{unit_suffix}": float("nan"),
            f"{prefix}_med_{unit_suffix}": float("nan"),
            f"{prefix}_p90_{unit_suffix}": float("nan"),
            f"{prefix}_max_{unit_suffix}": float("nan"),
        }
    return {
        f"{prefix}_rmse_{unit_suffix}": float(np.sqrt(np.mean(vals * vals))),
        f"{prefix}_mean_{unit_suffix}": float(np.mean(vals)),
        f"{prefix}_med_{unit_suffix}": float(np.median(vals)),
        f"{prefix}_p90_{unit_suffix}": float(np.percentile(vals, 90)),
        f"{prefix}_max_{unit_suffix}": float(np.max(vals)),
    }


def se3_umeyama_align(
    P_est: NDArray[np.float64],
    P_gt: NDArray[np.float64],
    *,
    rank_rel_tol: float = 1e-4,
    degen_ratio_thresh: float = 0.05,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Closed-form rigid SE(3) Umeyama alignment with fixed scale = 1 and det(R) = +1.

    Minimizes sum_i ||p_gt_i - (R p_est_i + t)||^2 subject to R in SO(3).
    """
    Pe = np.asarray(P_est, dtype=np.float64)
    Pg = np.asarray(P_gt, dtype=np.float64)
    if Pe.ndim != 2 or Pe.shape[1] != 3 or Pg.shape != Pe.shape:
        raise ValueError(f"Expected matching (N, 3) arrays, got {Pe.shape} vs {Pg.shape}")
    if len(Pe) < 3:
        raise ValueError(f"Need at least 3 points for SE(3) Umeyama, got {len(Pe)}")

    mu_e = Pe.mean(axis=0)
    mu_g = Pg.mean(axis=0)
    Xe = Pe - mu_e
    Xg = Pg - mu_g

    # Singular values of centered estimated trajectory (detect straight-line degeneracy)
    sv_pos = np.linalg.svd(Xe, compute_uv=False)
    s1 = float(sv_pos[0]) if len(sv_pos) > 0 else 0.0
    s2 = float(sv_pos[1]) if len(sv_pos) > 1 else 0.0
    s3 = float(sv_pos[2]) if len(sv_pos) > 2 else 0.0
    s2_over_s1 = (s2 / s1) if s1 > 1e-12 else 0.0
    s3_over_s1 = (s3 / s1) if s1 > 1e-12 else 0.0
    num_rank = int(np.sum(sv_pos > rank_rel_tol * max(s1, 1e-12))) if s1 > 1e-12 else 0
    is_degenerate = bool(num_rank < 2 or s2_over_s1 < degen_ratio_thresh)

    # Cross-covariance H = (1/N) * Xg^T @ Xe  =>  R = U @ S @ Vt
    H = (Xg.T @ Xe) / float(len(Pe))
    U, _, Vt = np.linalg.svd(H)
    S = np.eye(3, dtype=np.float64)
    if float(np.linalg.det(U @ Vt)) < 0.0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    # Numerical safety check: ensure proper SO(3)
    det_r = float(np.linalg.det(R))
    if det_r < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
        det_r = float(np.linalg.det(R))
    t = mu_g - R @ mu_e

    T_align = np.eye(4, dtype=np.float64)
    T_align[:3, :3] = R
    T_align[:3, 3] = t

    diag = {
        "sv1": s1,
        "sv2": s2,
        "sv3": s3,
        "s2_over_s1": s2_over_s1,
        "s3_over_s1": s3_over_s1,
        "numerical_rank": num_rank,
        "is_degenerate": is_degenerate,
        "det_R_align": det_r,
    }
    return T_align, diag


def eval_ate_se3(
    T_est: NDArray[np.float64],
    T_gt: NDArray[np.float64],
) -> dict[str, Any]:
    """Compute rigid SE(3) Umeyama ATE (scale=1) on matched (N, 4, 4) pose arrays."""
    Te = np.asarray(T_est, dtype=np.float64)
    Tg = np.asarray(T_gt, dtype=np.float64)
    if Te.shape != Tg.shape or Te.ndim != 3 or Te.shape[1:] != (4, 4):
        raise ValueError(f"Expected matching (N, 4, 4) arrays, got {Te.shape} vs {Tg.shape}")

    T_align, diag = se3_umeyama_align(Te[:, :3, 3], Tg[:, :3, 3])
    R_al = T_align[:3, :3]
    t_al = T_align[:3, 3]

    p_aligned = Te[:, :3, 3] @ R_al.T + t_al
    e_t_cm = np.linalg.norm(Tg[:, :3, 3] - p_aligned, axis=1) * 100.0

    R_aligned = np.einsum("ij,njk->nik", R_al, Te[:, :3, :3])
    e_r_deg = np.empty(len(Te), dtype=np.float64)
    for i in range(len(Te)):
        dR = Tg[i, :3, :3].T @ R_aligned[i]
        e_r_deg[i] = math.degrees(float(np.linalg.norm(so3_log(dR))))

    out: dict[str, Any] = {"n_poses": int(len(Te))}
    out.update(_stats_dict(e_t_cm, "ate_t", "cm"))
    out.update(_stats_dict(e_r_deg, "ate_r", "deg"))
    out.update(diag)
    return out


def eval_first_frame_aligned(
    T_est: NDArray[np.float64],
    T_gt: NDArray[np.float64],
) -> dict[str, float]:
    """Align by first pose T_align = T_gt[0] @ inv(T_est[0]) and compute RMSE + endpoint error."""
    Te = np.asarray(T_est, dtype=np.float64)
    Tg = np.asarray(T_gt, dtype=np.float64)
    T_align = Tg[0] @ se3_inv(Te[0])
    R_al = T_align[:3, :3]
    t_al = T_align[:3, 3]

    p_aligned = Te[:, :3, 3] @ R_al.T + t_al
    e_t_cm = np.linalg.norm(Tg[:, :3, 3] - p_aligned, axis=1) * 100.0
    R_aligned = np.einsum("ij,njk->nik", R_al, Te[:, :3, :3])
    e_r_deg = np.array(
        [math.degrees(float(np.linalg.norm(so3_log(Tg[i, :3, :3].T @ R_aligned[i])))) for i in range(len(Te))],
        dtype=np.float64,
    )
    return {
        "ff_t_rmse_cm": float(np.sqrt(np.mean(e_t_cm * e_t_cm))),
        "ff_r_rmse_deg": float(np.sqrt(np.mean(e_r_deg * e_r_deg))),
        "end_t_cm": float(e_t_cm[-1]),
        "end_r_deg": float(e_r_deg[-1]),
    }


def eval_anchor_relative(
    T_est_by_fid: dict[int, NDArray[np.float64]],
    T_gt_all: NDArray[np.float64],
    anchor_fid: int,
    frame_ids: Sequence[int],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Compute anchor-relative pose errors Z_ai = inv(T_a) @ T_i, E_ai = inv(Z_gt) @ Z_est."""
    anc = int(anchor_fid)
    fids = [int(f) for f in frame_ids]
    T_ea_inv = se3_inv(T_est_by_fid[anc])
    T_ga_inv = se3_inv(T_gt_all[anc])

    # Precompute cumulative GT path distance along sorted frame_ids
    fids_sorted = sorted(set(fids + [anc]))
    cum_s: dict[int, float] = {fids_sorted[0]: 0.0}
    for k in range(1, len(fids_sorted)):
        fp, fc = fids_sorted[k - 1], fids_sorted[k]
        cum_s[fc] = cum_s[fp] + float(np.linalg.norm(T_gt_all[fc, :3, 3] - T_gt_all[fp, :3, 3]))
    anc_s = cum_s[anc]

    e_t_all, e_r_all = [], []
    per_frame: list[dict[str, Any]] = []
    for f in fids:
        Ze = T_ea_inv @ T_est_by_fid[f]
        Zg = T_ga_inv @ T_gt_all[f]
        E = se3_inv(Zg) @ Ze
        et_cm = float(np.linalg.norm(E[:3, 3])) * 100.0
        er_deg = math.degrees(float(np.linalg.norm(so3_log(E[:3, :3]))))
        e_t_all.append(et_cm)
        e_r_all.append(er_deg)
        per_frame.append({
            "fid": f,
            "frame_dist": abs(f - anc),
            "gt_path_dist_m": abs(cum_s[f] - anc_s),
            "e_t_cm": et_cm,
            "e_r_deg": er_deg,
        })

    ta = np.asarray(e_t_all, dtype=np.float64)
    ra = np.asarray(e_r_all, dtype=np.float64)
    # Exclude anchor self-comparison (0, 0) only for distance bins; keep all for RMSE per spec
    summary: dict[str, float] = {"n_frames": int(len(fids))}
    summary.update(_stats_dict(ta, "anc_t", "cm"))
    summary.update(_stats_dict(ra, "anc_r", "deg"))
    # Also record non-anchor stats explicitly for transparency
    non_anc_t = np.array([r["e_t_cm"] for r in per_frame if r["fid"] != anc], dtype=np.float64)
    non_anc_r = np.array([r["e_r_deg"] for r in per_frame if r["fid"] != anc], dtype=np.float64)
    summary["anc_t_rmse_no_self_cm"] = float(np.sqrt(np.mean(non_anc_t * non_anc_t))) if len(non_anc_t) else float("nan")
    summary["anc_r_rmse_no_self_deg"] = float(np.sqrt(np.mean(non_anc_r * non_anc_r))) if len(non_anc_r) else float("nan")
    return summary, per_frame


def common_frame_intersection(
    pose_dicts: Sequence[dict[int, NDArray[np.float64]]],
    requested_fids: Sequence[int] | None = None,
) -> list[int]:
    """Return sorted exact intersection of valid finite frame IDs across all pose dicts."""
    if not pose_dicts:
        return []
    sets = []
    for d in pose_dicts:
        valid = {int(f) for f, T in d.items() if np.isfinite(T).all()}
        sets.append(valid)
    inter = set.intersection(*sets)
    if requested_fids is not None:
        inter &= {int(f) for f in requested_fids}
    return sorted(inter)


def eval_common_pair_rpe(
    T_est_by_fid: dict[int, NDArray[np.float64]],
    T_gt_all: NDArray[np.float64],
    pairs_by_lag: dict[int, Sequence[tuple[int, int]]],
    *,
    return_per_pair: bool = False,
) -> dict[int, dict[str, Any]]:
    """Compute RPE on exact pre-specified (fi, fj) pairs per lag."""
    out: dict[int, dict[str, Any]] = {}
    for lag, pairs in pairs_by_lag.items():
        t_errs, r_errs = [], []
        pair_rows = []
        for fi, fj in pairs:
            fi, fj = int(fi), int(fj)
            Ze = se3_inv(T_est_by_fid[fi]) @ T_est_by_fid[fj]
            Zg = se3_inv(T_gt_all[fi]) @ T_gt_all[fj]
            E = se3_inv(Zg) @ Ze
            et_cm = float(np.linalg.norm(E[:3, 3])) * 100.0
            er_deg = math.degrees(float(np.linalg.norm(so3_log(E[:3, :3]))))
            t_errs.append(et_cm)
            r_errs.append(er_deg)
            if return_per_pair:
                pair_rows.append({
                    "fi": fi,
                    "fj": fj,
                    "lag": int(lag),
                    "gt_rel_t_m": float(np.linalg.norm(Zg[:3, 3])),
                    "est_rel_t_m": float(np.linalg.norm(Ze[:3, 3])),
                    "e_t_cm": et_cm,
                    "e_r_deg": er_deg,
                })
        ta = np.asarray(t_errs, dtype=np.float64)
        ra = np.asarray(r_errs, dtype=np.float64)
        rec: dict[str, Any] = {"n_pairs": int(len(pairs))}
        rec.update(_stats_dict(ta, "rpe_t", "cm"))
        rec.update(_stats_dict(ra, "rpe_r", "deg"))
        if return_per_pair:
            rec["pairs"] = pair_rows
        out[int(lag)] = rec
    return out


def compute_path_length_m(T_gt_all: NDArray[np.float64], frame_ids: Sequence[int]) -> float:
    fids = sorted(int(f) for f in frame_ids)
    if len(fids) < 2:
        return 0.0
    pts = T_gt_all[fids, :3, 3]
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def segment_length_bin(seg_len: int) -> str:
    if seg_len <= 100:
        return "<=100"
    if seg_len <= 200:
        return "101-200"
    if seg_len <= 400:
        return "201-400"
    return ">=401"


def dedup_window_pairs_closest_anchor(
    pairs_with_meta: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """GT-free deterministic dedup of overlapping window pairs.

    For each unique (seq, fi, fj, lag), selects the window whose anchor_frame is closest
    to the pair midpoint (fi + fj) / 2 (tie-break by lower win_id). Never inspects GT error.
    """
    best: dict[tuple[Any, int, int, int], dict[str, Any]] = {}
    for rec in pairs_with_meta:
        key = (rec["seq"], int(rec["fi"]), int(rec["fj"]), int(rec["lag"]))
        mid = 0.5 * (int(rec["fi"]) + int(rec["fj"]))
        score = (abs(float(rec["anchor_frame"]) - mid), int(rec["win_id"]))
        if key not in best:
            best[key] = rec
        else:
            prev = best[key]
            prev_score = (abs(float(prev["anchor_frame"]) - mid), int(prev["win_id"]))
            if score < prev_score:
                best[key] = rec
    return list(best.values())


def detect_pose_jumps(
    T_est_by_fid: dict[int, NDArray[np.float64]],
    T_gt_all: NDArray[np.float64],
    frame_ids: Sequence[int],
    *,
    lag: int = 2,
    thresh_t_m: float = 0.5,
    thresh_r_deg: float = 2.0,
) -> list[dict[str, Any]]:
    """Detect consecutive pairs where relative motion deviates sharply from GT."""
    fset = set(int(f) for f in frame_ids)
    jumps = []
    for f in sorted(fset):
        if (f + lag) not in fset:
            continue
        Ze = se3_inv(T_est_by_fid[f]) @ T_est_by_fid[f + lag]
        Zg = se3_inv(T_gt_all[f]) @ T_gt_all[f + lag]
        E = se3_inv(Zg) @ Ze
        et_m = float(np.linalg.norm(E[:3, 3]))
        er_deg = math.degrees(float(np.linalg.norm(so3_log(E[:3, :3]))))
        if et_m > thresh_t_m or er_deg > thresh_r_deg:
            jumps.append({"fi": f, "fj": f + lag, "e_t_m": et_m, "e_r_deg": er_deg})
    return jumps


def check_se3_orthonormality(T_arr: NDArray[np.float64]) -> dict[str, Any]:
    """Audit (N, 4, 4) SE(3) array for finiteness, orthogonality, det(R)=+1, bottom row."""
    arr = np.asarray(T_arr, dtype=np.float64)
    n = len(arr)
    n_nonfinite = int(np.sum(~np.all(np.isfinite(arr), axis=(1, 2))))
    if n == 0:
        return {"n": 0, "n_nonfinite": 0, "max_ortho_err": 0.0, "min_det": 1.0, "max_det": 1.0, "max_row4_err": 0.0}
    R = arr[:, :3, :3]
    I3 = np.eye(3, dtype=np.float64)[None]
    RtR = np.einsum("nji,njk->nik", R, R)
    max_ortho = float(np.max(np.abs(RtR - I3)))
    dets = np.linalg.det(R)
    row4_err = float(np.max(np.abs(arr[:, 3, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
    return {
        "n": n,
        "n_nonfinite": n_nonfinite,
        "max_ortho_err": max_ortho,
        "min_det": float(np.min(dets)),
        "max_det": float(np.max(dets)),
        "max_row4_err": row4_err,
    }
