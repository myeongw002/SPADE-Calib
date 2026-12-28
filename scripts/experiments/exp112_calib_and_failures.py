#!/usr/bin/env python3
"""SPADE-EXP-112 Agent D: Calibration Performance, Seq 02 ty Bias & Hard-Discard Analysis.

Strictly diagnostic-only and read-only on src/, prior results/*, and prior exp104..111 scripts.
Sets single-thread BLAS/OMP env vars prior to importing NumPy/SciPy.
GT is strictly post-hoc only (never passed into optimization or LOFO ranking).
No plotting or figure generation.

Outputs (under out_dir):
  - calibration_per_seq.csv
  - dt_iteration_trace.csv
  - natural_xc3_propagation_summary.json
  - seq02_ty_contribution.csv          (when "02" is in seqs)
  - hard_discard_analysis.csv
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
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_p1_ablation_all11 import solve_dt_refine_v2 as solve_dt_refine_v2_orig
from exp112_common import (
    ALL_SEQS,
    CONFIG_HASH,
    CONFIG_VERSION,
    DT_CANNY_HI,
    DT_CANNY_LO,
    DT_GATE_PX,
    DT_IMG_BLUR_KSIZE,
    DT_IMG_BLUR_SIGMA,
    F_SCALE_DT_PX,
    MAX_NFEV,
    OOB_PENALTY,
    OUT_DIR,
    REF_DT6_EXPECTED,
    collect_dt_active,
    compute_analytic_dt_jacobian,
    eval_dt_residuals_and_cost,
    eval_pose_vs_gt,
    json_default,
    load_exp112_seq_data,
    load_natural_xc3_pool,
    pose_diff_metrics,
    solve_dt_refine_v2_audited,
    write_csv_rows,
)

# ---------------------------------------------------------------------------
# Classifiers & math helpers
# ---------------------------------------------------------------------------
DEPTH_BINS: tuple[tuple[str, float, float], ...] = (
    ("0-5", 0.0, 5.0),
    ("5-10", 5.0, 10.0),
    ("10-20", 10.0, 20.0),
    ("20-30", 20.0, 30.0),
    ("30-50", 30.0, 50.0),
    ("50+", 50.0, float("inf")),
)

DIAG_MAX_NFEV: int = 100


def classify_tr_tradeoff(
    d_t_cm: float,
    d_r_deg: float,
    *,
    solver_failed: bool = False,
    t_eps_cm: float = 0.1,
    r_eps_deg: float = 0.01,
) -> str:
    """Classify T/R error change (after - before; negative = improved).

    A: T↓ R↓
    B: T↓ R↑
    C: T↑ R↓
    D: T↑ R↑
    E: negligible (|ΔT| < 0.1 cm and |ΔR| < 0.01 deg)
    F: solver failure / hard-discard
    """
    if solver_failed:
        return "F"
    if not (math.isfinite(d_t_cm) and math.isfinite(d_r_deg)):
        return "F"
    if abs(d_t_cm) < t_eps_cm and abs(d_r_deg) < r_eps_deg:
        return "E"
    if d_t_cm < 0.0 and d_r_deg < 0.0:
        return "A"
    if d_t_cm < 0.0 and d_r_deg >= 0.0:
        return "B"
    if d_t_cm >= 0.0 and d_r_deg < 0.0:
        return "C"
    return "D"


def compute_linear_influence(
    H_full: np.ndarray,
    g_part: np.ndarray,
    *,
    rcond: float = 1e-10,
) -> np.ndarray:
    """Exact drop-one linearized parameter shift Δξ_{-part} - Δξ_full = +H^{-1} g_part.

    Convention: objective C(ξ) has gradient g = dC/dξ at ξ=0 and Gauss-Newton Hessian H >= 0.
    A full GN step is Δξ_full = -H^{-1} g.
    A subset pushing ty positively reduces cost when moving in +ty, so g_part[4] < 0;
    dropping it shifts the linearized ty estimate by +[H^{-1} g_part][4] < 0 (negatively).
    """
    H = np.asarray(H_full, dtype=np.float64)
    g = np.asarray(g_part, dtype=np.float64).reshape(6)
    try:
        cond = float(np.linalg.cond(H))
    except np.linalg.LinAlgError:
        cond = float("inf")
    if math.isfinite(cond) and cond < 1e10:
        return np.linalg.solve(H, g)
    return np.linalg.pinv(H, rcond=rcond) @ g


def _run_has_failure(diag: dict[str, Any]) -> bool:
    traces = diag.get("outer_traces", [])
    if not traces:
        return True
    for tr in traces:
        if tr.get("skipped_insufficient", False):
            return True
        st = tr.get("opt_status")
        if st is None or int(st) == 0 or not bool(tr.get("opt_success", False)):
            return True
    return False


def _returned_pose_stage(diag: dict[str, Any]) -> str:
    traces = diag.get("outer_traces", [])
    last_acc = -1
    for tr in traces:
        if bool(tr.get("accepted", False)):
            last_acc = int(tr["iter"])
    if last_acc < 0:
        return "X_c3"
    return f"after_it{last_acc}"


def _fmt_vec(vals: list[float] | np.ndarray, ndigits: int = 8) -> str:
    return json.dumps([round(float(v), ndigits) if math.isfinite(float(v)) else None for v in vals])


def _extract_gt_cols(ev: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    return {
        f"{prefix}t_cm": round(float(ev["t_cm"]), 6),
        f"{prefix}tx_cm": round(float(ev["tx_cm"]), 6),
        f"{prefix}ty_cm": round(float(ev["ty_cm"]), 6),
        f"{prefix}tz_cm": round(float(ev["tz_cm"]), 6),
        f"{prefix}r_deg": round(float(ev["r_deg"]), 6),
        f"{prefix}rx_deg": round(float(ev["rx_deg"]), 6),
        f"{prefix}ry_deg": round(float(ev["ry_deg"]), 6),
        f"{prefix}rz_deg": round(float(ev["rz_deg"]), 6),
        f"{prefix}joint_ok": int(ev["joint_ok"]),
    }


def _classify_nfev100_outcome(
    diag_100: dict[str, Any],
    ev_45: dict[str, Any],
    ev_100: dict[str, Any],
) -> str:
    if _run_has_failure(diag_100):
        return "still_status0"
    d_t = float(ev_100["t_cm"]) - float(ev_45["t_cm"])
    d_r = float(ev_100["r_deg"]) - float(ev_45["r_deg"])
    if abs(d_t) < 0.1 and abs(d_r) < 0.01:
        return "unchanged"
    if d_t < 0.0:
        return "gt_improved"
    return "gt_worsened_wrong_basin"


# ---------------------------------------------------------------------------
# Sobel / Canny edge orientation helper (for Seq 02 ty analysis)
# ---------------------------------------------------------------------------
def _compute_nearest_canny_orientations(
    img_path: Path,
    u: np.ndarray,
    v: np.ndarray,
    *,
    grad_min: float = 1e-6,
) -> np.ndarray:
    """Classify projected points into {'H','V','D','U'} using Sobel on nearest Canny edge pixel.

    Horizontal edge (H): edge tangent near horizontal => image gradient near vertical (|gy| dominates, angle >= 67.5 deg).
    Vertical edge (V):   edge tangent near vertical   => image gradient near horizontal (|gx| dominates, angle <= 22.5 deg).
    Diagonal edge (D):   22.5 deg < angle(|gy|, |gx|) < 67.5 deg.
    Unknown (U):         missing image, no edges, or degenerate gradient.
    """
    n = len(u)
    if n == 0:
        return np.empty(0, dtype="<U1")
    if not img_path.is_file():
        return np.full(n, "U", dtype="<U1")
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return np.full(n, "U", dtype="<U1")

    H_im, W_im = gray.shape
    blur = cv2.GaussianBlur(gray, DT_IMG_BLUR_KSIZE, DT_IMG_BLUR_SIGMA)
    edges = cv2.Canny(blur, DT_CANNY_LO, DT_CANNY_HI)
    if not np.any(edges > 0):
        return np.full(n, "U", dtype="<U1")

    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)

    _, (ny, nx) = distance_transform_edt(edges == 0, return_indices=True)
    ui = np.clip(np.rint(u).astype(np.int32), 0, W_im - 1)
    vi = np.clip(np.rint(v).astype(np.int32), 0, H_im - 1)
    ey = ny[vi, ui]
    ex = nx[vi, ui]
    gxs = gx[ey, ex]
    gys = gy[ey, ex]
    mag = np.hypot(gxs, gys)
    ang = np.degrees(np.arctan2(np.abs(gys), np.abs(gxs)))  # [0, 90]

    out = np.full(n, "D", dtype="<U1")
    out[ang >= 67.5] = "H"
    out[ang <= 22.5] = "V"
    out[mag < grad_min] = "U"
    return out


def _orientation_counts(labels: np.ndarray) -> dict[str, int]:
    return {
        "n_horiz": int(np.sum(labels == "H")),
        "n_vert": int(np.sum(labels == "V")),
        "n_diag": int(np.sum(labels == "D")),
        "n_unknown": int(np.sum(labels == "U")),
    }


def _active_set_point_keys(active: list[dict[str, Any]]) -> set[tuple[int, int]]:
    keys: set[tuple[int, int]] = set()
    for item in active:
        fi = int(item["frame_list_idx"])
        for pid in item["orig_pt_idx"]:
            keys.add((fi, int(pid)))
    return keys


# ---------------------------------------------------------------------------
# Focused Diagnosis A: Seq 02 ty Bias
# ---------------------------------------------------------------------------
SEQ02_FIELDNAMES: list[str] = [
    "seq",
    "eval_pose",
    "group_type",
    "group_id",
    "frame_list_idx",
    "frame_id",
    "n_edges",
    "depth_med_m",
    "n_horiz",
    "n_vert",
    "n_diag",
    "n_unknown",
    "H_yy",
    "H_pitch_y",
    "g_y",
    "g_pitch",
    "dt_med_px",
    "linear_influence_y_cm",
    "linear_influence_pitch_deg",
    "linear_influence_rank",
    "lofo_selected",
    "lofo_rank_reason",
    "actual_lofo_dty_cm",
    "actual_lofo_dt_cm",
    "actual_lofo_dr_deg",
    "actual_lofo_dt_error_cm",
    "actual_lofo_ty_error_cm",
    "actual_lofo_r_deg",
    "pred_vs_actual_ratio",
    "lofo_opt_status",
    "lofo_opt_success",
    "lofo_nfev",
    "notes",
]


def _decompose_pose_dt(
    X_eval: np.ndarray,
    dt_frames: list[dict[str, Any]],
    K: np.ndarray,
    img_dir: Path,
    *,
    fixed_active: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute exact IRLS gradient, GN Hessian, per-point attributes, and Sobel orientations."""
    if fixed_active is None:
        active, n_tot = collect_dt_active(X_eval, dt_frames, K, dt_gate_px=DT_GATE_PX)
    else:
        active = fixed_active
        n_tot = int(sum(len(a["pts"]) for a in active))

    R0 = X_eval[:3, :3].copy()
    t0 = X_eval[:3, 3].copy()
    xi0 = np.zeros(6, dtype=np.float64)

    ev = eval_dt_residuals_and_cost(
        xi0, R0, t0, active, K, f_scale_dt_px=F_SCALE_DT_PX, dt_gate_px=DT_GATE_PX, oob_penalty=OOB_PENALTY
    )
    J, _, _ = compute_analytic_dt_jacobian(
        xi0, R0, t0, active, K, f_scale_dt_px=F_SCALE_DT_PX, dt_gate_px=DT_GATE_PX, oob_penalty=OOB_PENALTY
    )

    r_raw = ev["r_raw"]
    r_scaled = ev["r_scaled"]
    w_irls = ev["w_irls"]
    u_all = ev["u"]
    v_all = ev["v"]
    z_cam_all = ev["z_raw"]

    # Per-point gradient & Hessian contributions:
    # g = sum_i w_irls[i] * r_scaled[i] * J[i]
    # H = sum_i w_irls[i] * J[i]^T J[i]
    g_pts = J * (w_irls * r_scaled)[:, None]  # (N, 6)
    g_total = np.sum(g_pts, axis=0)
    H_total = (J * w_irls[:, None]).T @ J
    H_total = 0.5 * (H_total + H_total.T)

    # Concatenate per-point metadata
    fi_parts, fid_parts, z_lidar_parts, H_im_parts, orient_parts = [], [], [], [], []
    # Build per-image Canny/Sobel maps once per frame_id for speed
    canny_sobel_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int] | None] = {}
    offset = 0
    frame_slices: dict[int, tuple[int, int, int]] = {}  # frame_list_idx -> (start, end, frame_id)
    for item in active:
        fi = int(item["frame_list_idx"])
        fid = int(item["frame_id"])
        pts = item["pts"]
        n_f = len(pts)
        u_f = u_all[offset : offset + n_f]
        v_f = v_all[offset : offset + n_f]
        frame_slices[fi] = (offset, offset + n_f, fid)
        offset += n_f

        fi_parts.append(np.full(n_f, fi, dtype=np.int32))
        fid_parts.append(np.full(n_f, fid, dtype=np.int32))
        z_lidar_parts.append(pts[:, 2].astype(np.float64))
        H_im_parts.append(np.full(n_f, float(item["H"]), dtype=np.float64))

        if fid not in canny_sobel_cache:
            img_p = img_dir / f"{fid:06d}.png"
            gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE) if img_p.is_file() else None
            if gray is None:
                canny_sobel_cache[fid] = None
            else:
                blur = cv2.GaussianBlur(gray, DT_IMG_BLUR_KSIZE, DT_IMG_BLUR_SIGMA)
                edges = cv2.Canny(blur, DT_CANNY_LO, DT_CANNY_HI)
                if not np.any(edges > 0):
                    canny_sobel_cache[fid] = None
                else:
                    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
                    gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
                    _, (ny, nx) = distance_transform_edt(edges == 0, return_indices=True)
                    canny_sobel_cache[fid] = (gx, gy, ny, nx, gray.shape[0], gray.shape[1])

        cs = canny_sobel_cache[fid]
        if cs is None:
            orient_f = np.full(n_f, "U", dtype="<U1")
        else:
            gx, gy, ny, nx, H_im, W_im = cs
            ui = np.clip(np.rint(u_f).astype(np.int32), 0, W_im - 1)
            vi = np.clip(np.rint(v_f).astype(np.int32), 0, H_im - 1)
            ey = ny[vi, ui]
            ex = nx[vi, ui]
            gxs = gx[ey, ex]
            gys = gy[ey, ex]
            mag = np.hypot(gxs, gys)
            ang = np.degrees(np.arctan2(np.abs(gys), np.abs(gxs)))
            orient_f = np.full(n_f, "D", dtype="<U1")
            orient_f[ang >= 67.5] = "H"
            orient_f[ang <= 22.5] = "V"
            orient_f[mag < 1e-6] = "U"
        orient_parts.append(orient_f)

    return {
        "active": active,
        "n_tot": n_tot,
        "cost": float(ev["cost"]),
        "r_raw": r_raw,
        "r_scaled": r_scaled,
        "w_irls": w_irls,
        "J": J,
        "g_pts": g_pts,
        "g_total": g_total,
        "H_total": H_total,
        "u": u_all,
        "v": v_all,
        "z_cam": z_cam_all,
        "z_lidar": np.concatenate(z_lidar_parts),
        "H_im": np.concatenate(H_im_parts),
        "frame_list_idx": np.concatenate(fi_parts),
        "frame_id": np.concatenate(fid_parts),
        "orient": np.concatenate(orient_parts),
        "frame_slices": frame_slices,
    }


def _summarize_mask_row(
    dec: dict[str, Any],
    mask: np.ndarray,
    *,
    seq: str,
    eval_pose: str,
    group_type: str,
    group_id: str,
    frame_list_idx: Any = "",
    frame_id: Any = "",
) -> dict[str, Any]:
    idx = np.flatnonzero(mask)
    n_e = int(len(idx))
    if n_e == 0:
        return {
            "seq": seq,
            "eval_pose": eval_pose,
            "group_type": group_type,
            "group_id": group_id,
            "frame_list_idx": frame_list_idx,
            "frame_id": frame_id,
            "n_edges": 0,
            "depth_med_m": "",
            "n_horiz": 0,
            "n_vert": 0,
            "n_diag": 0,
            "n_unknown": 0,
            "H_yy": 0.0,
            "H_pitch_y": 0.0,
            "g_y": 0.0,
            "g_pitch": 0.0,
            "dt_med_px": "",
            "linear_influence_y_cm": 0.0,
            "linear_influence_pitch_deg": 0.0,
            "linear_influence_rank": "",
            "lofo_selected": 0,
            "lofo_rank_reason": "",
            "actual_lofo_dty_cm": "",
            "actual_lofo_dt_cm": "",
            "actual_lofo_dr_deg": "",
            "actual_lofo_dt_error_cm": "",
            "actual_lofo_ty_error_cm": "",
            "actual_lofo_r_deg": "",
            "pred_vs_actual_ratio": "",
            "lofo_opt_status": "",
            "lofo_opt_success": "",
            "lofo_nfev": "",
            "notes": "",
        }
    J_s = dec["J"][idx]
    w_s = dec["w_irls"][idx]
    g_s = np.sum(dec["g_pts"][idx], axis=0)
    H_s = (J_s * w_s[:, None]).T @ J_s
    H_s = 0.5 * (H_s + H_s.T)
    infl = compute_linear_influence(dec["H_total"], g_s)
    oc = _orientation_counts(dec["orient"][idx])
    return {
        "seq": seq,
        "eval_pose": eval_pose,
        "group_type": group_type,
        "group_id": group_id,
        "frame_list_idx": frame_list_idx,
        "frame_id": frame_id,
        "n_edges": n_e,
        "depth_med_m": round(float(np.median(dec["z_cam"][idx])), 4),
        "n_horiz": oc["n_horiz"],
        "n_vert": oc["n_vert"],
        "n_diag": oc["n_diag"],
        "n_unknown": oc["n_unknown"],
        "H_yy": float(H_s[4, 4]),
        "H_pitch_y": float(H_s[0, 4]),
        "g_y": float(g_s[4]),
        "g_pitch": float(g_s[0]),
        "dt_med_px": round(float(np.median(dec["r_raw"][idx])), 4),
        "linear_influence_y_cm": float(infl[4] * 100.0),
        "linear_influence_pitch_deg": float(np.degrees(infl[0])),
        "linear_influence_rank": "",
        "lofo_selected": 0,
        "lofo_rank_reason": "",
        "actual_lofo_dty_cm": "",
        "actual_lofo_dt_cm": "",
        "actual_lofo_dr_deg": "",
        "actual_lofo_dt_error_cm": "",
        "actual_lofo_ty_error_cm": "",
        "actual_lofo_r_deg": "",
        "pred_vs_actual_ratio": "",
        "lofo_opt_status": "",
        "lofo_opt_success": "",
        "lofo_nfev": "",
        "notes": "",
    }


def _select_lofo_frames_gt_free(frame_rows: list[dict[str, Any]], max_frames: int = 12) -> dict[int, str]:
    """Select top frames strictly GT-free: union of top-6 |linear_influence_y|, top-4 |g_y|, top-4 H_yy."""
    valid = [r for r in frame_rows if int(r["n_edges"]) > 0]
    by_infl = [int(r["frame_list_idx"]) for r in sorted(valid, key=lambda r: abs(float(r["linear_influence_y_cm"])), reverse=True)[:6]]
    by_gy = [int(r["frame_list_idx"]) for r in sorted(valid, key=lambda r: abs(float(r["g_y"])), reverse=True)[:4]]
    by_hyy = [int(r["frame_list_idx"]) for r in sorted(valid, key=lambda r: float(r["H_yy"]), reverse=True)[:4]]

    reasons: dict[int, list[str]] = {}
    ordered: list[int] = []
    for tag, lst in (("top6_abs_infl_y", by_infl), ("top4_abs_g_y", by_gy), ("top4_H_yy", by_hyy)):
        for fi in lst:
            if fi not in reasons:
                reasons[fi] = []
                ordered.append(fi)
            reasons[fi].append(tag)

    selected: dict[int, str] = {}
    for fi in ordered[:max_frames]:
        selected[fi] = "+".join(reasons[fi])
    return selected


def analyze_seq02_ty_bias(data: dict[str, Any], X_dt_full: np.ndarray, diag_full: dict[str, Any]) -> list[dict[str, Any]]:
    """Run full Focused Diagnosis A on Seq 02 at X_C3, after_it0, and X_GT."""
    seq = str(data["seq"])
    dt_frames = data["dt_frames"]
    K = data["K"]
    X_c3 = data["X_c3"]
    X_gt = data["X_gt"]
    img_dir = data["img_dir"]
    traces = diag_full.get("outer_traces", [])
    X_after_it0 = np.asarray(traces[0]["X_after"], dtype=np.float64) if traces else X_c3.copy()

    rows: list[dict[str, Any]] = []
    eval_poses = [
        ("X_C3", X_c3),
        ("after_it0", X_after_it0),
        ("X_GT", X_gt),
    ]
    decomps: dict[str, dict[str, Any]] = {}

    for pose_name, X_ev in eval_poses:
        dec = _decompose_pose_dt(X_ev, dt_frames, K, img_dir)
        decomps[pose_name] = dec

        # 1. Per-frame rows (all 24 keyframes)
        frame_rows: list[dict[str, Any]] = []
        for fi, df in enumerate(dt_frames):
            mask = dec["frame_list_idx"] == fi
            fr = _summarize_mask_row(
                dec,
                mask,
                seq=seq,
                eval_pose=pose_name,
                group_type="frame",
                group_id=f"f{fi:02d}_fid{int(df['frame_id']):06d}",
                frame_list_idx=fi,
                frame_id=int(df["frame_id"]),
            )
            frame_rows.append(fr)

        # Rank frames strictly GT-free by |linear_influence_y_cm|
        ranked = sorted(
            range(len(frame_rows)),
            key=lambda i: abs(float(frame_rows[i]["linear_influence_y_cm"])),
            reverse=True,
        )
        for rank_idx, row_i in enumerate(ranked, start=1):
            frame_rows[row_i]["linear_influence_rank"] = rank_idx

        # Nonlinear LOFO at X_C3 (full 2-outer-iter solve dropping 1 frame)
        if pose_name == "X_C3":
            lofo_sel = _select_lofo_frames_gt_free(frame_rows, max_frames=12)
            for fr in frame_rows:
                fi = int(fr["frame_list_idx"])
                if fi not in lofo_sel:
                    continue
                fr["lofo_selected"] = 1
                fr["lofo_rank_reason"] = lofo_sel[fi]
                sub_frames = [df for j, df in enumerate(dt_frames) if j != fi]
                X_lofo, dg_lofo = solve_dt_refine_v2_audited(
                    X_c3, sub_frames, K, oob_penalty=OOB_PENALTY
                )
                diff_lofo = pose_diff_metrics(X_lofo, X_dt_full)
                ev_lofo = eval_pose_vs_gt(X_lofo, X_gt)
                dty_cm = float(diff_lofo["dt_cm"][1])
                pred_cm = float(fr["linear_influence_y_cm"])
                fr["actual_lofo_dty_cm"] = round(dty_cm, 6)
                fr["actual_lofo_dt_cm"] = round(float(diff_lofo["dt_norm_cm"]), 6)
                fr["actual_lofo_dr_deg"] = round(float(diff_lofo["dR_deg"]), 6)
                fr["actual_lofo_dt_error_cm"] = round(float(ev_lofo["t_cm"]), 6)
                fr["actual_lofo_ty_error_cm"] = round(float(ev_lofo["ty_cm"]), 6)
                fr["actual_lofo_r_deg"] = round(float(ev_lofo["r_deg"]), 6)
                fr["pred_vs_actual_ratio"] = round(pred_cm / dty_cm, 4) if abs(dty_cm) > 1e-6 else ""
                fr["lofo_opt_status"] = int(dg_lofo.get("opt_status")) if dg_lofo.get("opt_status") is not None else ""
                fr["lofo_opt_success"] = int(bool(dg_lofo.get("opt_success", False)))
                tr_lofo = dg_lofo.get("outer_traces", [])
                fr["lofo_nfev"] = "+".join(str(int(t.get("nfev", 0))) for t in tr_lofo)
        rows.extend(frame_rows)

        # 2. Orientation summary rows (H/V/D/U)
        for o_code, o_name in (("H", "horiz"), ("V", "vert"), ("D", "diag"), ("U", "unknown")):
            rows.append(
                _summarize_mask_row(
                    dec,
                    dec["orient"] == o_code,
                    seq=seq,
                    eval_pose=pose_name,
                    group_type="orientation",
                    group_id=o_name,
                )
            )

        # 3. Depth bin summary rows
        for bname, lo, hi in DEPTH_BINS:
            mask = (dec["z_cam"] >= lo) & (dec["z_cam"] < hi)
            rows.append(
                _summarize_mask_row(
                    dec,
                    mask,
                    seq=seq,
                    eval_pose=pose_name,
                    group_type="depth_bin",
                    group_id=bname,
                )
            )

        # 4. Upper vs lower image half
        half_v = 0.5 * dec["H_im"]
        rows.append(
            _summarize_mask_row(
                dec,
                dec["v"] < half_v,
                seq=seq,
                eval_pose=pose_name,
                group_type="image_half_v",
                group_id="upper_v_lt_H2",
            )
        )
        rows.append(
            _summarize_mask_row(
                dec,
                dec["v"] >= half_v,
                seq=seq,
                eval_pose=pose_name,
                group_type="image_half_v",
                group_id="lower_v_ge_H2",
            )
        )

        # 5. Ground-boundary proximity (z_lidar <= -0.5 m vs > -0.5 m)
        rows.append(
            _summarize_mask_row(
                dec,
                dec["z_lidar"] <= -0.5,
                seq=seq,
                eval_pose=pose_name,
                group_type="ground_prox",
                group_id="z_lidar_le_-0.5m",
            )
        )
        rows.append(
            _summarize_mask_row(
                dec,
                dec["z_lidar"] > -0.5,
                seq=seq,
                eval_pose=pose_name,
                group_type="ground_prox",
                group_id="z_lidar_gt_-0.5m",
            )
        )

    # 6. Fixed-support vs dynamic comparison & g_y at X_GT check
    dec_c3 = decomps["X_C3"]
    dec_it1 = decomps["after_it0"]
    dec_gt = decomps["X_GT"]
    ev_dyn = eval_pose_vs_gt(X_dt_full, X_gt)

    X_fix, dg_fix = solve_dt_refine_v2_audited(
        X_c3, dt_frames, K, oob_penalty=OOB_PENALTY, fixed_active_set=dec_c3["active"]
    )
    ev_fix = eval_pose_vs_gt(X_fix, X_gt)
    diff_dyn_fix = pose_diff_metrics(X_dt_full, X_fix)

    k_it0 = _active_set_point_keys(dec_c3["active"])
    k_it1 = _active_set_point_keys(dec_it1["active"])
    inter = len(k_it0 & k_it1)
    union = len(k_it0 | k_it1)
    jaccard = float(inter / max(union, 1))

    # Full-support total row at X_C3 (dynamic baseline)
    r_dyn = _summarize_mask_row(
        dec_c3,
        np.ones(dec_c3["n_tot"], dtype=bool),
        seq=seq,
        eval_pose="X_C3",
        group_type="fixed_support_check",
        group_id="dynamic_full_dt6",
    )
    r_dyn["actual_lofo_dt_error_cm"] = round(float(ev_dyn["t_cm"]), 6)
    r_dyn["actual_lofo_ty_error_cm"] = round(float(ev_dyn["ty_cm"]), 6)
    r_dyn["actual_lofo_r_deg"] = round(float(ev_dyn["r_deg"]), 6)
    r_dyn["lofo_opt_status"] = int(diag_full.get("opt_status")) if diag_full.get("opt_status") is not None else ""
    r_dyn["lofo_opt_success"] = int(bool(diag_full.get("opt_success", False)))
    r_dyn["notes"] = f"it0_it1_active_jaccard={jaccard:.4f};n_it0={len(k_it0)};n_it1={len(k_it1)}"
    rows.append(r_dyn)

    # Fixed-support (frozen X_C3 active set)
    r_fix = _summarize_mask_row(
        dec_c3,
        np.ones(dec_c3["n_tot"], dtype=bool),
        seq=seq,
        eval_pose="X_C3",
        group_type="fixed_support_check",
        group_id="fixed_support_c3_active",
    )
    r_fix["actual_lofo_dty_cm"] = round(float(-diff_dyn_fix["dt_cm"][1]), 6)
    r_fix["actual_lofo_dt_cm"] = round(float(diff_dyn_fix["dt_norm_cm"]), 6)
    r_fix["actual_lofo_dr_deg"] = round(float(diff_dyn_fix["dR_deg"]), 6)
    r_fix["actual_lofo_dt_error_cm"] = round(float(ev_fix["t_cm"]), 6)
    r_fix["actual_lofo_ty_error_cm"] = round(float(ev_fix["ty_cm"]), 6)
    r_fix["actual_lofo_r_deg"] = round(float(ev_fix["r_deg"]), 6)
    r_fix["lofo_opt_status"] = int(dg_fix.get("opt_status")) if dg_fix.get("opt_status") is not None else ""
    r_fix["lofo_opt_success"] = int(bool(dg_fix.get("opt_success", False)))
    r_fix["notes"] = f"dyn_minus_fix_dty_cm={diff_dyn_fix['dt_cm'][1]:.4f};dyn_minus_fix_dt_cm={diff_dyn_fix['dt_norm_cm']:.4f};dyn_minus_fix_dr_deg={diff_dyn_fix['dR_deg']:.4f}"
    rows.append(r_fix)

    # Total objective & gradient at X_GT (own active set)
    ev_gt_total = _summarize_mask_row(
        dec_gt,
        np.ones(dec_gt["n_tot"], dtype=bool),
        seq=seq,
        eval_pose="X_GT",
        group_type="fixed_support_check",
        group_id="x_gt_own_active",
    )
    ev_gt_total["notes"] = f"cost_at_gt={dec_gt['cost']:.6f};gn_step_ty_cm={-float(ev_gt_total['linear_influence_y_cm']):.4f}"
    rows.append(ev_gt_total)

    # Total objective & gradient at X_GT evaluated on frozen X_C3 active set
    dec_gt_frozen = _decompose_pose_dt(X_gt, dt_frames, K, img_dir, fixed_active=dec_c3["active"])
    ev_gt_frz = _summarize_mask_row(
        dec_gt_frozen,
        np.ones(dec_gt_frozen["n_tot"], dtype=bool),
        seq=seq,
        eval_pose="X_GT",
        group_type="fixed_support_check",
        group_id="x_gt_frozen_c3_active",
    )
    ev_gt_frz["notes"] = f"cost_at_gt_frozen={dec_gt_frozen['cost']:.6f};gn_step_ty_cm={-float(ev_gt_frz['linear_influence_y_cm']):.4f}"
    rows.append(ev_gt_frz)

    return rows


# ---------------------------------------------------------------------------
# Fieldnames for calibration, trace, and hard-discard CSVs
# ---------------------------------------------------------------------------
CALIB_FIELDNAMES: list[str] = [
    "seq",
    "cond",
    "variant",
    "stage",
    "t_cm",
    "tx_cm",
    "ty_cm",
    "tz_cm",
    "r_deg",
    "rx_deg",
    "ry_deg",
    "rz_deg",
    "joint_ok",
    "d_t_cm_from_prev",
    "d_r_deg_from_prev",
    "delta_from_c3_t_cm",
    "delta_from_c3_r_deg",
    "tr_class",
    "stage_tr_class",
    "prop_dx",
    "acc_dx",
    "prop_dt_cm",
    "prop_dr_deg",
    "accepted",
    "dt_res_med_px",
    "cost_before",
    "cost_after",
    "cost_drop_prop",
    "n_dt_active",
    "n_valid_frames",
    "oob_ratio",
    "opt_status",
    "opt_success",
    "nfev",
    "njev",
    "optimality",
    "opt_message",
    "any_iter_failed",
    "reg_vs_orig_max_abs_diff",
    "reg_vs_orig_dt_cm",
    "reg_vs_orig_dr_deg",
    "reg_vs_exp111_max_abs_diff",
    "ref_c3_t_cm",
    "ref_dt_t_cm",
    "ref_dt_r_deg",
    "reg_vs_ref_c3_diff_cm",
    "reg_vs_ref_dt_diff_cm",
    "reg_vs_ref_dr_diff_deg",
]

TRACE_FIELDNAMES: list[str] = [
    "seq",
    "cond",
    "variant",
    "outer_iter",
    "n_dt_active",
    "n_valid_frames",
    "skipped_insufficient",
    "before_t_cm",
    "before_tx_cm",
    "before_ty_cm",
    "before_tz_cm",
    "before_r_deg",
    "before_rx_deg",
    "before_ry_deg",
    "before_rz_deg",
    "before_joint_ok",
    "after_t_cm",
    "after_tx_cm",
    "after_ty_cm",
    "after_tz_cm",
    "after_r_deg",
    "after_rx_deg",
    "after_ry_deg",
    "after_rz_deg",
    "after_joint_ok",
    "prop_t_cm",
    "prop_tx_cm",
    "prop_ty_cm",
    "prop_tz_cm",
    "prop_r_deg",
    "prop_rx_deg",
    "prop_ry_deg",
    "prop_rz_deg",
    "prop_joint_ok",
    "d_t_cm_vs_before",
    "d_r_deg_vs_before",
    "prop_d_t_cm_vs_before",
    "prop_d_r_deg_vs_before",
    "dt_res_med_px",
    "cost_before",
    "prop_cost_after",
    "cost_after",
    "cost_drop_prop",
    "did_reduce_cost",
    "oob_ratio",
    "opt_status",
    "opt_success",
    "accepted",
    "nfev",
    "njev",
    "optimality",
    "opt_message",
    "prop_dx",
    "acc_dx",
    "prop_dt_cm",
    "prop_dr_deg",
    "iter_tr_class",
    "is_hard_discard",
]

HARD_DISCARD_FIELDNAMES: list[str] = [
    "row_kind",
    "is_failure",
    "seq",
    "cond",
    "source",
    "variant",
    "fp",
    "provenance",
    "failing_iter",
    "outer_iter",
    "any_iter_failed",
    "c3_t_cm",
    "c3_r_deg",
    "cost_before",
    "prop_cost_after",
    "cost_drop_prop",
    "did_reduce_cost",
    "prior_iter_kept",
    "returned_pose_stage",
    "nfev_45_status",
    "nfev_45_iter_status",
    "nfev_45_iter_nfev",
    "nfev_45_it0_status",
    "nfev_45_it0_nfev",
    "nfev_45_it1_status",
    "nfev_45_it1_nfev",
    "nfev_45_t_cm",
    "nfev_45_r_deg",
    "nfev_45_med_px",
    "nfev_45_oob_ratio",
    "nfev_45_prop_t_cm",
    "nfev_45_prop_r_deg",
    "nfev_45_prop_dt_cm",
    "nfev_45_prop_dr_deg",
    "nfev_45_opt_message",
    "nfev_100_status",
    "nfev_100_nfev",
    "nfev_100_it0_status",
    "nfev_100_it0_nfev",
    "nfev_100_it1_status",
    "nfev_100_it1_nfev",
    "nfev_100_t_cm",
    "nfev_100_r_deg",
    "nfev_100_med_px",
    "nfev_100_d_t_cm_vs_45",
    "nfev_100_d_r_deg_vs_45",
    "nfev_100_outcome",
]


def _build_hard_discard_rows(
    *,
    row_kind: str,
    seq: str,
    cond: str,
    source: str,
    variant: str,
    fp: str,
    provenance: str,
    X_c3: np.ndarray,
    X_gt: np.ndarray,
    dt_frames: list[dict[str, Any]],
    K: np.ndarray,
    X_45: np.ndarray,
    diag_45: dict[str, Any],
) -> list[dict[str, Any]]:
    traces = diag_45.get("outer_traces", [])
    ev_c3 = eval_pose_vs_gt(X_c3, X_gt)
    ev_45 = eval_pose_vs_gt(X_45, X_gt)
    any_fail = _run_has_failure(diag_45)
    ret_stage = _returned_pose_stage(diag_45)

    it0 = traces[0] if len(traces) > 0 else {}
    it1 = traces[1] if len(traces) > 1 else {}
    it0_st = it0.get("opt_status", "")
    it1_st = it1.get("opt_status", "")
    it0_nfev = it0.get("nfev", "")
    it1_nfev = it1.get("nfev", "")

    fail_iters = [
        int(tr["iter"])
        for tr in traces
        if tr.get("skipped_insufficient", False)
        or tr.get("opt_status") is None
        or int(tr.get("opt_status")) == 0
        or not bool(tr.get("opt_success", False))
    ]
    failing_iter_str = "+".join(str(i) for i in fail_iters) if fail_iters else "none"

    if not any_fail and row_kind != "normal_baseline":
        return []

    # Diagnostic max_nfev=100 replay only for failures (skip redundant work on normal baselines unless desired;
    # run on failures always and leave normal_baseline nfev_100 fields equal to nfev_45 when converged cleanly).
    if any_fail:
        X_100, diag_100 = solve_dt_refine_v2_audited(
            X_c3, dt_frames, K, oob_penalty=OOB_PENALTY, max_nfev=DIAG_MAX_NFEV
        )
        ev_100 = eval_pose_vs_gt(X_100, X_gt)
        outcome_100 = _classify_nfev100_outcome(diag_100, ev_45, ev_100)
        tr_100 = diag_100.get("outer_traces", [])
        nfev_100_total = int(sum(int(t.get("nfev", 0)) for t in tr_100))
        it0_100 = tr_100[0] if len(tr_100) > 0 else {}
        it1_100 = tr_100[1] if len(tr_100) > 1 else {}
        nfev_100_info = {
            "nfev_100_status": diag_100.get("opt_status", ""),
            "nfev_100_nfev": nfev_100_total,
            "nfev_100_it0_status": it0_100.get("opt_status", ""),
            "nfev_100_it0_nfev": it0_100.get("nfev", ""),
            "nfev_100_it1_status": it1_100.get("opt_status", ""),
            "nfev_100_it1_nfev": it1_100.get("nfev", ""),
            "nfev_100_t_cm": round(float(ev_100["t_cm"]), 6),
            "nfev_100_r_deg": round(float(ev_100["r_deg"]), 6),
            "nfev_100_med_px": diag_100.get("med_dt_px", ""),
            "nfev_100_d_t_cm_vs_45": round(float(ev_100["t_cm"]) - float(ev_45["t_cm"]), 6),
            "nfev_100_d_r_deg_vs_45": round(float(ev_100["r_deg"]) - float(ev_45["r_deg"]), 6),
            "nfev_100_outcome": outcome_100,
        }
    else:
        nfev_45_total = int(sum(int(t.get("nfev", 0)) for t in traces))
        nfev_100_info = {
            "nfev_100_status": diag_45.get("opt_status", ""),
            "nfev_100_nfev": nfev_45_total,
            "nfev_100_it0_status": it0_st,
            "nfev_100_it0_nfev": it0_nfev,
            "nfev_100_it1_status": it1_st,
            "nfev_100_it1_nfev": it1_nfev,
            "nfev_100_t_cm": round(float(ev_45["t_cm"]), 6),
            "nfev_100_r_deg": round(float(ev_45["r_deg"]), 6),
            "nfev_100_med_px": diag_45.get("med_dt_px", ""),
            "nfev_100_d_t_cm_vs_45": 0.0,
            "nfev_100_d_r_deg_vs_45": 0.0,
            "nfev_100_outcome": "unchanged",
        }

    target_traces = [tr for tr in traces if int(tr["iter"]) in fail_iters] if fail_iters else ([traces[-1]] if traces else [])
    out_rows: list[dict[str, Any]] = []
    for tr in target_traces:
        oit = int(tr["iter"])
        prior_kept = int(oit > 0 and any(int(p["iter"]) < oit and bool(p.get("accepted", False)) for p in traces))
        X_prop = np.asarray(tr["X_prop"], dtype=np.float64) if "X_prop" in tr else X_45
        ev_prop = eval_pose_vs_gt(X_prop, X_gt)
        cost_before = tr.get("cost_before")
        prop_cost_after = tr.get("prop_cost_after")
        cost_drop = tr.get("cost_drop_prop")
        did_red = int(cost_drop is not None and float(cost_drop) > 0.0)
        out_rows.append({
            "row_kind": row_kind,
            "is_failure": int(any_fail),
            "seq": seq,
            "cond": cond,
            "source": source,
            "variant": variant,
            "fp": fp,
            "provenance": provenance,
            "failing_iter": failing_iter_str,
            "outer_iter": oit,
            "any_iter_failed": int(any_fail),
            "c3_t_cm": round(float(ev_c3["t_cm"]), 6),
            "c3_r_deg": round(float(ev_c3["r_deg"]), 6),
            "cost_before": round(float(cost_before), 8) if cost_before is not None else "",
            "prop_cost_after": round(float(prop_cost_after), 8) if prop_cost_after is not None else "",
            "cost_drop_prop": round(float(cost_drop), 8) if cost_drop is not None else "",
            "did_reduce_cost": did_red,
            "prior_iter_kept": prior_kept,
            "returned_pose_stage": ret_stage,
            "nfev_45_status": diag_45.get("opt_status", ""),
            "nfev_45_iter_status": tr.get("opt_status", ""),
            "nfev_45_iter_nfev": tr.get("nfev", ""),
            "nfev_45_it0_status": it0_st,
            "nfev_45_it0_nfev": it0_nfev,
            "nfev_45_it1_status": it1_st,
            "nfev_45_it1_nfev": it1_nfev,
            "nfev_45_t_cm": round(float(ev_45["t_cm"]), 6),
            "nfev_45_r_deg": round(float(ev_45["r_deg"]), 6),
            "nfev_45_med_px": diag_45.get("med_dt_px", ""),
            "nfev_45_oob_ratio": diag_45.get("oob_ratio", ""),
            "nfev_45_prop_t_cm": round(float(ev_prop["t_cm"]), 6),
            "nfev_45_prop_r_deg": round(float(ev_prop["r_deg"]), 6),
            "nfev_45_prop_dt_cm": round(float(tr.get("prop_dt_cm", math.nan)), 6) if "prop_dt_cm" in tr else "",
            "nfev_45_prop_dr_deg": round(float(tr.get("prop_dr_deg", math.nan)), 6) if "prop_dr_deg" in tr else "",
            "nfev_45_opt_message": str(tr.get("opt_message", "")),
            **nfev_100_info,
        })
    return out_rows


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def run_calib_and_failures(
    seqs: list[str] | tuple[str, ...] | None = None,
    *,
    include_natural_pool: bool = True,
    out_dir: Path | str = OUT_DIR,
) -> dict[str, Any]:
    """Run Agent D diagnostics for the selected KITTI sequences."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    seq_list = [str(s) for s in (seqs if seqs is not None else ALL_SEQS)]
    seq_set = set(seq_list)

    calib_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    hard_discard_rows: list[dict[str, Any]] = []
    seq02_rows: list[dict[str, Any]] = []
    seq_data_cache: dict[str, dict[str, Any]] = {}
    regression_summary: dict[str, dict[str, Any]] = {}

    for seq in seq_list:
        data = load_exp112_seq_data(seq)
        seq_data_cache[seq] = data
        K = data["K"]
        X_he = data["X_he"]
        X_pre = data["X_pre"]
        X_c3 = data["X_c3"]
        X_dt_ckpt = data["X_dt"]
        X_gt = data["X_gt"]
        dt_frames = data["dt_frames"]

        # Exact audited solve + unmodified solve_dt_refine_v2 regression check
        X_dt_aud, diag_aud = solve_dt_refine_v2_audited(X_c3, dt_frames, K, oob_penalty=OOB_PENALTY)
        X_dt_orig, diag_orig = solve_dt_refine_v2_orig(X_c3, dt_frames, K, oob_penalty=OOB_PENALTY)

        diff_orig = pose_diff_metrics(X_dt_aud, X_dt_orig)
        diff_ckpt = pose_diff_metrics(X_dt_aud, X_dt_ckpt)
        ev_c3 = eval_pose_vs_gt(X_c3, X_gt)
        ev_dt = eval_pose_vs_gt(X_dt_aud, X_gt)
        ref = REF_DT6_EXPECTED.get(seq, {})
        ref_c3_diff = float(ev_c3["t_cm"] - ref["c3_t_cm"]) if "c3_t_cm" in ref else math.nan
        ref_dt_diff = float(ev_dt["t_cm"] - ref["dt_t_cm"]) if "dt_t_cm" in ref else math.nan
        ref_dr_diff = float(ev_dt["r_deg"] - ref["dt_r_deg"]) if "dt_r_deg" in ref else math.nan

        any_fail = _run_has_failure(diag_aud)
        seq_d_t = float(ev_dt["t_cm"] - ev_c3["t_cm"])
        seq_d_r = float(ev_dt["r_deg"] - ev_c3["r_deg"])
        seq_tr_class = classify_tr_tradeoff(seq_d_t, seq_d_r, solver_failed=any_fail)

        regression_summary[seq] = {
            "max_abs_diff_vs_orig": float(diff_orig["max_abs_diff"]),
            "dt_cm_vs_orig": float(diff_orig["dt_norm_cm"]),
            "dr_deg_vs_orig": float(diff_orig["dR_deg"]),
            "max_abs_diff_vs_exp111_ckpt": float(diff_ckpt["max_abs_diff"]),
            "orig_opt_status": diag_orig.get("opt_status"),
            "aud_opt_status": diag_aud.get("opt_status"),
            "c3_t_cm": round(float(ev_c3["t_cm"]), 4),
            "c3_ty_cm": round(float(ev_c3["ty_cm"]), 4),
            "c3_r_deg": round(float(ev_c3["r_deg"]), 4),
            "dt_t_cm": round(float(ev_dt["t_cm"]), 4),
            "dt_ty_cm": round(float(ev_dt["ty_cm"]), 4),
            "dt_r_deg": round(float(ev_dt["r_deg"]), 4),
            "tr_class": seq_tr_class,
            "any_iter_failed": any_fail,
            "ref_c3_diff_cm": round(ref_c3_diff, 4) if math.isfinite(ref_c3_diff) else None,
            "ref_dt_diff_cm": round(ref_dt_diff, 4) if math.isfinite(ref_dt_diff) else None,
            "ref_dr_diff_deg": round(ref_dr_diff, 4) if math.isfinite(ref_dr_diff) else None,
        }

        # Stage rows: HE -> GroundPre -> C3 -> DT_it0 -> DT_it1 -> Final_DT6
        traces = diag_aud.get("outer_traces", [])
        stages: list[tuple[str, np.ndarray, dict[str, Any] | None]] = [
            ("HE", X_he, None),
            ("GroundPre", X_pre, None),
            ("C3", X_c3, None),
        ]
        if len(traces) > 0 and "X_after" in traces[0]:
            stages.append(("DT_it0", np.asarray(traces[0]["X_after"], dtype=np.float64), traces[0]))
        if len(traces) > 1 and "X_after" in traces[1]:
            stages.append(("DT_it1", np.asarray(traces[1]["X_after"], dtype=np.float64), traces[1]))
        stages.append(("Final_DT6", X_dt_aud, traces[-1] if traces else None))

        prev_ev: dict[str, Any] | None = None
        for stage_name, X_st, tr in stages:
            ev_st = eval_pose_vs_gt(X_st, X_gt)
            if stage_name == "Final_DT6":
                d_t_prev = float(ev_st["t_cm"] - ev_c3["t_cm"])
                d_r_prev = float(ev_st["r_deg"] - ev_c3["r_deg"])
                stage_tr = seq_tr_class
            elif prev_ev is not None:
                d_t_prev = float(ev_st["t_cm"] - prev_ev["t_cm"])
                d_r_prev = float(ev_st["r_deg"] - prev_ev["r_deg"])
                st_fail = bool(tr is not None and (tr.get("skipped_insufficient", False) or not bool(tr.get("opt_success", False)) or tr.get("opt_status") == 0))
                stage_tr = classify_tr_tradeoff(d_t_prev, d_r_prev, solver_failed=st_fail) if tr is not None else ""
            else:
                d_t_prev = math.nan
                d_r_prev = math.nan
                stage_tr = ""

            calib_rows.append({
                "seq": seq,
                "cond": "E2_PGO_WIN",
                "variant": "M0_LEGACY_R0_BASELINE",
                "stage": stage_name,
                **_extract_gt_cols(ev_st),
                "d_t_cm_from_prev": round(d_t_prev, 6) if math.isfinite(d_t_prev) else "",
                "d_r_deg_from_prev": round(d_r_prev, 6) if math.isfinite(d_r_prev) else "",
                "delta_from_c3_t_cm": round(float(ev_st["t_cm"] - ev_c3["t_cm"]), 6),
                "delta_from_c3_r_deg": round(float(ev_st["r_deg"] - ev_c3["r_deg"]), 6),
                "tr_class": seq_tr_class,
                "stage_tr_class": stage_tr,
                "prop_dx": _fmt_vec(tr["prop_dx"]) if (tr and "prop_dx" in tr) else "",
                "acc_dx": _fmt_vec(tr["acc_dx"]) if (tr and "acc_dx" in tr) else "",
                "prop_dt_cm": round(float(tr["prop_dt_cm"]), 6) if (tr and "prop_dt_cm" in tr and math.isfinite(float(tr["prop_dt_cm"]))) else "",
                "prop_dr_deg": round(float(tr["prop_dr_deg"]), 6) if (tr and "prop_dr_deg" in tr and math.isfinite(float(tr["prop_dr_deg"]))) else "",
                "accepted": int(bool(tr.get("accepted", False))) if tr is not None else "",
                "dt_res_med_px": round(float(tr["med_dt_px"]), 4) if (tr and "med_dt_px" in tr) else (diag_aud.get("med_dt_px", "") if stage_name == "Final_DT6" else ""),
                "cost_before": round(float(tr["cost_before"]), 8) if (tr and tr.get("cost_before") is not None) else "",
                "cost_after": round(float(tr["cost_after"]), 8) if (tr and tr.get("cost_after") is not None) else "",
                "cost_drop_prop": round(float(tr["cost_drop_prop"]), 8) if (tr and tr.get("cost_drop_prop") is not None) else "",
                "n_dt_active": int(tr.get("n_dt", 0)) if tr is not None else "",
                "n_valid_frames": int(tr.get("n_valid_frames", 0)) if tr is not None else "",
                "oob_ratio": round(float(tr["oob_ratio"]), 6) if (tr and "oob_ratio" in tr) else "",
                "opt_status": tr.get("opt_status", "") if tr is not None else "",
                "opt_success": int(bool(tr.get("opt_success", False))) if tr is not None else "",
                "nfev": int(tr.get("nfev", 0)) if tr is not None else "",
                "njev": int(tr.get("njev", -1)) if tr is not None else "",
                "optimality": float(tr["optimality"]) if (tr and tr.get("optimality") is not None) else "",
                "opt_message": str(tr.get("opt_message", "")) if tr is not None else "",
                "any_iter_failed": int(any_fail),
                "reg_vs_orig_max_abs_diff": float(diff_orig["max_abs_diff"]) if stage_name == "Final_DT6" else "",
                "reg_vs_orig_dt_cm": float(diff_orig["dt_norm_cm"]) if stage_name == "Final_DT6" else "",
                "reg_vs_orig_dr_deg": float(diff_orig["dR_deg"]) if stage_name == "Final_DT6" else "",
                "reg_vs_exp111_max_abs_diff": float(diff_ckpt["max_abs_diff"]) if stage_name == "Final_DT6" else "",
                "ref_c3_t_cm": ref.get("c3_t_cm", "") if stage_name in ("C3", "Final_DT6") else "",
                "ref_dt_t_cm": ref.get("dt_t_cm", "") if stage_name == "Final_DT6" else "",
                "ref_dt_r_deg": ref.get("dt_r_deg", "") if stage_name == "Final_DT6" else "",
                "reg_vs_ref_c3_diff_cm": round(ref_c3_diff, 4) if (stage_name in ("C3", "Final_DT6") and math.isfinite(ref_c3_diff)) else "",
                "reg_vs_ref_dt_diff_cm": round(ref_dt_diff, 4) if (stage_name == "Final_DT6" and math.isfinite(ref_dt_diff)) else "",
                "reg_vs_ref_dr_diff_deg": round(ref_dr_diff, 4) if (stage_name == "Final_DT6" and math.isfinite(ref_dr_diff)) else "",
            })
            if stage_name != "Final_DT6":
                prev_ev = ev_st

        # Iteration trace rows
        for tr in traces:
            X_b = np.asarray(tr["X_before"], dtype=np.float64) if "X_before" in tr else X_c3
            X_a = np.asarray(tr["X_after"], dtype=np.float64) if "X_after" in tr else X_b
            X_p = np.asarray(tr["X_prop"], dtype=np.float64) if "X_prop" in tr else X_b
            ev_b = eval_pose_vs_gt(X_b, X_gt)
            ev_a = eval_pose_vs_gt(X_a, X_gt)
            ev_p = eval_pose_vs_gt(X_p, X_gt)
            dt_vs_b = float(ev_a["t_cm"] - ev_b["t_cm"])
            dr_vs_b = float(ev_a["r_deg"] - ev_b["r_deg"])
            it_fail = bool(
                tr.get("skipped_insufficient", False)
                or tr.get("opt_status") is None
                or int(tr.get("opt_status")) == 0
                or not bool(tr.get("opt_success", False))
            )
            cb = tr.get("cost_before")
            pca = tr.get("prop_cost_after")
            ca = tr.get("cost_after")
            cdp = tr.get("cost_drop_prop")
            trace_rows.append({
                "seq": seq,
                "cond": "E2_PGO_WIN",
                "variant": "M0_LEGACY_R0_BASELINE",
                "outer_iter": int(tr["iter"]),
                "n_dt_active": int(tr.get("n_dt", 0)),
                "n_valid_frames": int(tr.get("n_valid_frames", 0)),
                "skipped_insufficient": int(bool(tr.get("skipped_insufficient", False))),
                **_extract_gt_cols(ev_b, "before_"),
                **_extract_gt_cols(ev_a, "after_"),
                **_extract_gt_cols(ev_p, "prop_"),
                "d_t_cm_vs_before": round(dt_vs_b, 6),
                "d_r_deg_vs_before": round(dr_vs_b, 6),
                "prop_d_t_cm_vs_before": round(float(ev_p["t_cm"] - ev_b["t_cm"]), 6),
                "prop_d_r_deg_vs_before": round(float(ev_p["r_deg"] - ev_b["r_deg"]), 6),
                "dt_res_med_px": round(float(tr["med_dt_px"]), 4) if "med_dt_px" in tr else "",
                "cost_before": round(float(cb), 8) if cb is not None else "",
                "prop_cost_after": round(float(pca), 8) if pca is not None else "",
                "cost_after": round(float(ca), 8) if ca is not None else "",
                "cost_drop_prop": round(float(cdp), 8) if cdp is not None else "",
                "did_reduce_cost": int(cdp is not None and float(cdp) > 0.0),
                "oob_ratio": round(float(tr["oob_ratio"]), 6) if "oob_ratio" in tr else "",
                "opt_status": tr.get("opt_status", ""),
                "opt_success": int(bool(tr.get("opt_success", False))),
                "accepted": int(bool(tr.get("accepted", False))),
                "nfev": int(tr.get("nfev", 0)),
                "njev": int(tr.get("njev", -1)),
                "optimality": float(tr["optimality"]) if tr.get("optimality") is not None else "",
                "opt_message": str(tr.get("opt_message", "")),
                "prop_dx": _fmt_vec(tr["prop_dx"]) if "prop_dx" in tr else "",
                "acc_dx": _fmt_vec(tr["acc_dx"]) if "acc_dx" in tr else "",
                "prop_dt_cm": round(float(tr["prop_dt_cm"]), 6) if ("prop_dt_cm" in tr and math.isfinite(float(tr["prop_dt_cm"]))) else "",
                "prop_dr_deg": round(float(tr["prop_dr_deg"]), 6) if ("prop_dr_deg" in tr and math.isfinite(float(tr["prop_dr_deg"]))) else "",
                "iter_tr_class": classify_tr_tradeoff(dt_vs_b, dr_vs_b, solver_failed=it_fail),
                "is_hard_discard": int(it_fail),
            })

        # Baseline hard-discard / normal reference rows
        hard_discard_rows.extend(
            _build_hard_discard_rows(
                row_kind="failure" if any_fail else "normal_baseline",
                seq=seq,
                cond="E2_PGO_WIN",
                source="ALL11_BASELINE",
                variant="M0_LEGACY_R0_BASELINE",
                fp="baseline",
                provenance="ALL11_BASELINE:E2_PGO_WIN:M0_LEGACY_R0_BASELINE",
                X_c3=X_c3,
                X_gt=X_gt,
                dt_frames=dt_frames,
                K=K,
                X_45=X_dt_aud,
                diag_45=diag_aud,
            )
        )

        # Focused Diagnosis A: Seq 02 ty Bias
        if seq == "02":
            seq02_rows = analyze_seq02_ty_bias(data, X_dt_aud, diag_aud)

    # Deduplicated natural X_c3 pool replay (EXP-109, EXP-110, EXP-111)
    pool_summary: dict[str, Any] = {
        "config_version": CONFIG_VERSION,
        "config_hash": CONFIG_HASH,
        "seqs": seq_list,
        "pool_skipped": not include_natural_pool,
        "n_unique_xc3": 0,
        "counts_by_source": {},
        "counts_by_seq": {},
        "counts_by_tr_class": {},
        "it0_status_counts": {},
        "it1_status_counts": {},
        "n_any_hard_discard": 0,
        "n_it0_hard_discard": 0,
        "n_it1_only_hard_discard": 0,
        "runs": [],
    }

    if include_natural_pool:
        pool = load_natural_xc3_pool(include_exp109=True)
        pool_filtered = [r for r in pool if str(r["seq"]) in seq_set]
        src_counts: Counter[str] = Counter()
        seq_counts: Counter[str] = Counter()
        tr_counts: Counter[str] = Counter()
        it0_counts: Counter[str] = Counter()
        it1_counts: Counter[str] = Counter()
        n_any_hd = 0
        n_it0_hd = 0
        n_it1_only_hd = 0

        for rec in pool_filtered:
            seq = str(rec["seq"])
            if seq not in seq_data_cache:
                seq_data_cache[seq] = load_exp112_seq_data(seq)
            sdata = seq_data_cache[seq]
            X_c3 = np.asarray(rec["X_c3_4x4"], dtype=np.float64)
            X_gt = sdata["X_gt"]
            dt_frames = sdata["dt_frames"]
            K = sdata["K"]

            X_dt, diag = solve_dt_refine_v2_audited(X_c3, dt_frames, K, oob_penalty=OOB_PENALTY)
            traces = diag.get("outer_traces", [])
            it0 = traces[0] if len(traces) > 0 else {}
            it1 = traces[1] if len(traces) > 1 else {}

            ev_c3 = eval_pose_vs_gt(X_c3, X_gt)
            ev_dt = eval_pose_vs_gt(X_dt, X_gt)
            d_t = float(ev_dt["t_cm"] - ev_c3["t_cm"])
            d_r = float(ev_dt["r_deg"] - ev_c3["r_deg"])
            any_hd = _run_has_failure(diag)
            it0_hd = bool(
                not it0
                or it0.get("skipped_insufficient", False)
                or it0.get("opt_status") is None
                or int(it0.get("opt_status")) == 0
                or not bool(it0.get("opt_success", False))
            )
            it1_hd = bool(
                it1
                and (
                    it1.get("skipped_insufficient", False)
                    or it1.get("opt_status") is None
                    or int(it1.get("opt_status")) == 0
                    or not bool(it1.get("opt_success", False))
                )
            )
            tr_cls = classify_tr_tradeoff(d_t, d_r, solver_failed=any_hd)

            src_counts[str(rec["primary_source"])] += 1
            seq_counts[seq] += 1
            tr_counts[tr_cls] += 1
            it0_counts[str(it0.get("opt_status", "missing"))] += 1
            it1_counts[str(it1.get("opt_status", "missing"))] += 1
            if any_hd:
                n_any_hd += 1
            if it0_hd:
                n_it0_hd += 1
            elif it1_hd:
                n_it1_only_hd += 1

            pool_summary["runs"].append({
                "seq": seq,
                "cond": str(rec["cond"]),
                "fp": str(rec["fp"]),
                "primary_source": str(rec["primary_source"]),
                "primary_variant": str(rec["primary_variant"]),
                "provenance": list(rec["provenance"]),
                "c3_t_cm": round(float(ev_c3["t_cm"]), 4),
                "c3_r_deg": round(float(ev_c3["r_deg"]), 4),
                "dt_t_cm": round(float(ev_dt["t_cm"]), 4),
                "dt_r_deg": round(float(ev_dt["r_deg"]), 4),
                "d_t_cm": round(d_t, 4),
                "d_r_deg": round(d_r, 4),
                "tr_class": tr_cls,
                "any_hard_discard": any_hd,
                "returned_pose_stage": _returned_pose_stage(diag),
                "it0_status": it0.get("opt_status"),
                "it0_success": bool(it0.get("opt_success", False)),
                "it0_nfev": int(it0.get("nfev", 0)),
                "it0_accepted": bool(it0.get("accepted", False)),
                "it0_cost_drop_prop": it0.get("cost_drop_prop"),
                "it1_status": it1.get("opt_status") if it1 else None,
                "it1_success": bool(it1.get("opt_success", False)) if it1 else None,
                "it1_nfev": int(it1.get("nfev", 0)) if it1 else 0,
                "it1_accepted": bool(it1.get("accepted", False)) if it1 else None,
                "it1_cost_drop_prop": it1.get("cost_drop_prop") if it1 else None,
            })

            if any_hd:
                hard_discard_rows.extend(
                    _build_hard_discard_rows(
                        row_kind="failure",
                        seq=seq,
                        cond=str(rec["cond"]),
                        source=str(rec["primary_source"]),
                        variant=str(rec["primary_variant"]),
                        fp=str(rec["fp"]),
                        provenance=";".join(rec["provenance"]),
                        X_c3=X_c3,
                        X_gt=X_gt,
                        dt_frames=dt_frames,
                        K=K,
                        X_45=X_dt,
                        diag_45=diag,
                    )
                )

        pool_summary.update({
            "n_unique_xc3": len(pool_filtered),
            "counts_by_source": dict(sorted(src_counts.items())),
            "counts_by_seq": dict(sorted(seq_counts.items())),
            "counts_by_tr_class": dict(sorted(tr_counts.items())),
            "it0_status_counts": dict(sorted(it0_counts.items())),
            "it1_status_counts": dict(sorted(it1_counts.items())),
            "n_any_hard_discard": n_any_hd,
            "n_it0_hard_discard": n_it0_hd,
            "n_it1_only_hard_discard": n_it1_only_hd,
        })

    # Write outputs
    write_csv_rows(out_path / "calibration_per_seq.csv", CALIB_FIELDNAMES, calib_rows)
    write_csv_rows(out_path / "dt_iteration_trace.csv", TRACE_FIELDNAMES, trace_rows)
    write_csv_rows(out_path / "hard_discard_analysis.csv", HARD_DISCARD_FIELDNAMES, hard_discard_rows)
    (out_path / "natural_xc3_propagation_summary.json").write_text(
        json.dumps(pool_summary, indent=2, default=json_default), encoding="utf-8"
    )
    if "02" in seq_set:
        write_csv_rows(out_path / "seq02_ty_contribution.csv", SEQ02_FIELDNAMES, seq02_rows)

    return {
        "out_dir": str(out_path),
        "seqs": seq_list,
        "regression_summary": regression_summary,
        "n_calib_rows": len(calib_rows),
        "n_trace_rows": len(trace_rows),
        "n_hard_discard_rows": len(hard_discard_rows),
        "n_seq02_rows": len(seq02_rows),
        "pool_summary_counts": {
            "pool_skipped": pool_summary["pool_skipped"],
            "n_unique_xc3": pool_summary["n_unique_xc3"],
            "n_any_hard_discard": pool_summary["n_any_hard_discard"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SPADE-EXP-112 Agent D: Calibration, Seq 02 ty & Hard-Discard Analysis")
    parser.add_argument("--seqs", nargs="+", default=None, help="Sequence IDs (default: All-11)")
    parser.add_argument("--skip-pool", action="store_true", help="Skip EXP-109/110/111 natural X_c3 pool replay")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory")
    args = parser.parse_args(argv)

    summary = run_calib_and_failures(
        seqs=args.seqs,
        include_natural_pool=not args.skip_pool,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2, default=json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
