#!/usr/bin/env python3
"""Agent A: Surface C3 Optimization Trace, Hessian, and Plane-Group Contribution Analysis.

Reads ONLY from the shared precomputed cache:
  /home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/surface_diag_cache/

Outputs:
  1. .../results/surface_failure_diagnosis_20261222/stage_iteration_trace.csv
  2. .../results/surface_failure_diagnosis_20261222/hessian_analysis.csv
  3. .../results/surface_failure_diagnosis_20261222/plane_group_contribution.csv

Strictly read-only diagnostic script; modifies NO solver, config, or baseline files.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/surface_diag_cache"
)
OUT_DIR = Path("/home/myungw00/PROJECT/SPADE-Calib/results/surface_failure_diagnosis_20261222")
SEQS = ["01", "04", "06", "07"]
GROUP_NAMES = {0: "ground", 1: "wall_x", 2: "wall_y"}
EIG_THRESH = 1.0
ROT_EIG_THRESH = 10.0


def pose_errors(X: np.ndarray, X_gt: np.ndarray) -> dict[str, float]:
    """Match spade_calib.evaluation.kitti.evaluate_camera_lidar."""
    t_err_cm = (X[:3, 3] - X_gt[:3, 3]) * 100.0
    r_vec_deg = np.rad2deg(Rotation.from_matrix(X[:3, :3] @ X_gt[:3, :3].T).as_rotvec())
    return {
        "tx_err_cm": float(t_err_cm[0]),
        "ty_err_cm": float(t_err_cm[1]),
        "tz_err_cm": float(t_err_cm[2]),
        "t_l2_cm": float(np.linalg.norm(t_err_cm)),
        "r_deg": float(np.linalg.norm(r_vec_deg)),
        "rx_err_deg": float(r_vec_deg[0]),
        "ry_err_deg": float(r_vec_deg[1]),
        "rz_err_deg": float(r_vec_deg[2]),
    }


def step_delta(X_before: np.ndarray, X_after: np.ndarray) -> dict[str, float]:
    dt_cm = (X_after[:3, 3] - X_before[:3, 3]) * 100.0
    dr_deg_vec = np.rad2deg(Rotation.from_matrix(X_after[:3, :3] @ X_before[:3, :3].T).as_rotvec())
    return {
        "dtx_cm": float(dt_cm[0]),
        "dty_cm": float(dt_cm[1]),
        "dtz_cm": float(dt_cm[2]),
        "dt_l2_cm": float(np.linalg.norm(dt_cm)),
        "drx_deg": float(dr_deg_vec[0]),
        "dry_deg": float(dr_deg_vec[1]),
        "drz_deg": float(dr_deg_vec[2]),
        "dr_deg": float(np.linalg.norm(dr_deg_vec)),
    }


def eval_residuals_and_jac(
    P_c: np.ndarray,
    C_p: np.ndarray,
    N_p: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact residual and analytical Jacobian of fun_6dof.

    Residual:
      r_i = ((P_c - t) @ R - C_p) . N_p
    With left perturbation R_new = exp([w]_x) @ R, t_new = t + dt:
      q = P_c - t
      U_c = N_p @ R^T
      dr/dt = -U_c
      dr/dw = cross(U_c, q) = -cross(q, U_c)
    Note: matches both eval_normal_c2f_calib.py:270 and eval_c3_degguard_all11.py:72.
    """
    q = P_c - t
    pl = q @ R
    r = np.einsum("ij,ij->i", pl - C_p, N_p)
    U_c = N_p @ R.T
    J_t = -U_c
    J_R = np.cross(U_c, q)
    return r, U_c, J_t, J_R


def verify_jacobian_fd(P_c: np.ndarray, C_p: np.ndarray, N_p: np.ndarray, R: np.ndarray, t: np.ndarray) -> dict:
    """Central finite-difference verification of J_R and J_t against fun_6dof."""
    idx = np.linspace(0, len(P_c) - 1, min(64, len(P_c))).round().astype(int)
    p, c, n = P_c[idx], C_p[idx], N_p[idx]
    _, _, J_t, J_R = eval_residuals_and_jac(p, c, n, R, t)

    def fun(xi: np.ndarray) -> np.ndarray:
        Rn = Rotation.from_rotvec(xi[:3]).as_matrix() @ R
        tn = t + xi[3:6]
        return np.einsum("ij,ij->i", (p - tn) @ Rn - c, n)

    eps = 1e-7
    J_fd = np.zeros((len(p), 6), dtype=np.float64)
    for k in range(6):
        e = np.zeros(6)
        e[k] = eps
        J_fd[:, k] = (fun(e) - fun(-e)) / (2.0 * eps)

    J_ana = np.hstack([J_R, J_t])
    J_negR = np.hstack([-J_R, J_t])
    err_R = float(np.max(np.abs(J_ana[:, :3] - J_fd[:, :3])))
    err_R_neg = float(np.max(np.abs(J_negR[:, :3] - J_fd[:, :3])))
    err_t = float(np.max(np.abs(J_ana[:, 3:6] - J_fd[:, 3:6])))
    rel_R = err_R / max(float(np.max(np.abs(J_fd[:, :3]))), 1e-12)
    rel_t = err_t / max(float(np.max(np.abs(J_fd[:, 3:6]))), 1e-12)
    return {
        "max_abs_err_R": err_R,
        "max_rel_err_R": rel_R,
        "max_abs_err_R_negated": err_R_neg,
        "max_abs_err_t": err_t,
        "max_rel_err_t": rel_t,
    }


def cauchy_weights(r: np.ndarray, scale: float) -> np.ndarray:
    return 1.0 / (1.0 + (r / scale) ** 2)


def build_hessian_blocks(
    P_c: np.ndarray,
    C_p: np.ndarray,
    N_p: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    scale: float,
) -> dict:
    r, U_c, J_t, J_R = eval_residuals_and_jac(P_c, C_p, N_p, R, t)
    w = cauchy_weights(r, scale)
    H_tt = (J_t * w[:, None]).T @ J_t
    H_RR = (J_R * w[:, None]).T @ J_R
    H_Rt = (J_R * w[:, None]).T @ J_t
    H_tt = 0.5 * (H_tt + H_tt.T)
    H_RR = 0.5 * (H_RR + H_RR.T)
    H_6 = np.block([[H_RR, H_Rt], [H_Rt.T, H_tt]])
    H_6 = 0.5 * (H_6 + H_6.T)

    H_RR_pinv = np.linalg.pinv(H_RR, rcond=1e-9)
    H_tm = H_tt - H_Rt.T @ H_RR_pinv @ H_Rt
    H_tm = 0.5 * (H_tm + H_tm.T)

    g_t = (J_t * w[:, None]).T @ r
    g_R = (J_R * w[:, None]).T @ r
    g_6 = np.concatenate([g_R, g_t])
    return {
        "r": r,
        "w": w,
        "U_c": U_c,
        "J_t": J_t,
        "J_R": J_R,
        "H_tt": H_tt,
        "H_RR": H_RR,
        "H_Rt": H_Rt,
        "H_tm": H_tm,
        "H_6": H_6,
        "g_t": g_t,
        "g_R": g_R,
        "g_6": g_6,
    }


def vec_to_str(v: np.ndarray, ndigits: int = 4) -> str:
    return "[" + ",".join(f"{float(x):.{ndigits}f}" for x in v) + "]"


def dominant_axis(v3: np.ndarray) -> str:
    idx = int(np.argmax(np.abs(v3)))
    return ["X", "Y", "Z"][idx]


def vec_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    dot = np.clip(abs(float(np.dot(a, b) / (na * nb))), 0.0, 1.0)
    return float(np.degrees(np.arccos(dot)))


def analyze_matrix(
    name: str,
    H: np.ndarray,
    g: np.ndarray | None,
    dt_m: np.ndarray | None,
    dxi_6: np.ndarray | None = None,
    is_3d_cam: bool = True,
    basis_V: np.ndarray | None = None,
) -> dict:
    eigvals, eigvecs = np.linalg.eigh(H)
    d = len(eigvals)
    emin = float(eigvals[0])
    emax = float(eigvals[-1])
    cond = float(emax / max(emin, 1e-12)) if emin > 0 else float("inf")
    num_rank_tol = max(emax * 1e-12, 1e-9)
    num_rank = int(np.sum(eigvals > num_rank_tol))
    eig_ge1 = int(np.sum(eigvals >= EIG_THRESH))

    if is_3d_cam:
        v_weak = eigvecs[:, 0]
        weak_cam = v_weak if basis_V is None else (basis_V @ v_weak)
        weak_axis = dominant_axis(weak_cam)
        proj_dt_cm = []
        proj_g = []
        proj_gn_cm = []
        H_pinv = np.linalg.pinv(H, rcond=1e-9)
        gn_step = -H_pinv @ g if g is not None else None
        for k in range(d):
            vk = eigvecs[:, k]
            vk_cam = vk if basis_V is None else (basis_V @ vk)
            proj_dt_cm.append(float(np.dot(vk_cam, dt_m) * 100.0) if dt_m is not None else np.nan)
            proj_g.append(float(np.dot(vk, g)) if g is not None else np.nan)
            proj_gn_cm.append(float(np.dot(vk, gn_step) * 100.0) if gn_step is not None else np.nan)
        eigvecs_cam = eigvecs if basis_V is None else (basis_V @ eigvecs)
        return {
            "matrix": name,
            "dim": d,
            "eigvals": eigvals,
            "eigvecs": eigvecs_cam,
            "cond": cond,
            "num_rank": num_rank,
            "n_eig_ge1": eig_ge1,
            "weak_dir": vec_to_str(weak_cam, 4),
            "weak_axis": weak_axis,
            "weak_abs_x": float(abs(weak_cam[0])),
            "weak_abs_y": float(abs(weak_cam[1])),
            "weak_abs_z": float(abs(weak_cam[2])),
            "proj_dt_cm": proj_dt_cm,
            "proj_g": proj_g,
            "proj_gn_cm": proj_gn_cm,
        }
    else:
        v_weak = eigvecs[:, 0]
        labels = ["rx", "ry", "rz", "tx", "ty", "tz"]
        weak_axis = labels[int(np.argmax(np.abs(v_weak)))]
        proj_dxi = [float(np.dot(eigvecs[:, k], dxi_6)) if dxi_6 is not None else np.nan for k in range(d)]
        proj_g = [float(np.dot(eigvecs[:, k], g)) if g is not None else np.nan for k in range(d)]
        return {
            "matrix": name,
            "dim": d,
            "eigvals": eigvals,
            "eigvecs": eigvecs,
            "cond": cond,
            "num_rank": num_rank,
            "n_eig_ge1": eig_ge1,
            "weak_dir": vec_to_str(v_weak, 4),
            "weak_axis": weak_axis,
            "weak_abs_x": float(abs(v_weak[3])) if d == 6 else float(abs(v_weak[0])),
            "weak_abs_y": float(abs(v_weak[4])) if d == 6 else float(abs(v_weak[1])),
            "weak_abs_z": float(abs(v_weak[5])) if d == 6 else float(abs(v_weak[2])),
            "proj_dt_cm": proj_dxi,
            "proj_g": proj_g,
            "proj_gn_cm": [],
        }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def fmt(x: float | int | None, ndigits: int = 4) -> str | int:
    if x is None:
        return ""
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    xf = float(x)
    if np.isnan(xf):
        return ""
    if np.isinf(xf):
        return "inf" if xf > 0 else "-inf"
    return f"{xf:.{ndigits}f}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    trace_rows: list[dict] = []
    hess_rows: list[dict] = []
    grp_rows: list[dict] = []

    fd_checks = {}
    seq_summaries = {}

    for seq in SEQS:
        meta = json.loads((CACHE_DIR / f"seq_{seq}_meta.json").read_text())
        npz = np.load(CACHE_DIR / f"seq_{seq}_trace.npz")

        X_gt = np.asarray(meta["X_gt"], dtype=np.float64)
        X_he = np.asarray(meta["X_he"], dtype=np.float64)
        X_pre = np.asarray(meta["X_pre"], dtype=np.float64)
        X_c3 = np.asarray(meta["X_c3"], dtype=np.float64)
        gnd_pre = meta["gnd_pre"]

        # --- EXP-A-2: HE ---
        err_he = pose_errors(X_he, X_gt)
        trace_rows.append({
            "seq": seq, "row_idx": 0, "stage": "HE", "iter": -2, "is_fine": False,
            "tx_err_cm_before": fmt(err_he["tx_err_cm"], 2), "ty_err_cm_before": fmt(err_he["ty_err_cm"], 2),
            "tz_err_cm_before": fmt(err_he["tz_err_cm"], 2), "t_l2_cm_before": fmt(err_he["t_l2_cm"], 2),
            "r_deg_before": fmt(err_he["r_deg"], 4),
            "tx_err_cm": fmt(err_he["tx_err_cm"], 2), "ty_err_cm": fmt(err_he["ty_err_cm"], 2),
            "tz_err_cm": fmt(err_he["tz_err_cm"], 2), "t_l2_cm": fmt(err_he["t_l2_cm"], 2),
            "r_deg": fmt(err_he["r_deg"], 4),
            "status": "INIT",
        })

        # --- EXP-A-2: GndPre ---
        err_pre = pose_errors(X_pre, X_gt)
        d_pre = step_delta(X_he, X_pre)
        shift_vec_cm = [v * 100.0 for v in gnd_pre.get("shift_vec_m", [0.0, 0.0, 0.0])]
        trace_rows.append({
            "seq": seq, "row_idx": 1, "stage": "GndPre", "iter": -1, "is_fine": False,
            "tx_err_cm_before": fmt(err_he["tx_err_cm"], 2), "ty_err_cm_before": fmt(err_he["ty_err_cm"], 2),
            "tz_err_cm_before": fmt(err_he["tz_err_cm"], 2), "t_l2_cm_before": fmt(err_he["t_l2_cm"], 2),
            "r_deg_before": fmt(err_he["r_deg"], 4),
            "tx_err_cm_prop": fmt(err_pre["tx_err_cm"], 2), "ty_err_cm_prop": fmt(err_pre["ty_err_cm"], 2),
            "tz_err_cm_prop": fmt(err_pre["tz_err_cm"], 2), "t_l2_cm_prop": fmt(err_pre["t_l2_cm"], 2),
            "r_deg_prop": fmt(err_pre["r_deg"], 4),
            "tx_err_cm": fmt(err_pre["tx_err_cm"], 2), "ty_err_cm": fmt(err_pre["ty_err_cm"], 2),
            "tz_err_cm": fmt(err_pre["tz_err_cm"], 2), "t_l2_cm": fmt(err_pre["t_l2_cm"], 2),
            "r_deg": fmt(err_pre["r_deg"], 4),
            "dtx_cm": fmt(d_pre["dtx_cm"], 2), "dty_cm": fmt(d_pre["dty_cm"], 2),
            "dtz_cm": fmt(d_pre["dtz_cm"], 2), "dt_l2_cm": fmt(d_pre["dt_l2_cm"], 2),
            "dr_deg": fmt(d_pre["dr_deg"], 4),
            "status": "APPLIED" if gnd_pre.get("applied") else "SKIPPED",
            "accept_reason": "gnd_prealign" if gnd_pre.get("applied") else gnd_pre.get("reason", ""),
            "gnd_src": gnd_pre.get("src", ""),
            "gnd_n_samples": gnd_pre.get("n_samples", ""),
            "gnd_n_inliers": gnd_pre.get("n_inliers", ""),
            "gnd_shift_cm": fmt(gnd_pre.get("shift_cm"), 2),
            "gnd_s_star_m": fmt(gnd_pre.get("s_star_m"), 4),
            "gnd_n_C_bar": vec_to_str(np.asarray(gnd_pre.get("n_C_bar", [0, 0, 0])), 4),
            "gnd_shift_vec_cm": vec_to_str(np.asarray(shift_vec_cm), 2),
        })

        seq_it_info = []
        for it_meta in meta["iters"]:
            it = int(it_meta["iter"])
            stage = it_meta["stage"]
            is_fine = bool(it_meta["is_fine"])
            X_bef = np.asarray(it_meta["X_before"], dtype=np.float64)
            X_prop = np.asarray(it_meta["X_proposed"], dtype=np.float64)
            X_acc = np.asarray(it_meta["X_accepted"], dtype=np.float64)

            err_bef = pose_errors(X_bef, X_gt)
            err_prop = pose_errors(X_prop, X_gt)
            err_acc = pose_errors(X_acc, X_gt)
            d_act = step_delta(X_bef, X_acc)
            d_prop = step_delta(X_bef, X_prop)

            n_gnd, n_wx, n_wy = it_meta["n_groups"]
            f_scale = float(it_meta["f_scale_solver"])
            c_scale = float(it_meta["c_scale_info"])
            used_6dof = bool(it_meta["used_6dof"])
            obs_mask = np.asarray(it_meta["obs_mask"], dtype=bool)
            obs_dim = int(it_meta["obs_dim"])

            # --- EXP-A-2 row ---
            trace_rows.append({
                "seq": seq, "row_idx": 2 + it, "stage": stage, "iter": it, "is_fine": is_fine,
                "rad": fmt(it_meta["rad"], 2), "mp_w": fmt(it_meta["mp_w"], 2), "mp_g": fmt(it_meta["mp_g"], 2),
                "f_scale_solver": fmt(f_scale, 2), "c_scale_info": fmt(c_scale, 2), "use_m3": bool(it_meta["use_m3"]),
                "tx_err_cm_before": fmt(err_bef["tx_err_cm"], 2), "ty_err_cm_before": fmt(err_bef["ty_err_cm"], 2),
                "tz_err_cm_before": fmt(err_bef["tz_err_cm"], 2), "t_l2_cm_before": fmt(err_bef["t_l2_cm"], 2),
                "r_deg_before": fmt(err_bef["r_deg"], 4),
                "tx_err_cm_prop": fmt(err_prop["tx_err_cm"], 2), "ty_err_cm_prop": fmt(err_prop["ty_err_cm"], 2),
                "tz_err_cm_prop": fmt(err_prop["tz_err_cm"], 2), "t_l2_cm_prop": fmt(err_prop["t_l2_cm"], 2),
                "r_deg_prop": fmt(err_prop["r_deg"], 4),
                "tx_err_cm": fmt(err_acc["tx_err_cm"], 2), "ty_err_cm": fmt(err_acc["ty_err_cm"], 2),
                "tz_err_cm": fmt(err_acc["tz_err_cm"], 2), "t_l2_cm": fmt(err_acc["t_l2_cm"], 2),
                "r_deg": fmt(err_acc["r_deg"], 4),
                "dtx_cm": fmt(d_act["dtx_cm"], 2), "dty_cm": fmt(d_act["dty_cm"], 2),
                "dtz_cm": fmt(d_act["dtz_cm"], 2), "dt_l2_cm": fmt(d_act["dt_l2_cm"], 2),
                "dr_deg": fmt(d_act["dr_deg"], 4),
                "prop_dtx_cm": fmt(d_prop["dtx_cm"], 2), "prop_dty_cm": fmt(d_prop["dty_cm"], 2),
                "prop_dtz_cm": fmt(d_prop["dtz_cm"], 2), "prop_dt_l2_cm": fmt(d_prop["dt_l2_cm"], 2),
                "prop_dr_deg": fmt(d_prop["dr_deg"], 4),
                "cost_before": fmt(it_meta["cost_before"], 5), "cost_after": fmt(it_meta["cost_after"], 5),
                "raw_rms_before": fmt(it_meta["raw_rms_before"], 5), "raw_rms_after": fmt(it_meta["raw_rms_after"], 5),
                "raw_med_before": fmt(it_meta["raw_med_before"], 5), "raw_med_after": fmt(it_meta["raw_med_after"], 5),
                "w_rms_before": fmt(it_meta["w_rms_before"], 5), "w_rms_after": fmt(it_meta["w_rms_after"], 5),
                "n_total": int(it_meta["n_total"]), "n_gnd": int(n_gnd), "n_wx": int(n_wx), "n_wy": int(n_wy),
                "n_uniq_win_pid": int(it_meta["n_uniq_win_pid"]),
                "n_uniq_pid_global": int(it_meta["n_uniq_pid_global"]),
                "n_uniq_win_plane": int(it_meta["n_uniq_win_plane"]),
                "n_uniq_voxel": int(it_meta["n_uniq_voxel"]),
                "m3_bef": int(it_meta["m3_bef"]), "m3_aft": int(it_meta["m3_aft"]), "m3_rem": int(it_meta["m3_rem"]),
                "res_status": int(it_meta["res_status"]), "res_nfev": int(it_meta["res_nfev"]),
                "res_optimality": fmt(it_meta["res_optimality"], 6),
                "obs_dim": obs_dim, "t_deg": bool(it_meta["t_deg"]), "schur_deg": bool(it_meta["schur_deg"]),
                "is_degenerate": bool(it_meta["is_degenerate"]), "used_6dof": used_6dof,
                "status": it_meta["status"], "accept_reason": it_meta["accept_reason"],
            })

            # Load per-iteration correspondences
            p = f"it{it}_"
            P_c = npz[p + "P_c"]
            C_p = npz[p + "C_p"]
            N_p = npz[p + "N_p"]
            G_id = npz[p + "G_id"]
            r_bef_cached = npz[p + "r_before"]
            r_aft_cached = npz[p + "r_after"]

            R0, t0 = X_bef[:3, :3], X_bef[:3, 3]
            R1, t1 = X_acc[:3, :3], X_acc[:3, 3]

            # Finite-difference Jacobian verification once per sequence at it=3 (or 0)
            if it == 3:
                fd_checks[seq] = verify_jacobian_fd(P_c, C_p, N_p, R0, t0)

            # Build Hessian blocks at X_before for BOTH f_scale=0.10 and c_scale_info
            blk_f = build_hessian_blocks(P_c, C_p, N_p, R0, t0, f_scale)
            blk_c = build_hessian_blocks(P_c, C_p, N_p, R0, t0, c_scale)

            # Sanity checks against cached values
            assert np.max(np.abs(blk_f["r"] - r_bef_cached)) < 1e-12
            eig_c_check, vec_c_check = np.linalg.eigh(blk_c["H_tt"])
            assert np.max(np.abs(eig_c_check - np.asarray(it_meta["eigvals_htt"]))) < 1e-8
            eig_tm_c_check, _ = np.linalg.eigh(blk_c["H_tm"])
            assert np.max(np.abs(eig_tm_c_check - np.asarray(it_meta["eigvals_ht_marg"]))) < 1e-6

            V_obs = vec_c_check[:, obs_mask]
            V_drop = vec_c_check[:, ~obs_mask]
            dt_m = t1 - t0
            dr_rad = Rotation.from_matrix(R1 @ R0.T).as_rotvec()
            dxi_6 = np.concatenate([dr_rad, dt_m])

            # Outlier statistics vs f_scale and c_scale
            n_gt_f = int(np.sum(np.abs(blk_f["r"]) > f_scale))
            n_gt_c = int(np.sum(np.abs(blk_c["r"]) > c_scale))
            w_sum_f = float(np.sum(blk_f["w"]))
            w_sum_c = float(np.sum(blk_c["w"]))

            # Active Hessian matrices to log in EXP-A-3
            H_sub_f = V_obs.T @ blk_f["H_tt"] @ V_obs
            H_sub_f = 0.5 * (H_sub_f + H_sub_f.T)
            g_sub_f = V_obs.T @ blk_f["g_t"]

            eig_tt_f, vec_tt_f = np.linalg.eigh(blk_f["H_tt"])
            eig_tm_f, vec_tm_f = np.linalg.eigh(blk_f["H_tm"])
            eig_rr_f, _ = np.linalg.eigh(blk_f["H_RR"])
            eig_tm_c, vec_tm_c = np.linalg.eigh(blk_c["H_tm"])
            eig_rr_c, _ = np.linalg.eigh(blk_c["H_RR"])

            # Check counterfactual obs_dim under f_scale and under H_t_marg
            obs_dim_tt_f = int(np.sum(eig_tt_f >= EIG_THRESH))
            obs_dim_tm_c = int(np.sum(eig_tm_c_check >= EIG_THRESH))
            obs_dim_tm_f = int(np.sum(eig_tm_f >= EIG_THRESH))
            t_deg_f = obs_dim_tt_f < 3
            schur_deg_f = (float(eig_tm_f[0]) < EIG_THRESH) or (float(eig_rr_f[0]) < ROT_EIG_THRESH)
            angle_weak_c_vs_f = vec_angle_deg(vec_c_check[:, 0], vec_tt_f[:, 0])
            angle_weak_tt_vs_tm_f = vec_angle_deg(vec_tt_f[:, 0], vec_tm_f[:, 0])
            angle_weak_tt_vs_tm_c = vec_angle_deg(vec_c_check[:, 0], vec_tm_c[:, 0])

            # What-if: R-t coupling shift in 6-DoF (-H_tt^-1 H_Rt^T dR)
            rt_coup_dt_cm = np.full(3, np.nan)
            if used_6dof:
                rt_coup_dt_cm = (-np.linalg.pinv(blk_f["H_tt"], rcond=1e-9) @ blk_f["H_Rt"].T @ dr_rad) * 100.0

            obs_kept_str = ";".join(
                f"{dominant_axis(vec_c_check[:, k])}:{eig_c_check[k]:.2f}" for k in range(3) if obs_mask[k]
            )
            obs_drop_str = ";".join(
                f"{dominant_axis(vec_c_check[:, k])}:{eig_c_check[k]:.2f}" for k in range(3) if not obs_mask[k]
            )

            mats = [
                analyze_matrix("solver_Htt_f", blk_f["H_tt"], blk_f["g_t"], dt_m, is_3d_cam=True),
                analyze_matrix("solver_Htm_f", blk_f["H_tm"], None, dt_m, is_3d_cam=True),
                analyze_matrix("solver_H6_f", blk_f["H_6"], blk_f["g_6"], None, dxi_6=dxi_6, is_3d_cam=False),
                analyze_matrix("info_Htt_c", blk_c["H_tt"], blk_c["g_t"], dt_m, is_3d_cam=True),
                analyze_matrix("info_Htm_c", blk_c["H_tm"], None, dt_m, is_3d_cam=True),
                analyze_matrix("info_Hrr_c", blk_c["H_RR"], blk_c["g_R"], None, is_3d_cam=False),
                analyze_matrix("solver_Hrr_f", blk_f["H_RR"], blk_f["g_R"], None, is_3d_cam=False),
            ]
            if not used_6dof:
                mats.insert(2, analyze_matrix("solver_Hsub_f", H_sub_f, g_sub_f, dt_m, is_3d_cam=True, basis_V=V_obs))

            # Also check Trig/exact Cauchy effective weight note (negative curvature count: |r| > f_scale)
            for m in mats:
                scale_used = f_scale if m["matrix"].startswith("solver_") else c_scale
                w_sum_used = w_sum_f if m["matrix"].startswith("solver_") else w_sum_c
                is_htt_cmp = m["matrix"] == "info_Htt_c"
                is_htm_cmp = m["matrix"] == "info_Htm_c"
                eig_ratio_min = np.nan
                eig_ratio_max = np.nan
                if is_htt_cmp:
                    eig_ratio_min = float(eig_c_check[0] / max(eig_tt_f[0], 1e-12))
                    eig_ratio_max = float(eig_c_check[-1] / max(eig_tt_f[-1], 1e-12))
                elif is_htm_cmp:
                    eig_ratio_min = float(eig_tm_c_check[0] / max(eig_tm_f[0], 1e-12))
                    eig_ratio_max = float(eig_tm_c_check[-1] / max(eig_tm_f[-1], 1e-12))
                elif m["matrix"] == "info_Hrr_c":
                    eig_ratio_min = float(eig_rr_c[0] / max(eig_rr_f[0], 1e-12))
                    eig_ratio_max = float(eig_rr_c[-1] / max(eig_rr_f[-1], 1e-12))

                row = {
                    "seq": seq, "iter": it, "stage": stage, "used_6dof": used_6dof,
                    "matrix": m["matrix"], "dim": m["dim"],
                    "scale_used": fmt(scale_used, 2),
                    "f_scale_solver": fmt(f_scale, 2),
                    "c_scale_info": fmt(c_scale, 2),
                    "weight_sum": fmt(w_sum_used, 2),
                    "weight_sum_ratio_c_over_f": fmt(w_sum_c / max(w_sum_f, 1e-12), 4),
                    "n_total": int(len(P_c)),
                    "n_r_gt_fscale": n_gt_f,
                    "n_r_gt_cscale": n_gt_c,
                    "frac_r_gt_fscale": fmt(n_gt_f / max(len(P_c), 1), 4),
                    "eigvals": vec_to_str(m["eigvals"], 4),
                    "eig0": fmt(m["eigvals"][0], 4),
                    "eig1": fmt(m["eigvals"][1], 4) if m["dim"] >= 2 else "",
                    "eig2": fmt(m["eigvals"][2], 4) if m["dim"] >= 3 else "",
                    "eig_max": fmt(m["eigvals"][-1], 4),
                    "cond": fmt(m["cond"], 2),
                    "num_rank": m["num_rank"],
                    "n_eig_ge1": m["n_eig_ge1"],
                    "weak_dir": m["weak_dir"],
                    "weak_axis": m["weak_axis"],
                    "weak_abs_x": fmt(m["weak_abs_x"], 4),
                    "weak_abs_y": fmt(m["weak_abs_y"], 4),
                    "weak_abs_z": fmt(m["weak_abs_z"], 4),
                    "eigvec0": vec_to_str(m["eigvecs"][:, 0], 4),
                    "eigvec1": vec_to_str(m["eigvecs"][:, 1], 4) if m["dim"] >= 2 else "",
                    "eigvec2": vec_to_str(m["eigvecs"][:, 2], 4) if m["dim"] >= 3 else "",
                    "proj_dt_cm_or_dxi": vec_to_str(np.asarray(m["proj_dt_cm"]), 3),
                    "proj_g": vec_to_str(np.asarray(m["proj_g"]), 4),
                    "proj_gn_step_cm": vec_to_str(np.asarray(m["proj_gn_cm"]), 3) if m["proj_gn_cm"] else "",
                    "eig_ratio_min_c_over_f": fmt(eig_ratio_min, 4),
                    "eig_ratio_max_c_over_f": fmt(eig_ratio_max, 4),
                    "obs_dim_degguard": obs_dim,
                    "obs_dim_if_Htt_f": obs_dim_tt_f,
                    "obs_dim_if_Htm_c": obs_dim_tm_c,
                    "obs_dim_if_Htm_f": obs_dim_tm_f,
                    "t_deg_degguard": bool(it_meta["t_deg"]),
                    "t_deg_if_f": bool(t_deg_f),
                    "schur_deg_degguard": bool(it_meta["schur_deg"]),
                    "schur_deg_if_f": bool(schur_deg_f),
                    "is_degenerate": bool(it_meta["is_degenerate"]),
                    "obs_kept_from_Htt_c": obs_kept_str,
                    "obs_dropped_from_Htt_c": obs_drop_str,
                    "angle_weak_Htt_c_vs_f_deg": fmt(angle_weak_c_vs_f, 2),
                    "angle_weak_Htt_vs_Htm_f_deg": fmt(angle_weak_tt_vs_tm_f, 2),
                    "angle_weak_Htt_vs_Htm_c_deg": fmt(angle_weak_tt_vs_tm_c, 2),
                    "actual_dt_cam_cm": vec_to_str(dt_m * 100.0, 2),
                    "actual_dr_deg": fmt(d_act["dr_deg"], 4),
                    "rt_coup_dt_cm": vec_to_str(rt_coup_dt_cm, 2) if used_6dof else "",
                    "status": it_meta["status"],
                }
                hess_rows.append(row)

            # --- EXP-A-4: Plane-group contribution at BOTH X_before and X_accepted ---
            for eval_pose, R_ev, t_ev in [("before", R0, t0), ("accepted", R1, t1)]:
                blk = build_hessian_blocks(P_c, C_p, N_p, R_ev, t_ev, f_scale)
                if eval_pose == "accepted":
                    assert np.max(np.abs(blk["r"] - r_aft_cached)) < 1e-12

                w_tot = float(np.sum(blk["w"]))
                dt_act_m = t1 - t0
                dt_act_norm = float(np.linalg.norm(dt_act_m))
                u_dt_act = dt_act_m / dt_act_norm if dt_act_norm > 1e-12 else np.zeros(3)
                t_gt_dir = X_gt[:3, 3] - t_ev
                t_gt_norm = float(np.linalg.norm(t_gt_dir))
                u_to_gt = t_gt_dir / t_gt_norm if t_gt_norm > 1e-12 else np.zeros(3)

                if used_6dof:
                    H_act = blk["H_6"]
                    H_act_pinv = np.linalg.pinv(H_act, rcond=1e-9)
                    g_tot = blk["g_6"]
                else:
                    H_act = V_obs.T @ blk["H_tt"] @ V_obs
                    H_act = 0.5 * (H_act + H_act.T)
                    H_act_pinv = np.linalg.pinv(H_act, rcond=1e-9)
                    g_tot = V_obs.T @ blk["g_t"]

                sum_dt_m = np.zeros(3)
                sum_dr_rad = np.zeros(3)
                sum_g_t = np.zeros(3)
                sum_g_R = np.zeros(3)

                for gid in (0, 1, 2):
                    gmask = G_id == gid
                    n_g = int(np.sum(gmask))
                    if n_g == 0:
                        grp_rows.append({
                            "seq": seq, "iter": it, "stage": stage, "eval_pose": eval_pose,
                            "used_6dof": used_6dof, "obs_dim": obs_dim, "group": GROUP_NAMES[gid],
                            "n_pts": 0, "w_sum": fmt(0.0, 2), "w_frac": fmt(0.0, 4),
                            "raw_rms_m": "", "raw_med_m": "", "w_rms_m": "",
                            "g_t_norm": fmt(0.0, 4), "g_R_norm": fmt(0.0, 4),
                            "g_tx": fmt(0.0, 4), "g_ty": fmt(0.0, 4), "g_tz": fmt(0.0, 4),
                            "dtx_cm": fmt(0.0, 3), "dty_cm": fmt(0.0, 3), "dtz_cm": fmt(0.0, 3),
                            "dt_l2_cm": fmt(0.0, 3),
                            "drx_deg": fmt(0.0, 4), "dry_deg": fmt(0.0, 4), "drz_deg": fmt(0.0, 4),
                            "dr_deg": fmt(0.0, 4),
                            "proj_along_actual_dt_cm": fmt(0.0, 3),
                            "posthoc_dt_toward_gt_cm": fmt(0.0, 3),
                            "rt_coup_dtx_cm": "", "rt_coup_dty_cm": "", "rt_coup_dtz_cm": "",
                            "diff_sum_vs_actual_l2_cm": "", "cos_sim_sum_vs_actual": "",
                            "frac_Htt_trace": fmt(0.0, 4), "frac_Hrr_trace": fmt(0.0, 4),
                            "grp_htt_eigs": "", "grp_hrr_eigs": "",
                        })
                        continue

                    r_g = blk["r"][gmask]
                    w_g = blk["w"][gmask]
                    Jt_g = blk["J_t"][gmask]
                    JR_g = blk["J_R"][gmask]
                    g_t_g = (Jt_g * w_g[:, None]).T @ r_g
                    g_R_g = (JR_g * w_g[:, None]).T @ r_g
                    sum_g_t += g_t_g
                    sum_g_R += g_R_g

                    Htt_g = (Jt_g * w_g[:, None]).T @ Jt_g
                    Hrr_g = (JR_g * w_g[:, None]).T @ JR_g
                    e_tt_g = np.linalg.eigvalsh(0.5 * (Htt_g + Htt_g.T))
                    e_rr_g = np.linalg.eigvalsh(0.5 * (Hrr_g + Hrr_g.T))
                    tr_tt_tot = max(float(np.trace(blk["H_tt"])), 1e-12)
                    tr_rr_tot = max(float(np.trace(blk["H_RR"])), 1e-12)

                    if used_6dof:
                        g_6_g = np.concatenate([g_R_g, g_t_g])
                        dxi_g = -H_act_pinv @ g_6_g
                        dr_g = dxi_g[:3]
                        dt_g = dxi_g[3:6]
                        # Decompose dt_g into direct (-H_tt^-1 g_t_g) vs R-t coupling (-H_tt^-1 H_Rt^T dr_g)
                        # Here we report the R-t coupling portion induced by this group's rotation step dr_g
                        rt_coup_g_cm = (-np.linalg.pinv(blk["H_tt"], rcond=1e-9) @ blk["H_Rt"].T @ dr_g) * 100.0
                    else:
                        g_sub_g = V_obs.T @ g_t_g
                        dbeta_g = -H_act_pinv @ g_sub_g
                        dt_g = V_obs @ dbeta_g
                        dr_g = np.zeros(3)
                        rt_coup_g_cm = np.full(3, np.nan)

                    sum_dt_m += dt_g
                    sum_dr_rad += dr_g
                    w_sum_g = float(np.sum(w_g))
                    dr_deg_g = np.rad2deg(dr_g)
                    dt_cm_g = dt_g * 100.0

                    grp_rows.append({
                        "seq": seq, "iter": it, "stage": stage, "eval_pose": eval_pose,
                        "used_6dof": used_6dof, "obs_dim": obs_dim, "group": GROUP_NAMES[gid],
                        "n_pts": n_g, "w_sum": fmt(w_sum_g, 2), "w_frac": fmt(w_sum_g / max(w_tot, 1e-12), 4),
                        "raw_rms_m": fmt(float(np.sqrt(np.mean(r_g ** 2))), 5),
                        "raw_med_m": fmt(float(np.median(np.abs(r_g))), 5),
                        "w_rms_m": fmt(float(np.sqrt(np.sum(w_g * r_g ** 2) / max(w_sum_g, 1e-12))), 5),
                        "g_t_norm": fmt(float(np.linalg.norm(g_t_g)), 4),
                        "g_R_norm": fmt(float(np.linalg.norm(g_R_g)), 4),
                        "g_tx": fmt(g_t_g[0], 4), "g_ty": fmt(g_t_g[1], 4), "g_tz": fmt(g_t_g[2], 4),
                        "dtx_cm": fmt(dt_cm_g[0], 3), "dty_cm": fmt(dt_cm_g[1], 3), "dtz_cm": fmt(dt_cm_g[2], 3),
                        "dt_l2_cm": fmt(float(np.linalg.norm(dt_cm_g)), 3),
                        "drx_deg": fmt(dr_deg_g[0], 4), "dry_deg": fmt(dr_deg_g[1], 4), "drz_deg": fmt(dr_deg_g[2], 4),
                        "dr_deg": fmt(float(np.linalg.norm(dr_deg_g)), 4),
                        "proj_along_actual_dt_cm": fmt(float(np.dot(dt_cm_g, u_dt_act)), 3),
                        "posthoc_dt_toward_gt_cm": fmt(float(np.dot(dt_cm_g, u_to_gt)), 3),
                        "rt_coup_dtx_cm": fmt(rt_coup_g_cm[0], 3) if used_6dof else "",
                        "rt_coup_dty_cm": fmt(rt_coup_g_cm[1], 3) if used_6dof else "",
                        "rt_coup_dtz_cm": fmt(rt_coup_g_cm[2], 3) if used_6dof else "",
                        "diff_sum_vs_actual_l2_cm": "", "cos_sim_sum_vs_actual": "",
                        "frac_Htt_trace": fmt(float(np.trace(Htt_g)) / tr_tt_tot, 4),
                        "frac_Hrr_trace": fmt(float(np.trace(Hrr_g)) / tr_rr_tot, 4),
                        "grp_htt_eigs": vec_to_str(e_tt_g, 2),
                        "grp_hrr_eigs": vec_to_str(e_rr_g, 1),
                    })

                # Check linearity / additivity
                assert np.max(np.abs(sum_g_t - blk["g_t"])) < 1e-9
                assert np.max(np.abs(sum_g_R - blk["g_R"])) < 1e-9

                diff_l2_cm = float(np.linalg.norm((sum_dt_m - dt_act_m) * 100.0))
                sum_norm = float(np.linalg.norm(sum_dt_m))
                cos_sim = (
                    float(np.dot(sum_dt_m, dt_act_m) / (sum_norm * dt_act_norm))
                    if (sum_norm > 1e-12 and dt_act_norm > 1e-12)
                    else np.nan
                )
                sum_dr_deg = np.rad2deg(sum_dr_rad)
                sum_dt_cm = sum_dt_m * 100.0

                grp_rows.append({
                    "seq": seq, "iter": it, "stage": stage, "eval_pose": eval_pose,
                    "used_6dof": used_6dof, "obs_dim": obs_dim, "group": "SUM_ALL_GROUPS",
                    "n_pts": int(len(P_c)), "w_sum": fmt(w_tot, 2), "w_frac": fmt(1.0, 4),
                    "raw_rms_m": fmt(float(np.sqrt(np.mean(blk["r"] ** 2))), 5),
                    "raw_med_m": fmt(float(np.median(np.abs(blk["r"]))), 5),
                    "w_rms_m": fmt(float(np.sqrt(np.sum(blk["w"] * blk["r"] ** 2) / max(w_tot, 1e-12))), 5),
                    "g_t_norm": fmt(float(np.linalg.norm(sum_g_t)), 4),
                    "g_R_norm": fmt(float(np.linalg.norm(sum_g_R)), 4),
                    "g_tx": fmt(sum_g_t[0], 4), "g_ty": fmt(sum_g_t[1], 4), "g_tz": fmt(sum_g_t[2], 4),
                    "dtx_cm": fmt(sum_dt_cm[0], 3), "dty_cm": fmt(sum_dt_cm[1], 3), "dtz_cm": fmt(sum_dt_cm[2], 3),
                    "dt_l2_cm": fmt(float(np.linalg.norm(sum_dt_cm)), 3),
                    "drx_deg": fmt(sum_dr_deg[0], 4), "dry_deg": fmt(sum_dr_deg[1], 4), "drz_deg": fmt(sum_dr_deg[2], 4),
                    "dr_deg": fmt(float(np.linalg.norm(sum_dr_deg)), 4),
                    "proj_along_actual_dt_cm": fmt(float(np.dot(sum_dt_cm, u_dt_act)), 3),
                    "posthoc_dt_toward_gt_cm": fmt(float(np.dot(sum_dt_cm, u_to_gt)), 3),
                    "rt_coup_dtx_cm": "", "rt_coup_dty_cm": "", "rt_coup_dtz_cm": "",
                    "diff_sum_vs_actual_l2_cm": fmt(diff_l2_cm, 3),
                    "cos_sim_sum_vs_actual": fmt(cos_sim, 4),
                    "frac_Htt_trace": fmt(1.0, 4), "frac_Hrr_trace": fmt(1.0, 4),
                    "grp_htt_eigs": vec_to_str(np.linalg.eigvalsh(blk["H_tt"]), 2),
                    "grp_hrr_eigs": vec_to_str(np.linalg.eigvalsh(blk["H_RR"]), 1),
                })

                act_dt_cm = dt_act_m * 100.0
                act_dr_deg = np.rad2deg(dr_rad)
                grp_rows.append({
                    "seq": seq, "iter": it, "stage": stage, "eval_pose": eval_pose,
                    "used_6dof": used_6dof, "obs_dim": obs_dim, "group": "ACTUAL_STEP",
                    "n_pts": int(len(P_c)), "w_sum": fmt(w_tot, 2), "w_frac": fmt(1.0, 4),
                    "raw_rms_m": "", "raw_med_m": "", "w_rms_m": "",
                    "g_t_norm": "", "g_R_norm": "", "g_tx": "", "g_ty": "", "g_tz": "",
                    "dtx_cm": fmt(act_dt_cm[0], 3), "dty_cm": fmt(act_dt_cm[1], 3), "dtz_cm": fmt(act_dt_cm[2], 3),
                    "dt_l2_cm": fmt(float(np.linalg.norm(act_dt_cm)), 3),
                    "drx_deg": fmt(act_dr_deg[0], 4), "dry_deg": fmt(act_dr_deg[1], 4), "drz_deg": fmt(act_dr_deg[2], 4),
                    "dr_deg": fmt(float(np.linalg.norm(act_dr_deg)), 4),
                    "proj_along_actual_dt_cm": fmt(float(np.linalg.norm(act_dt_cm)), 3),
                    "posthoc_dt_toward_gt_cm": fmt(float(np.dot(act_dt_cm, u_to_gt)), 3),
                    "rt_coup_dtx_cm": fmt(rt_coup_dt_cm[0], 3) if used_6dof else "",
                    "rt_coup_dty_cm": fmt(rt_coup_dt_cm[1], 3) if used_6dof else "",
                    "rt_coup_dtz_cm": fmt(rt_coup_dt_cm[2], 3) if used_6dof else "",
                    "diff_sum_vs_actual_l2_cm": fmt(diff_l2_cm, 3),
                    "cos_sim_sum_vs_actual": fmt(cos_sim, 4),
                    "frac_Htt_trace": "", "frac_Hrr_trace": "",
                    "grp_htt_eigs": "", "grp_hrr_eigs": "",
                })

            seq_it_info.append({
                "stage": stage, "d_act": d_act, "err_bef": err_bef, "err_acc": err_acc,
                "eig_tt_c": eig_c_check, "eig_tt_f": eig_tt_f,
                "eig_tm_c": eig_tm_c_check, "eig_tm_f": eig_tm_f,
                "eig_rr_c": eig_rr_c, "eig_rr_f": eig_rr_f,
                "f_scale": f_scale, "c_scale": c_scale,
                "w_sum_f": w_sum_f, "w_sum_c": w_sum_c,
                "n_gt_f": n_gt_f, "n_total": int(len(P_c)),
                "n_groups": it_meta["n_groups"],
                "used_6dof": used_6dof, "is_degenerate": bool(it_meta["is_degenerate"]),
                "rt_coup_dt_cm": rt_coup_dt_cm,
            })

        # --- EXP-A-2: Final_C3 ---
        err_c3 = pose_errors(X_c3, X_gt)
        d_tot = step_delta(X_he, X_c3)
        trace_rows.append({
            "seq": seq, "row_idx": 2 + len(meta["iters"]), "stage": "Final_C3", "iter": 99, "is_fine": True,
            "tx_err_cm_before": fmt(err_he["tx_err_cm"], 2), "ty_err_cm_before": fmt(err_he["ty_err_cm"], 2),
            "tz_err_cm_before": fmt(err_he["tz_err_cm"], 2), "t_l2_cm_before": fmt(err_he["t_l2_cm"], 2),
            "r_deg_before": fmt(err_he["r_deg"], 4),
            "tx_err_cm": fmt(err_c3["tx_err_cm"], 2), "ty_err_cm": fmt(err_c3["ty_err_cm"], 2),
            "tz_err_cm": fmt(err_c3["tz_err_cm"], 2), "t_l2_cm": fmt(err_c3["t_l2_cm"], 2),
            "r_deg": fmt(err_c3["r_deg"], 4),
            "dtx_cm": fmt(d_tot["dtx_cm"], 2), "dty_cm": fmt(d_tot["dty_cm"], 2),
            "dtz_cm": fmt(d_tot["dtz_cm"], 2), "dt_l2_cm": fmt(d_tot["dt_l2_cm"], 2),
            "dr_deg": fmt(d_tot["dr_deg"], 4),
            "is_degenerate": bool(meta["c3_deg"]),
            "status": meta["c3_status"],
        })
        seq_summaries[seq] = (err_he, err_pre, err_c3, seq_it_info)

    # Write CSVs
    trace_fields = [
        "seq", "row_idx", "stage", "iter", "is_fine", "rad", "mp_w", "mp_g",
        "f_scale_solver", "c_scale_info", "use_m3",
        "tx_err_cm_before", "ty_err_cm_before", "tz_err_cm_before", "t_l2_cm_before", "r_deg_before",
        "tx_err_cm_prop", "ty_err_cm_prop", "tz_err_cm_prop", "t_l2_cm_prop", "r_deg_prop",
        "tx_err_cm", "ty_err_cm", "tz_err_cm", "t_l2_cm", "r_deg",
        "dtx_cm", "dty_cm", "dtz_cm", "dt_l2_cm", "dr_deg",
        "prop_dtx_cm", "prop_dty_cm", "prop_dtz_cm", "prop_dt_l2_cm", "prop_dr_deg",
        "cost_before", "cost_after", "raw_rms_before", "raw_rms_after",
        "raw_med_before", "raw_med_after", "w_rms_before", "w_rms_after",
        "n_total", "n_gnd", "n_wx", "n_wy",
        "n_uniq_win_pid", "n_uniq_pid_global", "n_uniq_win_plane", "n_uniq_voxel",
        "m3_bef", "m3_aft", "m3_rem",
        "res_status", "res_nfev", "res_optimality",
        "obs_dim", "t_deg", "schur_deg", "is_degenerate", "used_6dof",
        "status", "accept_reason",
        "gnd_src", "gnd_n_samples", "gnd_n_inliers", "gnd_shift_cm", "gnd_s_star_m",
        "gnd_n_C_bar", "gnd_shift_vec_cm",
    ]
    hess_fields = [
        "seq", "iter", "stage", "used_6dof", "matrix", "dim",
        "scale_used", "f_scale_solver", "c_scale_info", "weight_sum", "weight_sum_ratio_c_over_f",
        "n_total", "n_r_gt_fscale", "n_r_gt_cscale", "frac_r_gt_fscale",
        "eigvals", "eig0", "eig1", "eig2", "eig_max", "cond", "num_rank", "n_eig_ge1",
        "weak_dir", "weak_axis", "weak_abs_x", "weak_abs_y", "weak_abs_z",
        "eigvec0", "eigvec1", "eigvec2",
        "proj_dt_cm_or_dxi", "proj_g", "proj_gn_step_cm",
        "eig_ratio_min_c_over_f", "eig_ratio_max_c_over_f",
        "obs_dim_degguard", "obs_dim_if_Htt_f", "obs_dim_if_Htm_c", "obs_dim_if_Htm_f",
        "t_deg_degguard", "t_deg_if_f", "schur_deg_degguard", "schur_deg_if_f", "is_degenerate",
        "obs_kept_from_Htt_c", "obs_dropped_from_Htt_c",
        "angle_weak_Htt_c_vs_f_deg", "angle_weak_Htt_vs_Htm_f_deg", "angle_weak_Htt_vs_Htm_c_deg",
        "actual_dt_cam_cm", "actual_dr_deg", "rt_coup_dt_cm", "status",
    ]
    grp_fields = [
        "seq", "iter", "stage", "eval_pose", "used_6dof", "obs_dim", "group",
        "n_pts", "w_sum", "w_frac", "raw_rms_m", "raw_med_m", "w_rms_m",
        "g_t_norm", "g_R_norm", "g_tx", "g_ty", "g_tz",
        "dtx_cm", "dty_cm", "dtz_cm", "dt_l2_cm",
        "drx_deg", "dry_deg", "drz_deg", "dr_deg",
        "proj_along_actual_dt_cm", "posthoc_dt_toward_gt_cm",
        "rt_coup_dtx_cm", "rt_coup_dty_cm", "rt_coup_dtz_cm",
        "diff_sum_vs_actual_l2_cm", "cos_sim_sum_vs_actual",
        "frac_Htt_trace", "frac_Hrr_trace", "grp_htt_eigs", "grp_hrr_eigs",
    ]

    p_trace = OUT_DIR / "stage_iteration_trace.csv"
    p_hess = OUT_DIR / "hessian_analysis.csv"
    p_grp = OUT_DIR / "plane_group_contribution.csv"
    write_csv(p_trace, trace_rows, trace_fields)
    write_csv(p_hess, hess_rows, hess_fields)
    write_csv(p_grp, grp_rows, grp_fields)

    print("=== WRITTEN CSVs ===")
    for p in (p_trace, p_hess, p_grp):
        print(f"  {p} ({p.stat().st_size} bytes)")

    print("\n=== JACOBIAN FINITE-DIFFERENCE CHECK (it=3) ===")
    for seq, fd in fd_checks.items():
        print(
            f"  seq {seq}: rel_err_R={fd['max_rel_err_R']:.2e} (abs={fd['max_abs_err_R']:.2e}, negR_abs={fd['max_abs_err_R_negated']:.2e}) | "
            f"rel_err_t={fd['max_rel_err_t']:.2e} (abs={fd['max_abs_err_t']:.2e})"
        )

    print("\n=== PER-ITERATION TRAJECTORY & HESSIAN DISCREPANCY SUMMARY ===")
    for seq in SEQS:
        err_he, err_pre, err_c3, infos = seq_summaries[seq]
        print(f"\n--- SEQ {seq}: HE {err_he['t_l2_cm']:.2f}cm ({err_he['tx_err_cm']:+.2f},{err_he['ty_err_cm']:+.2f},{err_he['tz_err_cm']:+.2f})/{err_he['r_deg']:.3f}d "
              f"-> Pre {err_pre['t_l2_cm']:.2f}cm ({err_pre['tx_err_cm']:+.2f},{err_pre['ty_err_cm']:+.2f},{err_pre['tz_err_cm']:+.2f}) "
              f"-> C3 {err_c3['t_l2_cm']:.2f}cm ({err_c3['tx_err_cm']:+.2f},{err_c3['ty_err_cm']:+.2f},{err_c3['tz_err_cm']:+.2f})/{err_c3['r_deg']:.3f}d ---")
        for x in infos:
            da = x["d_act"]
            eb, ea = x["err_bef"], x["err_acc"]
            rt_s = f" rt_coup=({x['rt_coup_dt_cm'][0]:+.2f},{x['rt_coup_dt_cm'][1]:+.2f},{x['rt_coup_dt_cm'][2]:+.2f})" if x["used_6dof"] else ""
            print(
                f"  {x['stage']:10s} grp={x['n_groups']} 6dof={int(x['used_6dof'])} deg={int(x['is_degenerate'])} | "
                f"dt=({da['dtx_cm']:+7.2f},{da['dty_cm']:+7.2f},{da['dtz_cm']:+7.2f}) |dt|={da['dt_l2_cm']:6.2f} dr={da['dr_deg']:.3f}d | "
                f"err={eb['t_l2_cm']:6.2f}->{ea['t_l2_cm']:6.2f}cm ({ea['r_deg']:.3f}d){rt_s}"
            )
            print(
                f"    c={x['c_scale']:.2f} f={x['f_scale']:.2f} w_c/w_f={x['w_sum_c']/x['w_sum_f']:.2f} out>f={x['n_gt_f']}/{x['n_total']} | "
                f"Htt_c=[{x['eig_tt_c'][0]:.3f},{x['eig_tt_c'][1]:.2f},{x['eig_tt_c'][2]:.1f}] vs "
                f"Htt_f=[{x['eig_tt_f'][0]:.3f},{x['eig_tt_f'][1]:.2f},{x['eig_tt_f'][2]:.1f}] | "
                f"Htm_c=[{x['eig_tm_c'][0]:.3f},{x['eig_tm_c'][1]:.2f}] vs Htm_f=[{x['eig_tm_f'][0]:.3f},{x['eig_tm_f'][1]:.2f}]"
            )

    print("\n=== PLANE GROUP CONTRIBUTIONS (eval_pose=before) ===")
    for row in grp_rows:
        if row["eval_pose"] != "before":
            continue
        if row["seq"] in ("01", "04", "06", "07"):
            print(
                f"  seq={row['seq']} {row['stage']:10s} {row['group']:14s} n={row['n_pts']:5} w%={row['w_frac']:>6} "
                f"dt=({row['dtx_cm']:>8},{row['dty_cm']:>8},{row['dtz_cm']:>8}) |dt|={row['dt_l2_cm']:>7} "
                f"dr={row['dr_deg']:>7} | ->act={row['proj_along_actual_dt_cm']:>8} ->gt={row['posthoc_dt_toward_gt_cm']:>8}"
                + (f" diff={row['diff_sum_vs_actual_l2_cm']} cos={row['cos_sim_sum_vs_actual']}" if row["group"] == "SUM_ALL_GROUPS" else "")
            )


if __name__ == "__main__":
    main()
