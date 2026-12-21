#!/usr/bin/env python3
"""EXP-C: Tri-Depth Consistency & Motion-Guided Latent-Depth Schur BA Evaluation
on KITTI 03, 04, 05, 06, 07, 01 (and optional --seqs all 11).

Evaluates 6 Stage-1 Joint variants (ALL 100% GT-free, starting from exact same HE_GndPre -> C3_Schur_M3),
measuring accuracy BOTH before DT (Stage 1) AND after Stage 2 DT_AutoGuard (R3_DT_AngOOB):

  J0_C3                : C3_Schur_M3 only (also serves as D: C3 -> DT ablation!)
  J1_JointSat          : Existing Joint_C3_PBALid_Sat (also serves as F: C3 -> JointSat -> DT!)
  J2_MotionP2Plane     : Motion-triangulated 3D points P_i^M(X) = d_i^M(X) q_i in Point-to-Plane
  J3_TriDepthFilter    : Continuous Tri-Depth penetration weight w_surf suppressing (e_mp >> e_sm)
                         foliage/surface mismatches in 3D P2Plane + PBA
  J4_LatentDepthSchur  : Analytical Schur-Complement LM over (X, {d_i}) minimizing E_M (BALM2 motion
                         multi-view reprojection) + E_P (BALM2 thickness sigma_P^2 = sigma_min^2 + th^2)
  J5_LatentSchur_TriD  : J4 + Tri-Depth penetration weight w_surf + low-rot/high-parallax weighting
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from diagnose_tridepth_motion import build_tridepth_tracks
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import get_git_commit, solve_dt_rfixed, solve_p2plane_twostage_degguard
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_improvements_64ch import exact_within_dp_partition
from eval_joint_p2plane_vpline import collect_p2plane_correspondences
from eval_normal_c2f_calib import attach_sfm_normals
from eval_p1_ablation_all11 import extract_dt_frames_angular, solve_dt_refine_v2
from eval_pbacalib_rayplane import extract_window_with_poses, solve_pbacalib
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def skew(v: np.ndarray) -> np.ndarray:
    """Vectorized skew-symmetric matrices for (N, 3) -> (N, 3, 3)."""
    z = np.zeros(len(v), dtype=np.float64)
    return np.stack(
        [
            np.stack([z, -v[:, 2], v[:, 1]], axis=-1),
            np.stack([v[:, 2], z, -v[:, 0]], axis=-1),
            np.stack([-v[:, 1], v[:, 0], z], axis=-1),
        ],
        axis=-2,
    )


def pack_tracks_for_optimization(
    X_cur: np.ndarray,
    multi_items: list[dict],
    images_2d: dict,
    K: np.ndarray,
    *,
    min_parallax_deg: float = 1.5,
) -> dict | None:
    """Pack matched M3+Normal plane tracks and multi-view BALM2 observations into flat NumPy arrays,
    and compute Tri-Depth metrics (d_sfm, d_motion, d_plane, motion_conf, w_surf)."""
    K_inv = np.linalg.inv(K)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    recs = build_tridepth_tracks(X_cur, multi_items, images_2d, K_inv, min_frame_gap=3, min_baseline_m=0.5)
    if len(recs) < 20:
        return None

    R_x = X_cur[:3, :3]
    t_x = X_cur[:3, 3]
    X_inv = np.linalg.inv(X_cur)

    # Track-level arrays
    t_qi, t_cl, t_nl, t_th, t_grp = [], [], [], [], []
    t_ds, t_dm, t_dp, t_par, t_rot, t_conf, t_wsurf = [], [], [], [], [], [], []

    # Observation-level arrays (each obs belongs to track_id tid)
    o_tid, o_uj, o_RA, o_tA, o_par, o_rot = [], [], [], [], [], []

    for rec in recs:
        q_i = rec["q_i"]
        n_l = rec["n_l"]
        c_l = rec["c_l"]
        Rn = R_x @ n_l
        den_p = float(np.dot(q_i, Rn))
        if abs(den_p) < 0.05:
            continue
        d_plane = float((np.dot(Rn, t_x) + np.dot(n_l, c_l)) / den_p)
        if not (1.5 <= d_plane <= 60.0):
            continue

        # Multi-view motion triangulation & observation collection
        num_m = den_m = 0.0
        max_par = 0.0
        rots = []
        valid_obs = []
        for q_j, A_ji, base_m, rot_deg in rec["obs_j"]:
            B_ji = X_cur @ A_ji @ X_inv
            R_ji = B_ji[:3, :3]
            t_ji = B_ji[:3, 3]
            Rq_i = R_ji @ q_i
            par = float(np.rad2deg(np.arccos(np.clip(np.dot(q_j, Rq_i), -1.0, 1.0))))
            if par < min_parallax_deg:
                continue
            # Check initial reprojection outlier at d_plane
            p_cj = R_ji @ (d_plane * q_i) + t_ji
            if p_cj[2] < 1.0:
                continue
            u_j_px = np.array([fx * q_j[0] / q_j[2] + cx, fy * q_j[1] / q_j[2] + cy], dtype=np.float64)
            u_pred = np.array([fx * p_cj[0] / p_cj[2] + cx, fy * p_cj[1] / p_cj[2] + cy], dtype=np.float64)
            if float(np.hypot(*(u_pred - u_j_px))) > 25.0:
                continue

            a = np.cross(q_j, Rq_i)
            b = np.cross(q_j, t_ji)
            num_m += float(np.dot(a, b))
            den_m += float(np.dot(a, a))
            max_par = max(max_par, par)
            rots.append(rot_deg)
            valid_obs.append((u_j_px, A_ji[:3, :3], A_ji[:3, 3], par, rot_deg))

        if not valid_obs or den_m < 1e-8:
            continue
        d_motion = float(-num_m / den_m)
        if not (1.5 <= d_motion <= 60.0):
            continue

        mean_rot = float(np.mean(rots))
        # Motion confidence: high parallax + low rotation (EXP-B duality!)
        c_m = (max_par ** 2 / (max_par ** 2 + 3.0 ** 2)) * (1.0 / (1.0 + (mean_rot / 3.0) ** 2))
        e_sm = abs(rec["d_sfm"] - d_motion)
        e_mp = abs(d_motion - d_plane)
        # Continuous Tri-Depth penetration weight: suppresses foliage/surface mismatch (e_mp >> e_sm)
        excess = max(0.0, e_mp - e_sm)
        w_surf = 1.0 / (1.0 + c_m * ((excess / 0.12) ** 2))

        tid = len(t_qi)
        t_qi.append(q_i)
        t_cl.append(c_l)
        t_nl.append(n_l)
        t_th.append(rec["th"])
        t_grp.append(rec["grp"])
        t_ds.append(rec["d_sfm"])
        t_dm.append(d_motion)
        t_dp.append(d_plane)
        t_par.append(max_par)
        t_rot.append(mean_rot)
        t_conf.append(c_m)
        t_wsurf.append(w_surf)

        for u_j_px, RA, tA, par, rot_deg in valid_obs:
            o_tid.append(tid)
            o_uj.append(u_j_px)
            o_RA.append(RA)
            o_tA.append(tA)
            o_par.append(par)
            o_rot.append(rot_deg)

    if len(t_qi) < 20 or len(o_tid) < 50:
        return None

    return dict(
        n_tracks=len(t_qi),
        n_obs=len(o_tid),
        q_i=np.asarray(t_qi, dtype=np.float64),
        c_l=np.asarray(t_cl, dtype=np.float64),
        n_l=np.asarray(t_nl, dtype=np.float64),
        th=np.asarray(t_th, dtype=np.float64),
        grp=np.asarray(t_grp, dtype=np.int64),
        d_sfm=np.asarray(t_ds, dtype=np.float64),
        d_motion=np.asarray(t_dm, dtype=np.float64),
        d_plane=np.asarray(t_dp, dtype=np.float64),
        par=np.asarray(t_par, dtype=np.float64),
        rot=np.asarray(t_rot, dtype=np.float64),
        m_conf=np.asarray(t_conf, dtype=np.float64),
        w_surf=np.asarray(t_wsurf, dtype=np.float64),
        o_tid=np.asarray(o_tid, dtype=np.int64),
        o_uj=np.asarray(o_uj, dtype=np.float64),
        o_RA=np.asarray(o_RA, dtype=np.float64),
        o_tA=np.asarray(o_tA, dtype=np.float64),
        o_par=np.asarray(o_par, dtype=np.float64),
        o_rot=np.asarray(o_rot, dtype=np.float64),
    )


def solve_j2_motion_p2plane(
    X_init: np.ndarray,
    multi_items: list[dict],
    images_2d: dict,
    K: np.ndarray,
    *,
    outer_iters: int = 2,
    f_scale: float = 0.10,
) -> tuple[np.ndarray, dict]:
    """J2: Point-to-Plane using BALM2 Motion-Triangulated 3D points P_i^M(X) = d_i^M q_i."""
    X = X_init.copy()
    last_diag = {"n_tracks": 0}
    for _ in range(outer_iters):
        pk = pack_tracks_for_optimization(X, multi_items, images_2d, K, min_parallax_deg=2.0)
        if pk is None or pk["n_tracks"] < 30:
            break
        P_m = pk["d_motion"][:, None] * pk["q_i"]
        C_p = pk["c_l"]
        N_p = pk["n_l"]
        wt = np.sqrt(np.maximum(pk["m_conf"], 0.05))
        R0, t0 = X[:3, :3].copy(), X[:3, 3].copy()

        def fun(xi: np.ndarray) -> np.ndarray:
            R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
            t = t0 + xi[3:6]
            pl = (P_m - t) @ R
            return wt * np.einsum("ij,ij->i", pl - C_p, N_p)

        res = least_squares(fun, np.zeros(6), method="trf", loss="cauchy", f_scale=f_scale, x_scale="jac", max_nfev=60)
        if res.success and np.all(np.isfinite(res.x)):
            Xn = np.eye(4, dtype=np.float64)
            Xn[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
            Xn[:3, 3] = t0 + res.x[3:6]
            X = Xn
        last_diag = {"n_tracks": pk["n_tracks"]}
    return X, last_diag


def solve_j3_tridepth_filtered_joint(
    X_init: np.ndarray,
    multi_items: list[dict],
    images_2d: dict,
    K: np.ndarray,
    *,
    outer_iters: int = 2,
    f_scale_pba_px: float = 2.0,
) -> tuple[np.ndarray, dict]:
    """J3: Tri-Depth Consistency Filtered Joint (3D P2Plane + 2D PBA_LiDARPose weighted by w_surf)."""
    X = X_init.copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {"n_tracks": 0, "n_obs": 0, "mean_wsurf": 1.0}

    for _ in range(outer_iters):
        pk = pack_tracks_for_optimization(X, multi_items, images_2d, K, min_parallax_deg=1.5)
        if pk is None or pk["n_tracks"] < min_tracks or pk["n_obs"] < min_obs:
            last_diag = {
                "skipped": True,
                "reason": "insufficient_obs",
                "n_tracks": 0 if pk is None else pk["n_tracks"],
                "n_obs": 0 if pk is None else pk["n_obs"],
            }
            break

        # 3D P2Plane terms on these tracks weighted by w_surf
        P_s = pk["d_sfm"][:, None] * pk["q_i"]
        C_p = pk["c_l"]
        N_p = pk["n_l"]
        w_s = pk["w_surf"]
        n_t = pk["n_tracks"]

        # 2D PBA_LiDARPose terms on these tracks weighted by w_surf[tid]
        tid = pk["o_tid"]
        q_o = pk["q_i"][tid]
        cl_o = pk["c_l"][tid]
        nl_o = pk["n_l"][tid]
        cdn_o = np.einsum("ij,ij->i", cl_o, nl_o)
        RA_o = pk["o_RA"]
        tA_o = pk["o_tA"]
        uj_o = pk["o_uj"]
        ws_o = w_s[tid]
        n_o = pk["n_obs"]

        # Normalized outer weights (same saturation spirit as JointSat, modulated by w_surf)
        w_3d = w_s / max(float(np.sum(w_s)), 1.0)
        w_2d_obs = ws_o / max(2.0 * (float(np.sum(ws_o)) + 1500.0), 1.0)
        w_all = np.concatenate([w_3d, np.repeat(w_2d_obs, 2)])

        def loss_fn(z: np.ndarray) -> np.ndarray:
            out = np.empty((3, len(z)), dtype=np.float64)
            out[0] = w_all * np.log1p(z)
            out[1] = w_all / (1.0 + z)
            out[2] = -w_all / ((1.0 + z) ** 2)
            return out

        R0, t0 = X[:3, :3].copy(), X[:3, 3].copy()

        def fun(xi: np.ndarray) -> np.ndarray:
            R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
            t = t0 + xi[3:6]
            pl = (P_s - t) @ R
            r3 = np.einsum("ij,ij->i", pl - C_p, N_p) / 0.10

            Rn = nl_o @ R.T
            num = Rn @ t + cdn_o
            den = np.einsum("ij,ij->i", q_o, Rn)
            den_s = np.where(np.abs(den) < 1e-4, np.where(den >= 0, 1e-4, -1e-4), den)
            p_ik = np.clip(num / den_s, 0.5, 80.0)[:, None] * q_o
            p_lj = np.einsum("nij,nj->ni", RA_o, (p_ik - t) @ R) + tA_o
            p_jk = p_lj @ R.T + t
            zc = np.maximum(p_jk[:, 2], 0.5)
            du = (fx * p_jk[:, 0] / zc + cx - uj_o[:, 0]) / f_scale_pba_px
            dv = (fy * p_jk[:, 1] / zc + cy - uj_o[:, 1]) / f_scale_pba_px
            return np.concatenate([r3, np.column_stack([du, dv]).ravel()])

        res = least_squares(fun, np.zeros(6), method="trf", loss=loss_fn, x_scale="jac", max_nfev=50)
        if res.success and np.all(np.isfinite(res.x)):
            Xn = np.eye(4, dtype=np.float64)
            Xn[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
            Xn[:3, 3] = t0 + res.x[3:6]
            X = Xn
        last_diag = {
            "n_tracks": n_t,
            "n_obs": n_o,
            "mean_wsurf": round(float(np.mean(w_s)), 3),
            "frac_suppressed": round(float(np.mean(w_s < 0.5)), 3),
        }
    return X, last_diag


def solve_latent_depth_schur_ba(
    X_init: np.ndarray,
    multi_items: list[dict],
    images_2d: dict,
    K: np.ndarray,
    *,
    use_tridepth_weights: bool = False,
    outer_iters: int = 2,
    lm_iters: int = 15,
    sigma_u_px: float = 1.5,
    sigma_p_min_m: float = 0.03,
    min_tracks: int = 50,
    min_obs: int = 500,
    min_t_marg_eig: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """J4 / J5: Analytical Vectorized Schur-Complement LM over (X, {d_i}):
      min_{X, {d_i}}  E_M(X, d) [BALM2 motion multi-view reprojection]
                    + E_P(X, d) [BALM2 plane constraint with sigma_{P,i}^2 = sigma_min^2 + th_i^2]

    Zero SfM scale & zero SfM pose in the objective!
    Eliminates all N scalar depths d_i analytically in O(M) per LM step via exact Schur complement.
    """
    X = X_init.copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {"n_tracks": 0, "n_obs": 0, "cost_init": None, "cost_final": None}

    for _ in range(outer_iters):
        pk = pack_tracks_for_optimization(X, multi_items, images_2d, K, min_parallax_deg=1.5)
        if pk is None or pk["n_tracks"] < min_tracks or pk["n_obs"] < min_obs:
            last_diag = {
                "skipped": True,
                "reason": "insufficient_obs",
                "n_tracks": 0 if pk is None else pk["n_tracks"],
                "n_obs": 0 if pk is None else pk["n_obs"],
            }
            break

        N = pk["n_tracks"]
        M = pk["n_obs"]
        q_i = pk["q_i"]       # (N, 3)
        c_l = pk["c_l"]       # (N, 3)
        n_l = pk["n_l"]       # (N, 3)
        th = pk["th"]         # (N,)
        tid = pk["o_tid"]     # (M,)
        u_j = pk["o_uj"]      # (M, 2)
        RA = pk["o_RA"]       # (M, 3, 3)
        tA = pk["o_tA"]       # (M, 3)

        # Plane uncertainty from BALM2 eigenvalue thickness: sigma_P^2 = sigma_min^2 + th^2
        inv_sig_p = 1.0 / np.sqrt(sigma_p_min_m ** 2 + th ** 2)  # (N,)
        inv_sig_u = 1.0 / sigma_u_px

        if use_tridepth_weights:
            w_p_base = pk["w_surf"].copy()  # suppress foliage/surface penetration tracks
            # Motion observation weight: favor high parallax & low rotation (EXP-B duality!)
            par_w = (pk["o_par"] ** 2) / (pk["o_par"] ** 2 + 2.5 ** 2)
            rot_w = 1.0 / (1.0 + (pk["o_rot"] / 4.0) ** 2)
            w_m_base = par_w * rot_w
        else:
            w_p_base = np.ones(N, dtype=np.float64)
            w_m_base = np.ones(M, dtype=np.float64)

        # Balance E_P and E_M total weight scales (per-track average)
        # Note: each track has 1 plane residual and avg (M/N) 2D residuals.
        # Scale plane weight so strong surface geometry isn't drowned when tracks are long.
        avg_obs_per_track = float(M) / float(N)
        w_p_base = w_p_base * max(1.0, 0.5 * avg_obs_per_track)

        # Initialize latent depths d_i at weighted blend of d_plane and d_motion
        d = np.clip(0.5 * (pk["d_plane"] + pk["d_motion"]), 1.5, 60.0)

        def eval_cost_and_system(X_e: np.ndarray, d_e: np.ndarray, need_hess: bool = True):
            R = X_e[:3, :3]
            t = X_e[:3, 3]

            # --- 1. Plane residuals E_P (N,) ---
            q_p = d_e[:, None] * q_i - t[None, :]     # (N, 3)
            u_n = n_l @ R.T                           # (N, 3) = R n_l
            r_p_raw = np.einsum("ij,ij->i", q_p @ R - c_l, n_l)
            r_p = r_p_raw * inv_sig_p                 # normalized
            z_p = r_p * r_p
            cost_p = float(np.sum(w_p_base * np.log1p(z_p)))

            # --- 2. Motion reprojection residuals E_M (M, 2) ---
            q_o = q_i[tid]
            d_o = d_e[tid]
            qp_o = q_p[tid]                           # (M, 3) = d_i q_i - t
            # R_ji = R @ RA @ R^T
            R_RA = np.einsum("ij,njk->nik", R, RA)
            R_ji = np.einsum("nij,kj->nik", R_RA, R)
            RtA = tA @ R.T                            # (M, 3)
            p_cj = np.einsum("nij,nj->ni", R_ji, qp_o) + RtA + t[None, :]
            zc = np.maximum(p_cj[:, 2], 0.5)
            du = (fx * p_cj[:, 0] / zc + cx - u_j[:, 0]) * inv_sig_u
            dv = (fy * p_cj[:, 1] / zc + cy - u_j[:, 1]) * inv_sig_u
            z_m = du * du + dv * dv
            cost_m = float(np.sum(w_m_base * np.log1p(z_m)))
            total_cost = cost_p + cost_m
            if not need_hess:
                return total_cost, None

            # Cauchy IRLS weights: rho(z) = log(1 + z) => w_irls = 1 / (1 + z)
            wp = w_p_base / (1.0 + z_p)               # (N,)
            wm = w_m_base / (1.0 + z_m)               # (M,)

            # Plane Jacobians (scaled by inv_sig_p):
            # J_P_phi = -(q_p x u_n) * inv_sig_p, J_P_t = -u_n * inv_sig_p, J_P_d = (u_n . q_i) * inv_sig_p
            JP_phi = -np.cross(q_p, u_n) * inv_sig_p[:, None]
            JP_t = -u_n * inv_sig_p[:, None]
            JP_X = np.hstack([JP_phi, JP_t])          # (N, 6)
            JP_d = np.einsum("ij,ij->i", u_n, q_i) * inv_sig_p  # (N,)

            # Accumulate Plane into H_XX (6,6), g_X (6,), H_Xd (N,6), H_dd (N,), g_d (N,)
            H_XX = (JP_X * wp[:, None]).T @ JP_X
            g_X = JP_X.T @ (wp * r_p)
            H_Xd = JP_X * (wp * JP_d)[:, None]        # (N, 6)
            H_dd = wp * (JP_d * JP_d)                 # (N,)
            g_d = wp * JP_d * r_p                     # (N,)

            # Motion Reprojection Jacobians (scaled by inv_sig_u):
            # dp_cj / d_phi = -[p_cj - t]_x + R_ji [qp_o]_x
            v_o = p_cj - t[None, :]
            dp_dphi = -skew(v_o) + np.einsum("nij,njk->nik", R_ji, skew(qp_o))  # (M, 3, 3)
            dp_dt = np.eye(3, dtype=np.float64)[None, :, :] - R_ji              # (M, 3, 3)
            dp_dX = np.concatenate([dp_dphi, dp_dt], axis=2)                    # (M, 3, 6)
            dp_dd = np.einsum("nij,nj->ni", R_ji, q_o)                          # (M, 3)

            # Projection Jacobian J_pi (M, 2, 3) * inv_sig_u
            inv_z = 1.0 / zc
            inv_z2 = inv_z * inv_z
            fx_s = fx * inv_sig_u
            fy_s = fy * inv_sig_u
            J_u = np.column_stack([fx_s * inv_z, np.zeros(M), -fx_s * p_cj[:, 0] * inv_z2])  # (M, 3)
            J_v = np.column_stack([np.zeros(M), fy_s * inv_z, -fy_s * p_cj[:, 1] * inv_z2])  # (M, 3)

            JM_uX = np.einsum("ni,nij->nj", J_u, dp_dX)  # (M, 6)
            JM_vX = np.einsum("ni,nij->nj", J_v, dp_dX)  # (M, 6)
            JM_ud = np.einsum("ni,ni->n", J_u, dp_dd)    # (M,)
            JM_vd = np.einsum("ni,ni->n", J_v, dp_dd)    # (M,)

            H_XX += (JM_uX * wm[:, None]).T @ JM_uX + (JM_vX * wm[:, None]).T @ JM_vX
            g_X += JM_uX.T @ (wm * du) + JM_vX.T @ (wm * dv)

            # Scatter-add M observations into N track slots
            np.add.at(H_dd, tid, wm * (JM_ud * JM_ud + JM_vd * JM_vd))
            np.add.at(g_d, tid, wm * (JM_ud * du + JM_vd * dv))
            np.add.at(H_Xd, tid, JM_uX * (wm * JM_ud)[:, None] + JM_vX * (wm * JM_vd)[:, None])

            return total_cost, (H_XX, g_X, H_Xd, H_dd, g_d)

        lam = 1e-2
        cost_cur, sys_cur = eval_cost_and_system(X, d, need_hess=True)
        # Check Schur-marginalized translation observability before stepping
        H0_XX, _, H0_Xd, H0_dd, _ = sys_cur
        H0_bar = H0_XX - (H0_Xd / (H0_dd[:, None] + 1e-6)).T @ H0_Xd
        H0_tm = H0_bar[3:6, 3:6] - H0_bar[3:6, :3] @ np.linalg.pinv(H0_bar[:3, :3], rcond=1e-9) @ H0_bar[:3, 3:6]
        H0_tm = 0.5 * (H0_tm + H0_tm.T)
        min_eig_tm = float(np.linalg.eigvalsh(H0_tm)[0])
        if min_eig_tm < min_t_marg_eig:
            last_diag = {
                "skipped": True,
                "reason": "schur_hessian_degenerate",
                "n_tracks": N,
                "n_obs": M,
                "min_eig_hbar_tm": round(min_eig_tm, 3),
            }
            break

        cost_init = cost_cur
        for _lm in range(lm_iters):
            H_XX, g_X, H_Xd, H_dd, g_d = sys_cur
            # Damped diagonal on H_dd & H_XX
            H_dd_d = H_dd + lam * np.maximum(H_dd, 1.0) + 1e-6
            inv_Hdd = 1.0 / H_dd_d
            # Exact Schur complement eliminating all N depths
            H_bar = H_XX - (H_Xd * inv_Hdd[:, None]).T @ H_Xd
            g_bar = g_X - H_Xd.T @ (inv_Hdd * g_d)
            H_bar_d = H_bar + lam * np.diag(np.maximum(np.diag(H_bar), 1e-3))

            try:
                dx = -np.linalg.solve(H_bar_d, g_bar)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            dd = -inv_Hdd * (g_d + H_Xd @ dx)

            if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(dd))):
                lam *= 10.0
                continue

            X_try = np.eye(4, dtype=np.float64)
            X_try[:3, :3] = Rotation.from_rotvec(dx[:3]).as_matrix() @ X[:3, :3]
            X_try[:3, 3] = X[:3, 3] + dx[3:6]
            d_try = np.clip(d + dd, 1.0, 80.0)

            cost_try, _ = eval_cost_and_system(X_try, d_try, need_hess=False)
            if cost_try < cost_cur:
                X, d = X_try, d_try
                cost_cur, sys_cur = eval_cost_and_system(X, d, need_hess=True)
                lam = max(lam * 0.3, 1e-5)
                if float(np.linalg.norm(dx)) < 1e-6:
                    break
            else:
                lam = min(lam * 5.0, 1e6)

        last_diag = {
            "n_tracks": N,
            "n_obs": M,
            "cost_init": round(cost_init, 2),
            "cost_final": round(cost_cur, 2),
        }
    return X, last_diag


def verify_schur_jacobians() -> None:
    """Self-test: verify analytical Jacobians of E_M and E_P against finite differences (<1e-5)."""
    rng = np.random.default_rng(7)
    R0 = Rotation.from_euler("xyz", [0.1, -0.2, 0.3]).as_matrix()
    t0 = np.array([0.2, -0.1, 0.3])
    q_i = np.array([0.1, -0.05, 1.0]); q_i /= np.linalg.norm(q_i)
    d0 = 12.5
    n_l = np.array([0.2, 0.3, 0.9]); n_l /= np.linalg.norm(n_l)
    c_l = np.array([5.0, -2.0, -1.7])
    RA = Rotation.from_euler("xyz", [0.02, -0.03, 0.05]).as_matrix()
    tA = np.array([1.2, -0.3, 0.1])
    fx, fy, cx, cy = 720.0, 720.0, 610.0, 175.0

    def res_fn(xi, d_val):
        R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
        t = t0 + xi[3:6]
        rp = float(np.dot((d_val * q_i - t) @ R - c_l, n_l))
        R_ji = R @ RA @ R.T
        pc = R_ji @ (d_val * q_i - t) + R @ tA + t
        u = fx * pc[0] / pc[2] + cx
        v = fy * pc[1] / pc[2] + cy
        return np.array([rp, u, v])

    # Analytical
    qp = d0 * q_i - t0
    u_n = R0 @ n_l
    JP_x = np.concatenate([-np.cross(qp, u_n), -u_n])
    JP_d = float(np.dot(u_n, q_i))

    R_ji = R0 @ RA @ R0.T
    pc = R_ji @ qp + R0 @ tA + t0
    v_o = pc - t0
    dp_dphi = -skew(v_o[None])[0] + R_ji @ skew(qp[None])[0]
    dp_dt = np.eye(3) - R_ji
    dp_dX = np.hstack([dp_dphi, dp_dt])
    dp_dd = R_ji @ q_i
    Jpi = np.array([[fx / pc[2], 0.0, -fx * pc[0] / (pc[2] ** 2)], [0.0, fy / pc[2], -fy * pc[1] / (pc[2] ** 2)]])
    JM_x = Jpi @ dp_dX
    JM_d = Jpi @ dp_dd

    J_ana = np.zeros((3, 7))
    J_ana[0, :6], J_ana[0, 6] = JP_x, JP_d
    J_ana[1:, :6], J_ana[1:, 6] = JM_x, JM_d

    eps = 1e-6
    J_num = np.zeros((3, 7))
    for k in range(6):
        e = np.zeros(6); e[k] = eps
        J_num[:, k] = (res_fn(e, d0) - res_fn(-e, d0)) / (2 * eps)
    J_num[:, 6] = (res_fn(np.zeros(6), d0 + eps) - res_fn(np.zeros(6), d0 - eps)) / (2 * eps)

    err = float(np.max(np.abs(J_ana - J_num)))
    assert err < 1e-5, f"Jacobian mismatch: {err}\nana={J_ana}\nnum={J_num}"
    print(f"[PASS] Analytical Schur Jacobians verified vs finite-diff (max_err={err:.2e})", flush=True)


def run_seq(seq: str, g64_pattern: str) -> dict:
    t0 = time.time()
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=g64_pattern,
        only64=True, allow_clock_difference=True, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64 = d.pairs["64"]
    n_frames = len(d.ids)
    max_k_cap = max(12, n_frames // 100)

    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy(); X0_t0[:3, 3] = 0.0
    part, _ = exact_within_dp_partition(p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True)
    ev = estimate_pair_scales(p64, X0_t0, d.ss)
    mask = ev.valid & (part.groups(p64) >= 0)
    fit_he, _, _, _, _ = w.model(p64, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    X_he, scales = fit_he.T_camera_lidar, fit_he.scales

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    T_glim = load_glim_se3(Path(g64_pattern.format(seq=seq)).expanduser().resolve())
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"
    K = load_kitti_K2(seq)

    multi_items = []
    for k, (a, b) in enumerate(part.intervals):
        s_k = float(scales[k])
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            it = extract_window_with_poses(k, max(sa, smid - 40), min(sb, smid + 41), s_k, d, T_glim, lidar_dir, images_2d, tracks)
            if it is not None:
                multi_items.append(it)

    attach_anchor_raw_trees(seq, multi_items)
    attach_sfm_normals(multi_items)
    dt_frames_ang, _ = extract_dt_frames_angular(n_frames, lidar_dir, img_dir, n_keyframes=24, max_adj_deg=1.5)

    # Common Stage 1a: HE_GndPre -> C3_Schur_M3
    X_pre, _ = estimate_ground_offset_prealign(X_he, multi_items)
    X_c3, c3_diag = solve_p2plane_twostage_degguard(
        X_pre, multi_items, eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True, legacy_c3_fine_match=True
    )
    deg = bool(c3_diag["degenerate"])

    # Run J0..J5
    variants = {"J0_C3": (X_c3, {"status": c3_diag["status"]})}
    if deg:
        for name in ("J1_JointSat", "J2_MotionP2P", "J3_TriDepthFilt", "J4_LatentSchur", "J5_LatentTriD"):
            variants[name] = (X_c3.copy(), {"skipped": True, "reason": c3_diag["status"]})
    else:
        variants["J1_JointSat"] = solve_pbacalib(X_c3, multi_items, images_2d, K, mode="Joint_C3_PBALid_Sat")
        variants["J2_MotionP2P"] = solve_j2_motion_p2plane(X_c3, multi_items, images_2d, K)
        variants["J3_TriDepthFilt"] = solve_j3_tridepth_filtered_joint(X_c3, multi_items, images_2d, K)
        variants["J4_LatentSchur"] = solve_latent_depth_schur_ba(X_c3, multi_items, images_2d, K, use_tridepth_weights=False)
        variants["J5_LatentTriD"] = solve_latent_depth_schur_ba(X_c3, multi_items, images_2d, K, use_tridepth_weights=True)

    print(f"\n=== KITTI {seq} (win={len(multi_items)}, prep={time.time()-t0:.1f}s, deg={deg}) ===", flush=True)
    out = {"degenerate": deg, "methods": {}}
    for name, (X_s1, diag_s1) in variants.items():
        if deg:
            X_dt, _ = solve_dt_rfixed(X_s1, dt_frames_ang, K, oob_penalty=True)
        else:
            X_dt, _ = solve_dt_refine_v2(X_s1, dt_frames_ang, K, rot_prior_deg=None, oob_penalty=True)

        ev1 = evaluate_camera_lidar(X_s1, d.xgt)
        ev2 = evaluate_camera_lidar(X_dt, d.xgt)
        xyz1 = (X_s1[:3, 3] - d.xgt[:3, 3]) * 100.0
        xyz2 = (X_dt[:3, 3] - d.xgt[:3, 3]) * 100.0
        out["methods"][name] = {
            "stage1": {
                "t_cm": round(float(ev1["translation_error_total_m"] * 100.0), 2),
                "r_deg": round(float(ev1["rotation_error_total_deg"]), 3),
                "xyz_cm": [round(float(v), 2) for v in xyz1],
            },
            "after_dt": {
                "t_cm": round(float(ev2["translation_error_total_m"] * 100.0), 2),
                "r_deg": round(float(ev2["rotation_error_total_deg"]), 3),
                "xyz_cm": [round(float(v), 2) for v in xyz2],
            },
            "diag": diag_s1 if isinstance(diag_s1, dict) else {},
        }
        print(
            f"  {name:16s} | S1={ev1['translation_error_total_m']*100:6.2f}cm/{ev1['rotation_error_total_deg']:.3f}d "
            f"({xyz1[0]:+6.1f},{xyz1[1]:+6.1f},{xyz1[2]:+6.1f}) -> "
            f"+DT={ev2['translation_error_total_m']*100:6.2f}cm/{ev2['rotation_error_total_deg']:.3f}d",
            flush=True,
        )
    return out


def main():
    verify_schur_jacobians()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["03", "04", "05", "06", "07", "01"])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_exp_c_tridepth_20261221")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"git_commit": get_git_commit(), "seqs": args.seqs, "results": {}}
    for seq in args.seqs:
        g64_pat = "~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt" if seq == "00" else G64_PATTERN
        summary["results"][seq] = run_seq(seq, g64_pat)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    non01 = [s for s in args.seqs if s != "01"]
    mnames = ("J0_C3", "J1_JointSat", "J2_MotionP2P", "J3_TriDepthFilt", "J4_LatentSchur", "J5_LatentTriD")
    print("\n==================== EXP-C SUMMARY (NON-01 SEQS) ====================")
    print(f"  Seqs: {non01}")
    for m in mnames:
        t1 = [summary["results"][s]["methods"][m]["stage1"]["t_cm"] for s in non01]
        r1 = [summary["results"][s]["methods"][m]["stage1"]["r_deg"] for s in non01]
        t2 = [summary["results"][s]["methods"][m]["after_dt"]["t_cm"] for s in non01]
        r2 = [summary["results"][s]["methods"][m]["after_dt"]["r_deg"] for s in non01]
        print(
            f"  {m:16s} | S1: MEAN={np.mean(t1):5.2f}cm (med {np.median(t1):5.2f}) / {np.mean(r1):.3f}d | "
            f"+DT: MEAN={np.mean(t2):5.2f}cm (med {np.median(t2):5.2f}) / {np.mean(r2):.3f}d"
        )
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
