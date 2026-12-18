#!/usr/bin/env python3
"""Two-Stage Point-to-Plane (Coarse R_he-fixed 3-DoF -> Fine 6-DoF) with
Information-Matrix (H_tt) Eigenvalue Degeneracy Guard (Subspace Parameterization).

Pipeline (100% GT-free):
  1. HE_Init -> HE_GndPre (R_he-only 1D ground-offset pre-alignment)
  2. C3_TwoStage_DegGuard:
     - Coarse iters (0..2, rad=3.0, 2.2, 1.5 m): R = R_he fixed, optimize translation
       ONLY in the observable subspace V_obs of H_tt = sum w_i (R n_i)(R n_i)^T
       (eigenvalues >= eig_thresh). Unobservable axes (e.g., tz on highway 01) are frozen!
     - Fine iters (3..5, rad=1.2, 1.0, 0.9 m): unlock full 6-DoF ONLY if all 3 eigenvalues
       of H_tt >= eig_thresh; otherwise stay R_he-fixed in V_obs!
  3. Joint_C3_PBALid_Sat (skipped/guarded if degenerate & n_pba < 500)
  4. DT Refinement:
     - Standard DT_Only (6-DoF)
     - DT_RotPrior (sigma_R = 0.20 deg)
     - DT_AutoGuard (if C3 flagged degeneracy, keep R fixed in DT 3-DoF; else DT_Only / DT_RotPrior)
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
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign, solve_dt_refine
from eval_improvements_64ch import exact_within_dp_partition
from eval_joint_3way_dt import bilinear_sample_dt, extract_dt_frames
from eval_normal_c2f_calib import attach_sfm_normals
from eval_pbacalib_rayplane import extract_window_with_poses, solve_pbacalib
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def solve_p2plane_twostage_degguard(
    X_init: np.ndarray,
    seg_items: list[dict],
    *,
    normal_cos_thresh: float = 0.866,  # cos(30 deg)
    ray_cos_thresh: float = 0.174,     # cos(80 deg)
    f_scale: float = 0.10,
    eig_thresh: float = 10.0,
) -> tuple[np.ndarray, dict]:
    """Two-Stage C3_NormalHybrid with H_tt eigenvalue subspace degeneracy guard."""
    X = X_init.copy()
    radii = [3.0, 2.2, 1.5, 1.2, 1.0, 0.9]
    max_perp_wall = [2.20, 1.20, 0.60, 0.40, 0.30, 0.25]
    max_perp_gnd = [1.50, 1.00, 0.40, 0.25, 0.18, 0.15]
    fine_start_it = 3

    last_diag = {
        "n_total": 0,
        "n_groups": [0, 0, 0],
        "eigvals_htt": [0.0, 0.0, 0.0],
        "obs_dim": 0,
        "degenerate": True,
        "used_6dof": False,
    }

    for it in range(len(radii)):
        rad = radii[it]
        mp_w = max_perp_wall[it]
        mp_g = max_perp_gnd[it]
        is_fine = it >= fine_start_it
        use_m3 = is_fine

        T_lc = np.linalg.inv(X)
        R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
        R_cl = X[:3, :3]

        all_pc, all_c, all_n, all_grp = [], [], [], []
        for item in seg_items:
            if item["tree"] is None or len(item["sfm_c"]) == 0:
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
                cand_ok = valid_cand & has_n[:, None] & (ndot >= normal_cos_thresh)
            else:
                norm_pass = (~has_n[:, None]) | (ndot >= normal_cos_thresh)
                cand_ok = valid_cand & norm_pass & (rdot <= -ray_cos_thresh)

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

            if use_m3 and np.any(keep & is_gnd) and item.get("raw_tree") is not None:
                g_idx = np.flatnonzero(keep & is_gnd)
                pl_g = pl_m[g_idx]
                d_xy, nn_raw = item["raw_tree"].query(pl_g[:, :2], k=5, distance_upper_bound=0.50)
                has_sup = np.all(np.isfinite(d_xy), axis=1)
                if np.any(has_sup):
                    nn_s = np.where(has_sup[:, None], nn_raw, 0)
                    z_nb = item["raw_z"][nn_s]
                    z_span = np.ptp(z_nb, axis=1)
                    z_road = np.median(z_nb, axis=1)
                    flat_ok = has_sup & (z_span <= 0.08)
                else:
                    flat_ok = np.zeros(len(g_idx), dtype=bool)
                    z_road = np.zeros(len(g_idx), dtype=np.float64)

                clear_ok = np.ones(len(g_idx), dtype=bool)
                if item.get("raw_tree_all") is not None and np.any(flat_ok):
                    cand_lists = item["raw_tree_all"].query_ball_point(pl_g[flat_ok, :2], r=0.60)
                    flat_pos = np.flatnonzero(flat_ok)
                    z_all = item["raw_z_all"]
                    for li, idxs in enumerate(cand_lists):
                        if idxs:
                            dz = z_all[idxs] - z_road[flat_pos[li]]
                            if np.any((dz >= 0.15) & (dz <= 1.50)):
                                clear_ok[flat_pos[li]] = False
                keep[g_idx] = flat_ok & clear_ok

            if np.any(keep):
                all_pc.append(pc[sel_pts[keep]])
                all_c.append(c_m[keep])
                all_n.append(n_m[keep])
                all_grp.append(g_m[keep])

        if not all_pc or sum(len(a) for a in all_pc) < 20:
            break

        P_c = np.vstack(all_pc)
        C_p = np.vstack(all_c)
        N_p = np.vstack(all_n)
        G_id = np.concatenate(all_grp)
        n_groups = [int(np.sum(G_id == g)) for g in range(3)]

        # Compute effective translation information matrix H_tt in camera frame:
        # J_{t,i} = -(R n_i)^T, weighted by Cauchy weight 1 / (1 + (r_i / f_scale)^2)
        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()
        pl0 = (P_c - t0) @ R0
        r0 = np.einsum("ij,ij->i", pl0 - C_p, N_p)
        # In coarse stage, use wider Cauchy scale (mp_g) to evaluate directional support
        c_scale = max(f_scale, 0.5 * mp_g) if not is_fine else f_scale
        w_eff = 1.0 / (1.0 + (r0 / c_scale) ** 2)
        U_c = N_p @ R0.T  # (N, 3) unit plane normals in camera frame
        H_tt = (U_c * w_eff[:, None]).T @ U_c  # (3, 3) PSD

        eigvals, eigvecs = np.linalg.eigh(H_tt)  # ascending
        obs_mask = eigvals >= eig_thresh
        obs_dim = int(np.sum(obs_mask))
        is_degenerate = obs_dim < 3

        if obs_dim == 0:
            last_diag = {
                "n_total": int(len(P_c)),
                "n_groups": n_groups,
                "eigvals_htt": [round(float(v), 2) for v in eigvals],
                "obs_dim": 0,
                "degenerate": True,
                "used_6dof": False,
            }
            break

        V_obs = eigvecs[:, obs_mask]  # (3, obs_dim)
        use_6dof = is_fine and (not is_degenerate)

        if use_6dof:
            def fun_6dof(xi: np.ndarray) -> np.ndarray:
                R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                t = t0 + xi[3:6]
                pl_cur = (P_c - t) @ R
                return np.einsum("ij,ij->i", pl_cur - C_p, N_p)

            res = least_squares(
                fun_6dof, np.zeros(6), method="trf", loss="cauchy", f_scale=f_scale,
                x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9,
            )
            X_new = np.eye(4, dtype=np.float64)
            X_new[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
            X_new[:3, 3] = t0 + res.x[3:6]
        else:
            # R fixed! Optimize ONLY along observable translation subspace V_obs
            # Precompute constant term: n_i^T (R0^T p_i - c_i)
            const_term = np.einsum("ij,ij->i", P_c @ R0 - C_p, N_p)
            U_sub = U_c @ V_obs  # (N, obs_dim), where r(beta) = const_term - U_c @ t0 - U_sub @ beta
            r_base = const_term - U_c @ t0

            def fun_sub(beta: np.ndarray) -> np.ndarray:
                return r_base - U_sub @ beta

            res = least_squares(
                fun_sub, np.zeros(obs_dim), method="trf", loss="cauchy", f_scale=f_scale,
                x_scale="jac", max_nfev=60, ftol=1e-9, xtol=1e-9,
            )
            X_new = X.copy()
            X_new[:3, 3] = t0 + V_obs @ res.x

        X = X_new
        last_diag = {
            "n_total": int(len(P_c)),
            "n_groups": n_groups,
            "eigvals_htt": [round(float(v), 2) for v in eigvals],
            "obs_dim": obs_dim,
            "degenerate": is_degenerate,
            "used_6dof": use_6dof,
        }

    return X, last_diag


def solve_dt_rfixed(
    X_init: np.ndarray,
    dt_frames: list[dict],
    K: np.ndarray,
    *,
    outer_iters: int = 3,
    f_scale_dt_px: float = 4.0,
    dt_gate_px: float = 30.0,
) -> tuple[np.ndarray, dict]:
    """3-DoF Translation-only DT refinement (R fixed) for degenerate scenes like highway 01."""
    X = X_init.copy()
    R_fix = X[:3, :3].copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {"n_dt": 0, "med_dt_px": None}

    for _ in range(outer_iters):
        t_cur = X[:3, 3]
        dt_active = []
        n_dt_tot = 0
        for df in dt_frames:
            pts = df["pts"]
            pc = pts @ R_fix.T + t_cur
            ok = pc[:, 2] >= 2.0
            if not np.any(ok):
                continue
            pts_ok, pc_ok = pts[ok], pc[ok]
            u = fx * pc_ok[:, 0] / pc_ok[:, 2] + cx
            v = fy * pc_ok[:, 1] / pc_ok[:, 2] + cy
            in_b = (u >= 2.0) & (u < df["W"] - 2.0) & (v >= 2.0) & (v < df["H"] - 2.0)
            if not np.any(in_b):
                continue
            pts_b = pts_ok[in_b]
            d_vals = bilinear_sample_dt(df["dt"], u[in_b], v[in_b])
            keep_dt = d_vals <= dt_gate_px
            if np.any(keep_dt):
                dt_active.append((pts_b[keep_dt] @ R_fix.T, df["dt"]))
                n_dt_tot += int(np.sum(keep_dt))

        if n_dt_tot < 50:
            break

        t0 = t_cur.copy()

        def fun_t(dt: np.ndarray) -> np.ndarray:
            t = t0 + dt
            parts = []
            for pr, dt_map in dt_active:
                pc = pr + t
                zc = np.maximum(pc[:, 2], 0.5)
                u = fx * pc[:, 0] / zc + cx
                v = fy * pc[:, 1] / zc + cy
                parts.append(bilinear_sample_dt(dt_map, u, v))
            return np.concatenate(parts)

        res = least_squares(
            fun_t, np.zeros(3), method="trf", loss="cauchy", f_scale=f_scale_dt_px,
            x_scale="jac", diff_step=1e-4, max_nfev=45, ftol=1e-7, xtol=1e-7,
        )
        X[:3, 3] = t0 + res.x

        dt_end = []
        tf = X[:3, 3]
        for pr, dt_map in dt_active:
            pc = pr + tf
            zc = np.maximum(pc[:, 2], 0.5)
            dt_end.append(bilinear_sample_dt(dt_map, fx * pc[:, 0] / zc + cx, fy * pc[:, 1] / zc + cy))
        last_diag = {"n_dt": n_dt_tot, "med_dt_px": round(float(np.median(np.concatenate(dt_end))), 2)}

    return X, last_diag


def run_seq(seq: str, g64_pattern: str, eig_thresh: float = 10.0) -> dict:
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
    dt_frames = extract_dt_frames(seq, n_frames, lidar_dir, img_dir, n_keyframes=24)

    # 1. Ground-Offset Pre-alignment
    X_pre, gdiag = estimate_ground_offset_prealign(X_he, multi_items)

    # 2. Two-Stage C3 with H_tt Eigenvalue Degeneracy Guard
    X_c3, c3_diag = solve_p2plane_twostage_degguard(X_pre, multi_items, eig_thresh=eig_thresh)

    # 3. Joint_C3_PBALid_Sat (guarded if C3 flagged degeneracy)
    if c3_diag["degenerate"]:
        X_sat = X_c3.copy()
        sat_guarded = True
    else:
        X_sat, _ = solve_pbacalib(X_c3, multi_items, images_2d, K, mode="Joint_C3_PBALid_Sat")
        sat_guarded = False

    # 4. DT Refinement (AutoGuard: R-fixed 3-DoF if degenerate, else standard 6-DoF DT & DT_RotPrior)
    if c3_diag["degenerate"]:
        X_dt, dt_diag = solve_dt_rfixed(X_sat, dt_frames, K)
        X_dtrp, dtrp_diag = solve_dt_refine(X_sat, dt_frames, K, rot_prior_deg=0.20, dt_gate_px=30.0)
    else:
        X_dt, dt_diag = solve_dt_refine(X_sat, dt_frames, K, rot_prior_deg=None)
        X_dtrp, dtrp_diag = solve_dt_refine(X_sat, dt_frames, K, rot_prior_deg=0.20)

    print(
        f"\n=== KITTI {seq} (win={len(multi_items)}, prep={time.time()-t0:.1f}s) | "
        f"H_tt eigs={c3_diag['eigvals_htt']} obs_dim={c3_diag['obs_dim']} "
        f"deg={c3_diag['degenerate']} grp={c3_diag['n_groups']} ===",
        flush=True,
    )
    out = {"gnd_pre_diag": gdiag, "c3_diag": c3_diag, "sat_guarded": sat_guarded}
    for label, Xm, extra in [
        ("HE_Init", X_he, {}),
        ("HE_GndPre", X_pre, {}),
        ("C3_TwoStage_DegGuard", X_c3, {}),
        ("JointSat_Guarded", X_sat, {}),
        ("DT_AutoGuard", X_dt, dt_diag),
        ("DT_RotPrior", X_dtrp, dtrp_diag),
    ]:
        evm = evaluate_camera_lidar(Xm, d.xgt)
        xyz = (Xm[:3, 3] - d.xgt[:3, 3]) * 100.0
        out[label] = {
            "t_cm": round(float(evm["translation_error_total_m"] * 100.0), 2),
            "r_deg": round(float(evm["rotation_error_total_deg"]), 3),
            "xyz_cm": [round(float(v), 2) for v in xyz],
            **extra,
        }
        print(
            f"  {label:22s} | t={evm['translation_error_total_m']*100:6.2f}cm "
            f"xyz=({xyz[0]:+7.2f},{xyz[1]:+7.2f},{xyz[2]:+7.2f}) | r={evm['rotation_error_total_deg']:.3f}deg",
            flush=True,
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--eig-thresh", type=float, default=5.0)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_c3_degguard_all11_20261218")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"seqs": args.seqs, "eig_thresh": args.eig_thresh, "results": {}}
    for seq in args.seqs:
        g64_pat = "~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt" if seq == "00" else G64_PATTERN
        summary["results"][seq] = run_seq(seq, g64_pat, eig_thresh=args.eig_thresh)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    non01 = [s for s in args.seqs if s != "01"]
    urban8 = [s for s in ("00", "02", "05", "06", "07", "08", "09", "10") if s in summary["results"]]
    print("\n==================== TWO-STAGE C3 + H_tt DEGENERACY GUARD SUMMARY ====================")
    for label, subset in [
        ("ALL 11 (00-10)", args.seqs),
        ("NON-HWY 10 (00,02-10)", non01),
        ("URBAN 8 (00,02,05-10)", urban8),
    ]:
        if not subset:
            continue
        print(f"\n--- {label} ---")
        for mname in ("HE_Init", "HE_GndPre", "C3_TwoStage_DegGuard", "JointSat_Guarded", "DT_AutoGuard", "DT_RotPrior"):
            ts = [summary["results"][s][mname]["t_cm"] for s in subset]
            rs = [summary["results"][s][mname]["r_deg"] for s in subset]
            print(
                f"  {mname:22s} | MEAN t={np.mean(ts):6.2f}cm med={np.median(ts):5.2f}cm | "
                f"MEAN r={np.mean(rs):.3f}deg"
            )
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
