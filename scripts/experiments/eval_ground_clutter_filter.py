#!/usr/bin/env python3
"""Evaluate GT-free One-sided Ground Clutter Filtering on KITTI 07, 09, 10 (64ch BALM2).

Tests whether removing above-ground clutter (curbs, sidewalks, vehicle underbodies,
occluded ground regions) from BALM2 ground-plane correspondences eliminates the
systematic ty ≈ -5.5 cm bias and breaks below 5 cm translation error (100% GT-free).

Variants compared (all initialized from 2_t0_effDP_BASE X_he, plus GT-start check):
  M0_Baseline:           Original BALM2 P2Plane (L0, L1, L2)
  M1_RawGroundSupport:   Ground match requires k=5 anchor-frame raw LiDAR ground pts within 0.5m XY
  M2_PureRoad_NoCurbObs: M1 + local raw ground flatness (z_max - z_min <= 0.08m)
                         + no raw LiDAR obstacle pts in [z_g + 0.15m, z_g + 1.5m] within 0.6m XY
  M3_M2_TightGroundGate: M2 + tighter ground perpendicular gate [0.40, 0.25, 0.18, 0.15]m
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from run_balm2_p2plane_calib import KITTI, build_segment_data
from spade_calib.evaluation.kitti import evaluate_camera_lidar


def attach_anchor_raw_trees(seq: str, seg_items: list[dict]) -> None:
    """Attach anchor-frame raw LiDAR 2D ground & obstacle KDTrees (100% GT-free)."""
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    for item in seg_items:
        anc_f = item["anchor_frame"]
        raw = np.fromfile(lidar_dir / f"{anc_f:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        # Forward-ish region covering camera FoV
        fwd = (raw[:, 0] >= 2.0) & (raw[:, 0] <= 40.0) & (np.abs(raw[:, 1]) <= 25.0)
        raw_fwd = raw[fwd]

        g_mask = (raw_fwd[:, 2] >= -2.6) & (raw_fwd[:, 2] <= -1.0)
        raw_g = raw_fwd[g_mask]
        item["raw_g_xyz"] = raw_g
        item["raw_g_tree2d"] = cKDTree(raw_g[:, :2]) if len(raw_g) >= 10 else None

        # Potential above-ground obstacles (curbs/cars/poles/walls)
        obs_mask = (raw_fwd[:, 2] >= -1.8) & (raw_fwd[:, 2] <= 1.0)
        raw_obs = raw_fwd[obs_mask]
        item["raw_obs_xyz"] = raw_obs
        item["raw_obs_tree2d"] = cKDTree(raw_obs[:, :2]) if len(raw_obs) >= 10 else None


def solve_p2plane_filtered(
    X_init: np.ndarray,
    seg_items: list[dict],
    *,
    loss_mode: str = "L0_unweighted",
    filter_mode: str = "M0_Baseline",
    outer_iters: int = 4,
    n0_sat: float = 500.0,
    group_alphas: tuple[float, float, float] = (0.25, 0.375, 0.375),
    f_scale: float = 0.10,
) -> tuple[np.ndarray, dict]:
    X = X_init.copy()
    radii = [1.5, 1.2, 1.0, 0.9][:outer_iters]
    max_perp_wall = [0.60, 0.40, 0.30, 0.25][:outer_iters]
    if filter_mode == "M3_M2_TightGroundGate":
        max_perp_gnd = [0.40, 0.25, 0.18, 0.15][:outer_iters]
    else:
        max_perp_gnd = max_perp_wall

    last_diag = {}
    for it in range(outer_iters):
        rad = radii[it]
        mp_w = max_perp_wall[it]
        mp_g = max_perp_gnd[it]

        T_lc = np.linalg.inv(X)
        R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]

        all_pc, all_c, all_n, all_grp, all_q, all_vid = [], [], [], [], [], []
        vid_offset = 0

        for item in seg_items:
            pc = item["sfm_c"]
            pl = pc @ R_lc.T + t_lc
            dists, nn = item["tree"].query(pl, k=1)
            ok = dists <= rad
            if not np.any(ok):
                vid_offset += len(item["plane_c"])
                continue

            idx_p = nn[ok]
            pc_ok = pc[ok]
            pl_ok = pl[ok]
            c_ok = item["plane_c"][idx_p]
            n_ok = item["plane_n"][idx_p]
            th_ok = item["plane_th"][idx_p]
            grp_ok = item["plane_grp"][idx_p]
            w_sfm_ok = item["sfm_w"][ok]

            perp = np.abs(np.einsum("ij,ij->i", pl_ok - c_ok, n_ok))
            gate = np.where(grp_ok == 0, mp_g, mp_w)
            ok2 = perp <= gate

            # Apply GT-free ground clutter filter ONLY to ground matches (grp == 0)
            if filter_mode != "M0_Baseline" and np.any(ok2 & (grp_ok == 0)):
                g_sel = np.flatnonzero(ok2 & (grp_ok == 0))
                if item["raw_g_tree2d"] is None:
                    ok2[g_sel] = False
                else:
                    pts_g_xy = pl_ok[g_sel, :2]
                    d2, idx2 = item["raw_g_tree2d"].query(pts_g_xy, k=5, distance_upper_bound=0.50)
                    has_sup = np.all(np.isfinite(d2), axis=1)

                    if filter_mode in ("M2_PureRoad_NoCurbObs", "M3_M2_TightGroundGate") and np.any(has_sup):
                        raw_g_z = item["raw_g_xyz"][:, 2]
                        z_nbrs = raw_g_z[idx2[has_sup]]
                        z_med = np.median(z_nbrs, axis=1)
                        z_span = np.max(z_nbrs, axis=1) - np.min(z_nbrs, axis=1)
                        flat_ok = z_span <= 0.08

                        # Check free-space above ground: no raw LiDAR point in [z_med + 0.15, z_med + 1.5] within 0.6m XY
                        obs_free = np.ones(len(z_med), dtype=bool)
                        if item["raw_obs_tree2d"] is not None:
                            obs_z = item["raw_obs_xyz"][:, 2]
                            nbr_lists = item["raw_obs_tree2d"].query_ball_point(pts_g_xy[has_sup], r=0.60)
                            for ii, nlist in enumerate(nbr_lists):
                                if nlist:
                                    oz = obs_z[nlist]
                                    if np.any((oz >= z_med[ii] + 0.15) & (oz <= z_med[ii] + 1.50)):
                                        obs_free[ii] = False

                        # Also check BALM2 plane centroid height consistency with local raw ground
                        c_z = c_ok[g_sel[has_sup], 2]
                        height_consistent = np.abs(c_z - z_med) <= 0.10

                        sub_ok = np.zeros(len(g_sel), dtype=bool)
                        sub_ok[has_sup] = flat_ok & obs_free & height_consistent
                        ok2[g_sel] = sub_ok
                    else:
                        ok2[g_sel] = has_sup

            if not np.any(ok2):
                vid_offset += len(item["plane_c"])
                continue

            q_plane = 0.054 / np.sqrt(0.05**2 + th_ok[ok2] ** 2)
            q_comb = w_sfm_ok[ok2] * q_plane

            all_pc.append(pc_ok[ok2])
            all_c.append(c_ok[ok2])
            all_n.append(n_ok[ok2])
            all_grp.append(grp_ok[ok2])
            all_q.append(q_comb)
            all_vid.append(idx_p[ok2] + vid_offset)
            vid_offset += len(item["plane_c"])

        if not all_pc or sum(len(a) for a in all_pc) < 20:
            last_diag = {"n_total": int(sum(len(a) for a in all_pc)), "n_groups": [0, 0, 0], "fallback": True}
            break

        P_c = np.vstack(all_pc)
        C_p = np.vstack(all_c)
        N_p = np.vstack(all_n)
        G_id = np.concatenate(all_grp)
        Q_w = np.concatenate(all_q)
        V_id = np.concatenate(all_vid)

        n_g = np.array([int(np.sum(G_id == g)) for g in range(3)], dtype=np.int64)

        _, inv_v, cnt_v = np.unique(V_id, return_inverse=True, return_counts=True)
        q_dedup = Q_w / np.sqrt(cnt_v[inv_v].astype(np.float64))

        if loss_mode == "L0_unweighted":
            w_outer = np.ones(len(P_c), dtype=np.float64)
        elif loss_mode == "L1_equal_1_over_N":
            w_outer = np.zeros(len(P_c), dtype=np.float64)
            for g in range(3):
                m = G_id == g
                if np.any(m):
                    w_outer[m] = 1.0 / (3.0 * n_g[g])
        elif loss_mode == "L2_saturated":
            w_outer = np.zeros(len(P_c), dtype=np.float64)
            for g in range(3):
                m = G_id == g
                if np.any(m):
                    q_g = q_dedup[m]
                    q_sq_norm = (q_g**2) * (len(q_g) / max(float(np.sum(q_g**2)), 1e-12))
                    w_grp = group_alphas[g] / (float(n_g[g]) + n0_sat)
                    w_outer[m] = w_grp * q_sq_norm
        else:
            raise ValueError(loss_mode)

        f2 = f_scale**2

        def outer_cauchy(z: np.ndarray) -> np.ndarray:
            s = z / f2
            out = np.empty((3, len(z)), dtype=np.float64)
            out[0] = w_outer * f2 * np.log1p(s)
            out[1] = w_outer / (1.0 + s)
            out[2] = -w_outer / (f2 * (1.0 + s) ** 2)
            return out

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()

        def fun(xi: np.ndarray) -> np.ndarray:
            dR = Rotation.from_rotvec(xi[:3]).as_matrix()
            R = dR @ R0
            t = t0 + xi[3:6]
            pl_cur = (P_c - t) @ R
            return np.einsum("ij,ij->i", pl_cur - C_p, N_p)

        def jac(xi: np.ndarray) -> np.ndarray:
            dR = Rotation.from_rotvec(xi[:3]).as_matrix()
            R = dR @ R0
            t = t0 + xi[3:6]
            pc_shift = P_c - t
            Rn = N_p @ R.T
            J = np.empty((len(P_c), 6), dtype=np.float64)
            J[:, :3] = np.cross(Rn, pc_shift)
            J[:, 3:6] = -Rn
            return J

        res = least_squares(
            fun, np.zeros(6, dtype=np.float64), jac=jac,
            method="trf", loss=outer_cauchy,
            x_scale="jac", max_nfev=60,
            ftol=1e-9, xtol=1e-9, gtol=1e-9,
        )
        X_new = np.eye(4, dtype=np.float64)
        X_new[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
        X_new[:3, 3] = t0 + res.x[3:6]
        X = X_new

        last_diag = {
            "n_total": int(len(P_c)),
            "n_groups": [int(x) for x in n_g],
        }

    return X, last_diag


def main():
    out_dir = ROOT / "outputs" / "eval_ground_clutter_20261217"
    out_dir.mkdir(parents=True, exist_ok=True)

    filter_modes = [
        "M0_Baseline",
        "M1_RawGroundSupport",
        "M2_PureRoad_NoCurbObs",
        "M3_M2_TightGroundGate",
    ]
    loss_modes = ["L0_unweighted", "L1_equal_1_over_N", "L2_saturated"]

    summary = {}
    for seq in ("07", "09", "10"):
        print(f"\n==================== KITTI {seq} ====================", flush=True)
        d, part, mask, X_he, scales, seg_items = build_segment_data(seq, scan_stride=2, max_cam_dist=35.0)
        attach_anchor_raw_trees(seq, seg_items)
        X_gt = d.xgt

        seq_res = {}
        for fm in filter_modes:
            seq_res[fm] = {}
            for lm in loss_modes:
                X_est, diag = solve_p2plane_filtered(X_he, seg_items, loss_mode=lm, filter_mode=fm)
                ev = evaluate_camera_lidar(X_est, X_gt)
                xyz = (X_est[:3, 3] - X_gt[:3, 3]) * 100.0

                X_gt_s, _ = solve_p2plane_filtered(X_gt, seg_items, loss_mode=lm, filter_mode=fm)
                sol_diff_t = float(np.linalg.norm(X_est[:3, 3] - X_gt_s[:3, 3]) * 100.0)

                seq_res[fm][lm] = {
                    "t_cm": round(float(ev["translation_error_total_m"] * 100.0), 2),
                    "r_deg": round(float(ev["rotation_error_total_deg"]), 3),
                    "xyz_cm": [round(float(v), 2) for v in xyz],
                    "sol_diff_t_cm": round(sol_diff_t, 3),
                    "n_groups": diag["n_groups"],
                }
                print(
                    f"  {fm:22s} | {lm:18s} | t={ev['translation_error_total_m']*100:5.2f}cm "
                    f"xyz=({xyz[0]:+5.2f},{xyz[1]:+5.2f},{xyz[2]:+5.2f}) | r={ev['rotation_error_total_deg']:.3f}deg | "
                    f"d_sol={sol_diff_t:.3f}cm | n(G/WX/WY)={diag['n_groups']}",
                    flush=True,
                )
        summary[seq] = seq_res

    print("\n==================== 3-SEQ MEAN SUMMARY (07, 09, 10) ====================")
    mean_summary = {}
    for fm in filter_modes:
        mean_summary[fm] = {}
        for lm in loss_modes:
            ts = [summary[s][fm][lm]["t_cm"] for s in ("07", "09", "10")]
            rs = [summary[s][fm][lm]["r_deg"] for s in ("07", "09", "10")]
            tys = [summary[s][fm][lm]["xyz_cm"][1] for s in ("07", "09", "10")]
            mean_summary[fm][lm] = {
                "mean_t_cm": round(float(np.mean(ts)), 2),
                "mean_r_deg": round(float(np.mean(rs)), 3),
                "mean_ty_cm": round(float(np.mean(tys)), 2),
                "per_seq_t_cm": ts,
                "per_seq_ty_cm": tys,
            }
            print(
                f"  {fm:22s} | {lm:18s} | MEAN t={np.mean(ts):5.2f}cm {ts} | "
                f"mean_ty={np.mean(tys):+5.2f}cm {tys} | MEAN r={np.mean(rs):.3f}deg"
            )

    summary["mean_3seq"] = mean_summary
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
