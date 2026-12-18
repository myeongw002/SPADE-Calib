#!/usr/bin/env python3
"""Evaluate Normal-Guided Coarse-to-Fine 6-DoF P2Plane Calibration + Fine-Stage M3.

Combines:
  1. Coarse-to-Fine search schedule:
       radii     = [3.0, 2.2, 1.5, 1.2, 1.0, 0.9]
       max_perp  = [1.5, 1.0, 0.6, 0.4, 0.3, 0.25] (wall)
       M3 ground clutter filter enabled ONLY in Fine stage (it >= 3, rad <= 1.2m).
  2. Translation-invariant Sparse SfM local PCA normal estimation (100% GT-free):
       k=15 kNN within 1.2m, planarity l0/l1 <= 0.10, l1 >= 0.01.
       Multi-candidate (k=8) plane matching selects nearest plane with |n_sfm . (R n_lidar)| >= cos(30 deg).

Controlled A/B on MultiWin + L0_unweighted (HE_start, 100% GT-free + d_sol check):
  C0_Base_M3:           Existing best (4-iter 1.5->0.9m, M3 all iters, no normal)
  C1_C2F_NoNormal:      6-iter C2F (3.0->0.9m), Fine-stage M3, no normal
  C2_C2F_NormalStrict:  C1 + normal-matched k=8 (only planar SfM pts with valid normal)
  C3_C2F_NormalHybrid:  C1 + Coarse: normal-matched only; Fine: normal-matched if has_normal,
                        else front-facing viewing-ray check (angle <= 80 deg)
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
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from eval_ground_clutter_filter import attach_anchor_raw_trees, solve_p2plane_filtered
from eval_improvements_64ch import exact_within_dp_partition
from eval_subwindow_multi_seq import extract_window_item
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.io.colmap import load_registered_images
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def attach_sfm_normals(items: list[dict], k_nn: int = 15, max_rad: float = 1.2, max_planarity: float = 0.10) -> None:
    """Estimate local PCA normals & planarity for Sparse SfM points in anchor camera frame (vectorized)."""
    for it in items:
        pts = it["sfm_c"]
        n_pts = len(pts)
        if n_pts < k_nn:
            it["sfm_n"] = np.zeros((n_pts, 3), dtype=np.float64)
            it["sfm_has_n"] = np.zeros(n_pts, dtype=bool)
            continue

        tree = cKDTree(pts)
        dists, idxs = tree.query(pts, k=k_nn)
        nbrs = pts[idxs]  # (N, k, 3)
        mu = nbrs.mean(axis=1, keepdims=True)
        dif = nbrs - mu
        cov = np.einsum("nki,nkj->nij", dif, dif) / float(k_nn)
        eigvals, eigvecs = np.linalg.eigh(cov)  # ascending: l0 <= l1 <= l2

        l0 = np.maximum(eigvals[:, 0], 0.0)
        l1 = np.maximum(eigvals[:, 1], 1e-12)
        normals = eigvecs[:, :, 0]
        # Orient normals toward anchor camera origin (-pts)
        flip = np.einsum("ij,ij->i", normals, pts) > 0.0
        normals[flip] *= -1.0

        has_n = (dists[:, -1] <= max_rad) & ((l0 / l1) <= max_planarity) & (l1 >= 0.01)
        it["sfm_n"] = normals
        it["sfm_has_n"] = has_n


def solve_p2plane_normal_c2f(
    X_init: np.ndarray,
    seg_items: list[dict],
    *,
    mode: str = "C2_C2F_NormalStrict",
    normal_cos_thresh: float = 0.866,  # cos(30 deg)
    ray_cos_thresh: float = 0.174,     # cos(80 deg) front-facing check
    f_scale: float = 0.10,
) -> tuple[np.ndarray, dict]:
    X = X_init.copy()
    radii = [3.0, 2.2, 1.5, 1.2, 1.0, 0.9]
    max_perp_wall = [1.50, 1.00, 0.60, 0.40, 0.30, 0.25]
    max_perp_gnd = [1.50, 1.00, 0.40, 0.25, 0.18, 0.15]
    fine_start_it = 3  # M3 ground clutter filter turns on at it >= 3 (rad <= 1.2m)

    last_diag = {"n_total": 0, "n_groups": [0, 0, 0]}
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

            if mode == "C1_C2F_NoNormal":
                dists, nn = item["tree"].query(pl, k=1, distance_upper_bound=rad)
                ok = np.isfinite(dists) & (nn < n_planes)
                if not np.any(ok):
                    continue
                sel_pts = np.flatnonzero(ok)
                sel_pln = nn[ok]
            else:
                # Multi-candidate k=8 search for normal-guided plane selection
                k_cand = min(8, n_planes)
                dists, nn = item["tree"].query(pl, k=k_cand, distance_upper_bound=rad)
                if k_cand == 1:
                    dists = dists[:, None]
                    nn = nn[:, None]
                valid_cand = np.isfinite(dists) & (nn < n_planes)
                if not np.any(valid_cand):
                    continue

                # SfM normals in LiDAR anchor frame: n_sfm_l = n_sfm_c @ R_cl (since R_lc = R_cl^T)
                n_sfm_l = item["sfm_n"] @ R_cl  # (N, 3)
                has_n = item["sfm_has_n"]

                # Viewing rays (camera -> point) in LiDAR frame: unit(pc) @ R_cl
                ray_c = pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-9)
                ray_l = ray_c @ R_cl  # (N, 3)

                nn_safe = np.where(valid_cand, nn, 0)
                cand_n = item["plane_n"][nn_safe]  # (N, K, 3)

                # Normal agreement: |n_sfm_l . n_plane| >= normal_cos_thresh
                ndot = np.abs(np.einsum("ni,nki->nk", n_sfm_l, cand_n))
                # Front-facing viewing ray check: ray_l . n_plane <= -ray_cos_thresh
                # (Note: ground normal points +Z, camera ray points downward -Z => dot < 0;
                #  wall normal points toward sensor, ray points away => dot < 0)
                rdot = np.einsum("ni,nki->nk", ray_l, cand_n)

                if mode == "C2_C2F_NormalStrict":
                    cand_ok = valid_cand & has_n[:, None] & (ndot >= normal_cos_thresh)
                elif mode == "C3_C2F_NormalHybrid":
                    if not is_fine:
                        # Coarse stage: strictly use reliable planar normals to prevent cross-plane pulls
                        cand_ok = valid_cand & has_n[:, None] & (ndot >= normal_cos_thresh)
                    else:
                        # Fine stage: enforce normal match if has_n; else require front-facing ray
                        cand_ok = valid_cand & np.where(
                            has_n[:, None],
                            ndot >= normal_cos_thresh,
                            rdot <= -ray_cos_thresh,
                        )
                else:
                    raise ValueError(mode)

                has_any = np.any(cand_ok, axis=1)
                if not np.any(has_any):
                    continue
                # First True column is nearest valid candidate (since KDTree returns sorted by distance)
                best_col = np.argmax(cand_ok[has_any], axis=1)
                sel_pts = np.flatnonzero(has_any)
                sel_pln = nn[sel_pts, best_col]

            pc_ok = pc[sel_pts]
            pl_ok = pl[sel_pts]
            c_ok = item["plane_c"][sel_pln]
            n_ok = item["plane_n"][sel_pln]
            grp_ok = item["plane_grp"][sel_pln]

            perp = np.abs(np.einsum("ij,ij->i", pl_ok - c_ok, n_ok))
            gate = np.where(grp_ok == 0, mp_g, mp_w)
            ok2 = perp <= gate

            # Apply M3 ground clutter filter ONLY in Fine stage
            if use_m3 and np.any(ok2 & (grp_ok == 0)):
                g_sel = np.flatnonzero(ok2 & (grp_ok == 0))
                if item["raw_g_tree2d"] is None:
                    ok2[g_sel] = False
                else:
                    pts_g_xy = pl_ok[g_sel, :2]
                    d2, idx2 = item["raw_g_tree2d"].query(pts_g_xy, k=5, distance_upper_bound=0.50)
                    has_sup = np.all(np.isfinite(d2), axis=1)
                    if np.any(has_sup):
                        raw_g_z = item["raw_g_xyz"][:, 2]
                        z_nbrs = raw_g_z[idx2[has_sup]]
                        z_med = np.median(z_nbrs, axis=1)
                        z_span = np.max(z_nbrs, axis=1) - np.min(z_nbrs, axis=1)
                        flat_ok = z_span <= 0.08

                        obs_free = np.ones(len(z_med), dtype=bool)
                        if item["raw_obs_tree2d"] is not None:
                            obs_z = item["raw_obs_xyz"][:, 2]
                            nbr_lists = item["raw_obs_tree2d"].query_ball_point(pts_g_xy[has_sup], r=0.60)
                            for ii, nlist in enumerate(nbr_lists):
                                if nlist:
                                    oz = obs_z[nlist]
                                    if np.any((oz >= z_med[ii] + 0.15) & (oz <= z_med[ii] + 1.50)):
                                        obs_free[ii] = False

                        c_z = c_ok[g_sel[has_sup], 2]
                        height_consistent = np.abs(c_z - z_med) <= 0.10
                        sub_ok = np.zeros(len(g_sel), dtype=bool)
                        sub_ok[has_sup] = flat_ok & obs_free & height_consistent
                        ok2[g_sel] = sub_ok
                    else:
                        ok2[g_sel] = False

            if not np.any(ok2):
                continue
            all_pc.append(pc_ok[ok2])
            all_c.append(c_ok[ok2])
            all_n.append(n_ok[ok2])
            all_grp.append(grp_ok[ok2])

        if not all_pc or sum(len(a) for a in all_pc) < 20:
            last_diag = {"n_total": int(sum(len(a) for a in all_pc)), "n_groups": [0, 0, 0], "fallback": True}
            break

        P_c = np.vstack(all_pc)
        C_p = np.vstack(all_c)
        N_p = np.vstack(all_n)
        G_id = np.concatenate(all_grp)
        n_g = [int(np.sum(G_id == g)) for g in range(3)]

        # In coarse iterations, use wider Cauchy f_scale so 1-2m errors pull smoothly
        f_it = 0.30 if it == 0 else (0.20 if it == 1 else f_scale)
        f2 = f_it**2

        def outer_cauchy(z: np.ndarray) -> np.ndarray:
            s = z / f2
            out = np.empty((3, len(z)), dtype=np.float64)
            out[0] = f2 * np.log1p(s)
            out[1] = 1.0 / (1.0 + s)
            out[2] = -1.0 / (f2 * (1.0 + s) ** 2)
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
        last_diag = {"n_total": int(len(P_c)), "n_groups": n_g}

    return X, last_diag


def run_seq(seq: str, subwin_stride: int = 150, g64_pattern: str = G64_PATTERN) -> dict:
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
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0
    part, _ = exact_within_dp_partition(p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True)
    ev = estimate_pair_scales(p64, X0_t0, d.ss)
    mask = ev.valid & (part.groups(p64) >= 0)
    fit_he, _, _, _, _ = w.model(p64, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    X_he = fit_he.T_camera_lidar
    scales = fit_he.scales

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    imgs = load_registered_images(sfm_dir / "images.bin")
    frame_to_img = {}
    for _, rec in imgs.items():
        fid = frame_id_from_name(rec.name)
        q = np.asarray(rec.qvec_wxyz, dtype=np.float64)
        R_cw = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        t_cw = np.asarray(rec.tvec, dtype=np.float64)
        frame_to_img[fid] = (rec.image_id, R_cw, t_cw)
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))

    glim_path = Path(g64_pattern.format(seq=seq)).expanduser().resolve()
    T_glim = load_glim_se3(glim_path)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"

    multi_items = []
    for k, (a, b) in enumerate(part.intervals):
        s_k = float(scales[k])
        L = b - a
        n_win = max(1, int(round(L / float(subwin_stride))))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            sws, swe = max(sa, smid - 40), min(sb, smid + 41)
            it = extract_window_item(seq, k, sws, swe, s_k, d, T_glim, lidar_dir, frame_to_img, tracks)
            if it["tree"] is not None and len(it["sfm_c"]) > 0:
                multi_items.append(it)

    attach_anchor_raw_trees(seq, multi_items)
    attach_sfm_normals(multi_items)
    n_tot_sfm = sum(len(it["sfm_c"]) for it in multi_items)
    n_has_n = sum(int(np.sum(it["sfm_has_n"])) for it in multi_items)
    ev_he = evaluate_camera_lidar(X_he, d.xgt)

    print(
        f"\n=== KITTI {seq} (K={part.count}, win={len(multi_items)}, sfm_planar={n_has_n}/{n_tot_sfm} "
        f"({100.0*n_has_n/max(n_tot_sfm,1):.1f}%), HE={ev_he['translation_error_total_m']*100:.2f}cm/{ev_he['rotation_error_total_deg']:.3f}deg, {time.time()-t0:.1f}s) ===",
        flush=True,
    )

    out = {"HE_t_cm": round(float(ev_he["translation_error_total_m"] * 100.0), 2), "runs": {}}

    # C0: Existing best (M3_MultiWin_L0)
    X_c0, d_c0 = solve_p2plane_filtered(X_he, multi_items, loss_mode="L0_unweighted", filter_mode="M3_M2_TightGroundGate")
    X_c0g, _ = solve_p2plane_filtered(d.xgt, multi_items, loss_mode="L0_unweighted", filter_mode="M3_M2_TightGroundGate")
    ev0 = evaluate_camera_lidar(X_c0, d.xgt)
    xyz0 = (X_c0[:3, 3] - d.xgt[:3, 3]) * 100.0
    dsol0 = float(np.linalg.norm(X_c0[:3, 3] - X_c0g[:3, 3]) * 100.0)
    out["runs"]["C0_Base_M3"] = {
        "t_cm": round(float(ev0["translation_error_total_m"] * 100.0), 2),
        "r_deg": round(float(ev0["rotation_error_total_deg"]), 3),
        "xyz_cm": [round(float(v), 2) for v in xyz0],
        "d_sol_cm": round(dsol0, 2),
        "n_groups": d_c0["n_groups"],
    }
    print(
        f"  {'C0_Base_M3':21s} | t={ev0['translation_error_total_m']*100:6.2f}cm "
        f"xyz=({xyz0[0]:+6.2f},{xyz0[1]:+6.2f},{xyz0[2]:+6.2f}) | r={ev0['rotation_error_total_deg']:.3f}deg | "
        f"d_sol={dsol0:6.2f}cm | n(G/WX/WY)={d_c0['n_groups']}",
        flush=True,
    )

    for mname in ("C1_C2F_NoNormal", "C2_C2F_NormalStrict", "C3_C2F_NormalHybrid"):
        X_est, diag = solve_p2plane_normal_c2f(X_he, multi_items, mode=mname)
        X_gts, _ = solve_p2plane_normal_c2f(d.xgt, multi_items, mode=mname)
        ev_opt = evaluate_camera_lidar(X_est, d.xgt)
        xyz = (X_est[:3, 3] - d.xgt[:3, 3]) * 100.0
        d_sol = float(np.linalg.norm(X_est[:3, 3] - X_gts[:3, 3]) * 100.0)
        out["runs"][mname] = {
            "t_cm": round(float(ev_opt["translation_error_total_m"] * 100.0), 2),
            "r_deg": round(float(ev_opt["rotation_error_total_deg"]), 3),
            "xyz_cm": [round(float(v), 2) for v in xyz],
            "d_sol_cm": round(d_sol, 2),
            "n_groups": diag["n_groups"],
        }
        print(
            f"  {mname:21s} | t={ev_opt['translation_error_total_m']*100:6.2f}cm "
            f"xyz=({xyz[0]:+6.2f},{xyz[1]:+6.2f},{xyz[2]:+6.2f}) | r={ev_opt['rotation_error_total_deg']:.3f}deg | "
            f"d_sol={d_sol:6.2f}cm | n(G/WX/WY)={diag['n_groups']}",
            flush=True,
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["06", "04", "01", "07", "09", "10"])
    parser.add_argument("--g64", type=str, default=G64_PATTERN)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_normal_c2f_20261218")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"seqs": args.seqs, "g64": args.g64, "results": {}}
    for seq in args.seqs:
        summary["results"][seq] = run_seq(seq, g64_pattern=args.g64)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    print("\n==================== SUMMARY ====================")
    for mname in ("C0_Base_M3", "C1_C2F_NoNormal", "C2_C2F_NormalStrict", "C3_C2F_NormalHybrid"):
        ts = [summary["results"][s]["runs"][mname]["t_cm"] for s in args.seqs]
        rs = [summary["results"][s]["runs"][mname]["r_deg"] for s in args.seqs]
        non01 = [summary["results"][s]["runs"][mname]["t_cm"] for s in args.seqs if s != "01"]
        print(
            f"  {mname:21s} | ALL={np.mean(ts):6.2f}cm | excl01={np.mean(non01):5.2f}cm | "
            f"r={np.mean(rs):.3f}deg | per={dict(zip(args.seqs, ts))}"
        )

    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
