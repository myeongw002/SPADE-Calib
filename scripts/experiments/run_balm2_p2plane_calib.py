#!/usr/bin/env python3
"""6-DoF Camera-LiDAR Extrinsic Calibration using PyCOLMAP SfM 3D Points <-> BALM2 Planes.

Baseline frontend: 2_t0_effDP_BASE (batch64_times 64ch, fixed segment scales & fixed BALM2 planes).
Initialization: HE extrinsic (GT-free). GT-start is run ONLY as an objective-bias diagnostic.

Compares 4 loss formulations:
  L0: Unweighted point-to-plane (Cauchy)
  L1: Naive 1/N_g equal-group weighting (Cauchy)
  L2: Principled Saturated Group Weighting W_g = alpha_g / (N_g + N0)
      + BALM2 plane quality & SfM distance weighting (Cauchy)
  L3: L2 + weak HE rotation/translation motion prior (from 2_t0_effDP_BASE)
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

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
from balm2_wrapper import BALM2Settings, run_balm2, transform_and_classify_planes
from eval_improvements_64ch import exact_within_dp_partition
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar, kitti_gt_camera_lidar
from spade_calib.io.colmap import load_registered_images
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.selection.scale_segmentation import ScalePartition, estimate_pair_scales

KITTI = Path("/media/myungw00/256GB_SSD/kitti")
G64_PATTERN = "~/PROJECT/glim/batch64_times/result_kitti{seq}_64/odom_lidar.txt"


def load_glim_se3(path: Path) -> np.ndarray:
    a = np.loadtxt(path, dtype=np.float64, ndmin=2)
    T = np.repeat(np.eye(4, dtype=np.float64)[None], len(a), axis=0)
    T[:, :3, :3] = Rotation.from_quat(a[:, 4:8]).as_matrix()
    T[:, :3, 3] = a[:, 1:4]
    return T


def build_segment_data(seq: str, scan_stride: int = 2, max_cam_dist: float = 35.0):
    """Run 2_t0_effDP_BASE, extract BALM2 planes per segment, and collect anchor-local SfM points."""
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=G64_PATTERN,
        only64=True, allow_clock_difference=False, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64 = d.pairs["64"]
    n_frames = len(d.ids)

    # 1. Improved 2_t0_effDP_BASE frontend (100% GT-free)
    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0
    part, _ = exact_within_dp_partition(p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=12, use_eff_bic=True)
    ev = estimate_pair_scales(p64, X0_t0, d.ss)
    mask = ev.valid & (part.groups(p64) >= 0)
    fit_he, _, _, _, _ = w.model(p64, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    X_he = fit_he.T_camera_lidar
    scales = fit_he.scales

    # 2. Load COLMAP images & sparse tracks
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

    glim_path = Path(G64_PATTERN.format(seq=seq)).expanduser().resolve()
    T_glim = load_glim_se3(glim_path)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"

    # 3. For each segment, run BALM2 on a local window around the segment anchor (or full segment)
    #    Using anchor +- 40 frames (up to 80 frames, stride 2 -> ~40 scans) avoids 300-frame open-loop drift
    #    while giving dense multi-scan BALM2 planes covering the entire 35m SfM view!
    seg_items = []
    for k, (a, b) in enumerate(part.intervals):
        s_k = float(scales[k])
        mid = (a + b) // 2
        w_start = max(a, mid - 40)
        w_stop = min(b, mid + 41)
        frame_ids = [int(d.ids[idx]) for idx in range(w_start, w_stop, scan_stride)]
        if len(frame_ids) < 10:
            frame_ids = [int(d.ids[idx]) for idx in range(a, b, scan_stride)]
        anc_local = len(frame_ids) // 2
        anc_frame = frame_ids[anc_local]
        scan_paths = [lidar_dir / f"{f:06d}.bin" for f in frame_ids]

        res_b = run_balm2(scan_paths, T_glim[frame_ids], BALM2Settings(voxel_size=2.0, outer_iters=2))
        planes = transform_and_classify_planes(res_b.planes_world, res_b.poses_world_lidar[anc_local])

        # Filter high-quality BALM2 planes: n_scans >= 4, n_points >= 60, thickness <= 0.08m, sqrt(l1) >= 0.20m
        lbl_arr = np.array(planes.labels)
        good_p = (
            (planes.n_scans >= 4)
            & (planes.n_points >= 60)
            & (planes.thickness_m <= 0.08)
            & (planes.eigenvalues[:, 1] >= 0.04)
            & np.isin(lbl_arr, ["ground", "wall"])
        )
        c_p = planes.centroids[good_p]
        n_p = planes.normals[good_p]
        th_p = planes.thickness_m[good_p]
        lbl_p = lbl_arr[good_p]
        # Classify into 3 orthogonal groups: 0=ground, 1=wall_X, 2=wall_Y
        grp_p = np.zeros(len(c_p), dtype=np.int64)
        is_wall = lbl_p == "wall"
        is_wx = is_wall & (np.abs(n_p[:, 0]) >= np.abs(n_p[:, 1]))
        is_wy = is_wall & ~is_wx
        grp_p[is_wx] = 1
        grp_p[is_wy] = 2

        # Collect high-quality SfM points observed in the local window around anchor
        _, R_cw_anc, t_cw_anc = frame_to_img[anc_frame]
        win_img_ids = {frame_to_img[f][0] for f in range(frame_ids[0], frame_ids[-1] + 1) if f in frame_to_img}
        pts_c = []
        pts_w_sfm = []
        for tr in tracks:
            if len(tr.image_ids) < 4 or tr.error_px > 1.5:
                continue
            if sum(1 for iid in tr.image_ids if iid in win_img_ids) < 3:
                continue
            pc = s_k * (R_cw_anc @ tr.xyz + t_cw_anc)
            rng = float(np.linalg.norm(pc))
            if 2.0 <= rng <= max_cam_dist:
                pts_c.append(pc)
                # Smooth distance reliability weight: 1 / sqrt(1 + (rng/20)^2)
                pts_w_sfm.append(1.0 / np.sqrt(1.0 + (rng / 20.0) ** 2))
        pts_c = np.asarray(pts_c, dtype=np.float64)
        pts_w_sfm = np.asarray(pts_w_sfm, dtype=np.float64)

        seg_items.append(dict(
            seg=k, anchor_frame=anc_frame, scale=s_k,
            n_scans=len(frame_ids),
            plane_c=c_p, plane_n=n_p, plane_th=th_p, plane_grp=grp_p,
            tree=cKDTree(c_p),
            sfm_c=pts_c, sfm_w=pts_w_sfm,
        ))
        print(
            f"  [seg {k} anc={anc_frame:4d}] s={s_k:6.2f} | BALM2 planes(G/WX/WY)="
            f"{int((grp_p==0).sum())}/{int((grp_p==1).sum())}/{int((grp_p==2).sum())} | "
            f"SfM pts={len(pts_c):5d} | {res_b.meta['elapsed_s']:.1f}s",
            flush=True,
        )

    return d, part, mask, X_he, scales, seg_items


def solve_p2plane_6dof(
    X_init: np.ndarray,
    seg_items: list[dict],
    *,
    mode: str = "L2_saturated",
    outer_iters: int = 4,
    n0_sat: float = 500.0,
    group_alphas: tuple[float, float, float] = (0.25, 0.375, 0.375),
    f_scale: float = 0.10,
    use_he_prior: bool = False,
    X_he_prior: np.ndarray | None = None,
    prior_sigma_r_deg: float = 0.35,
    prior_sigma_t_m: float = 0.50,
    he_prior_weight: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Iterative 6-DoF point-to-plane optimization with group-balanced robust loss."""
    X = X_init.copy()
    radii = [1.5, 1.2, 1.0, 0.9][:outer_iters]
    max_perp = [0.60, 0.40, 0.30, 0.25][:outer_iters]

    last_diag = {}
    for it in range(outer_iters):
        rad = radii[it]
        mperp = max_perp[it]
        T_lc = np.linalg.inv(X)
        R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]

        # Collect correspondences across all segments
        all_pc = []
        all_c = []
        all_n = []
        all_grp = []
        all_q = []

        for item in seg_items:
            pc = item["sfm_c"]
            if len(pc) == 0:
                continue
            pl = pc @ R_lc.T + t_lc
            dists, nn = item["tree"].query(pl, k=1, workers=-1)
            c_m = item["plane_c"][nn]
            n_m = item["plane_n"][nn]
            perp = np.abs(np.einsum("ij,ij->i", pl - c_m, n_m))
            ok = (dists <= rad) & (perp <= mperp)
            if not np.any(ok):
                continue

            nn_ok = nn[ok]
            # Per-voxel multiplicity normalization: 1 / sqrt(count_in_voxel)
            vox_counts = np.bincount(nn_ok, minlength=len(item["plane_c"]))
            w_vox = 1.0 / np.sqrt(np.maximum(vox_counts[nn_ok], 1.0))
            # Plane thickness quality: 1 / sqrt(0.05^2 + th^2) normalized to ~1 at th=0.02m
            th_ok = item["plane_th"][nn_ok]
            w_th = 0.054 / np.sqrt(0.05**2 + th_ok**2)
            w_qual = item["sfm_w"][ok] * w_vox * w_th

            all_pc.append(pc[ok])
            all_c.append(c_m[ok])
            all_n.append(n_m[ok])
            all_grp.append(item["plane_grp"][nn_ok])
            all_q.append(w_qual)

        P_c = np.vstack(all_pc)
        C_l = np.vstack(all_c)
        N_l = np.vstack(all_n)
        G_id = np.concatenate(all_grp)
        Q_w = np.concatenate(all_q)

        # Compute group weights according to mode
        N_tot = len(P_c)
        n_g = np.array([int(np.sum(G_id == g)) for g in range(3)], dtype=float)
        if mode == "L0_unweighted":
            sw = np.ones(N_tot, dtype=float) / np.sqrt(max(N_tot, 1))
        elif mode == "L1_equal_1_over_N":
            sw = np.zeros(N_tot, dtype=float)
            for g in range(3):
                if n_g[g] > 0:
                    sw[G_id == g] = np.sqrt((1.0 / 3.0) / n_g[g])
        else:
            # L2_saturated: W_g = alpha_g / (N_g_eff + N0) * quality_weight
            # Effective quality sum per group: S_g = sum_{i in g} Q_w[i]^2
            sw = np.zeros(N_tot, dtype=float)
            for g in range(3):
                mg = G_id == g
                if not np.any(mg):
                    continue
                q2_sum = float(np.sum(Q_w[mg] ** 2))
                # Normalize Q_w inside group so mean Q_w^2 = 1, then apply saturated factor alpha_g / (n_g + N0)
                q_norm = Q_w[mg] / np.sqrt(max(q2_sum / n_g[g], 1e-12))
                w_grp = group_alphas[g] / (n_g[g] + n0_sat)
                sw[mg] = np.sqrt(w_grp) * q_norm

        # Scale residuals so f_scale=0.10m acts in physical meters BEFORE outer weighting!
        # Using scipy's custom outer-weighted Cauchy loss: sum w_i * rho((r_i / f_scale)^2)
        w_outer = sw ** 2
        R0, t0 = X[:3, :3], X[:3, 3]

        def outer_cauchy(weights_vec):
            wv = weights_vec.ravel()
            def loss(z):
                # rho(z) = log(1 + z), rho'(z) = 1/(1+z), rho''(z) = -1/(1+z)^2
                inv = 1.0 / (1.0 + z)
                return np.array([wv * np.log1p(z), wv * inv, -wv * inv * inv])
            return loss

        if use_he_prior and X_he_prior is not None:
            # Append 6-DoF prior rows with fixed weight
            w_prior = np.full(6, he_prior_weight / 6.0, dtype=float)
            w_all = np.concatenate([w_outer, w_prior])
            R_pr, t_pr = X_he_prior[:3, :3], X_he_prior[:3, 3]
            sig_pr = np.r_[np.full(3, np.deg2rad(prior_sigma_r_deg)), np.full(3, prior_sigma_t_m)]
        else:
            w_all = w_outer

        def res_fun(x):
            R = Rotation.from_rotvec(x[:3]).as_matrix() @ R0
            t = t0 + x[3:6]
            # p_L = R^T (p_C - t)
            p_l = (P_c - t[None, :]) @ R
            r_p2p = np.einsum("ij,ij->i", p_l - C_l, N_l) / f_scale
            if use_he_prior and X_he_prior is not None:
                rr = Rotation.from_matrix(R @ R_pr.T).as_rotvec()
                rt = t - t_pr
                r_pr = np.r_[rr, rt] / sig_pr
                return np.concatenate([r_p2p, r_pr])
            return r_p2p

        sol = least_squares(
            res_fun, np.zeros(6),
            method="trf", loss=outer_cauchy(w_all),
            x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9, gtol=1e-9,
        )
        X_new = np.eye(4)
        X_new[:3, :3] = Rotation.from_rotvec(sol.x[:3]).as_matrix() @ R0
        X_new[:3, 3] = t0 + sol.x[3:6]
        X = X_new

        # Compute effective group weight shares
        shares = [float(np.sum(w_outer[G_id == g]) / max(np.sum(w_outer), 1e-12)) for g in range(3)]
        last_diag = dict(
            n_total=N_tot,
            n_groups=[int(v) for v in n_g],
            weight_shares=[round(v, 3) for v in shares],
            cost=float(sol.cost),
            success=bool(sol.success),
        )

    return X, last_diag


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", nargs="+", default=["07"])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/balm2_p2plane_calib_20261217")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    all_reports = {}
    for seq in args.seq:
        print(f"\n=== Building KITTI {seq} 2_t0_effDP_BASE + BALM2 Planes ===")
        d, part, mask, X_he, scales, seg_items = build_segment_data(seq, scan_stride=2, max_cam_dist=35.0)
        e_he = evaluate_camera_lidar(X_he, d.xgt)
        print(
            f"\n[{seq} Initial HE (2_t0_effDP_BASE)] t_err={e_he['translation_error_total_m']:.4f}m "
            f"xyz={[round(v,4) for v in e_he['translation_error_vector_camera_m']]} "
            f"r_err={e_he['rotation_error_total_deg']:.4f}deg"
        )

        configs = [
            ("L0_Unweighted", "L0_unweighted", False),
            ("L1_EqualGroup_1/N", "L1_equal_1_over_N", False),
            ("L2_Saturated_Pure", "L2_saturated", False),
            ("L3_Saturated+HEprior", "L2_saturated", True),
        ]

        report = dict(
            sequence=seq,
            initial_he=dict(
                t_m=e_he["translation_error_total_m"],
                r_deg=e_he["rotation_error_total_deg"],
                xyz=e_he["translation_error_vector_camera_m"],
                K=part.count,
                boundaries=list(part.boundaries),
                scales=[float(x) for x in scales],
            ),
            runs=[],
        )

        print(f"\n{'Start':>8s} | {'Loss Mode':22s} | {'t_err(m)':>8s} | {'xyz (m)':>23s} | {'r_deg':>7s} | {'n_pts (G/WX/WY)':>20s} | {'wt_share (G/WX/WY)':>19s}")
        print("-" * 120)
        for start_name, X_start in [("HE_start", X_he), ("GT_start", d.xgt)]:
            for label, mode, use_pr in configs:
                X_opt, diag = solve_p2plane_6dof(
                    X_start, seg_items,
                    mode=mode, outer_iters=4, n0_sat=500.0,
                    group_alphas=(0.25, 0.375, 0.375), f_scale=0.10,
                    use_he_prior=use_pr, X_he_prior=X_he,
                    prior_sigma_r_deg=0.30, prior_sigma_t_m=0.50, he_prior_weight=0.15,
                )
                e = evaluate_camera_lidar(X_opt, d.xgt)
                rec = dict(
                    start=start_name, label=label, mode=mode, use_he_prior=use_pr,
                    t_m=e["translation_error_total_m"],
                    r_deg=e["rotation_error_total_deg"],
                    xyz=e["translation_error_vector_camera_m"],
                    diag=diag,
                )
                report["runs"].append(rec)
                xyz_s = f"[{rec['xyz'][0]:+6.3f},{rec['xyz'][1]:+6.3f},{rec['xyz'][2]:+6.3f}]"
                ng = diag["n_groups"]
                ws = diag["weight_shares"]
                print(
                    f"{start_name:>8s} | {label:22s} | {rec['t_m']:8.4f} | {xyz_s} | {rec['r_deg']:7.4f} | "
                    f"{ng[0]:5d}/{ng[1]:5d}/{ng[2]:5d}   | {ws[0]:.2f} / {ws[1]:.2f} / {ws[2]:.2f}"
                )
        all_reports[seq] = report

    (out_dir / "summary.json").write_text(json.dumps(all_reports, indent=2))
    print(f"\nSaved to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
