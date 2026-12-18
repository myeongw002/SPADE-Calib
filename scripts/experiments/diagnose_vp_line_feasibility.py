#!/usr/bin/env python3
"""Feasibility Diagnostic: Vanishing-Point-Guided 3D-2D Structural Line Matching on KITTI 01, 03, 04, 07.

Checks BEFORE building a full optimizer:
  1. 3D Line extraction yield from two complementary sources (anchor LiDAR frame):
     - Source A: Adjacent BALM2 plane intersections (ground∩wall, wall_X∩wall_Y) verified by LiDAR support.
     - Source B: Vertical poles/posts (light poles, sign posts, barrier pillars) directly from local 5-scan LiDAR cloud.
  2. VP direction filter selectivity (using HE rotation R_he, translation-free):
       e_dir = |l^T K R_he d_L| / (||K^T l|| ||d_L||) <= sin(5 deg).
  3. At X = X_gt:
     - Inlier match rate (perp <= 5px & <= 10px with 2D overlap) & median pixel error.
     - Ambiguity: avg number of VP-consistent 2D LSD candidates within 20px / 50px of projected 3D line.
     - Translation Fisher Information H_t = sum (m_i m_i^T) (1px sigma -> theoretical sigma_tx, sigma_ty, sigma_tz [cm])!
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from eval_improvements_64ch import exact_within_dp_partition
from eval_subwindow_multi_seq import extract_window_item
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.io.colmap import load_registered_images
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def load_kitti_K2(seq: str) -> np.ndarray:
    for line in (KITTI / f"data_odometry_calib/sequences/{seq}/calib.txt").read_text().splitlines():
        if line.startswith("P2:"):
            P2 = np.fromstring(line.split(":", 1)[1], sep=" ").reshape(3, 4)
            return P2[:3, :3].copy()
    raise RuntimeError(f"P2 not found for {seq}")


def build_local_lidar_cloud(lidar_dir: Path, T_glim: np.ndarray, anc_f: int, half_win: int = 4) -> np.ndarray:
    """Accumulate +-half_win scans (stride 2) into anc_f LiDAR frame."""
    T_anc_inv = np.linalg.inv(T_glim[anc_f])
    pts_list = []
    for f in range(max(0, anc_f - half_win), min(len(T_glim), anc_f + half_win + 1), 2):
        p = lidar_dir / f"{f:06d}.bin"
        if not p.is_file():
            continue
        raw = np.fromfile(p, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        rng = np.linalg.norm(raw, axis=1)
        raw = raw[(rng >= 2.0) & (rng <= 45.0)]
        T_rel = T_anc_inv @ T_glim[f]
        pts_list.append(raw @ T_rel[:3, :3].T + T_rel[:3, 3])
    return np.vstack(pts_list) if pts_list else np.zeros((0, 3), dtype=np.float64)


def extract_balm2_plane_intersections(item: dict, local_cloud: np.ndarray) -> list[dict]:
    """Extract physically supported 3D line segments from adjacent orthogonal BALM2 planes."""
    c = item["plane_c"]
    n = item["plane_n"]
    if len(c) < 2 or len(local_cloud) < 50:
        return []
    # Only planes in front of camera
    fwd = (c[:, 0] >= 3.0) & (c[:, 0] <= 38.0) & (np.abs(c[:, 1]) <= 22.0)
    c, n = c[fwd], n[fwd]
    if len(c) < 2:
        return []

    tree_p = cKDTree(c)
    pairs = tree_p.query_pairs(r=2.5)
    cloud_tree = cKDTree(local_cloud)

    lines = []
    used_mid = []
    for i, j in pairs:
        dot = abs(float(np.dot(n[i], n[j])))
        if dot > 0.5:  # require 60..120 deg between normals
            continue
        v = np.cross(n[i], n[j])
        vn = float(np.linalg.norm(v))
        if vn < 0.5:
            continue
        v /= vn

        # Point on intersection closest to midpoint (c[i] + c[j]) / 2
        mid = 0.5 * (c[i] + c[j])
        d1 = -float(np.dot(n[i], c[i]))
        d2 = -float(np.dot(n[j], c[j]))
        # Solve 3x3: n1.p = -d1, n2.p = -d2, v.p = v.mid
        A = np.vstack([n[i], n[j], v])
        b = np.array([-d1, -d2, float(np.dot(v, mid))], dtype=np.float64)
        try:
            p0 = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            continue
        if p0[0] < 3.0 or p0[0] > 38.0:
            continue
        # Verify physical LiDAR point support near p0 along v
        nbr_idx = cloud_tree.query_ball_point(p0, r=1.5)
        if len(nbr_idx) < 20:
            continue
        q = local_cloud[nbr_idx]
        dif = q - p0
        proj = dif @ v
        perp = np.linalg.norm(dif - np.outer(proj, v), axis=1)
        on_line = perp <= 0.25
        if int(np.sum(on_line)) < 15:
            continue
        t_vals = proj[on_line]
        t_lo, t_hi = float(np.percentile(t_vals, 5)), float(np.percentile(t_vals, 95))
        length = t_hi - t_lo
        if length < 1.0:
            continue

        ps = p0 + t_lo * v
        pe = p0 + t_hi * v
        pm = 0.5 * (ps + pe)
        # Deduplicate nearby collinear segments
        if any(np.linalg.norm(pm - um) < 1.2 for um in used_mid):
            continue
        used_mid.append(pm)

        if abs(v[2]) >= 0.85:
            ltype = "vertical"
        elif abs(v[1]) >= 0.70:
            ltype = "transverse"
        else:
            ltype = "longitudinal"

        lines.append(dict(source="balm2_inter", ltype=ltype, ps=ps, pe=pe, d=v, length=length))
    return lines


def extract_vertical_poles(local_cloud: np.ndarray) -> list[dict]:
    """Extract vertical linear structures (poles, sign posts, barrier pillars) from local LiDAR cloud."""
    m = (
        (local_cloud[:, 0] >= 4.0) & (local_cloud[:, 0] <= 38.0)
        & (np.abs(local_cloud[:, 1]) <= 20.0)
        & (local_cloud[:, 2] >= -1.2) & (local_cloud[:, 2] <= 3.5)
    )
    pts = local_cloud[m]
    if len(pts) < 50:
        return []

    # 2D grid clustering (0.5m cells)
    cell = 0.5
    gx = np.floor(pts[:, 0] / cell).astype(np.int32)
    gy = np.floor(pts[:, 1] / cell).astype(np.int32)
    keys = gx.astype(np.int64) * 100000 + (gy.astype(np.int64) + 50000)
    order = np.argsort(keys)
    keys_s = keys[order]
    pts_s = pts[order]
    splits = np.flatnonzero(np.diff(keys_s)) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(keys_s)]

    lines = []
    used_xy = []
    for l_i, r_i in zip(starts, ends):
        if r_i - l_i < 25:
            continue
        c_pts = pts_s[l_i:r_i]
        z_span = float(c_pts[:, 2].max() - c_pts[:, 2].min())
        if z_span < 1.2:
            continue
        mu = c_pts.mean(axis=0)
        dif = c_pts - mu
        cov = (dif.T @ dif) / len(c_pts)
        eig, vec = np.linalg.eigh(cov)  # ascending: l0 <= l1 <= l2
        v = vec[:, 2]  # principal axis
        if abs(v[2]) < 0.92:
            continue
        # Must be slender (pole-like, not a wide wall): sqrt(l1) <= 0.18m, l2/l1 >= 12
        if np.sqrt(max(eig[1], 0.0)) > 0.18 or (eig[2] / max(eig[1], 1e-9)) < 12.0:
            continue
        if v[2] < 0:
            v = -v
        if any(np.linalg.norm(mu[:2] - u) < 1.0 for u in used_xy):
            continue
        used_xy.append(mu[:2])

        proj = dif @ v
        ps = mu + float(np.percentile(proj, 5)) * v
        pe = mu + float(np.percentile(proj, 95)) * v
        lines.append(dict(source="raw_pole", ltype="vertical", ps=ps, pe=pe, d=v, length=float(np.linalg.norm(pe - ps))))
    return lines


def detect_lsd_lines(img_path: Path, min_len_px: float = 25.0):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.zeros((0, 4)), np.zeros((0, 3)), (0, 0)
    H, W = img.shape
    lsd = cv2.createLineSegmentDetector(0)
    raw_lines = lsd.detect(img)[0]
    if raw_lines is None:
        return np.zeros((0, 4)), np.zeros((0, 3)), (H, W)
    segs = raw_lines.reshape(-1, 4).astype(np.float64)
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    segs = segs[lens >= min_len_px]
    # Homogeneous line equations l = p1 x p2, normalized so sqrt(a^2 + b^2) = 1 (pixel distance!)
    p1 = np.column_stack([segs[:, 0], segs[:, 1], np.ones(len(segs))])
    p2 = np.column_stack([segs[:, 2], segs[:, 3], np.ones(len(segs))])
    l_hom = np.cross(p1, p2)
    ab_norm = np.maximum(np.hypot(l_hom[:, 0], l_hom[:, 1]), 1e-12)
    l_norm = l_hom / ab_norm[:, None]
    return segs, l_norm, (H, W)


def seg_overlap_ratio(p_a: np.ndarray, p_b: np.ndarray, q_a: np.ndarray, q_b: np.ndarray) -> float:
    """1D projection overlap ratio of projected 3D segment (p_a,p_b) onto 2D segment (q_a,q_b)."""
    u = q_b - q_a
    L = float(np.linalg.norm(u))
    if L < 1e-6:
        return 0.0
    u /= L
    t1 = float(np.dot(p_a - q_a, u))
    t2 = float(np.dot(p_b - q_a, u))
    lo, hi = min(t1, t2), max(t1, t2)
    inter = max(0.0, min(hi, L) - max(lo, 0.0))
    return inter / max(min(L, hi - lo), 1e-6)


def analyze_seq(seq: str):
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=G64_PATTERN,
        only64=True, allow_clock_difference=False, lag=10,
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
    R_he = X_he[:3, :3]
    X_gt = d.xgt
    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]
    K = load_kitti_K2(seq)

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
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"

    # Extract MultiWin anchors (cap at 8 evenly spaced windows for speed)
    win_specs = []
    for k, (a, b) in enumerate(part.intervals):
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            win_specs.append((k, max(sa, smid - 40), min(sb, smid + 41), float(fit_he.scales[k])))

    n_vis_by_src = {"balm2_inter": 0, "raw_pole": 0}
    n_vis_by_type = {"vertical": 0, "transverse": 0, "longitudinal": 0}
    n_inlier_5px = 0
    n_inlier_10px = 0
    inlier_by_type = {"vertical": 0, "transverse": 0, "longitudinal": 0}
    vp_pass_ratios = []
    cands_20px, cands_50px = [], []
    inlier_px_errs = []

    # Translation Fisher Information H_t (for 1px image noise: J_t = (1/Z_c) * ... -> use exact point-to-line Jacobian!)
    H_t = np.zeros((3, 3), dtype=np.float64)
    H_t_pole_only = np.zeros((3, 3), dtype=np.float64)

    sin_5deg = np.sin(np.radians(5.0))

    for k, ws, we, s_k in win_specs:
        it = extract_window_item(seq, k, ws, we, s_k, d, T_glim, lidar_dir, frame_to_img, tracks)
        af = it["anchor_frame"]
        local_cloud = build_local_lidar_cloud(lidar_dir, T_glim, af, half_win=4)
        lines_3d = extract_balm2_plane_intersections(it, local_cloud) + extract_vertical_poles(local_cloud)

        segs_2d, l_norm, (H_img, W_img) = detect_lsd_lines(img_dir / f"{af:06d}.png", min_len_px=25.0)
        if len(segs_2d) == 0 or len(lines_3d) == 0:
            continue

        # Precompute ||K^T l_i|| for VP direction error
        KT_l = l_norm @ K  # (M, 3) since (K^T l)^T = l^T K
        KT_l_norm = np.maximum(np.linalg.norm(KT_l, axis=1), 1e-12)

        for l3 in lines_3d:
            # Project endpoints with X_gt
            ps_c = R_gt @ l3["ps"] + t_gt
            pe_c = R_gt @ l3["pe"] + t_gt
            if ps_c[2] <= 1.0 or pe_c[2] <= 1.0:
                continue
            us = (K @ ps_c); us = us[:2] / us[2]
            ue = (K @ pe_c); ue = ue[:2] / ue[2]
            if not ((0 <= us[0] < W_img and 0 <= us[1] < H_img) or (0 <= ue[0] < W_img and 0 <= ue[1] < H_img)):
                continue

            n_vis_by_src[l3["source"]] += 1
            n_vis_by_type[l3["ltype"]] += 1

            # 1. VP direction filter using R_he (100% translation-free!)
            vp_hat = K @ (R_he @ l3["d"])  # (3,)
            e_dir = np.abs(l_norm @ vp_hat) / KT_l_norm
            vp_ok = e_dir <= sin_5deg
            vp_pass_ratios.append(float(np.mean(vp_ok)))
            if not np.any(vp_ok):
                cands_20px.append(0)
                cands_50px.append(0)
                continue

            # 2. Pixel distance of projected endpoints (us, ue) to VP-consistent 2D lines + overlap
            idx_vp = np.flatnonzero(vp_ok)
            l_vp = l_norm[idx_vp]
            s_vp = segs_2d[idx_vp]
            d_s = np.abs(l_vp[:, 0] * us[0] + l_vp[:, 1] * us[1] + l_vp[:, 2])
            d_e = np.abs(l_vp[:, 0] * ue[0] + l_vp[:, 1] * ue[1] + l_vp[:, 2])
            d_mean = 0.5 * (d_s + d_e)

            ov = np.array([seg_overlap_ratio(us, ue, s_vp[m, :2], s_vp[m, 2:4]) for m in range(len(idx_vp))])
            valid_ov = ov >= 0.25

            cands_20px.append(int(np.sum(valid_ov & (d_mean <= 20.0))))
            cands_50px.append(int(np.sum(valid_ov & (d_mean <= 50.0))))

            if np.any(valid_ov):
                best_j = int(np.argmin(np.where(valid_ov, d_mean, 1e9)))
                best_err = float(d_mean[best_j])
                if best_err <= 10.0:
                    n_inlier_10px += 1
                    if best_err <= 5.0:
                        n_inlier_5px += 1
                        inlier_by_type[l3["ltype"]] += 1
                        inlier_px_errs.append(best_err)

                        # Exact pixel residual Jacobian wrt t_X (for 1px noise):
                        # r(t) = l_norm^T [fx*Xc/Zc + cx, fy*Yc/Zc + cy, 1]
                        # dr/dP_c = [l_a*fx/Zc, l_b*fy/Zc, -(l_a*fx*Xc + l_b*fy*Yc)/Zc^2]
                        la, lb = l_vp[best_j, 0], l_vp[best_j, 1]
                        fx, fy = K[0, 0], K[1, 1]
                        for pc_end in (ps_c, pe_c):
                            Xc, Yc, Zc = pc_end
                            J_t = np.array([la * fx / Zc, lb * fy / Zc, -(la * fx * Xc + lb * fy * Yc) / (Zc**2)])
                            H_t += np.outer(J_t, J_t)
                            if l3["source"] == "raw_pole":
                                H_t_pole_only += np.outer(J_t, J_t)

    n_vis_tot = sum(n_vis_by_src.values())
    # Theoretical 1-sigma std (in cm) for 1px line detection noise (and 2px realistic noise -> x2)
    def fisher_sigmas_cm(H):
        if np.linalg.cond(H) > 1e10 or np.min(np.linalg.eigvalsh(H)) < 1e-6:
            return [None, None, None]
        cov = np.linalg.inv(H)
        return [round(float(np.sqrt(max(cov[i, i], 0.0)) * 100.0), 2) for i in range(3)]

    sig_all = fisher_sigmas_cm(H_t)
    sig_pole = fisher_sigmas_cm(H_t_pole_only)

    res = dict(
        n_windows=len(win_specs),
        n_vis_tot=n_vis_tot,
        n_vis_by_src=n_vis_by_src,
        n_vis_by_type=n_vis_by_type,
        vp_filter_keep_pct=round(float(np.mean(vp_pass_ratios) * 100.0), 1) if vp_pass_ratios else 0.0,
        n_inlier_5px=n_inlier_5px,
        n_inlier_10px=n_inlier_10px,
        inlier_rate_5px_pct=round(100.0 * n_inlier_5px / max(n_vis_tot, 1), 1),
        inlier_by_type=inlier_by_type,
        med_inlier_px=round(float(np.median(inlier_px_errs)), 2) if inlier_px_errs else None,
        avg_cands_20px=round(float(np.mean(cands_20px)), 2) if cands_20px else 0.0,
        avg_cands_50px=round(float(np.mean(cands_50px)), 2) if cands_50px else 0.0,
        fisher_1px_sigma_xyz_cm=sig_all,
        fisher_pole_only_1px_sigma_xyz_cm=sig_pole,
    )
    print(f"\n=== KITTI {seq} (win={len(win_specs)}) ===")
    print(f"  Visible 3D lines: {n_vis_tot} | src={n_vis_by_src} | type={n_vis_by_type}")
    print(f"  VP filter (<=5deg, R_he): keeps {res['vp_filter_keep_pct']}% of LSD lines (rejects {100-res['vp_filter_keep_pct']:.1f}%)")
    print(f"  GT Inliers: <=5px: {n_inlier_5px} ({res['inlier_rate_5px_pct']}%, med={res['med_inlier_px']}px) | <=10px: {n_inlier_10px} | by_type={inlier_by_type}")
    print(f"  Ambiguity (VP-consistent 2D cands w/ overlap): within 20px={res['avg_cands_20px']}, within 50px={res['avg_cands_50px']}")
    print(f"  Theoretical 1px Fisher std (tx,ty,tz) [cm]: ALL={sig_all} | POLE_ONLY={sig_pole}", flush=True)
    return res


def main():
    out_dir = ROOT / "outputs" / "diag_vp_line_feasibility_20261218"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for seq in ("01", "03", "04", "07"):
        summary[seq] = analyze_seq(seq)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
