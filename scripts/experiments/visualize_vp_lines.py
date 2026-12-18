#!/usr/bin/env python3
"""Save visual overlay PNGs of 2D LSD lines + projected 3D LiDAR lines (BALM2 intersections & poles)
and VP-guided matches at X = X_gt for KITTI 01, 03, 04, 07.

Outputs saved to: outputs/vis_vp_lines_20261218/
  - {seq}_f{frame:06d}_overlay.png
  - {seq}_f{frame:06d}_3d_lines.ply  (for CloudCompare inspection)
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from diagnose_vp_line_feasibility import (
    build_local_lidar_cloud,
    detect_lsd_lines,
    extract_balm2_plane_intersections,
    extract_vertical_poles,
    load_kitti_K2,
    seg_overlap_ratio,
)
from eval_improvements_64ch import exact_within_dp_partition
from eval_subwindow_multi_seq import extract_window_item
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.io.colmap import load_registered_images
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def save_lines_ply(path: Path, lines_3d: list[dict], samples_per_line: int = 25) -> None:
    """Export 3D line segments as colored point samples for CloudCompare (Cyan=BALM2 inter, Magenta=Pole)."""
    rows = []
    for l3 in lines_3d:
        r, g, b = (0, 220, 255) if l3["source"] == "balm2_inter" else (255, 60, 220)
        for t in np.linspace(0.0, 1.0, samples_per_line):
            p = (1.0 - t) * l3["ps"] + t * l3["pe"]
            rows.append(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {r} {g} {b}")
    header = [
        "ply", "format ascii 1.0", f"element vertex {len(rows)}",
        "property float x", "property float y", "property float z",
        "property uchar red", "property uchar green", "property uchar blue",
        "end_header",
    ]
    path.write_text("\n".join(header + rows) + "\n", encoding="utf-8")


def render_seq(seq: str, out_dir: Path, max_frames: int = 3) -> list[Path]:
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
    R_he = fit_he.T_camera_lidar[:3, :3]
    R_gt, t_gt = d.xgt[:3, :3], d.xgt[:3, 3]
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

    # Pick up to max_frames evenly spaced segment anchors
    segs = list(enumerate(part.intervals))
    pick_idx = np.linspace(0, len(segs) - 1, min(max_frames, len(segs))).round().astype(int)
    sin_5deg = np.sin(np.radians(5.0))
    saved = []

    for si in sorted(set(pick_idx.tolist())):
        k, (a, b) = segs[si]
        mid = (a + b) // 2
        ws, we = max(a, mid - 40), min(b, mid + 41)
        it = extract_window_item(seq, k, ws, we, float(fit_he.scales[k]), d, T_glim, lidar_dir, frame_to_img, tracks)
        af = it["anchor_frame"]
        local_cloud = build_local_lidar_cloud(lidar_dir, T_glim, af, half_win=4)
        lines_3d = extract_balm2_plane_intersections(it, local_cloud) + extract_vertical_poles(local_cloud)

        img_path = img_dir / f"{af:06d}.png"
        vis = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        H_img, W_img = vis.shape[:2]
        segs_2d, l_norm, _ = detect_lsd_lines(img_path, min_len_px=25.0)
        KT_l_norm = np.maximum(np.linalg.norm(l_norm @ K, axis=1), 1e-12) if len(segs_2d) else np.zeros(0)

        # 1. Draw all 2D LSD lines in faint gray
        for s in segs_2d:
            cv2.line(vis, (int(round(s[0])), int(round(s[1]))), (int(round(s[2])), int(round(s[3]))), (170, 170, 170), 1, cv2.LINE_AA)

        n_vis, n_match = 0, 0
        for l3 in lines_3d:
            ps_c = R_gt @ l3["ps"] + t_gt
            pe_c = R_gt @ l3["pe"] + t_gt
            if ps_c[2] <= 1.5 or pe_c[2] <= 1.5:
                continue
            us = K @ ps_c; us = us[:2] / us[2]
            ue = K @ pe_c; ue = ue[:2] / ue[2]
            if not ((0 <= us[0] < W_img and 0 <= us[1] < H_img) or (0 <= ue[0] < W_img and 0 <= ue[1] < H_img)):
                continue
            n_vis += 1

            matched_seg = None
            matched_err = None
            if len(segs_2d) > 0:
                vp_hat = K @ (R_he @ l3["d"])
                e_dir = np.abs(l_norm @ vp_hat) / KT_l_norm
                idx_vp = np.flatnonzero(e_dir <= sin_5deg)
                if len(idx_vp) > 0:
                    l_vp = l_norm[idx_vp]
                    s_vp = segs_2d[idx_vp]
                    d_mean = 0.5 * (
                        np.abs(l_vp[:, 0] * us[0] + l_vp[:, 1] * us[1] + l_vp[:, 2])
                        + np.abs(l_vp[:, 0] * ue[0] + l_vp[:, 1] * ue[1] + l_vp[:, 2])
                    )
                    best_err = 1e9
                    for m in np.flatnonzero(d_mean <= 8.0):
                        if seg_overlap_ratio(us, ue, s_vp[m, :2], s_vp[m, 2:4]) >= 0.25 and d_mean[m] < best_err:
                            best_err = float(d_mean[m])
                            matched_seg = s_vp[m]
                            matched_err = best_err

            p1 = (int(round(us[0])), int(round(us[1])))
            p2 = (int(round(ue[0])), int(round(ue[1])))
            if matched_seg is not None:
                n_match += 1
                # Matched 2D LSD line in RED
                cv2.line(vis, (int(round(matched_seg[0])), int(round(matched_seg[1]))),
                         (int(round(matched_seg[2])), int(round(matched_seg[3]))), (0, 0, 255), 3, cv2.LINE_AA)
                # Matched projected 3D LiDAR line in GREEN
                cv2.line(vis, p1, p2, (0, 255, 0), 2, cv2.LINE_AA)
                tag = f"{'I' if l3['source']=='balm2_inter' else 'P'}:{matched_err:.1f}px"
                mx, my = int(round(0.5 * (us[0] + ue[0]))), int(round(0.5 * (us[1] + ue[1])))
                cv2.putText(vis, tag, (max(5, mx + 3), max(15, my)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA)
            else:
                # Unmatched projected 3D LiDAR line in YELLOW (Pole) or CYAN (BALM2 inter)
                col = (255, 220, 0) if l3["source"] == "balm2_inter" else (0, 230, 255)
                cv2.line(vis, p1, p2, col, 2, cv2.LINE_AA)

        # Legend bar
        cv2.rectangle(vis, (0, 0), (W_img, 28), (20, 20, 20), -1)
        legend = (
            f"KITTI {seq} f={af:06d} | Gray=LSD({len(segs_2d)}) | "
            f"Green=Matched3D({n_match}/{n_vis}) Red=Matched2D | Yellow=UnmatchedPole Cyan=UnmatchedInter"
        )
        cv2.putText(vis, legend, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)

        out_png = out_dir / f"kitti{seq}_f{af:06d}_overlay.png"
        out_ply = out_dir / f"kitti{seq}_f{af:06d}_3d_lines.ply"
        cv2.imwrite(str(out_png), vis)
        save_lines_ply(out_ply, lines_3d)
        saved.append(out_png)
        print(f"  Saved {out_png.name} (matched {n_match}/{n_vis}, LSD={len(segs_2d)})", flush=True)
    return saved


def main():
    out_dir = ROOT / "outputs" / "vis_vp_lines_20261218"
    out_dir.mkdir(parents=True, exist_ok=True)
    for seq in ("01", "03", "04", "07"):
        print(f"\n=== Visualizing KITTI {seq} ===", flush=True)
        render_seq(seq, out_dir, max_frames=3 if seq != "04" else 2)
    print(f"\nAll visualizations saved -> {out_dir}")


if __name__ == "__main__":
    main()
