#!/usr/bin/env python3
"""Diagnostic: Check how accurately PyCOLMAP SfM 3D points (scaled by 2_t0_effDP_BASE segment scales)
land on BALM2 converged LiDAR planes under GT Extrinsic vs HE Extrinsic.

Also exports CloudCompare PLYs in the exact same anchor LiDAR frame as points_planes_only_colored.ply.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar
from spade_calib.io.colmap import load_registered_images
from spade_calib.io.kitti import frame_id_from_name

KITTI = Path("/media/myungw00/256GB_SSD/kitti")
CALIB_PATH = KITTI / "data_odometry_calib/sequences/07/calib.txt"
SFM_DIR = Path("/home/myungw00/PROJECT/pycolmap/output_kitti07_ov5/sparse/0")
PLANES_DIR = ROOT / "outputs/balm2_planes_pilot_20261217"
EFFDP_SUMMARY = ROOT / "outputs/effdp_64_vs_gt_20261217/summary.json"

# KITTI 07 2_t0_effDP_BASE boundaries: [0, 120, 220, 320, 420, 760, 920, 1091]
PILOT_SEGMENTS = [
    ("seg0", 0, 0, 120, 60),
    ("seg2", 2, 220, 320, 270),
    ("seg6", 6, 920, 1091, 1006),
]


def load_planes_anchor_csv(path: Path):
    rows = list(csv.DictReader(path.open("r", encoding="utf-8")))
    c = np.array([[float(r["cx"]), float(r["cy"]), float(r["cz"])] for r in rows], dtype=np.float64)
    n = np.array([[float(r["nx"]), float(r["ny"]), float(r["nz"])] for r in rows], dtype=np.float64)
    lbl = np.array([r["label"] for r in rows])
    return c, n, lbl


def write_binary_rgb_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    n = len(xyz)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    buf = np.empty(n, dtype=dtype)
    buf["x"] = xyz[:, 0].astype(np.float32)
    buf["y"] = xyz[:, 1].astype(np.float32)
    buf["z"] = xyz[:, 2].astype(np.float32)
    buf["r"] = rgb[:, 0]
    buf["g"] = rgb[:, 1]
    buf["b"] = rgb[:, 2]
    with path.open("wb") as f:
        f.write(header)
        buf.tofile(f)


def eval_sfm_on_planes(pts_lidar: np.ndarray, c: np.ndarray, n: np.ndarray, lbl: np.ndarray, max_dist: float = 1.8):
    tree = cKDTree(c)
    dists, nn = tree.query(pts_lidar, k=1, workers=-1)
    # Signed point-to-plane distance: n . (p - c)
    signed = np.einsum("ij,ij->i", pts_lidar - c[nn], n[nn])
    abs_d = np.abs(signed)
    valid = dists <= max_dist

    nn_lbl = lbl[nn]
    nn_n = n[nn]
    groups = {
        "all_planes": valid & (nn_lbl != ""),
        "ground": valid & (nn_lbl == "ground"),
        "wall_all": valid & (nn_lbl == "wall"),
        "wall_X": valid & (nn_lbl == "wall") & (np.abs(nn_n[:, 0]) >= np.abs(nn_n[:, 1])),
        "wall_Y": valid & (nn_lbl == "wall") & (np.abs(nn_n[:, 0]) < np.abs(nn_n[:, 1])),
        "other": valid & (nn_lbl == "other"),
    }
    stats = {}
    for gname, m in groups.items():
        if not np.any(m):
            stats[gname] = dict(n=0)
            continue
        sd = signed[m]
        ad = abs_d[m]
        inlier_20 = float(np.mean(ad <= 0.20) * 100.0)
        inlier_10 = float(np.mean(ad <= 0.10) * 100.0)
        stats[gname] = dict(
            n=int(m.sum()),
            abs_med_cm=float(np.median(ad) * 100.0),
            abs_p75_cm=float(np.percentile(ad, 75) * 100.0),
            signed_med_cm=float(np.median(sd) * 100.0),
            signed_mean_cm=float(np.mean(sd) * 100.0),
            rmse_inlier50_cm=float(np.sqrt(np.mean(ad[ad <= 0.50] ** 2)) * 100.0) if np.any(ad <= 0.50) else float("nan"),
            pct_le_10cm=inlier_10,
            pct_le_20cm=inlier_20,
        )
    return stats, valid, abs_d


def main():
    eff = json.loads(EFFDP_SUMMARY.read_text())["07"]["new_64_fixed64"]
    scales = eff["multi_scales"]

    # Also recover HE X from eval_improvements_64ch or refit quickly using GT_X + multi_xyz
    X_gt = kitti_gt_camera_lidar(CALIB_PATH, 2)
    T_lc_gt = np.linalg.inv(X_gt)

    # Load COLMAP registered images & points3D
    imgs = load_registered_images(SFM_DIR / "images.bin")
    frame_to_img = {}
    imgid_to_frame = {}
    for _, rec in imgs.items():
        fid = frame_id_from_name(rec.name)
        q = np.asarray(rec.qvec_wxyz, dtype=np.float64)
        R_cw = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        t_cw = np.asarray(rec.tvec, dtype=np.float64)
        frame_to_img[fid] = (rec.image_id, R_cw, t_cw)
        imgid_to_frame[rec.image_id] = fid

    print("Loading COLMAP points3D.bin ...")
    tracks = list(read_sparse_tracks(SFM_DIR / "points3D.bin"))
    print(f"Loaded {len(tracks):,d} sparse 3D points.")

    # Also build HE extrinsic X_he by adding known error? Better: fit exact 2_t0_effDP_BASE X_he!
    import compare_kitti_he as cmp_he
    import run_scale_weighting_final as w
    from types import SimpleNamespace as NS
    from spade_calib.selection.scale_segmentation import ScalePartition, estimate_pair_scales

    cmp_args = NS(
        archive="outputs/scale_glim64_all", kitti=KITTI,
        sfm=None, g16=None, g64="~/PROJECT/glim/batch64_times/result_kitti{seq}_64/odom_lidar.txt",
        only64=True, allow_clock_difference=False, lag=10,
    )
    d = cmp_he.inputs(cmp_args, "07")
    p64 = d.pairs["64"]
    X0_t0 = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0[:3, 3] = 0.0
    part = ScalePartition(tuple(eff["boundaries"]))
    ev = estimate_pair_scales(p64, X0_t0, d.ss)
    mask = ev.valid & (part.groups(p64) >= 0)
    fit_he, _, _, _, _ = w.model(p64, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    X_he = fit_he.T_camera_lidar
    T_lc_he = np.linalg.inv(X_he)

    summary = {}
    for seg_name, seg_idx, start_f, stop_f, anchor_f in PILOT_SEGMENTS:
        s_k = float(scales[seg_idx])
        _, R_cw_anc, t_cw_anc = frame_to_img[anchor_f]
        seg_img_ids = {frame_to_img[f][0] for f in range(start_f, stop_f) if f in frame_to_img}

        # Filter SfM points observed in >=2 frames of this segment, track_len >= 3, reproj <= 2.0 px
        pts_cam = []
        for tr in tracks:
            if len(tr.image_ids) < 3 or tr.error_px > 2.0:
                continue
            seg_obs = sum(1 for iid in tr.image_ids if iid in seg_img_ids)
            if seg_obs < 2:
                continue
            p_c = s_k * (R_cw_anc @ tr.xyz + t_cw_anc)
            # Keep points within 65m of anchor camera
            if 0.5 <= np.linalg.norm(p_c) <= 65.0:
                pts_cam.append(p_c)
        pts_cam = np.asarray(pts_cam, dtype=np.float64)

        pts_l_gt = pts_cam @ T_lc_gt[:3, :3].T + T_lc_gt[:3, 3]
        pts_l_he = pts_cam @ T_lc_he[:3, :3].T + T_lc_he[:3, 3]

        c, n, lbl = load_planes_anchor_csv(PLANES_DIR / seg_name / "planes_anchor.csv")
        st_gt, val_gt, ad_gt = eval_sfm_on_planes(pts_l_gt, c, n, lbl)
        st_he, val_he, ad_he = eval_sfm_on_planes(pts_l_he, c, n, lbl)

        # Save CloudCompare PLYs:
        # 1) sfm_gtX_magenta.ply (bright magenta so it pops against green/red/blue LiDAR planes!)
        # 2) sfm_gtX_err_heatmap.ply (green <=10cm, yellow 10-25cm, red >25cm)
        seg_dir = PLANES_DIR / seg_name
        mag = np.tile(np.array([255, 0, 255], dtype=np.uint8), (len(pts_l_gt), 1))
        write_binary_rgb_ply(seg_dir / "sfm_gtX_magenta.ply", pts_l_gt, mag)

        heat = np.full((len(pts_l_gt), 3), [180, 180, 180], dtype=np.uint8)
        heat[val_gt & (ad_gt <= 0.10)] = [0, 255, 255]      # cyan: <= 10cm
        heat[val_gt & (ad_gt > 0.10) & (ad_gt <= 0.25)] = [255, 255, 0]  # yellow: 10-25cm
        heat[val_gt & (ad_gt > 0.25)] = [255, 50, 200]      # pink/red: > 25cm
        write_binary_rgb_ply(seg_dir / "sfm_gtX_err_heatmap.ply", pts_l_gt, heat)

        cya = np.tile(np.array([255, 165, 0], dtype=np.uint8), (len(pts_l_he), 1))
        write_binary_rgb_ply(seg_dir / "sfm_heX_orange.ply", pts_l_he, cya)

        print(f"\n==================== {seg_name} (anc={anchor_f}, scale={s_k:.3f}, SfM pts={len(pts_cam):,d}) ====================")
        print(f"  {'Group':11s} | {'GT_X n':>6s} | {'GT med':>7s} | {'GT sgn':>7s} | {'GT<=10c':>7s} | {'GT<=20c':>7s} || {'HE med':>7s} | {'HE sgn':>7s} | {'HE<=20c':>7s}")
        print("  " + "-" * 92)
        for gname in ("all_planes", "ground", "wall_all", "wall_X", "wall_Y", "other"):
            sg = st_gt[gname]
            sh = st_he[gname]
            if sg["n"] == 0:
                continue
            print(
                f"  {gname:11s} | {sg['n']:6d} | {sg['abs_med_cm']:6.2f}c | {sg['signed_med_cm']:+6.2f}c | "
                f"{sg['pct_le_10cm']:6.1f}% | {sg['pct_le_20cm']:6.1f}% || "
                f"{sh['abs_med_cm']:6.2f}c | {sh['signed_med_cm']:+6.2f}c | {sh['pct_le_20cm']:6.1f}%"
            )

        summary[seg_name] = dict(scale=s_k, n_sfm=len(pts_cam), gt_X=st_gt, he_X=st_he)

    (PLANES_DIR / "sfm_on_planes_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved summary & SfM PLYs to {PLANES_DIR}")


if __name__ == "__main__":
    main()
