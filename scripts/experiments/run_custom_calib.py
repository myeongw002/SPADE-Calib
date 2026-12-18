#!/usr/bin/env python3
"""100% GT-Free Custom Dataset Calibration Pipeline (R3_DT_AngOOB + VLP-16 Post-BALM Deskew):
  - Dataset: rosbag2_2026_10_08-15_05_54 (VLP-16 raw PCD + FULL_OPENCV 1280x720 + PyCOLMAP + GLIM)
  - Pipeline:
      0. Timestamp sync (COLMAP images + GLIM traj_lidar.txt + raw VLP-16 PCD + JPG, <5ms)
      1. Multi-Scale Hand-Eye (2_t0_effDP_BASE, lag=15 for ~1m/s motion)
      2. Subwindow BALM2 with Two-Pass Deskew:
           Pass 1: Pre-BALM continuous SE(3) deskew using GLIM poses -> BALM2 pose refinement
           Pass 2: Post-BALM continuous SE(3) deskew using BALM2 poses -> BALM2 plane extraction
      3. R_he-based 1D Ground-Offset Pre-alignment (HE_GndPre)
      4. Two-Stage C3 + Shared M3 (adaptive ground z-band) + Fine 6-DoF Schur DegGuard (eig_thresh=1.0)
      5. JointSat_Guarded (3D P2Plane + 2D PBA_LiDARPose using undistorted FULL_OPENCV rays)
      6. Stage-2 2D DT Refinement (R3: within-ring angular adjacency + OOB penalty on undistorted images)
      7. Quantitative GT-free metrics + Perturbation Stability (d_sol) + Visual Projection Overlays
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import struct
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import run_scale_weighting_final as w
from eval_c3_degguard_all11 import get_git_commit, solve_dt_rfixed, solve_p2plane_twostage_degguard
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_improvements_64ch import exact_within_dp_partition
from eval_normal_c2f_calib import attach_sfm_normals
from eval_p1_ablation_all11 import solve_dt_refine_v2
from eval_pbacalib_rayplane import solve_pbacalib
from balm2_wrapper import BALM2Settings, run_balm2, transform_and_classify_planes
from spade_calib.handeye.solver import HandEyeSettings
from spade_calib.io.kitti import MatchedTrajectories
from spade_calib.selection.scale_segmentation import ScaleSegmentationSettings, build_frame_lag_pairs, estimate_pair_scales

SFM_DIR = Path("/home/myungw00/PROJECT/pycolmap/output/merged_refined")
GLIM_TRAJ = Path("/home/myungw00/PROJECT/glim/result_15_05_54/traj_lidar.txt")
PCD_DIR = Path("/media/myungw00/asd/extracted/rosbag2_2026_10_08-15_05_54/points/velodyne_points")
IMG_DIR = Path("/media/myungw00/asd/extracted/rosbag2_2026_10_08-15_05_54/matched_images")
OUT_DIR = ROOT / "outputs" / "custom_15_05_54_20261218"

VLP16_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("ring", "<u2"), ("time", "<f4")])


def read_colmap_camera(cameras_bin: Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Read FULL_OPENCV (or PINHOLE/OPENCV) camera from COLMAP cameras.bin."""
    MODELS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12}
    with cameras_bin.open("rb") as f:
        _ = struct.unpack("<Q", f.read(8))[0]
        _, mid, W, H = struct.unpack("<iiQQ", f.read(24))
        n_p = MODELS[mid]
        params = np.array(struct.unpack(f"<{n_p}d", f.read(8 * n_p)), dtype=np.float64)
    fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = params[4:] if len(params) > 4 else np.zeros(5, dtype=np.float64)
    return K, dist, int(W), int(H)


def read_colmap_images_fast(images_bin: Path, K: np.ndarray, dist: np.ndarray, keep_2d_stems: set[str] | None = None) -> dict:
    """Fast streaming parse of large COLMAP images.bin; undistorts 2D keypoints for selected stems."""
    images = {}
    with images_bin.open("rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        pt_dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])
        for _ in range(num_images):
            img_id = struct.unpack("<i", f.read(4))[0]
            qvec = struct.unpack("<4d", f.read(32))
            tvec = struct.unpack("<3d", f.read(24))
            _cam_id = struct.unpack("<i", f.read(4))[0]
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8")
            stem = Path(name).stem
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            byte_len = 24 * num_pts2d

            q = np.asarray(qvec, dtype=np.float64)
            R_cw = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            t_cw = np.asarray(tvec, dtype=np.float64)

            if keep_2d_stems is None or stem in keep_2d_stems:
                raw = f.read(byte_len)
                arr = np.frombuffer(raw, dtype=pt_dt)
                valid = arr["pid"] >= 0
                if np.any(valid):
                    xy_raw = np.column_stack([arr["x"][valid], arr["y"][valid]]).astype(np.float64)
                    # Undistort to pinhole pixel coords matching K
                    xy_und = cv2.undistortPoints(xy_raw.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
                    pids = arr["pid"][valid].copy()
                else:
                    xy_und = np.zeros((0, 2), dtype=np.float64)
                    pids = np.zeros(0, dtype=np.int64)
                images[stem] = dict(image_id=img_id, name=name, R_cw=R_cw, t_cw=t_cw, xy=xy_und, pid=pids)
            else:
                f.seek(byte_len, os.SEEK_CUR)
                images[stem] = dict(image_id=img_id, name=name, R_cw=R_cw, t_cw=t_cw, xy=None, pid=None)
    return images


def read_points3d_filtered(points3d_bin: Path, target_img_ids: set[int], min_track_len: int = 4, max_err_px: float = 1.5) -> dict:
    """Fast streaming parse of large COLMAP points3D.bin, keeping only tracks seen in target_img_ids."""
    tracks = {}
    with points3d_bin.open("rb") as f:
        num_pts = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_pts):
            pid = struct.unpack("<Q", f.read(8))[0]
            xyz = struct.unpack("<3d", f.read(24))
            _rgb = f.read(3)
            err = struct.unpack("<d", f.read(8))[0]
            tlen = struct.unpack("<Q", f.read(8))[0]
            raw_t = f.read(8 * tlen)
            if tlen < min_track_len or err > max_err_px:
                continue
            img_ids = np.frombuffer(raw_t, dtype="<i4")[::2]
            if any(int(iid) in target_img_ids for iid in img_ids):
                tracks[int(pid)] = (np.asarray(xyz, dtype=np.float64), img_ids.copy())
    return tracks


def load_glim_traj_with_times(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load GLIM traj_lidar.txt -> (timestamps_sec, T_world_lidar (N,4,4))."""
    data = np.loadtxt(path)
    ts = data[:, 0].astype(np.float64)
    N = len(ts)
    T = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], N, axis=0)
    T[:, :3, :3] = Rotation.from_quat(data[:, 4:8]).as_matrix()
    T[:, :3, 3] = data[:, 1:4]
    return ts, T


def read_vlp16_pcd(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        while True:
            line = f.readline().decode("utf-8", errors="ignore").strip()
            if line.startswith("DATA"):
                break
        buf = f.read()
    arr = np.frombuffer(buf, dtype=VLP16_DTYPE)
    r2 = arr["x"] ** 2 + arr["y"] ** 2 + arr["z"] ** 2
    valid = np.isfinite(arr["x"]) & np.isfinite(arr["y"]) & np.isfinite(arr["z"]) & np.isfinite(arr["time"]) & (r2 > 0.25) & (r2 < 6400.0)
    return arr[valid]


def deskew_scan_se3(
    arr: np.ndarray,
    t_scan: float,
    traj_ts: np.ndarray,
    traj_T: np.ndarray,
) -> np.ndarray:
    """Deskew raw VLP-16 scan to its reference timestamp t_scan using continuous SE(3) interpolation.
    Point time is relative to t_scan (typically [-0.10, 0.0] s).
    """
    pts = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
    rel_t = arr["time"].astype(np.float64)
    # Clamp query times inside trajectory bounds
    t_min, t_max = float(traj_ts[0]), float(traj_ts[-1])
    t_ref = float(np.clip(t_scan, t_min, t_max))
    t_pts = np.clip(t_scan + rel_t, t_min, t_max)

    # Local bracket around [min(t_pts), max(t_pts)] for fast Slerp
    i0 = max(0, int(np.searchsorted(traj_ts, float(t_pts.min()))) - 1)
    i1 = min(len(traj_ts) - 1, int(np.searchsorted(traj_ts, float(t_pts.max()))) + 1)
    if i1 <= i0:
        return pts

    loc_ts = traj_ts[i0 : i1 + 1]
    loc_T = traj_T[i0 : i1 + 1]
    # Ensure strictly increasing timestamps
    keep = np.concatenate([[True], np.diff(loc_ts) > 1e-9])
    loc_ts = loc_ts[keep]
    loc_T = loc_T[keep]
    if len(loc_ts) < 2:
        return pts

    slerp = Slerp(loc_ts, Rotation.from_matrix(loc_T[:, :3, :3]))
    # Reference pose T_ref
    t_ref_c = float(np.clip(t_ref, loc_ts[0], loc_ts[-1]))
    R_ref = slerp([t_ref_c]).as_matrix()[0]
    p_ref = np.array([np.interp(t_ref_c, loc_ts, loc_T[:, k, 3]) for k in range(3)])

    # Quantize point times into 20 bins (5 ms steps) for ultra-fast vectorized SE(3) deskew
    t_pts_c = np.clip(t_pts, loc_ts[0], loc_ts[-1])
    bins = np.linspace(float(t_pts_c.min()), float(t_pts_c.max()), 21)
    if bins[-1] - bins[0] < 1e-5:
        return pts
    b_idx = np.clip(np.searchsorted(bins, t_pts_c) - 1, 0, 19)
    b_mid = 0.5 * (bins[:-1] + bins[1:])
    R_bins = slerp(b_mid).as_matrix()  # (20, 3, 3)
    p_bins = np.column_stack([np.interp(b_mid, loc_ts, loc_T[:, k, 3]) for k in range(3)])  # (20, 3)

    # Transform to reference scan frame: p_deskew = R_ref^T (R_bin p + p_bin - p_ref)
    R_rel = np.einsum("ij,njk->nik", R_ref.T, R_bins)  # (20, 3, 3)
    t_rel = (p_bins - p_ref[None, :]) @ R_ref          # (20, 3)

    out = np.empty_like(pts)
    for b in range(20):
        m = b_idx == b
        if np.any(m):
            out[m] = pts[m] @ R_rel[b].T + t_rel[b]
    return out


def write_bin_scan(pts: np.ndarray, intensity: np.ndarray, path: Path) -> None:
    arr = np.column_stack([pts, intensity]).astype(np.float32)
    arr.tofile(path)


def extract_custom_window_with_post_balm_deskew(
    seg_k: int,
    win_indices: list[int],
    s_k: float,
    synced: list[dict],
    glim_ts: np.ndarray,
    glim_T: np.ndarray,
    images_2d: dict,
    tracks: dict,
    tmp_root: Path,
    max_cam_dist: float = 35.0,
) -> dict | None:
    """Two-pass BALM2 on raw VLP-16 scans:
      Pass 1: GLIM-deskewed scans -> BALM2 pose refinement
      Pass 2: Re-deskew raw scans using BALM2 refined poses -> BALM2 plane extraction!
    """
    if len(win_indices) < 10:
        return None
    anc_local = len(win_indices) // 2
    anc_rec = synced[win_indices[anc_local]]
    anc_stem = anc_rec["stem"]
    if anc_stem not in images_2d or images_2d[anc_stem]["xy"] is None:
        return None

    win_dir = tmp_root / f"win_{seg_k}_{anc_stem}"
    p1_dir = win_dir / "pass1"
    p2_dir = win_dir / "pass2"
    p1_dir.mkdir(parents=True, exist_ok=True)
    p2_dir.mkdir(parents=True, exist_ok=True)

    raw_arrays = []
    scan_ts = []
    init_poses = []
    p1_paths = []
    for loc_i, gidx in enumerate(win_indices):
        rec = synced[gidx]
        arr = read_vlp16_pcd(rec["pcd"])
        raw_arrays.append(arr)
        scan_ts.append(rec["t_sec"])
        init_poses.append(rec["T_wl"])
        pts_d1 = deskew_scan_se3(arr, rec["t_sec"], glim_ts, glim_T)
        bp = p1_dir / f"{loc_i:04d}.bin"
        write_bin_scan(pts_d1, arr["intensity"], bp)
        p1_paths.append(bp)

    init_poses_arr = np.asarray(init_poses, dtype=np.float64)
    scan_ts_arr = np.asarray(scan_ts, dtype=np.float64)

    # Pass 1: BALM2 pose refinement on GLIM-deskewed scans
    res_p1 = run_balm2(p1_paths, init_poses_arr, BALM2Settings(voxel_size=2.0, outer_iters=2))

    # Pass 2: Post-BALM Deskew using BALM2 refined poses -> final plane extraction!
    p2_paths = []
    anc_deskew_pts = None
    for loc_i, arr in enumerate(raw_arrays):
        pts_d2 = deskew_scan_se3(arr, scan_ts[loc_i], scan_ts_arr, res_p1.poses_world_lidar)
        if loc_i == anc_local:
            anc_deskew_pts = pts_d2
        bp = p2_dir / f"{loc_i:04d}.bin"
        write_bin_scan(pts_d2, arr["intensity"], bp)
        p2_paths.append(bp)

    res_p2 = run_balm2(
        p2_paths,
        res_p1.poses_world_lidar,
        BALM2Settings(voxel_size=2.0, outer_iters=1, final_revoxel=True),
    )
    planes = transform_and_classify_planes(res_p2.planes_world, res_p2.poses_world_lidar[anc_local])

    lbl_arr = np.array(planes.labels)
    good_p = (
        (planes.n_scans >= 4)
        & (planes.n_points >= 40)   # VLP-16 is 4x sparser than HDL-64E
        & (planes.thickness_m <= 0.08)
        & (planes.eigenvalues[:, 1] >= 0.04)
        & np.isin(lbl_arr, ["ground", "wall"])
    )
    c_p = planes.centroids[good_p]
    n_p = planes.normals[good_p]
    th_p = planes.thickness_m[good_p]
    lbl_p = lbl_arr[good_p]
    if len(c_p) == 0:
        return None

    grp_p = np.zeros(len(c_p), dtype=np.int64)
    is_wall = lbl_p == "wall"
    is_wx = is_wall & (np.abs(n_p[:, 0]) >= np.abs(n_p[:, 1]))
    is_wy = is_wall & ~is_wx
    grp_p[is_wx] = 1
    grp_p[is_wy] = 2
    for i in range(len(c_p)):
        if grp_p[i] == 0:
            if n_p[i, 2] < 0:
                n_p[i] = -n_p[i]
        else:
            if np.dot(n_p[i], c_p[i]) > 0:
                n_p[i] = -n_p[i]

    # Adaptive raw ground/obstacle 2D trees from POST-BALM deskewed anchor scan
    g_planes = c_p[grp_p == 0]
    g_z_ref = float(np.median(g_planes[:, 2])) if len(g_planes) >= 3 else -1.5
    fwd = (anc_deskew_pts[:, 0] >= 1.5) & (anc_deskew_pts[:, 0] <= 40.0) & (np.abs(anc_deskew_pts[:, 1]) <= 25.0)
    raw_fwd = anc_deskew_pts[fwd]
    raw_g = raw_fwd[(raw_fwd[:, 2] >= g_z_ref - 0.6) & (raw_fwd[:, 2] <= g_z_ref + 0.6)]
    raw_obs = raw_fwd[(raw_fwd[:, 2] >= g_z_ref + 0.05) & (raw_fwd[:, 2] <= g_z_ref + 2.5)]

    # Anchor-frame SfM points + point3D_id for PBA
    anc_img = images_2d[anc_stem]
    R_cw_anc, t_cw_anc = anc_img["R_cw"], anc_img["t_cw"]
    win_img_ids = {images_2d[synced[gidx]["stem"]]["image_id"] for gidx in win_indices if synced[gidx]["stem"] in images_2d}

    pts_c, pts_w_sfm, pts_pid = [], [], []
    for pid, (xyz, img_ids) in tracks.items():
        if sum(1 for iid in img_ids if int(iid) in win_img_ids) < 3:
            continue
        pc = s_k * (R_cw_anc @ xyz + t_cw_anc)
        rng = float(np.linalg.norm(pc))
        if 2.0 <= rng <= max_cam_dist:
            pts_c.append(pc)
            pts_w_sfm.append(1.0 / np.sqrt(1.0 + (rng / 20.0) ** 2))
            pts_pid.append(pid)
    if len(pts_c) < 30:
        return None

    # Map local frame index -> BALM2 pose (indexed by global synced index so PBA uses integer frame_ids!)
    balm_poses = {gidx: res_p2.poses_world_lidar[loc_i] for loc_i, gidx in enumerate(win_indices)}

    return dict(
        seg=seg_k,
        anchor_frame=win_indices[anc_local],
        frame_ids=list(win_indices),
        balm_poses=balm_poses,
        scale=s_k,
        plane_c=c_p,
        plane_n=n_p,
        plane_th=th_p,
        plane_grp=grp_p,
        tree=cKDTree(c_p),
        sfm_c=np.asarray(pts_c, dtype=np.float64),
        sfm_w=np.asarray(pts_w_sfm, dtype=np.float64),
        sfm_pid=np.asarray(pts_pid, dtype=np.int64),
        raw_g_xyz=raw_g,
        raw_g_tree2d=cKDTree(raw_g[:, :2]) if len(raw_g) >= 10 else None,
        raw_obs_xyz=raw_obs,
        raw_obs_tree2d=cKDTree(raw_obs[:, :2]) if len(raw_obs) >= 10 else None,
    )


def extract_custom_dt_frames(
    synced: list[dict],
    glim_ts: np.ndarray,
    glim_T: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    *,
    n_keyframes: int = 24,
    max_pts_per_frame: int = 600,
    max_adj_deg: float = 1.5,
) -> tuple[list[dict], dict]:
    """Extract deskewed VLP-16 within-ring depth-jump silhouettes + undistorted Canny DT maps."""
    n_tot = len(synced)
    fids = sorted(set(np.linspace(20, n_tot - 20, min(n_keyframes, n_tot - 40)).round().astype(int).tolist()))
    cos_thresh = float(np.cos(np.deg2rad(max_adj_deg)))

    dt_frames = []
    n_raw_j = n_ang_j = 0
    for idx in fids:
        rec = synced[idx]
        bgr = cv2.imread(str(rec["img"]))
        if bgr is None:
            continue
        und_bgr = cv2.undistort(bgr, K, dist, None, K)
        gray = cv2.cvtColor(und_bgr, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        blur = cv2.GaussianBlur(gray, (3, 3), 0.8)
        edges = cv2.Canny(blur, 60, 150)
        dt_map = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5).astype(np.float32)
        dt_map = cv2.GaussianBlur(dt_map, (3, 3), 0.7)

        arr = read_vlp16_pcd(rec["pcd"])
        pts_d = deskew_scan_se3(arr, rec["t_sec"], glim_ts, glim_T)
        rings = arr["ring"]
        # Sort by (ring, azimuth) so consecutive points are truly adjacent within each ring
        az = np.arctan2(pts_d[:, 1], pts_d[:, 0])
        order = np.lexsort((az, rings))
        pts_s = pts_d[order]
        rings_s = rings[order]

        rng = np.linalg.norm(pts_s, axis=1)
        unit = pts_s / np.maximum(rng[:, None], 1e-6)
        same_ring = rings_s[:-1] == rings_s[1:]
        dr = np.abs(np.diff(rng))
        cos_ang = np.einsum("ij,ij->i", unit[:-1], unit[1:])

        raw_j = same_ring & (dr > 0.6)
        ang_j = raw_j & (cos_ang >= cos_thresh)
        n_raw_j += int(np.sum(raw_j))
        n_ang_j += int(np.sum(ang_j))

        j_idx = np.flatnonzero(ang_j)
        if len(j_idx) == 0:
            continue
        fg_idx = np.unique(np.where(rng[j_idx] < rng[j_idx + 1], j_idx, j_idx + 1))
        pts_fg = pts_s[fg_idx]
        m = (pts_fg[:, 0] >= 2.0) & (pts_fg[:, 0] <= 28.0) & (np.abs(pts_fg[:, 1]) <= 18.0) & (pts_fg[:, 2] >= -1.4)
        pts_fg = pts_fg[m]
        if len(pts_fg) < 20:
            continue
        if len(pts_fg) > max_pts_per_frame:
            sub = np.linspace(0, len(pts_fg) - 1, max_pts_per_frame).round().astype(int)
            pts_fg = pts_fg[sub]
        dt_frames.append(dict(frame=idx, stem=rec["stem"], pts=pts_fg, pts_all=pts_s, dt=dt_map, und_bgr=und_bgr, H=H, W=W))

    stats = {
        "n_keyframes": len(dt_frames),
        "n_raw_jumps": n_raw_j,
        "n_ang_kept": n_ang_j,
        "ang_kept_ratio": round(float(n_ang_j / max(n_raw_j, 1)), 4),
    }
    return dt_frames, stats


def save_projection_overlay(df: dict, K: np.ndarray, stages: list[tuple[str, np.ndarray]], out_path: Path) -> None:
    """Save 2x2 LiDAR-on-undistorted-image overlay panel for visual verification."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    H, W = df["H"], df["W"]
    pts = df["pts_all"]
    panels = []
    for title, X in stages:
        canvas = df["und_bgr"].copy()
        pc = pts @ X[:3, :3].T + X[:3, 3]
        ok = (pc[:, 2] >= 1.5) & (pc[:, 2] <= 30.0)
        pc = pc[ok]
        u = (fx * pc[:, 0] / pc[:, 2] + cx).round().astype(np.int32)
        v = (fy * pc[:, 1] / pc[:, 2] + cy).round().astype(np.int32)
        in_b = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v, z = u[in_b], v[in_b], pc[in_b, 2]
        # Depth colormap (TURBO)
        z_norm = np.clip((z - 2.0) / 22.0, 0.0, 1.0)
        colors = cv2.applyColorMap((z_norm * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
        for ui, vi, ci in zip(u, v, colors):
            cv2.circle(canvas, (int(ui), int(vi)), 2, (int(ci[0]), int(ci[1]), int(ci[2])), -1)
        t_v = X[:3, 3]
        eul = Rotation.from_matrix(X[:3, :3]).as_euler("xyz", degrees=True)
        cv2.rectangle(canvas, (0, 0), (W, 42), (0, 0, 0), -1)
        cv2.putText(
            canvas,
            f"{title} | t=({t_v[0]:+.3f},{t_v[1]:+.3f},{t_v[2]:+.3f})m | r=({eul[0]:+.2f},{eul[1]:+.2f},{eul[2]:+.2f})deg",
            (12, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        panels.append(cv2.resize(canvas, (640, 360)))
    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:4])])
    cv2.imwrite(str(out_path), grid)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "vis").mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading camera intrinsics, GLIM trajectory, and syncing timestamps...", flush=True)
    K, dist, W, H = read_colmap_camera(SFM_DIR / "cameras.bin")
    glim_ts, glim_T = load_glim_traj_with_times(GLIM_TRAJ)

    # First pass: read camera_poses.csv for fast timestamp sync (avoiding 2D load for unused frames)
    cam_poses = {}
    with (SFM_DIR / "camera_poses.csv").open() as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 10:
                continue
            stem = Path(parts[1]).stem
            qw, qx, qy, qz = map(float, parts[3:7])
            tx, ty, tz = map(float, parts[7:10])
            R_cw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            t_cw = np.array([tx, ty, tz], dtype=np.float64)
            T_wc = np.eye(4, dtype=np.float64)
            T_wc[:3, :3] = R_cw.T
            T_wc[:3, 3] = -R_cw.T @ t_cw
            cam_poses[stem] = T_wc

    pcds = sorted(PCD_DIR.glob("*.pcd"))
    synced = []
    for pcd_p in pcds:
        stem = pcd_p.stem
        img_p = IMG_DIR / f"{stem}.jpg"
        if stem not in cam_poses or not img_p.is_file():
            continue
        t_sec = int(stem) * 1e-9
        j = int(np.searchsorted(glim_ts, t_sec))
        best_j = min(
            [c for c in (j - 1, j) if 0 <= c < len(glim_ts)],
            key=lambda c: abs(glim_ts[c] - t_sec),
        )
        if abs(glim_ts[best_j] - t_sec) > 0.005:
            continue
        synced.append(
            dict(
                stem=stem,
                t_sec=t_sec,
                pcd=pcd_p,
                img=img_p,
                T_wc=cam_poses[stem],
                T_wl=glim_T[best_j],
            )
        )
    n_frames = len(synced)
    print(f"  Synced frames: {n_frames} (elapsed {time.time()-t0:.1f}s)", flush=True)

    # 2. Multi-Scale Hand-Eye (2_t0_effDP_BASE)
    print("[2/6] Running Multi-Scale Hand-Eye (exact_within_dp + eff_BIC)...", flush=True)
    samples = MatchedTrajectories(
        timestamps_ns=np.array([int(r["stem"]) for r in synced], dtype=np.int64),
        image_names=tuple(f"{r['stem']}.jpg" for r in synced),
        lidar_R_world=np.asarray([r["T_wl"][:3, :3] for r in synced], dtype=np.float64),
        lidar_t_world_m=np.asarray([r["T_wl"][:3, 3] for r in synced], dtype=np.float64),
        camera_R_world_sfm=np.asarray([r["T_wc"][:3, :3] for r in synced], dtype=np.float64),
        camera_t_world_sfm=np.asarray([r["T_wc"][:3, 3] for r in synced], dtype=np.float64),
        total_registered=len(cam_poses),
        discarded_outside_glim=len(cam_poses) - n_frames,
    )
    lag = 15
    pairs = build_frame_lag_pairs(samples, lag=lag)
    hs = HandEyeSettings()
    ss = ScaleSegmentationSettings()
    max_k_cap = max(12, n_frames // 200)

    X0_nat = np.array(w.fit_full_trajectory(samples, hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy(); X0_t0[:3, 3] = 0.0
    part, _ = exact_within_dp_partition(pairs, n_frames, X0_t0, ss, lag=lag, max_k_cap=max_k_cap, use_eff_bic=True)
    ev = estimate_pair_scales(pairs, X0_t0, ss)
    mask = ev.valid & (part.groups(pairs) >= 0)
    fit_he, _, _, _, _ = w.model(pairs, part, mask, mask, mask, X0_t0, ev, ss, hs)
    X_he, scales = fit_he.T_camera_lidar, fit_he.scales
    print(
        f"  Segments K={len(part.intervals)}, scales range=[{scales.min():.3f}, {scales.max():.3f}] | "
        f"HE t=({X_he[0,3]:+.3f},{X_he[1,3]:+.3f},{X_he[2,3]:+.3f})m "
        f"r={np.round(Rotation.from_matrix(X_he[:3,:3]).as_euler('xyz', degrees=True), 2)}deg",
        flush=True,
    )

    # 3. Select up to 16 evenly-spaced subwindows across segments for BALM2 + Two-Pass Deskew
    win_specs = []
    for k, (a, b) in enumerate(part.intervals):
        n_win = max(1, int(round((b - a) / 300.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            w_idx = list(range(max(sa, smid - 40), min(sb, smid + 41), 2))
            if len(w_idx) >= 12:
                win_specs.append((k, float(scales[k]), w_idx))
    if len(win_specs) > 16:
        sub = np.linspace(0, len(win_specs) - 1, 16).round().astype(int)
        win_specs = [win_specs[i] for i in sub]

    # Collect stems needed for 2D keypoints & 3D tracks
    needed_stems = {synced[gidx]["stem"] for _, _, w_idx in win_specs for gidx in w_idx}
    print(f"[3/6] Loading COLMAP 2D/3D tracks for {len(win_specs)} subwindows ({len(needed_stems)} frames)...", flush=True)
    images_by_stem = read_colmap_images_fast(SFM_DIR / "images.bin", K, dist, keep_2d_stems=needed_stems)
    target_img_ids = {images_by_stem[st]["image_id"] for st in needed_stems if st in images_by_stem}
    tracks = read_points3d_filtered(SFM_DIR / "points3D.bin", target_img_ids)
    # Build integer-indexed images_2d dict (keyed by synced global index) for solve_pbacalib compatibility!
    images_2d_idx = {}
    for _, _, w_idx in win_specs:
        for gidx in w_idx:
            st = synced[gidx]["stem"]
            if st in images_by_stem and images_by_stem[st]["xy"] is not None:
                images_2d_idx[gidx] = images_by_stem[st]
    print(f"  Loaded {len(tracks)} filtered 3D tracks ({time.time()-t0:.1f}s)", flush=True)

    # 4. Run Two-Pass BALM2 (Pre-BALM GLIM Deskew -> BALM2 -> Post-BALM Deskew -> Plane Extraction)
    print(f"[4/6] Running Two-Pass BALM2 + Post-BALM VLP-16 Deskew on {len(win_specs)} windows...", flush=True)
    multi_items = []
    with tempfile.TemporaryDirectory(prefix="spade_custom_balm2_") as tmp_s:
        tmp_root = Path(tmp_s)
        for wi, (k, s_k, w_idx) in enumerate(win_specs):
            it = extract_custom_window_with_post_balm_deskew(
                k, w_idx, s_k, synced, glim_ts, glim_T, images_by_stem, tracks, tmp_root
            )
            if it is not None:
                multi_items.append(it)
            if (wi + 1) % 4 == 0 or wi == len(win_specs) - 1:
                print(f"  BALM2 windows done: {wi+1}/{len(win_specs)} (valid={len(multi_items)}, {time.time()-t0:.1f}s)", flush=True)

    attach_sfm_normals(multi_items)
    print("[5/6] Extracting deskewed VLP-16 within-ring DT keyframes & running R3_DT_AngOOB pipeline...", flush=True)
    dt_frames, dt_ang_stats = extract_custom_dt_frames(synced, glim_ts, glim_T, K, dist, n_keyframes=24, max_adj_deg=1.5)

    def run_pipeline(X_start: np.ndarray) -> dict:
        X_pre, gdiag = estimate_ground_offset_prealign(X_start, multi_items)
        X_c3, c3_diag = solve_p2plane_twostage_degguard(
            X_pre, multi_items, eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True, legacy_c3_fine_match=True
        )
        if c3_diag["degenerate"]:
            X_sat = X_c3.copy()
            sat_diag = {"skipped": True, "reason": c3_diag["status"]}
            X_dt, dt_diag = solve_dt_rfixed(X_sat, dt_frames, K, oob_penalty=True)
            X_rp, rp_diag = solve_dt_refine_v2(X_sat, dt_frames, K, rot_prior_deg=0.20, dt_gate_px=30.0, oob_penalty=True)
        else:
            X_sat, sat_raw = solve_pbacalib(X_c3, multi_items, images_2d_idx, K, mode="Joint_C3_PBALid_Sat")
            sat_diag = {"skipped": False, **(sat_raw if isinstance(sat_raw, dict) else {})}
            X_dt, dt_diag = solve_dt_refine_v2(X_sat, dt_frames, K, rot_prior_deg=None, oob_penalty=True)
            X_rp, rp_diag = solve_dt_refine_v2(X_sat, dt_frames, K, rot_prior_deg=0.20, oob_penalty=True)
        return dict(
            X_pre=X_pre, X_c3=X_c3, X_sat=X_sat, X_dt=X_dt, X_rp=X_rp,
            gdiag=gdiag, c3_diag=c3_diag, sat_diag=sat_diag, dt_diag=dt_diag, rp_diag=rp_diag,
        )

    res_he = run_pipeline(X_he)

    # GT-free convergence stability test: perturb X_he by +15cm & +2 deg and verify same solution!
    X_pert = X_he.copy()
    X_pert[:3, :3] = Rotation.from_euler("xyz", [1.5, -1.0, 1.0], degrees=True).as_matrix() @ X_he[:3, :3]
    X_pert[:3, 3] = X_he[:3, 3] + np.array([0.12, -0.08, 0.10])
    res_pt = run_pipeline(X_pert)

    d_sol_c3 = float(np.linalg.norm(res_he["X_c3"][:3, 3] - res_pt["X_c3"][:3, 3]) * 100.0)
    d_sol_sat = float(np.linalg.norm(res_he["X_sat"][:3, 3] - res_pt["X_sat"][:3, 3]) * 100.0)
    d_sol_dt = float(np.linalg.norm(res_he["X_dt"][:3, 3] - res_pt["X_dt"][:3, 3]) * 100.0)
    d_rot_dt = float(np.rad2deg(Rotation.from_matrix(res_he["X_dt"][:3, :3] @ res_pt["X_dt"][:3, :3].T).magnitude()))

    # 6. Save Visual Overlays (6 evenly-spaced keyframes)
    print("[6/6] Saving visual LiDAR-on-Image projection overlays...", flush=True)
    vis_idxs = np.linspace(0, len(dt_frames) - 1, min(6, len(dt_frames))).round().astype(int)
    vis_paths = []
    stages = [
        ("1. HE_Init", X_he),
        ("2. C3_Schur_M3", res_he["X_c3"]),
        ("3. JointSat", res_he["X_sat"]),
        ("4. DT_AutoGuard", res_he["X_dt"]),
    ]
    for vi in vis_idxs:
        df = dt_frames[int(vi)]
        vp = OUT_DIR / "vis" / f"overlay_f{df['frame']:04d}_{df['stem']}.png"
        save_projection_overlay(df, K, stages, vp)
        vis_paths.append(str(vp))

    def fmt_X(Xm: np.ndarray) -> dict:
        return {
            "t_m": [round(float(v), 5) for v in Xm[:3, 3]],
            "euler_xyz_deg": [round(float(v), 3) for v in Rotation.from_matrix(Xm[:3, :3]).as_euler("xyz", degrees=True)],
            "T_camera_lidar": [[round(float(v), 6) for v in row] for row in Xm],
        }

    summary = {
        "git_commit": get_git_commit(),
        "dataset": "rosbag2_2026_10_08-15_05_54",
        "n_synced_frames": n_frames,
        "n_segments": len(part.intervals),
        "scales": [round(float(s), 4) for s in scales],
        "n_windows": len(multi_items),
        "dt_ang_stats": dt_ang_stats,
        "gnd_pre_diag": res_he["gdiag"],
        "c3_diag": res_he["c3_diag"],
        "sat_diag": res_he["sat_diag"],
        "dt_diag": res_he["dt_diag"],
        "rp_diag": res_he["rp_diag"],
        "stability_vs_perturbed_start": {
            "d_sol_c3_cm": round(d_sol_c3, 2),
            "d_sol_sat_cm": round(d_sol_sat, 2),
            "d_sol_dt_cm": round(d_sol_dt, 2),
            "d_rot_dt_deg": round(d_rot_dt, 3),
        },
        "extrinsics": {
            "HE_Init": fmt_X(X_he),
            "HE_GndPre": fmt_X(res_he["X_pre"]),
            "C3_Schur_M3": fmt_X(res_he["X_c3"]),
            "JointSat": fmt_X(res_he["X_sat"]),
            "DT_AutoGuard": fmt_X(res_he["X_dt"]),
            "DT_RotPrior": fmt_X(res_he["X_rp"]),
        },
        "vis_overlays": vis_paths,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    print("\n==================== CUSTOM DATASET CALIBRATION SUMMARY ====================")
    print(f"  C3 status={res_he['c3_diag']['status']} n_groups={res_he['c3_diag']['n_groups']} "
          f"m3_rem={res_he['c3_diag']['m3_gnd_removed']} eig_tm={res_he['c3_diag']['eigvals_ht_marg']}")
    print(f"  DT med_px={res_he['dt_diag']['med_dt_px']}px n_dt={res_he['dt_diag']['n_dt']} "
          f"oob={res_he['dt_diag']['oob_ratio']} | ang_kept={dt_ang_stats['ang_kept_ratio']*100:.1f}%")
    print(f"  Stability (HE vs +15cm/+2deg perturb): d_sol C3={d_sol_c3:.2f}cm, Sat={d_sol_sat:.2f}cm, "
          f"DT={d_sol_dt:.2f}cm / {d_rot_dt:.3f}deg")
    for k, v in summary["extrinsics"].items():
        print(f"  {k:14s} | t={v['t_m']} m | euler_xyz={v['euler_xyz_deg']} deg")
    print(f"\nSaved -> {OUT_DIR / 'summary.json'} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
