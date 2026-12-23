#!/usr/bin/env python3
"""SPADE-EXP-099 Step 1: Shared cache extractor (Seq 04 primary, Seq 06 control).

Reuses the exact frozen N3_METRIC_RELATIVE + default D1 DegGuard pipeline
(commit 4a43a99) without modifying any solver or threshold.

Saves:
  - Scratch cache (never committed):
      .../scratch/exp099_cache/seq_{04,06}_exp099.{npz,json}
  - Deliverable CSV:
      results/wallx_structural_bias_20261223/correspondence_inventory.csv
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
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
from diagnose_surface_c3_failure import (
    _collect_correspondences,
    _compute_triang_angles,
    attach_sfm_normals_with_planarity,
    estimate_ground_offset_prealign_traced,
    extract_window_with_meta,
)
from eval_c3_degguard_all11 import (
    compute_6dof_information,
    get_git_commit,
    solve_p2plane_twostage_degguard,
)
from eval_ground_clutter_filter import attach_anchor_raw_trees
from exp099_geometry import compute_kitti_gt_cam2_poses, read_colmap_cameras
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.metric_normalization import (
    estimate_pair_scales_mode,
    estimate_reference_scale,
    exact_within_dp_partition_with_ev,
    normalize_colmap_images_and_tracks,
    normalize_motion_pairs,
)

DEFAULT_CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp099_cache"
)
DEFAULT_OUT_DIR = ROOT / "results/wallx_structural_bias_20261223"


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _read_kitti_bin(path: Path) -> np.ndarray:
    pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    return pts[np.all(np.isfinite(pts), axis=1)]


def run_d1_coarse_it0_step(
    X_pre: np.ndarray,
    corr: dict,
    *,
    f_scale: float = 0.10,
    eig_thresh: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Exact replica of D1 Coarse_it0 translation-only update."""
    P_c = corr["P_c"]
    C_p = corr["C_p"]
    N_p = corr["N_p"]
    R0 = X_pre[:3, :3].copy()
    t0 = X_pre[:3, 3].copy()

    info = compute_6dof_information(P_c, C_p, N_p, R0, t0, c_scale=f_scale)
    eigvals = info["eig_tt"]
    eigvecs = info["vec_tt"]
    U_c = info["U_c"]
    obs_mask = eigvals >= eig_thresh
    obs_dim = int(np.sum(obs_mask))
    V_obs = eigvecs[:, obs_mask]

    const_term = np.einsum("ij,ij->i", P_c @ R0 - C_p, N_p)
    U_sub = U_c @ V_obs
    r_base = const_term - U_c @ t0

    def fun_sub(beta: np.ndarray) -> np.ndarray:
        return r_base - U_sub @ beta

    res = least_squares(
        fun_sub,
        np.zeros(obs_dim),
        method="trf",
        loss="cauchy",
        f_scale=f_scale,
        x_scale="jac",
        max_nfev=60,
        ftol=1e-9,
        xtol=1e-9,
    )
    X_new = X_pre.copy()
    X_new[:3, 3] = t0 + V_obs @ res.x
    diag = {
        "opt_success": bool(res.success),
        "opt_status": int(res.status),
        "opt_nfev": int(res.nfev),
        "obs_dim": obs_dim,
        "eigvals_htt": [float(v) for v in eigvals],
        "dt_m": (X_new[:3, 3] - t0).tolist(),
        "r_before": r_base,
    }
    return X_new, diag


def extract_seq(seq: str, cache_dir: Path) -> dict:
    t0 = time.time()
    print(f"\n=== Extracting EXP-099 cache for KITTI Seq {seq} ===", flush=True)

    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI,
        sfm=None,
        g16=None,
        g64=G64_PATTERN,
        only64=True,
        allow_clock_difference=True,
        lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64_raw = d.pairs["64"]
    n_frames = len(d.ids)
    max_k_cap = max(12, n_frames // 100)

    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0

    ref = estimate_reference_scale(p64_raw, lidar_min_baseline_m=0.5)
    assert ref.valid, f"s_ref failed on {seq}: {ref.failure_reason}"
    p64_metric = normalize_motion_pairs(p64_raw, ref.s_ref).pairs

    ev = estimate_pair_scales_mode(
        p64_metric, X0_t0, d.ss, mode="N3_METRIC_RELATIVE", s_ref=ref.s_ref, lidar_min_baseline_m=0.5
    )
    part, _ = exact_within_dp_partition_with_ev(
        p64_metric, ev, n_frames, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True
    )
    groups = part.groups(p64_metric)
    mask = ev.valid & (groups >= 0)
    fit, _, _, _, _ = w.model(p64_metric, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    X_he = fit.T_camera_lidar
    alpha_k = np.asarray(fit.scales, dtype=np.float64)

    # Load COLMAP cameras, images, tracks (raw units preserved!)
    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    cameras = read_colmap_cameras(sfm_dir / "cameras.bin")
    assert len(cameras) == 1, f"Expected 1 camera in {sfm_dir}, got {len(cameras)}"
    cam = next(iter(cameras.values()))
    K_cam = cam["K"]

    images_2d_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    tracks_raw_by_pid = {int(tr.point_id): tr for tr in tracks_raw}
    norm_scene = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, ref.s_ref)
    triang_deg_map = _compute_triang_angles(norm_scene.tracks, norm_scene.images_2d)

    # GT Camera2 poses (full sequence)
    gt_poses = compute_kitti_gt_cam2_poses(seq, KITTI)
    # Cross-check X_GT matches d.xgt
    xgt_diff = float(np.max(np.abs(gt_poses["T_C2_L"] - d.xgt)))
    assert xgt_diff < 1e-10, f"T_C2_L mismatch vs d.xgt: {xgt_diff}"

    T_glim = load_glim_se3(Path(G64_PATTERN.format(seq=seq)).expanduser().resolve())
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"

    items = []
    for k, (a, b) in enumerate(part.intervals):
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            it = extract_window_with_meta(
                k, max(sa, smid - 40), min(sb, smid + 41), float(alpha_k[k]), d, T_glim,
                lidar_dir, norm_scene.images_2d, norm_scene.tracks, triang_deg_map,
            )
            if it is not None:
                items.append(it)
    attach_anchor_raw_trees(seq, items)
    attach_sfm_normals_with_planarity(items)

    # Ground Pre-alignment + default D1 C3 (legacy_coarse_c_scale=False)
    X_pre, gnd_diag = estimate_ground_offset_prealign_traced(X_he, items)
    X_c3, c3_dg = solve_p2plane_twostage_degguard(
        X_pre, items, eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True,
        legacy_c3_fine_match=True, legacy_coarse_c_scale=False,
    )

    # Collect exact Coarse_it0 correspondences
    corr0 = _collect_correspondences(
        X_pre, items, rad=3.0, mp_w=2.20, mp_g=1.50, is_fine=False, use_m3=False,
        normal_cos_thresh=0.866, ray_cos_thresh=0.174, legacy_c3_fine_match=True,
    )
    X_c0, c0_diag = run_d1_coarse_it0_step(X_pre, corr0, f_scale=0.10, eig_thresh=1.0)

    ev_he = evaluate_camera_lidar(X_he, d.xgt)
    ev_pre = evaluate_camera_lidar(X_pre, d.xgt)
    ev_c0 = evaluate_camera_lidar(X_c0, d.xgt)
    ev_c3 = evaluate_camera_lidar(X_c3, d.xgt)

    n_total = int(corr0["n_total"])
    G_id = corr0["G_id"]
    n_g = int(np.sum(G_id == 0))
    n_wx = int(np.sum(G_id == 1))
    n_wy = int(np.sum(G_id == 2))

    init_tz_cm = float((X_pre[2, 3] - d.xgt[2, 3]) * 100.0)
    c0_dtz_cm = float((X_c0[2, 3] - X_pre[2, 3]) * 100.0)
    c0_tz_cm = float((X_c0[2, 3] - d.xgt[2, 3]) * 100.0)
    c3_tz_cm = float((X_c3[2, 3] - d.xgt[2, 3]) * 100.0)

    print(
        f"  s_ref={ref.s_ref:.6f} K={len(part.intervals)} n_win={len(items)} "
        f"Coarse_it0: Total={n_total} (G={n_g}, WX={n_wx}, WY={n_wy})",
        flush=True,
    )
    print(
        f"  HE={ev_he['translation_error_total_m']*100:.2f}cm/{ev_he['rotation_error_total_deg']:.3f}deg | "
        f"GndPre tz={init_tz_cm:+.2f}cm | C0 dtz={c0_dtz_cm:+.2f}cm -> tz={c0_tz_cm:+.2f}cm | "
        f"C3={ev_c3['translation_error_total_m']*100:.2f}cm (tz={c3_tz_cm:+.2f}cm, deg={c3_dg['degenerate']})",
        flush=True,
    )

    if seq == "04":
        assert n_total == 1752 and n_g == 890 and n_wx == 122 and n_wy == 740, (
            f"Seq 04 Coarse_it0 counts mismatch: Total={n_total} G={n_g} WX={n_wx} WY={n_wy}"
        )
        assert abs(init_tz_cm - 17.10) < 0.15, f"Seq 04 init_tz_cm={init_tz_cm:.3f} != +17.10"
        assert abs(c0_dtz_cm - (-56.43)) < 0.15, f"Seq 04 c0_dtz_cm={c0_dtz_cm:.3f} != -56.43"
        assert abs(c0_tz_cm - (-39.33)) < 0.15, f"Seq 04 c0_tz_cm={c0_tz_cm:.3f} != -39.33"
        print("  [PASS] Exact Seq 04 Part 0-2 reproduction verified!", flush=True)

    # Map per-correspondence window metadata
    win_anchor = np.array([int(it["anchor_frame"]) for it in items], dtype=np.int64)
    win_seg = np.array([int(it["seg"]) for it in items], dtype=np.int64)
    win_alpha = np.array([float(it["scale"]) for it in items], dtype=np.float64)
    win_scale_used = ref.s_ref * win_alpha

    corr_win_idx = corr0["win_idx"]
    corr_anchor_frame = win_anchor[corr_win_idx]
    corr_seg_id = win_seg[corr_win_idx]
    corr_alpha_k = win_alpha[corr_win_idx]
    corr_scale_used = win_scale_used[corr_win_idx]
    corr_pid = corr0["sfm_pid"]

    # Raw COLMAP 3D world coords for every correspondence + round-trip check
    corr_P_raw_world = np.array([tracks_raw_by_pid[int(pid)].xyz for pid in corr_pid], dtype=np.float64)
    max_pc_rt_err = 0.0
    for i in range(n_total):
        anc_f = int(corr_anchor_frame[i])
        im = images_2d_raw[anc_f]
        pc_rt = corr_scale_used[i] * (im["R_cw"] @ corr_P_raw_world[i] + im["t_cw"])
        max_pc_rt_err = max(max_pc_rt_err, float(np.max(np.abs(pc_rt - corr0["P_c"][i]))))
    assert max_pc_rt_err < 1e-11, f"P_c round-trip mismatch: {max_pc_rt_err}"
    print(f"  [PASS] P_c = s_ref * alpha_k * (R_cw_raw @ X_raw + t_cw_raw) max diff = {max_pc_rt_err:.2e} m", flush=True)

    # Check plane_planarity (compute from eigenvalues: (l1 - l0) / l2 or l0 / l1; store both!)
    eigs = corr0["pln_eigvals"]
    l0 = np.maximum(eigs[:, 0], 0.0)
    l1 = np.maximum(eigs[:, 1], 1e-12)
    l2 = np.maximum(eigs[:, 2], 1e-12)
    corr_pln_planarity = (l1 - l0) / l2

    # Build ALL 2D observations for every unique Wall_X point3D_id (from raw COLMAP images.bin)
    wx_mask = G_id == 1
    wx_pids_uniq = sorted({int(pid) for pid in corr_pid[wx_mask]})
    wx_pid_set = set(wx_pids_uniq)

    obs_pid, obs_fid, obs_iid, obs_u, obs_v, obs_has_gt = [], [], [], [], [], []
    n_gt_frames = len(gt_poses["T_W_C2"])
    # Also store per-frame COLMAP raw poses for all registered frames
    col_fids = sorted(images_2d_raw.keys())
    col_iids = np.array([int(images_2d_raw[f]["image_id"]) for f in col_fids], dtype=np.int64)
    col_R_cw = np.array([images_2d_raw[f]["R_cw"] for f in col_fids], dtype=np.float64)
    col_t_cw = np.array([images_2d_raw[f]["t_cw"] for f in col_fids], dtype=np.float64)
    col_fids_arr = np.array(col_fids, dtype=np.int64)

    for f in col_fids:
        im = images_2d_raw[f]
        pids = im["pid"]
        xys = im["xy"]
        hits = np.flatnonzero(np.isin(pids, wx_pids_uniq))
        for idx in hits:
            obs_pid.append(int(pids[idx]))
            obs_fid.append(int(f))
            obs_iid.append(int(im["image_id"]))
            obs_u.append(float(xys[idx, 0]))
            obs_v.append(float(xys[idx, 1]))
            obs_has_gt.append(bool(0 <= f < n_gt_frames))

    obs_pid = np.asarray(obs_pid, dtype=np.int64)
    obs_fid = np.asarray(obs_fid, dtype=np.int64)
    obs_iid = np.asarray(obs_iid, dtype=np.int64)
    obs_u = np.asarray(obs_u, dtype=np.float64)
    obs_v = np.asarray(obs_v, dtype=np.float64)
    obs_has_gt = np.asarray(obs_has_gt, dtype=bool)

    # Check completeness vs track_len
    n_obs_mismatch = 0
    for pid in wx_pids_uniq:
        if int(np.sum(obs_pid == pid)) != len(tracks_raw_by_pid[pid].image_ids):
            n_obs_mismatch += 1
    print(
        f"  Wall_X 2D obs: {len(wx_pids_uniq)} unique pids, {len(obs_pid)} total 2D obs, "
        f"has_gt={int(np.sum(obs_has_gt))}/{len(obs_pid)}, track_len_mismatch={n_obs_mismatch}",
        flush=True,
    )

    # Reconstruct BALM2-posed raw LiDAR support neighborhoods around every unique Wall_X plane
    # NOTE: BALM2 CLI does not export per-voxel inlier point IDs; we transform each window's
    # exact BALM2-posed raw scans into the anchor LiDAR frame and retain all points within 2.5 m
    # Euclidean radius of each unique Wall_X plane centroid (covers voxel_size=2.0 m completely).
    wx_pln_keys = sorted({
        (int(corr_win_idx[i]), int(corr0["pln_local_idx"][i]))
        for i in np.flatnonzero(wx_mask)
    })
    support_by_key: dict[str, np.ndarray] = {}
    win_clouds_ds: dict[str, np.ndarray] = {}

    for wi, it in enumerate(items):
        keys_in_win = [(w_, p_) for (w_, p_) in wx_pln_keys if w_ == wi]
        if not keys_in_win and seq != "04":
            continue
        anc_f = int(it["anchor_frame"])
        T_w_anc = it["balm_poses"][anc_f]
        T_anc_w = np.linalg.inv(T_w_anc)

        centroids = np.array([it["plane_c"][p_] for (_, p_) in keys_in_win], dtype=np.float64) if keys_in_win else np.empty((0, 3))
        per_key_bufs = {p_: [] for (_, p_) in keys_in_win}
        ds_buf = []

        for f in it["frame_ids"]:
            scan = _read_kitti_bin(lidar_dir / f"{f:06d}.bin")
            T_anc_f = T_anc_w @ it["balm_poses"][f]
            pts_anc = scan @ T_anc_f[:3, :3].T + T_anc_f[:3, 3]
            if len(centroids) > 0:
                # Vectorized bounding check per plane (2.5 m sphere)
                for ki, (_, p_) in enumerate(keys_in_win):
                    cp = centroids[ki]
                    d2 = np.sum((pts_anc - cp[None, :]) ** 2, axis=1)
                    hit = d2 <= 2.5 * 2.5
                    if np.any(hit):
                        per_key_bufs[p_].append(pts_anc[hit])
            # Subsampled overview cloud for Fig 1 (anchor frame + stride 4 scans, within camera forward FOV)
            if f == anc_f or (f % 8 == 0):
                in_box = (
                    (pts_anc[:, 0] >= -5.0) & (pts_anc[:, 0] <= 45.0)
                    & (pts_anc[:, 1] >= -20.0) & (pts_anc[:, 1] <= 20.0)
                    & (pts_anc[:, 2] >= -3.0) & (pts_anc[:, 2] <= 12.0)
                )
                sub = pts_anc[in_box][::12]
                if len(sub) > 0:
                    ds_buf.append(sub)

        for (_, p_) in keys_in_win:
            arr = np.vstack(per_key_bufs[p_]) if per_key_bufs[p_] else np.empty((0, 3), dtype=np.float64)
            support_by_key[f"sup_w{wi}_p{p_}"] = arr
        if ds_buf:
            win_clouds_ds[f"win_cloud_w{wi}"] = np.vstack(ds_buf)

    # Save NPZ cache
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"seq_{seq}_exp099.npz"
    json_path = cache_dir / f"seq_{seq}_exp099.json"

    npz_dict = {
        "K": K_cam,
        "X_he": X_he,
        "X_pre": X_pre,
        "X_c0": X_c0,
        "X_c3": X_c3,
        "X_gt": d.xgt,
        "alpha_k_per_seg": alpha_k,
        "win_anchor_frame": win_anchor,
        "win_seg_id": win_seg,
        "win_alpha_k": win_alpha,
        "win_scale_used": win_scale_used,
        # Coarse_it0 correspondences
        "corr_win_idx": corr_win_idx,
        "corr_anchor_frame": corr_anchor_frame,
        "corr_seg_id": corr_seg_id,
        "corr_alpha_k": corr_alpha_k,
        "corr_scale_used": corr_scale_used,
        "corr_sfm_local_idx": corr0["sfm_local_idx"],
        "corr_sfm_pid": corr_pid,
        "corr_pln_local_idx": corr0["pln_local_idx"],
        "corr_pln_voxel_id": corr0["pln_voxel_id"],
        "corr_P_c": corr0["P_c"],
        "corr_P_raw_world": corr_P_raw_world,
        "corr_C_p": corr0["C_p"],
        "corr_N_p": corr0["N_p"],
        "corr_G_id": G_id,
        "corr_pln_th": corr0["pln_th"],
        "corr_pln_eigvals": corr0["pln_eigvals"],
        "corr_pln_planarity": corr_pln_planarity,
        "corr_pln_n_pts": corr0["pln_n_pts"],
        "corr_pln_n_scans": corr0["pln_n_scans"],
        "corr_sfm_n": corr0["sfm_n"],
        "corr_sfm_has_n": corr0["sfm_has_n"],
        "corr_sfm_planarity": corr0["sfm_planarity"],
        "corr_sfm_l1": corr0["sfm_l1"],
        "corr_sfm_track_len": corr0["sfm_track_len"],
        "corr_sfm_reproj_err": corr0["sfm_reproj_err"],
        "corr_sfm_triang_deg": corr0["sfm_triang_deg"],
        "corr_eucl_dist": corr0["eucl_dist"],
        "corr_tang_dist": corr0["tang_dist"],
        "corr_r_gndpre": c0_diag["r_before"],
        # All 2D obs for Wall_X unique landmarks
        "obs_pid": obs_pid,
        "obs_fid": obs_fid,
        "obs_iid": obs_iid,
        "obs_u": obs_u,
        "obs_v": obs_v,
        "obs_has_gt": obs_has_gt,
        # Full COLMAP raw poses
        "col_fids": col_fids_arr,
        "col_iids": col_iids,
        "col_R_cw_raw": col_R_cw,
        "col_t_cw_raw": col_t_cw,
        # Full KITTI GT Camera2 poses
        "gt_T_W_C2": gt_poses["T_W_C2"],
        "gt_R_cw": gt_poses["R_cw"],
        "gt_t_cw": gt_poses["t_cw"],
        "gt_T_C2_L": gt_poses["T_C2_L"],
        "gt_T_C0_C2": gt_poses["T_C0_C2"],
        # Window plane sets (for context plotting)
        **{f"win_plane_c_w{wi}": it["plane_c"] for wi, it in enumerate(items)},
        **{f"win_plane_n_w{wi}": it["plane_n"] for wi, it in enumerate(items)},
        **{f"win_plane_grp_w{wi}": it["plane_grp"] for wi, it in enumerate(items)},
        **support_by_key,
        **win_clouds_ds,
    }
    np.savez_compressed(npz_path, **npz_dict)

    wx_pids_all = corr_pid[wx_mask]
    wx_win_pln = [(int(corr_win_idx[i]), int(corr0["pln_local_idx"][i])) for i in np.flatnonzero(wx_mask)]
    wx_vox_all = corr0["pln_voxel_id"][wx_mask]

    meta = {
        "seq": seq,
        "git_commit": get_git_commit(),
        "s_ref": float(ref.s_ref),
        "K_segments": int(len(part.intervals)),
        "boundaries": [int(x) for x in part.boundaries],
        "alpha_k": [float(x) for x in alpha_k],
        "scale_raw_to_metric_per_seg": [float(ref.s_ref * x) for x in alpha_k],
        "n_windows": int(len(items)),
        "windows": [
            {
                "win_idx": int(wi),
                "seg_id": int(it["seg"]),
                "anchor_frame": int(it["anchor_frame"]),
                "frame_ids": [int(f) for f in it["frame_ids"]],
                "n_planes": int(len(it["plane_c"])),
                "n_sfm": int(len(it["sfm_c"])),
            }
            for wi, it in enumerate(items)
        ],
        "camera": {
            "camera_id": cam["camera_id"],
            "model_id": cam["model_id"],
            "model_name": cam["model_name"],
            "width": cam["width"],
            "height": cam["height"],
            "params": cam["params"],
        },
        "plane_support_source": "balm2_posed_window_scans_r2.5m (BALM2 CLI does not export per-voxel inlier IDs)",
        "coarse_it0_counts": {
            "total": n_total,
            "ground": n_g,
            "wall_x": n_wx,
            "wall_y": n_wy,
            "wall_x_uniq_pid": int(len(set(int(x) for x in wx_pids_all))),
            "wall_x_uniq_win_pid": int(len(set((int(corr_win_idx[i]), int(corr_pid[i])) for i in np.flatnonzero(wx_mask)))),
            "wall_x_uniq_win_plane": int(len(set(wx_win_pln))),
            "wall_x_uniq_voxel_id": int(len(set(int(x) for x in wx_vox_all))),
            "wall_x_2d_obs_total": int(len(obs_pid)),
            "wall_x_2d_obs_mismatch_vs_track_len": int(n_obs_mismatch),
        },
        "reproduction": {
            "he_t_cm": float(ev_he["translation_error_total_m"] * 100.0),
            "he_r_deg": float(ev_he["rotation_error_total_deg"]),
            "gndpre_t_cm": float(ev_pre["translation_error_total_m"] * 100.0),
            "gndpre_tz_cm": init_tz_cm,
            "c0_dtz_cm": c0_dtz_cm,
            "c0_tz_cm": c0_tz_cm,
            "c0_t_cm": float(ev_c0["translation_error_total_m"] * 100.0),
            "c0_obs_dim": int(c0_diag["obs_dim"]),
            "c0_eigvals_htt": c0_diag["eigvals_htt"],
            "c3_t_cm": float(ev_c3["translation_error_total_m"] * 100.0),
            "c3_tz_cm": c3_tz_cm,
            "c3_r_deg": float(ev_c3["rotation_error_total_deg"]),
            "c3_degenerate": bool(c3_dg["degenerate"]),
            "c3_n_total": int(c3_dg["n_total"]),
        },
        "gndpre_diag": gnd_diag,
        "pc_roundtrip_max_err_m": max_pc_rt_err,
        "elapsed_s": round(time.time() - t0, 2),
        "npz_path": str(npz_path),
        "npz_size_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
    }
    json_path.write_text(json.dumps(meta, indent=2, default=_json_default))
    print(f"  Saved {npz_path} ({meta['npz_size_mb']:.2f} MB) in {meta['elapsed_s']:.1f}s", flush=True)
    return meta


def write_inventory_csv(metas: list[dict], out_path: Path) -> None:
    rows = []
    for m in metas:
        c = m["coarse_it0_counts"]
        r = m["reproduction"]
        rows.append({
            "seq": m["seq"],
            "s_ref": round(m["s_ref"], 6),
            "K_segments": m["K_segments"],
            "n_windows": m["n_windows"],
            "camera_model": m["camera"]["model_name"],
            "total_corr": c["total"],
            "ground_corr": c["ground"],
            "wall_x_corr": c["wall_x"],
            "wall_y_corr": c["wall_y"],
            "wall_x_uniq_pid": c["wall_x_uniq_pid"],
            "wall_x_uniq_win_pid": c["wall_x_uniq_win_pid"],
            "wall_x_uniq_win_plane": c["wall_x_uniq_win_plane"],
            "wall_x_uniq_voxel_id": c["wall_x_uniq_voxel_id"],
            "wall_x_2d_obs_total": c["wall_x_2d_obs_total"],
            "he_t_cm": round(r["he_t_cm"], 3),
            "he_r_deg": round(r["he_r_deg"], 4),
            "gndpre_tz_cm": round(r["gndpre_tz_cm"], 3),
            "c0_dtz_cm": round(r["c0_dtz_cm"], 3),
            "c0_tz_cm": round(r["c0_tz_cm"], 3),
            "c3_t_cm": round(r["c3_t_cm"], 3),
            "c3_tz_cm": round(r["c3_tz_cm"], 3),
            "c3_r_deg": round(r["c3_r_deg"], 4),
            "c3_degenerate": r["c3_degenerate"],
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Wrote {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["04", "06"])
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    metas = [extract_seq(s, args.cache_dir) for s in args.seqs]
    write_inventory_csv(metas, args.out_dir / "correspondence_inventory.csv")


if __name__ == "__main__":
    main()
