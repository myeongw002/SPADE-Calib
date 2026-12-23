#!/usr/bin/env python3
"""SPADE-EXP-100 Step 1: Shared cache extractor for KITTI Seq 04 & Seq 06.

Reuses the exact frozen N3_METRIC_RELATIVE + default D1 DegGuard + Always 6-DoF DT
(EXP-098 A2) pipeline without modifying any solver or threshold.

Caches into scratch (never committed):
  .../scratch/exp100_cache/seq_{04,06}_exp100.{npz,json}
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
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import get_git_commit, solve_p2plane_twostage_degguard
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_p1_ablation_all11 import extract_dt_frames_angular, pack_eval, solve_dt_refine_v2
from exp099_geometry import compute_kitti_gt_cam2_poses, read_colmap_cameras
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.metric_normalization import (
    estimate_pair_scales_mode,
    estimate_reference_scale,
    exact_within_dp_partition_with_ev,
    normalize_colmap_images_and_tracks,
    normalize_motion_pairs,
)

DEFAULT_CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp100_cache"
)
EXP099_CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp099_cache"
)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def extract_seq(seq: str, cache_dir: Path) -> dict:
    t0 = time.time()
    print(f"\n=== Extracting EXP-100 shared cache for KITTI Seq {seq} ===", flush=True)

    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=G64_PATTERN,
        only64=True, allow_clock_difference=True, lag=10,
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

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    cams = read_colmap_cameras(sfm_dir / "cameras.bin")
    cam = next(iter(cams.values()))
    K_cam = cam["K"]

    images_2d_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    norm_scene = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, ref.s_ref)
    triang_deg_map = _compute_triang_angles(norm_scene.tracks, norm_scene.images_2d)

    gt_poses = compute_kitti_gt_cam2_poses(seq, KITTI)
    T_glim = load_glim_se3(Path(G64_PATTERN.format(seq=seq)).expanduser().resolve())
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"
    K_dt = load_kitti_K2(seq)
    assert np.allclose(K_cam, K_dt, atol=1e-6), "COLMAP K != KITTI P2 K"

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

    # Baseline reproduction: GndPre -> D1 C3 -> Always 6-DoF DT (EXP-098 A2)
    X_pre, _ = estimate_ground_offset_prealign_traced(X_he, items)
    X_c3, c3_dg = solve_p2plane_twostage_degguard(
        X_pre, items, eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True,
        legacy_c3_fine_match=True, legacy_coarse_c_scale=False,
    )
    dt_frames, _ = extract_dt_frames_angular(n_frames, lidar_dir, img_dir, n_keyframes=24, max_adj_deg=1.5)
    X_dt, dt_dg = solve_dt_refine_v2(X_c3, dt_frames, K_dt, rot_prior_deg=None, oob_penalty=True)

    e_he = pack_eval(X_he, d.xgt)
    e_pre = pack_eval(X_pre, d.xgt)
    e_c3 = pack_eval(X_c3, d.xgt)
    e_dt = pack_eval(X_dt, d.xgt)
    print(
        f"  Baseline A2: HE={e_he['t_cm']:.2f}/{e_he['r_deg']:.3f} | "
        f"GndPre={e_pre['t_cm']:.2f} | C3={e_c3['t_cm']:.2f}/{e_c3['r_deg']:.3f} (deg={c3_dg['degenerate']}) | "
        f"DT6={e_dt['t_cm']:.2f}/{e_dt['r_deg']:.3f}",
        flush=True,
    )
    if seq == "04":
        assert abs(e_c3["t_cm"] - 41.84) < 0.05 and abs(e_dt["t_cm"] - 18.76) < 0.05
    elif seq == "06":
        assert abs(e_c3["t_cm"] - 4.60) < 0.05 and abs(e_dt["t_cm"] - 1.73) < 0.05
    print("  [PASS] Exact EXP-098 A2 baseline reproduced!", flush=True)

    # Collect all unique point3D_id across ALL Surface windows
    win_pids_all = set()
    for it in items:
        win_pids_all.update(int(x) for x in it["sfm_pid"])
    win_pids_sorted = np.array(sorted(win_pids_all), dtype=np.int64)

    # Collect ALL 2D observations for every point3D_id in win_pids_sorted (and index by sorted pid)
    obs_pid_list, obs_fid_list, obs_u_list, obs_v_list = [], [], [], []
    col_R_cw_raw = np.full((n_frames, 3, 3), np.nan, dtype=np.float64)
    col_t_cw_raw = np.full((n_frames, 3), np.nan, dtype=np.float64)
    col_registered = np.zeros(n_frames, dtype=bool)

    for f, im in sorted(images_2d_raw.items()):
        if 0 <= f < n_frames:
            col_R_cw_raw[f] = im["R_cw"]
            col_t_cw_raw[f] = im["t_cw"]
            col_registered[f] = True
        pids = im["pid"]
        xys = im["xy"]
        # Fast vectorized membership check via searchsorted
        pos = np.searchsorted(win_pids_sorted, pids)
        pos_clip = np.minimum(pos, len(win_pids_sorted) - 1)
        hit = (pos < len(win_pids_sorted)) & (win_pids_sorted[pos_clip] == pids)
        if np.any(hit):
            obs_pid_list.append(pids[hit].astype(np.int64))
            obs_fid_list.append(np.full(int(np.sum(hit)), int(f), dtype=np.int64))
            obs_u_list.append(xys[hit, 0].astype(np.float64))
            obs_v_list.append(xys[hit, 1].astype(np.float64))

    obs_pid = np.concatenate(obs_pid_list)
    obs_fid = np.concatenate(obs_fid_list)
    obs_u = np.concatenate(obs_u_list)
    obs_v = np.concatenate(obs_v_list)
    # Sort by (obs_pid, obs_fid) for O(1) CSR-style slicing per pid
    order = np.lexsort((obs_fid, obs_pid))
    obs_pid = obs_pid[order]
    obs_fid = obs_fid[order]
    obs_u = obs_u[order]
    obs_v = obs_v[order]
    uniq_obs_pids, obs_starts, obs_counts = np.unique(obs_pid, return_index=True, return_counts=True)
    assert np.array_equal(uniq_obs_pids, win_pids_sorted), "Some window pids missing 2D obs!"
    print(f"  Window SfM unique pids: {len(win_pids_sorted)}, total 2D obs: {len(obs_pid)}", flush=True)

    # Load EXP-099 Wall_X fixed correspondence subset if available
    exp099_npz = np.load(EXP099_CACHE_DIR / f"seq_{seq}_exp099.npz")
    wx_mask_99 = exp099_npz["corr_G_id"] == 1

    # Pack NPZ
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"seq_{seq}_exp100.npz"
    json_path = cache_dir / f"seq_{seq}_exp100.json"

    npz_dict: dict[str, np.ndarray] = {
        "K": K_cam,
        "X_he": X_he,
        "X_pre": X_pre,
        "X_c3": X_c3,
        "X_dt": X_dt,
        "X_gt": d.xgt,
        "s_ref": np.array([ref.s_ref], dtype=np.float64),
        "alpha_k_per_seg": alpha_k,
        "boundaries": np.asarray(part.boundaries, dtype=np.int64),
        "T_glim": T_glim[:n_frames],
        "gt_T_W_C2": gt_poses["T_W_C2"][:n_frames],
        "gt_R_cw": gt_poses["R_cw"][:n_frames],
        "gt_t_cw": gt_poses["t_cw"][:n_frames],
        "col_registered": col_registered,
        "col_R_cw_raw": col_R_cw_raw,
        "col_t_cw_raw": col_t_cw_raw,
        # CSR-indexed 2D observations for all window landmarks
        "uniq_pids": uniq_obs_pids,
        "obs_starts": obs_starts.astype(np.int64),
        "obs_counts": obs_counts.astype(np.int64),
        "obs_fid": obs_fid,
        "obs_u": obs_u,
        "obs_v": obs_v,
        # EXP-099 fixed Coarse_it0 correspondences (G_id: 0=G, 1=WX, 2=WY)
        "corr99_win_idx": exp099_npz["corr_win_idx"],
        "corr99_sfm_pid": exp099_npz["corr_sfm_pid"],
        "corr99_pln_local_idx": exp099_npz["corr_pln_local_idx"],
        "corr99_P_c": exp099_npz["corr_P_c"],
        "corr99_C_p": exp099_npz["corr_C_p"],
        "corr99_N_p": exp099_npz["corr_N_p"],
        "corr99_G_id": exp099_npz["corr_G_id"],
        # DT frames
        "n_dt_frames": np.array([len(dt_frames)], dtype=np.int64),
    }

    for di, df in enumerate(dt_frames):
        npz_dict[f"dt_pts_{di}"] = df["pts"]
        npz_dict[f"dt_map_{di}"] = df["dt"]
        npz_dict[f"dt_meta_{di}"] = np.array([df.get("frame_id", df.get("fid", di)), df["W"], df["H"]], dtype=np.int64)

    for wi, it in enumerate(items):
        fids = np.asarray(it["frame_ids"], dtype=np.int64)
        balm_p = np.asarray([it["balm_poses"][int(f)] for f in fids], dtype=np.float64)
        npz_dict[f"win_{wi}_seg"] = np.array([it["seg"]], dtype=np.int64)
        npz_dict[f"win_{wi}_anchor"] = np.array([it["anchor_frame"]], dtype=np.int64)
        npz_dict[f"win_{wi}_scale_used"] = np.array([ref.s_ref * float(it["scale"])], dtype=np.float64)
        npz_dict[f"win_{wi}_frame_ids"] = fids
        npz_dict[f"win_{wi}_balm_poses"] = balm_p
        npz_dict[f"win_{wi}_plane_c"] = it["plane_c"]
        npz_dict[f"win_{wi}_plane_n"] = it["plane_n"]
        npz_dict[f"win_{wi}_plane_grp"] = it["plane_grp"]
        npz_dict[f"win_{wi}_plane_th"] = it["plane_th"]
        npz_dict[f"win_{wi}_plane_vid"] = it["plane_voxel_id"]
        npz_dict[f"win_{wi}_sfm_pid"] = it["sfm_pid"]
        npz_dict[f"win_{wi}_sfm_c"] = it["sfm_c"]
        npz_dict[f"win_{wi}_sfm_w"] = it["sfm_w"]
        npz_dict[f"win_{wi}_sfm_n"] = it["sfm_n"]
        npz_dict[f"win_{wi}_sfm_has_n"] = it["sfm_has_n"]
        npz_dict[f"win_{wi}_sfm_planarity"] = it["sfm_planarity"]
        npz_dict[f"win_{wi}_sfm_l1"] = it["sfm_l1"]
        npz_dict[f"win_{wi}_sfm_track_len"] = it["sfm_track_len"]
        npz_dict[f"win_{wi}_sfm_reproj_err"] = it["sfm_reproj_err"]
        npz_dict[f"win_{wi}_raw_g_xyz"] = it["raw_g_xyz"]
        npz_dict[f"win_{wi}_raw_obs_xyz"] = it["raw_obs_xyz"]

    np.savez_compressed(npz_path, **npz_dict)

    meta = {
        "seq": seq,
        "git_commit": get_git_commit(),
        "n_frames": int(n_frames),
        "s_ref": float(ref.s_ref),
        "alpha_k": [float(x) for x in alpha_k],
        "boundaries": [int(x) for x in part.boundaries],
        "n_windows": int(len(items)),
        "n_unique_win_pids": int(len(win_pids_sorted)),
        "n_2d_obs_total": int(len(obs_pid)),
        "n_dt_frames": int(len(dt_frames)),
        "n_exp099_wx": int(np.sum(wx_mask_99)),
        "baseline_a2": {
            "he": e_he,
            "gndpre": e_pre,
            "c3": e_c3,
            "c3_deg": bool(c3_dg["degenerate"]),
            "dt6": e_dt,
        },
        "npz_path": str(npz_path),
        "npz_size_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
        "elapsed_s": round(time.time() - t0, 2),
    }
    json_path.write_text(json.dumps(meta, indent=2, default=_json_default))
    print(f"  Saved {npz_path} ({meta['npz_size_mb']:.2f} MB) in {meta['elapsed_s']:.1f}s", flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["04", "06"])
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    for s in args.seqs:
        extract_seq(s, args.cache_dir)


if __name__ == "__main__":
    main()
