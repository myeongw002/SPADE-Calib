#!/usr/bin/env python3
"""Precompute GT-free Surface & per-frame DT information caches for SPADE-Calib.

Caches lightweight (~1-5 KB/frame) geometry features + 6x6 information matrices
(NO float32 DT maps stored on disk or retained in RAM) under:
  outputs/complementary_scene_selection_cache/

Strictly GT-free: never reads or uses ``d.xgt`` or ``calib.txt`` poses.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import resource
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import get_git_commit, solve_p2plane_twostage_degguard
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_improvements_64ch import exact_within_dp_partition
from eval_normal_c2f_calib import attach_sfm_normals
from eval_pbacalib_rayplane import extract_window_with_poses
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.complementary_selection import (
    GEOMETRY_FEATURE_NAMES,
    bilinear_sample_and_grad,
    build_gt_free_perturbation_hypotheses,
    compute_edge_and_dt_map,
    compute_surface_information,
    dt_point_jacobian,
    extract_frame_dt_info,
    extract_lidar_depth_disc_points,
    make_cache_key,
)
from spade_calib.selection.scale_segmentation import estimate_pair_scales

DEFAULT_CFG = ROOT / "results/complementary_scene_selection_20261221/configs/experiment_config.json"
DEFAULT_CACHE = ROOT / "outputs/complementary_scene_selection_cache"
DEFAULT_COV = ROOT / "results/complementary_scene_selection_20261221/coverage"


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _worker_extract_chunk(args: tuple) -> list[dict]:
    """Process a chunk of frames without retaining float32 DT maps."""
    (
        fids,
        lidar_dir_s,
        img_dir_s,
        hyp_Xs,
        K,
        max_pts,
        max_adj_deg,
        dt_gate_px,
        sigma_dt_px,
        compute_hyps,
    ) = args
    cv2.setNumThreads(1)
    lidar_dir = Path(lidar_dir_s)
    img_dir = Path(img_dir_s)
    X_nom = hyp_Xs[0]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    n_hyp = len(hyp_Xs) if compute_hyps else 1

    out: list[dict] = []
    for fid in fids:
        bin_p = lidar_dir / f"{fid:06d}.bin"
        img_p = img_dir / f"{fid:06d}.png"
        if not bin_p.is_file() or not img_p.is_file():
            continue
        gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        H_im, W_im = gray.shape
        edges, dt_map, labels = compute_edge_and_dt_map(gray, need_labels=True)
        pts, lstats = extract_lidar_depth_disc_points(
            bin_p, max_pts=max_pts, max_adj_deg=max_adj_deg
        )

        info = extract_frame_dt_info(
            fid,
            bin_p,
            img_p,
            X_nom,
            K,
            max_pts=max_pts,
            max_adj_deg=max_adj_deg,
            dt_gate_px=dt_gate_px,
            sigma_dt_px=sigma_dt_px,
            compute_both_jacobians=True,
            preloaded_pts=pts,
            preloaded_dt=(edges, dt_map, labels),
            preloaded_gray=gray,
        )
        # Restore exact raw/ang stats from extract_lidar_depth_disc_points
        info["n_raw_jumps"] = int(lstats["n_raw_jumps"])
        info["n_ang_kept"] = int(lstats["n_ang_kept"])
        info["features"]["n_depth_disc"] = float(lstats["n_depth_disc"])

        # Multi-hypothesis per-frame H_i^(m) sharing the SAME DT map & LiDAR points!
        H_hyps = np.zeros((n_hyp, 6, 6), dtype=np.float64)
        H_hyps[0] = info["H_i_mode_A"] if "H_i_mode_A" in info else info["H_i"]
        if compute_hyps and len(pts) >= 20:
            for m in range(1, n_hyp):
                Xm = hyp_Xs[m]
                Rm, tm = Xm[:3, :3], Xm[:3, 3]
                pc = pts @ Rm.T + tm
                ok = pc[:, 2] >= 2.0
                if not np.any(ok):
                    continue
                pm, pcm = pts[ok], pc[ok]
                u = fx * pcm[:, 0] / pcm[:, 2] + cx
                v = fy * pcm[:, 1] / pcm[:, 2] + cy
                in_b = (u >= 2.0) & (u < W_im - 2.0) & (v >= 2.0) & (v < H_im - 2.0)
                if not np.any(in_b):
                    continue
                dm, gu, gv = bilinear_sample_and_grad(dt_map, u[in_b], v[in_b])
                gn = np.hypot(gu, gv)
                act = (dm <= dt_gate_px) & (gn > 1e-6)
                if not np.any(act):
                    continue
                da = dm[act]
                w_eff = (1.0 / (1.0 + (da / sigma_dt_px) ** 2)) / (sigma_dt_px ** 2)
                J = dt_point_jacobian(pm[in_b][act], Xm, K, np.column_stack([gu[act], gv[act]]))
                Hm = (J * w_eff[:, None]).T @ J
                H_hyps[m] = 0.5 * (Hm + Hm.T)

        out.append({
            "frame_id": int(fid),
            "valid": bool(info["valid"]),
            "feat_vec": np.array([info["features"][k] for k in GEOMETRY_FEATURE_NAMES], dtype=np.float32),
            "H_A": np.asarray(info.get("H_i_mode_A", info["H_i"]), dtype=np.float64),
            "H_B": np.asarray(info["H_i_mode_B"], dtype=np.float64),
            "H_geom": np.asarray(info["H_i_geom_only"], dtype=np.float64),
            "H_conf": np.asarray(info["H_i_conf"], dtype=np.float64),
            "H_hyps": H_hyps,
            "n_raw_jumps": int(info["n_raw_jumps"]),
            "n_ang_kept": int(info["n_ang_kept"]),
            "n_excl_z": int(info["n_excluded_near_z"]),
            "n_excl_oob": int(info["n_excluded_oob"]),
            "n_excl_zg": int(info["n_excluded_zero_grad"]),
            "med_dt_px": float(info["med_dt_px"]) if info["med_dt_px"] is not None else float("nan"),
            "mean_dt_px": float(info["mean_dt_px"]) if info["mean_dt_px"] is not None else float("nan"),
            "grad_norm_mean": float(info["grad_norm_mean"]),
        })
    return out


def _load_or_build_f_surface(seq: str, multi_items: list[dict], cov_dir: Path) -> tuple[list[int], str]:
    cov_path = cov_dir / f"seq_{seq}_frame_sets.json"
    if cov_path.is_file():
        with open(cov_path) as f:
            data = json.load(f)
        for key in ("F_surface", "f_surface", "surface_frame_ids"):
            if key in data:
                return sorted(set(int(x) for x in data[key])), str(cov_path)
    f_surf = sorted(set(int(fid) for it in multi_items for fid in it.get("frame_ids", [])))
    return f_surf, "computed_from_multi_items"


def process_seq(
    seq: str,
    cfg: dict,
    cache_dir: Path,
    cov_dir: Path,
    *,
    stride: int = 1,
    workers: int = 8,
    force: bool = False,
    compute_hyps: bool = True,
) -> dict:
    t_start = time.time()
    git_commit = get_git_commit()
    fb = cfg["frozen_baseline"][seq]
    g64_pattern = fb["glim_pattern"]
    sfm_dir = Path(fb["sfm_dir"])
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"
    K = load_kitti_K2(seq)

    max_pts = int(cfg["dt_max_pts_per_frame"])
    max_adj_deg = float(cfg["dt_max_adj_deg"])
    dt_gate_px = float(cfg["dt_gate_px"])
    sigma_dt_px = float(cfg["dt_f_scale_px"])
    sigma_s_m = float(cfg["surface_f_scale_m"])

    # Use frozen C3_Multi pose strictly as the GT-free Stage-1 linearization point,
    # SVD-reorthogonalized onto SO(3) to match Agent B exactly.
    X_c3_frozen = np.asarray(fb["C3_Multi"]["T_camera_lidar"], dtype=np.float64).copy()
    R_raw = X_c3_frozen[:3, :3]
    ortho_err_before = float(np.linalg.norm(R_raw.T @ R_raw - np.eye(3)))
    U_s, _, Vt_s = np.linalg.svd(R_raw)
    X_c3_frozen[:3, :3] = U_s @ np.diag([1.0, 1.0, float(np.linalg.det(U_s @ Vt_s))]) @ Vt_s
    ortho_err_after = float(np.linalg.norm(X_c3_frozen[:3, :3].T @ X_c3_frozen[:3, :3] - np.eye(3)))
    settings = {
        "stride": stride,
        "max_pts": max_pts,
        "max_adj_deg": max_adj_deg,
        "dt_gate_px": dt_gate_px,
        "sigma_dt_px": sigma_dt_px,
        "sigma_s_m": sigma_s_m,
        "compute_hyps": bool(compute_hyps),
        "hyp_t_m": 0.20,
        "hyp_r_deg": 0.50,
        "xc3_reorthogonalized_so3": True,
    }
    cache_key = make_cache_key(
        git_commit=git_commit,
        seq=seq,
        data_paths=[str(lidar_dir), str(img_dir), str(sfm_dir), str(g64_pattern)],
        initial_X=X_c3_frozen,
        settings=settings,
    )
    npz_path = cache_dir / f"seq_{seq}_{cache_key}.npz"
    meta_path = cache_dir / f"seq_{seq}_{cache_key}.json"
    if npz_path.is_file() and meta_path.is_file() and not force:
        with open(meta_path) as f:
            meta = json.load(f)
        meta["cold_vs_warm"] = "warm"
        print(f"[CACHE HIT] seq {seq} -> {npz_path.name} ({meta['n_frames_cached']} frames)", flush=True)
        return meta

    # 1. Reconstruct GT-free Stage-1 multi_items & Surface information H_S
    t_surf0 = time.time()
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=g64_pattern,
        only64=True, allow_clock_difference=True, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64 = d.pairs["64"]
    n_matched = len(d.ids)
    max_k_cap = max(12, n_matched // 100)

    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy(); X0_t0[:3, 3] = 0.0
    ev = estimate_pair_scales(p64, X0_t0, d.ss)
    part_multi, _ = exact_within_dp_partition(p64, n_matched, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True)
    mask_multi = ev.valid & (part_multi.groups(p64) >= 0)
    fit_multi, _, _, _, _ = w.model(p64, part_multi, mask_multi, mask_multi, mask_multi, X0_t0, ev, d.ss, d.hs)
    X_he_multi, scales_multi = fit_multi.T_camera_lidar, fit_multi.scales

    images_2d = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    T_glim = load_glim_se3(Path(g64_pattern.format(seq=seq)).expanduser().resolve())

    multi_items = []
    for k, (a, b) in enumerate(part_multi.intervals):
        s_k = float(scales_multi[k])
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            it = extract_window_with_poses(
                k, max(sa, smid - 40), min(sb, smid + 41), s_k, d, T_glim, lidar_dir, images_2d, tracks
            )
            if it is not None:
                multi_items.append(it)

    attach_anchor_raw_trees(seq, multi_items)
    attach_sfm_normals(multi_items)
    X_pre_m, _ = estimate_ground_offset_prealign(X_he_multi, multi_items)
    X_c3, c3_diag = solve_p2plane_twostage_degguard(
        X_pre_m, multi_items, eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True, legacy_c3_fine_match=True
    )
    c3_diff_t_cm = float(np.linalg.norm(X_c3[:3, 3] - X_c3_frozen[:3, 3]) * 100.0)
    c3_diff_r_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(X_c3[:3, :3].T @ X_c3_frozen[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))

    # Compute Surface information at strict SO(3) X_c3_frozen (exact alignment with Agent B)
    X_c3_use = X_c3_frozen
    surf_info = compute_surface_information(
        X_c3_use, multi_items,
        f_scale=sigma_s_m,
        use_plane_thickness=False,
        include_scale_uncertainty=True,
        eig_thresh=1.0,
        rot_eig_thresh=10.0,
    )
    surf_info_thick = compute_surface_information(
        X_c3_use, multi_items,
        f_scale=sigma_s_m,
        use_plane_thickness=True,
        include_scale_uncertainty=False,
        eig_thresh=1.0,
        rot_eig_thresh=10.0,
    )

    hyps = build_gt_free_perturbation_hypotheses(X_c3_use, t_step_m=0.20, r_step_deg=0.50)
    hyp_labels = [lbl for lbl, _ in hyps]
    hyp_Xs = [Xh for _, Xh in hyps] if compute_hyps else [X_c3_use]
    H_S_hyps = np.stack([
        compute_surface_information(Xh, multi_items, f_scale=sigma_s_m)["H_S"]
        for Xh in hyp_Xs
    ], axis=0)

    f_surface, f_surf_src = _load_or_build_f_surface(seq, multi_items, cov_dir)
    t_surf_s = time.time() - t_surf0

    # 2. Extract per-frame DT features & 6x6 H_i over F_raw (parallelized, zero DT maps kept)
    t_dt0 = time.time()
    all_imgs = sorted(img_dir.glob("*.png"))
    all_raw_fids = [int(p.stem) for p in all_imgs]
    cand_fids = all_raw_fids[::max(1, stride)]
    n_workers = max(1, min(workers, len(cand_fids)))
    chunks = [cand_fids[i::n_workers] for i in range(n_workers)]
    tasks = [
        (
            ch, str(lidar_dir), str(img_dir), hyp_Xs, K,
            max_pts, max_adj_deg, dt_gate_px, sigma_dt_px, compute_hyps,
        )
        for ch in chunks if ch
    ]
    rows: list[dict] = []
    if n_workers == 1:
        for t in tasks:
            rows.extend(_worker_extract_chunk(t))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for part in ex.map(_worker_extract_chunk, tasks):
                rows.extend(part)
    rows.sort(key=lambda r: r["frame_id"])
    t_dt_s = time.time() - t_dt0

    # Pack into compact NPZ
    fids_arr = np.array([r["frame_id"] for r in rows], dtype=np.int32)
    valid_arr = np.array([r["valid"] for r in rows], dtype=bool)
    feats_arr = np.stack([r["feat_vec"] for r in rows], axis=0)
    H_A_arr = np.stack([r["H_A"] for r in rows], axis=0)
    H_B_arr = np.stack([r["H_B"] for r in rows], axis=0)
    H_geom_arr = np.stack([r["H_geom"] for r in rows], axis=0)
    H_conf_arr = np.stack([r["H_conf"] for r in rows], axis=0)
    H_hyps_arr = np.stack([r["H_hyps"] for r in rows], axis=0)
    stats_arr = np.column_stack([
        [r["n_raw_jumps"] for r in rows],
        [r["n_ang_kept"] for r in rows],
        [r["n_excl_z"] for r in rows],
        [r["n_excl_oob"] for r in rows],
        [r["n_excl_zg"] for r in rows],
    ]).astype(np.int32)
    dt_px_arr = np.column_stack([
        [r["med_dt_px"] for r in rows],
        [r["mean_dt_px"] for r in rows],
        [r["grad_norm_mean"] for r in rows],
    ]).astype(np.float32)

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        frame_ids=fids_arr,
        valid=valid_arr,
        features=feats_arr,
        H_A=H_A_arr,
        H_B=H_B_arr,
        H_geom=H_geom_arr,
        H_conf=H_conf_arr,
        H_hyps=H_hyps_arr,
        stats=stats_arr,
        dt_px=dt_px_arr,
        X_c3=X_c3_use,
        H_S=surf_info["H_S"],
        H_S_raw=surf_info["H_S_raw"],
        H_S_ground_only=surf_info["H_S_ground_only"],
        H_S_thick=surf_info_thick["H_S"],
        H_S_scale_marg=(
            surf_info["H_S_scale_marg"]
            if surf_info["H_S_scale_marg"] is not None
            else np.zeros((6, 6), dtype=np.float64)
        ),
        H_S_hyps=H_S_hyps,
        weak_eigvecs=surf_info["weak_eigvecs"],
        K=K,
        f_surface=np.array(f_surface, dtype=np.int32),
        matched_ids=np.array([int(x) for x in d.ids], dtype=np.int32),
    )

    total_s = time.time() - t_start
    meta = {
        "seq": seq,
        "git_commit": git_commit,
        "cache_key": cache_key,
        "npz_path": str(npz_path),
        "cold_vs_warm": "cold",
        "settings": settings,
        "feature_names": list(GEOMETRY_FEATURE_NAMES),
        "hyp_labels": hyp_labels[:len(hyp_Xs)],
        "n_raw_total": len(all_raw_fids),
        "n_matched_sfm": int(n_matched),
        "n_frames_cached": int(len(rows)),
        "n_frames_valid_dt": int(np.sum(valid_arr)),
        "n_f_surface": len(f_surface),
        "f_surface_source": f_surf_src,
        "n_windows": len(multi_items),
        "deg_multi": bool(c3_diag["degenerate"]),
        "c3_status": c3_diag["status"],
        "xc3_reorthogonalized_so3": True,
        "xc3_ortho_err_before_svd": ortho_err_before,
        "xc3_ortho_err_after_svd": ortho_err_after,
        "c3_recompute_diff_vs_frozen_t_cm": round(c3_diff_t_cm, 4),
        "c3_recompute_diff_vs_frozen_r_deg": round(c3_diff_r_deg, 5),
        "surface_info": {
            "n_corresp": int(surf_info["n_corresp"]),
            "n_groups": surf_info["n_groups"],
            "fallback_mode": surf_info["fallback_mode"],
            "eig_tt": [float(x) for x in surf_info["eig_tt"]],
            "eig_tm": [float(x) for x in surf_info["eig_tm"]],
            "eig_rr": [float(x) for x in surf_info["eig_rr"]],
            "eig_tm_raw": [float(x) for x in surf_info["eig_tm_raw"]],
            "cond_tm": float(surf_info["cond_tm"]) if np.isfinite(surf_info["cond_tm"]) else None,
            "eff_rank": int(surf_info["eff_rank"]),
            "m3_gnd_removed": int(surf_info["m3_gnd_removed"]),
            "scale_marg_eig_tm": (
                [float(x) for x in np.linalg.eigvalsh(
                    surf_info["H_S_scale_marg"][3:, 3:]
                    - surf_info["H_S_scale_marg"][3:, :3]
                    @ np.linalg.pinv(surf_info["H_S_scale_marg"][:3, :3], rcond=1e-9)
                    @ surf_info["H_S_scale_marg"][:3, 3:]
                )]
                if surf_info["H_S_scale_marg"] is not None
                else None
            ),
        },
        "surf_time_s": round(t_surf_s, 2),
        "dt_extract_time_s": round(t_dt_s, 2),
        "preprocess_time_s": round(total_s, 2),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "npz_size_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[SEQ {seq}] cached {len(rows)}/{len(all_raw_fids)} frames (valid={meta['n_frames_valid_dt']}, "
        f"F_surf={len(f_surface)}, deg={meta['deg_multi']}, c3_diff={c3_diff_t_cm:.3f}cm/{c3_diff_r_deg:.4f}d) | "
        f"surf={t_surf_s:.1f}s dt={t_dt_s:.1f}s tot={total_s:.1f}s | "
        f"size={meta['npz_size_mb']:.2f}MB rss={meta['peak_rss_mb']:.0f}MB",
        flush=True,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["01", "04", "06", "07", "09"])
    parser.add_argument("--cfg", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--cov-dir", type=Path, default=DEFAULT_COV)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-hyps", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    with open(args.cfg) as f:
        cfg = json.load(f)

    manifest = {}
    for seq in args.seqs:
        manifest[seq] = process_seq(
            seq, cfg, args.cache_dir, args.cov_dir,
            stride=args.stride, workers=args.workers,
            force=args.force, compute_hyps=not args.no_hyps,
        )
    idx_path = args.cache_dir / "latest_manifest.json"
    existing = {}
    if idx_path.is_file():
        with open(idx_path) as f:
            existing = json.load(f)
    existing.update(manifest)
    with open(idx_path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"\nUpdated manifest -> {idx_path}", flush=True)


if __name__ == "__main__":
    main()
