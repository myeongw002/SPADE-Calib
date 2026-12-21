#!/usr/bin/env python3
"""Shared helpers for EXP-3 (DT sampling ablation) and EXP-4 (DT convergence basin).

Does NOT modify any existing solver code or baseline outputs.
Provides:
  - Frozen config loader (`load_experiment_config`)
  - Exact `F_raw`, `F_surface`, `F_unused`, `part_multi.boundaries`, window intervals
  - Exact single-frame Canny+DT+angular-adjacency extraction (identical to `extract_dt_frames_angular`)
  - Instrumented exact copies of `solve_dt_refine_v2` and `solve_dt_rfixed` with optional:
      * uint16-quantized DT maps (scale=50.0, 0.02 px precision) for memory-safe D9_ALL
      * full optimizer diagnostics (`nfev`, `optimality`, `message`, `cost`, `||J^T r||`, `||J||`, `H_tt`, per-frame `n_dt`)
      * fixed-seed active-point subsampling for point-budget-matched ablations
      * fixed active correspondences mode (for 1D cost profiles)
"""
from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts/experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/experiments"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_improvements_64ch import exact_within_dp_partition
from eval_joint_3way_dt import bilinear_sample_dt
from eval_normal_c2f_calib import attach_sfm_normals
from eval_pbacalib_rayplane import extract_window_with_poses
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import estimate_pair_scales

STUDY_DIR = ROOT / "results" / "complementary_scene_selection_20261221"
CONFIG_PATH = STUDY_DIR / "configs" / "experiment_config.json"
DT_U16_SCALE = 50.0  # 0.02 px precision, range [0, 1310.7] px


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def get_peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def load_experiment_config() -> dict:
    with open(CONFIG_PATH) as f:
        return json.load(f)


def project_so3(X: np.ndarray) -> np.ndarray:
    """Re-orthogonalize upper-left 3x3 block onto SO(3) via SVD."""
    Xo = np.array(X, dtype=np.float64, copy=True)
    U, _, Vt = np.linalg.svd(Xo[:3, :3])
    s = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    Xo[:3, :3] = U @ np.diag([1.0, 1.0, s]) @ Vt
    return Xo


def glim_pattern_for_seq(seq: str) -> str:
    if seq == "00":
        return "~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt"
    return G64_PATTERN


def get_seq_dirs(seq: str) -> tuple[Path, Path]:
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"
    return lidar_dir, img_dir


def get_f_raw(seq: str) -> list[int]:
    """All synchronized (image_2/{f:06d}.png, velodyne/{f:06d}.bin) frame IDs on disk."""
    lidar_dir, img_dir = get_seq_dirs(seq)
    img_ids = {int(p.stem) for p in img_dir.glob("*.png")}
    lid_ids = {int(p.stem) for p in lidar_dir.glob("*.bin")}
    return sorted(img_ids & lid_ids)


def load_seq_he_inputs(seq: str):
    pat = glim_pattern_for_seq(seq)
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=pat,
        only64=True, allow_clock_difference=True, lag=10,
    )
    return cmp_he.inputs(cmp_args, seq), pat


def compute_frame_sets(seq: str, cache_path: Path | None = None) -> dict:
    """Compute exact F_raw, F_surface, F_unused, part_multi boundaries, and accepted windows.

    Checks Agent A's `coverage/seq_{seq}_frame_sets.json` first if it exists, verifies against
    disk F_raw, and also reads/writes optional local cache to avoid re-running BALM2.
    """
    if cache_path is not None and cache_path.is_file():
        with open(cache_path) as f:
            cached = json.load(f)
        if seq in cached:
            return cached[seq]

    f_raw = get_f_raw(seq)
    agent_a_file = STUDY_DIR / "coverage" / f"seq_{seq}_frame_sets.json"

    d, pat = load_seq_he_inputs(seq)
    n_frames = len(d.ids)

    # Check if Agent A already computed exact F_surface & boundaries
    if agent_a_file.is_file():
        with open(agent_a_file) as f:
            a_data = json.load(f)
        a_sets = a_data.get("sets", a_data)
        f_surf = sorted(int(x) for x in a_sets["F_surface"])
        f_raw_set = set(f_raw)
        f_surf_valid = [x for x in f_surf if x in f_raw_set]
        f_unused = sorted(f_raw_set - set(f_surf_valid))
        part_b = a_data.get("boundaries_matched_idx", a_data.get("part_boundaries", a_data.get("boundaries", [])))
        pwins = a_data.get("planned_windows", a_data.get("window_intervals", []))
        acc_wins = [w_i for w_i in pwins if w_i.get("accepted", True)]
        out = {
            "seq": seq,
            "source": str(agent_a_file),
            "len_d_ids": n_frames,
            "F_raw": f_raw,
            "F_surface": f_surf_valid,
            "F_unused": f_unused,
            "part_boundaries": [int(b) for b in part_b],
            "part_intervals": [[int(part_b[i]), int(part_b[i + 1])] for i in range(len(part_b) - 1)] if len(part_b) >= 2 else [],
            "window_intervals": acc_wins,
            "n_windows": int(a_data.get("n_windows_accepted", len(acc_wins))),
            "n_segments_multi": int(a_data.get("n_segments_multi", max(0, len(part_b) - 1))),
        }
        if cache_path is not None:
            _save_cache_entry(cache_path, seq, out)
        return out

    # Otherwise compute directly using the EXACT eval_core_ablation_af_all11.py loop
    p64 = d.pairs["64"]
    max_k_cap = max(12, n_frames // 100)
    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0
    ev = estimate_pair_scales(p64, X0_t0, d.ss)

    part_multi, _ = exact_within_dp_partition(
        p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True
    )
    mask_multi = ev.valid & (part_multi.groups(p64) >= 0)
    fit_multi, _, _, _, _ = w.model(p64, part_multi, mask_multi, mask_multi, mask_multi, X0_t0, ev, d.ss, d.hs)
    scales_multi = fit_multi.scales

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    T_glim = load_glim_se3(Path(pat.format(seq=seq)).expanduser().resolve())
    lidar_dir, _ = get_seq_dirs(seq)

    multi_items = []
    window_intervals = []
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
                window_intervals.append({
                    "seg": int(k),
                    "anchor_frame": int(it["anchor_frame"]),
                    "start": int(it["frame_ids"][0]),
                    "end": int(it["frame_ids"][-1]),
                    "n_scans": len(it["frame_ids"]),
                    "frame_ids": [int(x) for x in it["frame_ids"]],
                })

    f_surf = sorted({int(f) for it in multi_items for f in it["frame_ids"]})
    f_raw_set = set(f_raw)
    f_unused = sorted(f_raw_set - set(f_surf))

    out = {
        "seq": seq,
        "source": "computed_eval_core_ablation_af_all11",
        "len_d_ids": n_frames,
        "F_raw": f_raw,
        "F_surface": f_surf,
        "F_unused": f_unused,
        "part_boundaries": [int(b) for b in part_multi.boundaries],
        "part_intervals": [[int(a), int(b)] for a, b in part_multi.intervals],
        "window_intervals": window_intervals,
        "n_windows": len(multi_items),
        "n_segments_multi": len(part_multi.intervals),
    }
    if cache_path is not None:
        _save_cache_entry(cache_path, seq, out)
    return out


def _save_cache_entry(cache_path: Path, seq: str, entry: dict) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if cache_path.is_file():
        with open(cache_path) as f:
            data = json.load(f)
    data[seq] = entry
    with open(cache_path, "w") as f:
        json.dump(data, f, indent=2)


def extract_single_dt_frame(
    f: int,
    lidar_dir: Path,
    img_dir: Path,
    *,
    max_pts_per_frame: int = 600,
    max_adj_deg: float = 1.5,
    use_u16: bool = False,
) -> tuple[dict | None, int, int]:
    """Exact single-frame logic matching `eval_p1_ablation_all11.extract_dt_frames_angular`."""
    img_p = img_dir / f"{f:06d}.png"
    bin_p = lidar_dir / f"{f:06d}.bin"
    if not img_p.is_file() or not bin_p.is_file():
        return None, 0, 0
    gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, 0, 0
    H, W = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0.8)
    edges = cv2.Canny(blur, 60, 150)
    dt_map = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5).astype(np.float32)
    dt_map = cv2.GaussianBlur(dt_map, (3, 3), 0.7)

    raw = np.fromfile(bin_p, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    rng = np.linalg.norm(raw, axis=1)
    valid_r = rng > 1e-3
    unit = np.zeros_like(raw)
    unit[valid_r] = raw[valid_r] / rng[valid_r, None]

    cos_thresh = float(np.cos(np.deg2rad(max_adj_deg)))
    dr = np.abs(np.diff(rng))
    cos_ang = np.einsum("ij,ij->i", unit[:-1], unit[1:])
    raw_jump = (dr > 0.6) & valid_r[:-1] & valid_r[1:]
    ang_jump = raw_jump & (cos_ang >= cos_thresh)

    n_raw_j = int(np.sum(raw_jump))
    n_ang_j = int(np.sum(ang_jump))

    jump_idx = np.flatnonzero(ang_jump)
    if len(jump_idx) == 0:
        return None, n_raw_j, n_ang_j
    fg_idx = np.where(rng[jump_idx] < rng[jump_idx + 1], jump_idx, jump_idx + 1)
    fg_idx = np.unique(fg_idx)
    pts = raw[fg_idx]
    m = (pts[:, 0] >= 3.0) & (pts[:, 0] <= 28.0) & (np.abs(pts[:, 1]) <= 18.0) & (pts[:, 2] >= -1.2)
    pts = pts[m]
    if len(pts) < 20:
        return None, n_raw_j, n_ang_j
    if len(pts) > max_pts_per_frame:
        sub = np.linspace(0, len(pts) - 1, max_pts_per_frame).round().astype(int)
        pts = pts[sub]

    if use_u16:
        dt_store = np.clip(np.rint(dt_map * DT_U16_SCALE), 0, 65535).astype(np.uint16)
        dt_scale = float(DT_U16_SCALE)
    else:
        dt_store = dt_map
        dt_scale = 1.0

    return dict(frame=int(f), pts=pts, dt=dt_store, dt_scale=dt_scale, H=int(H), W=int(W)), n_raw_j, n_ang_j


def extract_dt_frames_by_ids(
    fids: list[int],
    lidar_dir: Path,
    img_dir: Path,
    *,
    max_pts_per_frame: int = 600,
    max_adj_deg: float = 1.5,
    use_u16: bool = False,
    n_workers: int = 1,
) -> tuple[list[dict], dict]:
    """Extract DT frames for an explicit list of frame IDs (preserving order)."""
    t0 = time.time()
    n_raw_jumps = 0
    n_ang_kept = 0
    dt_frames = []
    if n_workers > 1 and len(fids) > 100:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(
                lambda f: extract_single_dt_frame(
                    f, lidar_dir, img_dir,
                    max_pts_per_frame=max_pts_per_frame,
                    max_adj_deg=max_adj_deg,
                    use_u16=use_u16,
                ),
                fids,
            ))
    else:
        results = [
            extract_single_dt_frame(
                f, lidar_dir, img_dir,
                max_pts_per_frame=max_pts_per_frame,
                max_adj_deg=max_adj_deg,
                use_u16=use_u16,
            )
            for f in fids
        ]
    for df, nr, na in results:
        n_raw_jumps += nr
        n_ang_kept += na
        if df is not None:
            dt_frames.append(df)
    stats = {
        "n_nominated": len(fids),
        "n_valid_frames": len(dt_frames),
        "n_raw_jumps": n_raw_jumps,
        "n_ang_kept": n_ang_kept,
        "ang_kept_ratio": round(float(n_ang_kept / max(n_raw_jumps, 1)), 4),
        "max_adj_deg": max_adj_deg,
        "use_u16": bool(use_u16),
        "preprocess_s": round(time.time() - t0, 3),
    }
    return dt_frames, stats


def bilinear_sample_dt_scaled(dt_map: np.ndarray, u: np.ndarray, v: np.ndarray, dt_scale: float = 1.0) -> np.ndarray:
    if dt_scale == 1.0 and dt_map.dtype == np.float32:
        return bilinear_sample_dt(dt_map, u, v)
    H, W = dt_map.shape
    u_c = np.clip(u, 0.0, W - 1.001)
    v_c = np.clip(v, 0.0, H - 1.001)
    x0 = u_c.astype(np.int32)
    y0 = v_c.astype(np.int32)
    dx = u_c - x0
    dy = v_c - y0
    v00 = dt_map[y0, x0].astype(np.float64)
    v10 = dt_map[y0, x0 + 1].astype(np.float64)
    v01 = dt_map[y0 + 1, x0].astype(np.float64)
    v11 = dt_map[y0 + 1, x0 + 1].astype(np.float64)
    val = (1.0 - dx) * (1.0 - dy) * v00 + dx * (1.0 - dy) * v10 + (1.0 - dx) * dy * v01 + dx * dy * v11
    return val / dt_scale


def legacy_dt_frame_ids(n_total_frames: int, n_keyframes: int = 24) -> list[int]:
    f_start = min(15, n_total_frames // 10)
    f_end = max(f_start + 1, n_total_frames - 15)
    return sorted(set(np.linspace(f_start, f_end, min(n_keyframes, f_end - f_start)).round().astype(int).tolist()))


def eval_dt_active_and_residuals(
    X: np.ndarray,
    dt_frames: list[dict],
    K: np.ndarray,
    *,
    dt_gate_px: float,
    oob_penalty: bool = True,
) -> tuple[list[tuple], int, int, list[int]]:
    """Collect active gated DT points at pose X."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    R_cur, t_cur = X[:3, :3], X[:3, 3]
    dt_active = []
    n_dt_tot = 0
    n_in_bounds_tot = 0
    contrib_fids = []
    for df in dt_frames:
        pts = df["pts"]
        pc = pts @ R_cur.T + t_cur
        ok = pc[:, 2] >= 2.0
        if not np.any(ok):
            continue
        pts_ok, pc_ok = pts[ok], pc[ok]
        u = fx * pc_ok[:, 0] / pc_ok[:, 2] + cx
        v = fy * pc_ok[:, 1] / pc_ok[:, 2] + cy
        in_b = (u >= 2.0) & (u < df["W"] - 2.0) & (v >= 2.0) & (v < df["H"] - 2.0)
        if not np.any(in_b):
            continue
        n_in_bounds_tot += int(np.sum(in_b))
        pts_b = pts_ok[in_b]
        sc = df.get("dt_scale", 1.0)
        d_vals = bilinear_sample_dt_scaled(df["dt"], u[in_b], v[in_b], sc)
        keep_dt = d_vals <= dt_gate_px
        n_k = int(np.sum(keep_dt))
        if n_k > 0:
            dt_active.append((df["frame"], pts_b[keep_dt], df["dt"], sc, df["W"], df["H"]))
            n_dt_tot += n_k
            contrib_fids.append(int(df["frame"]))
    return dt_active, n_dt_tot, n_in_bounds_tot, contrib_fids


def subsample_dt_active(dt_active: list[tuple], target_n: int, seed: int = 0) -> tuple[list[tuple], int]:
    """Randomly subsample across all active points to exact `target_n` (fixed seed)."""
    total = sum(len(item[1]) for item in dt_active)
    if target_n >= total:
        return dt_active, total
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(total, size=target_n, replace=False))
    out = []
    offset = 0
    for fid, pts_b, dt_map, sc, W_im, H_im in dt_active:
        m = len(pts_b)
        lo = np.searchsorted(chosen, offset, side="left")
        hi = np.searchsorted(chosen, offset + m, side="left")
        if hi > lo:
            idx = chosen[lo:hi] - offset
            out.append((fid, pts_b[idx], dt_map, sc, W_im, H_im))
        offset += m
    return out, sum(len(item[1]) for item in out)


def solve_dt_refine_v2_diag(
    X_init: np.ndarray,
    dt_frames: list[dict],
    K: np.ndarray,
    *,
    rot_prior_deg: float | None = None,
    outer_iters: int = 2,
    f_scale_dt_px: float = 3.0,
    dt_gate_px: float = 15.0,
    oob_penalty: bool = True,
    match_active_n: int | None = None,
    match_seed: int = 0,
    return_full_diag: bool = False,
) -> tuple[np.ndarray, dict]:
    """Exact instrumented version of `eval_p1_ablation_all11.solve_dt_refine_v2`."""
    t_start = time.time()
    X = X_init.copy()
    R_prior = X_init[:3, :3].copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {
        "n_dt": 0, "n_dt_iter0": 0, "n_in_bounds_iter0": 0,
        "contributing_frame_ids": [], "per_frame_n_dt": {},
        "med_dt_px": None, "oob_ratio": 0.0,
        "opt_success": False, "opt_status": None, "opt_message": "insufficient_pts",
        "nfev": 0, "opt_optimality": None, "refine_s": 0.0,
    }
    outer_logs = []

    for it in range(outer_iters):
        dt_active, n_dt_tot, n_in_b, contrib_fids = eval_dt_active_and_residuals(
            X, dt_frames, K, dt_gate_px=dt_gate_px, oob_penalty=oob_penalty
        )
        if it == 0:
            last_diag["n_dt_iter0"] = n_dt_tot
            last_diag["n_in_bounds_iter0"] = n_in_b
        if match_active_n is not None and n_dt_tot > match_active_n:
            dt_active, n_dt_tot = subsample_dt_active(dt_active, match_active_n, seed=match_seed + it)
            contrib_fids = [int(a[0]) for a in dt_active]
        if n_dt_tot < 50:
            last_diag["opt_message"] = f"n_dt_tot={n_dt_tot}<50"
            break

        w_dt = np.full(n_dt_tot, 1.0 / n_dt_tot, dtype=np.float64)
        use_rp = rot_prior_deg is not None and rot_prior_deg > 0
        sigma_r_rad = np.deg2rad(rot_prior_deg) if use_rp else 1.0
        w_rp = np.full(3, 0.05 / 3.0, dtype=np.float64) if use_rp else np.zeros(0)

        def loss_fn(z: np.ndarray) -> np.ndarray:
            out = np.empty((3, len(z)), dtype=np.float64)
            out[0, :n_dt_tot] = w_dt * np.log1p(z[:n_dt_tot])
            out[1, :n_dt_tot] = w_dt / (1.0 + z[:n_dt_tot])
            out[2, :n_dt_tot] = -w_dt / ((1.0 + z[:n_dt_tot]) ** 2)
            if use_rp:
                out[0, n_dt_tot:] = w_rp * z[n_dt_tot:]
                out[1, n_dt_tot:] = w_rp
                out[2, n_dt_tot:] = 0.0
            return out

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()

        def fun(xi: np.ndarray) -> np.ndarray:
            R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
            t = t0 + xi[3:6]
            parts = []
            for _fid, pts_b, dt_map, sc, W_im, H_im in dt_active:
                pc = pts_b @ R.T + t
                if oob_penalty:
                    z_raw = pc[:, 2]
                    zc = np.maximum(z_raw, 1.0)
                    u = fx * pc[:, 0] / zc + cx
                    v = fy * pc[:, 1] / zc + cy
                    d_in = bilinear_sample_dt_scaled(dt_map, u, v, sc)
                    dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
                    dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
                    dz_out = np.maximum(0.0, 1.0 - z_raw) * 20.0
                    is_oob = (z_raw < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)
                    val = np.where(is_oob, dt_gate_px + np.hypot(dx_out, dy_out) + dz_out, d_in)
                    parts.append(val / f_scale_dt_px)
                else:
                    zc = np.maximum(pc[:, 2], 0.5)
                    u = fx * pc[:, 0] / zc + cx
                    v = fy * pc[:, 1] / zc + cy
                    parts.append(bilinear_sample_dt_scaled(dt_map, u, v, sc) / f_scale_dt_px)
            if use_rp:
                dR = R @ R_prior.T
                rv = Rotation.from_matrix(dR).as_rotvec()
                parts.append(rv / sigma_r_rad)
            return np.concatenate(parts)

        r0_vec = fun(np.zeros(6))
        cost0 = 0.5 * float(np.sum(loss_fn(r0_vec ** 2)[0]))

        res = least_squares(
            fun, np.zeros(6), method="trf", loss=loss_fn,
            x_scale="jac", diff_step=1e-4, max_nfev=45, ftol=1e-7, xtol=1e-7,
        )
        opt_ok = bool(res.success) and np.all(np.isfinite(res.x))
        if opt_ok:
            X_new = np.eye(4, dtype=np.float64)
            X_new[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
            X_new[:3, 3] = t0 + res.x[3:6]
            X = X_new

        dt_end = []
        n_oob = 0
        Rf, tf = X[:3, :3], X[:3, 3]
        for _fid, pts_b, dt_map, sc, W_im, H_im in dt_active:
            pc = pts_b @ Rf.T + tf
            zc = np.maximum(pc[:, 2], 0.5)
            u = fx * pc[:, 0] / zc + cx
            v = fy * pc[:, 1] / zc + cy
            n_oob += int(np.sum((pc[:, 2] < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)))
            dt_end.append(bilinear_sample_dt_scaled(dt_map, u, v, sc))

        it_log = {
            "iter": it,
            "n_dt": n_dt_tot,
            "cost_init": cost0,
            "cost_final": float(res.cost),
            "res_x": [float(v) for v in res.x],
            "status": int(res.status),
            "success": bool(res.success),
            "message": str(res.message),
            "nfev": int(res.nfev),
            "optimality": float(res.optimality),
        }
        if return_full_diag:
            # Weighted gradient and Gauss-Newton Hessian at res.x
            J = res.jac
            z = res.fun ** 2
            rho = loss_fn(z)
            g = J.T @ (rho[1] * res.fun)
            H = J.T @ (rho[1][:, None] * J)
            eig_H = np.linalg.eigvalsh(H)
            eig_Htt = np.linalg.eigvalsh(H[3:6, 3:6])
            it_log.update({
                "grad_norm": float(np.linalg.norm(g)),
                "jac_norm": float(np.linalg.norm(J)),
                "jac_col_norms": [float(v) for v in np.linalg.norm(J, axis=0)],
                "eigvals_H": [float(v) for v in eig_H],
                "eigvals_Htt": [float(v) for v in eig_Htt],
            })
        outer_logs.append(it_log)

        last_diag = {
            "n_dt": n_dt_tot,
            "n_dt_iter0": last_diag["n_dt_iter0"],
            "n_in_bounds_iter0": last_diag["n_in_bounds_iter0"],
            "contributing_frame_ids": contrib_fids,
            "per_frame_n_dt": {int(a[0]): int(len(a[1])) for a in dt_active},
            "med_dt_px": round(float(np.median(np.concatenate(dt_end))), 3),
            "oob_ratio": round(float(n_oob / max(n_dt_tot, 1)), 5),
            "opt_success": opt_ok,
            "opt_status": int(res.status),
            "opt_message": str(res.message),
            "nfev": int(sum(x["nfev"] for x in outer_logs)),
            "opt_optimality": float(res.optimality),
            "cost_init_iter0": outer_logs[0]["cost_init"],
            "cost_final": float(res.cost),
            "refine_s": round(time.time() - t_start, 3),
        }
        if return_full_diag:
            last_diag["outer_logs"] = outer_logs
            last_diag["grad_norm"] = outer_logs[-1]["grad_norm"]
            last_diag["eigvals_Htt"] = outer_logs[-1]["eigvals_Htt"]

    return X, last_diag


def solve_dt_rfixed_diag(
    X_init: np.ndarray,
    dt_frames: list[dict],
    K: np.ndarray,
    *,
    outer_iters: int = 3,
    f_scale_dt_px: float = 4.0,
    dt_gate_px: float = 30.0,
    oob_penalty: bool = True,
    match_active_n: int | None = None,
    match_seed: int = 0,
    return_full_diag: bool = False,
) -> tuple[np.ndarray, dict]:
    """Exact instrumented version of `eval_c3_degguard_all11.solve_dt_rfixed`."""
    t_start = time.time()
    X = X_init.copy()
    R_fix = X[:3, :3].copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {
        "n_dt": 0, "n_dt_iter0": 0, "n_in_bounds_iter0": 0,
        "contributing_frame_ids": [], "per_frame_n_dt": {},
        "med_dt_px": None, "oob_ratio": 0.0,
        "opt_success": False, "opt_status": None, "opt_message": "insufficient_pts",
        "nfev": 0, "opt_optimality": None, "refine_s": 0.0,
    }
    outer_logs = []

    for it in range(outer_iters):
        dt_active, n_dt_tot, n_in_b, contrib_fids = eval_dt_active_and_residuals(
            X, dt_frames, K, dt_gate_px=dt_gate_px, oob_penalty=oob_penalty
        )
        if it == 0:
            last_diag["n_dt_iter0"] = n_dt_tot
            last_diag["n_in_bounds_iter0"] = n_in_b
        if match_active_n is not None and n_dt_tot > match_active_n:
            dt_active, n_dt_tot = subsample_dt_active(dt_active, match_active_n, seed=match_seed + it)
            contrib_fids = [int(a[0]) for a in dt_active]
        if n_dt_tot < 50:
            last_diag["opt_message"] = f"n_dt_tot={n_dt_tot}<50"
            break

        # Pre-rotate points by R_fix just like solve_dt_rfixed
        pr_active = [(fid, pts_b @ R_fix.T, dt_map, sc, W_im, H_im) for fid, pts_b, dt_map, sc, W_im, H_im in dt_active]
        t0 = X[:3, 3].copy()

        def fun_t(dt: np.ndarray) -> np.ndarray:
            t = t0 + dt
            parts = []
            for _fid, pr, dt_map, sc, W_im, H_im in pr_active:
                pc = pr + t
                if oob_penalty:
                    z_raw = pc[:, 2]
                    zc = np.maximum(z_raw, 1.0)
                    u = fx * pc[:, 0] / zc + cx
                    v = fy * pc[:, 1] / zc + cy
                    d_in = bilinear_sample_dt_scaled(dt_map, u, v, sc)
                    dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
                    dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
                    dz_out = np.maximum(0.0, 1.0 - z_raw) * 20.0
                    is_oob = (z_raw < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)
                    parts.append(np.where(is_oob, dt_gate_px + np.hypot(dx_out, dy_out) + dz_out, d_in))
                else:
                    zc = np.maximum(pc[:, 2], 0.5)
                    u = fx * pc[:, 0] / zc + cx
                    v = fy * pc[:, 1] / zc + cy
                    parts.append(bilinear_sample_dt_scaled(dt_map, u, v, sc))
            return np.concatenate(parts)

        r0_vec = fun_t(np.zeros(3))
        z0 = (r0_vec / f_scale_dt_px) ** 2
        cost0 = 0.5 * float(np.sum((f_scale_dt_px ** 2) * np.log1p(z0)))

        res = least_squares(
            fun_t, np.zeros(3), method="trf", loss="cauchy", f_scale=f_scale_dt_px,
            x_scale="jac", diff_step=1e-4, max_nfev=45, ftol=1e-7, xtol=1e-7,
        )
        opt_ok = bool(res.success) and np.all(np.isfinite(res.x))
        if opt_ok:
            X[:3, 3] = t0 + res.x

        dt_end = []
        n_oob = 0
        tf = X[:3, 3]
        for _fid, pr, dt_map, sc, W_im, H_im in pr_active:
            pc = pr + tf
            zc = np.maximum(pc[:, 2], 0.5)
            u = fx * pc[:, 0] / zc + cx
            v = fy * pc[:, 1] / zc + cy
            n_oob += int(np.sum((pc[:, 2] < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)))
            dt_end.append(bilinear_sample_dt_scaled(dt_map, u, v, sc))

        it_log = {
            "iter": it,
            "n_dt": n_dt_tot,
            "cost_init": cost0,
            "cost_final": float(res.cost),
            "res_x": [float(v) for v in res.x],
            "status": int(res.status),
            "success": bool(res.success),
            "message": str(res.message),
            "nfev": int(res.nfev),
            "optimality": float(res.optimality),
        }
        if return_full_diag:
            J = res.jac
            z = (res.fun / f_scale_dt_px) ** 2
            w_c = 1.0 / (1.0 + z)
            g = J.T @ (w_c * res.fun)
            H = J.T @ (w_c[:, None] * J)
            eig_Htt = np.linalg.eigvalsh(H)
            it_log.update({
                "grad_norm": float(np.linalg.norm(g)),
                "jac_norm": float(np.linalg.norm(J)),
                "jac_col_norms": [float(v) for v in np.linalg.norm(J, axis=0)],
                "eigvals_H": [float(v) for v in eig_Htt],
                "eigvals_Htt": [float(v) for v in eig_Htt],
            })
        outer_logs.append(it_log)

        last_diag = {
            "n_dt": n_dt_tot,
            "n_dt_iter0": last_diag["n_dt_iter0"],
            "n_in_bounds_iter0": last_diag["n_in_bounds_iter0"],
            "contributing_frame_ids": contrib_fids,
            "per_frame_n_dt": {int(a[0]): int(len(a[1])) for a in dt_active},
            "med_dt_px": round(float(np.median(np.concatenate(dt_end))), 3),
            "oob_ratio": round(float(n_oob / max(n_dt_tot, 1)), 5),
            "opt_success": opt_ok,
            "opt_status": int(res.status),
            "opt_message": str(res.message),
            "nfev": int(sum(x["nfev"] for x in outer_logs)),
            "opt_optimality": float(res.optimality),
            "cost_init_iter0": outer_logs[0]["cost_init"],
            "cost_final": float(res.cost),
            "refine_s": round(time.time() - t_start, 3),
        }
        if return_full_diag:
            last_diag["outer_logs"] = outer_logs
            last_diag["grad_norm"] = outer_logs[-1]["grad_norm"]
            last_diag["eigvals_Htt"] = outer_logs[-1]["eigvals_Htt"]

    return X, last_diag


def eval_pose_metrics(X: np.ndarray, X_gt: np.ndarray, X_c3: np.ndarray | None = None) -> dict:
    ev = evaluate_camera_lidar(X, X_gt)
    xyz_cm = (X[:3, 3] - X_gt[:3, 3]) * 100.0
    out = {
        "t_cm": float(ev["translation_error_total_m"] * 100.0),
        "r_deg": float(ev["rotation_error_total_deg"]),
        "xyz_cm": [float(v) for v in xyz_cm],
    }
    if X_c3 is not None:
        ev_c3 = evaluate_camera_lidar(X, X_c3)
        out["delta_t_from_c3_cm"] = float(ev_c3["translation_error_total_m"] * 100.0)
        out["delta_r_from_c3_deg"] = float(ev_c3["rotation_error_total_deg"])
    return out
