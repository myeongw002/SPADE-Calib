#!/usr/bin/env python3
"""SPADE-EXP-100 Agent A: Camera Pose Quality, Full Window Re-triangulation & Sensitivity.

Covers:
  - Part A: Camera Pose Candidates (P0, P0R, P1, P2, P3, P4, P5) + GLIM64 vs BALM2 check
  - Part B: Full Window SfM Re-triangulation (Seq 04: 10,584; Seq 06: 46,860)
  - Part C: Camera RPE, Anchor-relative translation error, Held-out reprojection error
  - Part F: Extrinsic perturbation sensitivity on Seq 04 (122 Wall_X landmarks)

Outputs:
  - results/lidar_guided_sfm_reconstruction_20261223/camera_pose_quality.csv
  - results/lidar_guided_sfm_reconstruction_20261223/landmark_reconstruction_quality.csv
  - results/lidar_guided_sfm_reconstruction_20261223/extrinsic_sensitivity.csv
  - <cache_dir>/seq_{04,06}_recon.npz
  - <cache_dir>/seq_04_anchor65_traj_err.npz
"""
from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "experiments"))

from exp100_motion_and_tri import (
    build_camera_trajectory_from_lidar_and_extrinsic,
    build_camera_trajectory_p0,
    build_camera_trajectory_p1,
    build_camera_trajectory_p2,
    compute_rpe_metrics,
    project_to_so3,
    se3_inverse,
    triangulate_multiview_fast,
)

CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp100_cache"
)
OUT_DIR = REPO_ROOT / "results" / "lidar_guided_sfm_reconstruction_20261223"

# Global worker state for multiprocessing
_WORKER_CTX: dict[str, Any] = {}


def _init_worker(ctx: dict[str, Any]) -> None:
    global _WORKER_CTX
    _WORKER_CTX = ctx


def _triangulate_one_task(task: tuple[int, int, int]) -> tuple[int, int, np.ndarray, bool, str, float, float, float]:
    """Worker function: triangulate a single landmark (wi, pt_local_idx, obs_idx)."""
    wi, pt_local_idx, obs_idx = task
    ctx = _WORKER_CTX
    K = ctx["K"]
    R_cw = ctx["R_cw"]
    t_cw = ctx["t_cw"]
    col_reg = ctx["col_reg"]
    obs_starts = ctx["obs_starts"]
    obs_counts = ctx["obs_counts"]
    obs_fid = ctx["obs_fid"]
    obs_u = ctx["obs_u"]
    obs_v = ctx["obs_v"]
    R_cw_p0 = ctx["R_cw_p0_list"][wi]
    t_cw_p0 = ctx["t_cw_p0_list"][wi]
    anc = ctx["anc_list"][wi]
    P_c_p0 = ctx["P_c_p0_list"][wi][pt_local_idx]

    s = int(obs_starts[obs_idx])
    c = int(obs_counts[obs_idx])
    fids_raw = obs_fid[s : s + c]
    mask = col_reg[fids_raw]
    fids = fids_raw[mask]
    uv = np.column_stack([obs_u[s : s + c][mask], obs_v[s : s + c][mask]])

    res = triangulate_multiview_fast(
        K,
        R_cw[fids],
        t_cw[fids],
        uv,
        min_views=2,
        min_parallax_deg=0.1,
        rank_ratio_thresh=1e-6,
    )
    X_w = res["X_w"]
    if np.all(np.isfinite(X_w)):
        P_c = R_cw[anc] @ X_w + t_cw[anc]
        # Observing-camera depth difference vs P0
        X_w_p0 = R_cw_p0[anc].T @ (P_c_p0 - t_cw_p0[anc])
        z_cond = (R_cw[fids] @ X_w + t_cw[fids])[:, 2]
        z_p0 = (R_cw_p0[fids] @ X_w_p0 + t_cw_p0[fids])[:, 2]
        obs_depth_diff = float(np.median(z_cond - z_p0))
    else:
        P_c = np.full(3, np.nan, dtype=np.float64)
        obs_depth_diff = float("nan")

    return (
        wi,
        pt_local_idx,
        P_c,
        bool(res["ok"]),
        str(res["status"]),
        float(res["reproj_med_px"]),
        float(res["max_parallax_deg"]),
        obs_depth_diff,
    )


def check_glim_vs_balm2(seq: str, d: np.lib.npyio.NpzFile, n_windows: int) -> dict[str, Any]:
    """Compare GLIM64 (T_glim) vs BALM2 (win_{wi}_balm_poses) within BALM2 windows."""
    T_glim = d["T_glim"]
    all_t1, all_r1 = [], []
    all_t5, all_r5 = [], []
    all_t15, all_r15 = [], []
    per_win = []
    for wi in range(n_windows):
        fids = d[f"win_{wi}_frame_ids"]
        balm = d[f"win_{wi}_balm_poses"]
        n = len(fids)
        R_g = np.empty((n, 3, 3), dtype=np.float64)
        t_g = np.empty((n, 3), dtype=np.float64)
        R_b = np.empty((n, 3, 3), dtype=np.float64)
        t_b = np.empty((n, 3), dtype=np.float64)
        for k in range(n):
            Tg_inv = se3_inverse(T_glim[int(fids[k])])
            Tb_inv = se3_inverse(balm[k])
            R_g[k], t_g[k] = Tg_inv[:3, :3], Tg_inv[:3, 3]
            R_b[k], t_b[k] = Tb_inv[:3, :3], Tb_inv[:3, 3]
        rpe = compute_rpe_metrics(R_g, t_g, R_b, t_b, np.ones(n, dtype=bool), lags=(1, 5, 15))
        per_win.append(
            {
                "win": wi,
                "t_rpe_med_lag1_m": rpe["lag_1"]["t_rpe_med_m"],
                "r_rpe_med_lag1_deg": rpe["lag_1"]["r_rpe_med_deg"],
                "t_rpe_med_lag5_m": rpe["lag_5"]["t_rpe_med_m"],
                "r_rpe_med_lag5_deg": rpe["lag_5"]["r_rpe_med_deg"],
                "t_rpe_med_lag15_m": rpe["lag_15"]["t_rpe_med_m"],
                "r_rpe_med_lag15_deg": rpe["lag_15"]["r_rpe_med_deg"],
            }
        )
        all_t1.append(rpe["lag_1"]["t_rpe_med_m"])
        all_r1.append(rpe["lag_1"]["r_rpe_med_deg"])
        all_t5.append(rpe["lag_5"]["t_rpe_med_m"])
        all_r5.append(rpe["lag_5"]["r_rpe_med_deg"])
        all_t15.append(rpe["lag_15"]["t_rpe_med_m"])
        all_r15.append(rpe["lag_15"]["r_rpe_med_deg"])

    return {
        "seq": seq,
        "stride": 2,
        "lag1_2f_t_med_m": float(np.median(all_t1)),
        "lag1_2f_r_med_deg": float(np.median(all_r1)),
        "lag5_10f_t_med_m": float(np.median(all_t5)),
        "lag5_10f_r_med_deg": float(np.median(all_r5)),
        "lag15_30f_t_med_m": float(np.median(all_t15)),
        "lag15_30f_r_med_deg": float(np.median(all_r15)),
        "per_win": per_win,
    }


def compute_anchor_rel_err(
    R_cw_est: np.ndarray,
    t_cw_est: np.ndarray,
    R_cw_gt: np.ndarray,
    t_cw_gt: np.ndarray,
    anc: int,
    frames: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute signed [tx, ty, tz] error, norm, and rotation error of B = T_cw[anc] @ inv(T_cw[f])."""
    T_anc_est = np.eye(4, dtype=np.float64)
    T_anc_est[:3, :3], T_anc_est[:3, 3] = R_cw_est[anc], t_cw_est[anc]
    T_anc_gt = np.eye(4, dtype=np.float64)
    T_anc_gt[:3, :3], T_anc_gt[:3, 3] = R_cw_gt[anc], t_cw_gt[anc]

    err_xyz = np.empty((len(frames), 3), dtype=np.float64)
    err_norm = np.empty(len(frames), dtype=np.float64)
    rot_err_deg = np.empty(len(frames), dtype=np.float64)

    for i, f in enumerate(frames):
        Tf_est = np.eye(4, dtype=np.float64)
        Tf_est[:3, :3], Tf_est[:3, 3] = R_cw_est[f], t_cw_est[f]
        Tf_gt = np.eye(4, dtype=np.float64)
        Tf_gt[:3, :3], Tf_gt[:3, 3] = R_cw_gt[f], t_cw_gt[f]

        B_est = T_anc_est @ se3_inverse(Tf_est)
        B_gt = T_anc_gt @ se3_inverse(Tf_gt)
        d_xyz = B_est[:3, 3] - B_gt[:3, 3]
        err_xyz[i] = d_xyz
        err_norm[i] = float(np.linalg.norm(d_xyz))
        rot_err_deg[i] = float(np.degrees(Rotation.from_matrix(B_est[:3, :3] @ B_gt[:3, :3].T).magnitude()))

    return err_xyz, err_norm, rot_err_deg


def select_held_out_landmarks(
    seq: str,
    d: np.lib.npyio.NpzFile,
    n_windows: int,
    pid_to_obs_idx: dict[int, int],
    target_total: int = 500,
) -> list[dict[str, Any]]:
    """Deterministically select up to 500 landmarks with n_obs >= 5 (plus all Seq 04 Wall_X with n_obs >= 5)."""
    col_reg = d["col_registered"]
    obs_starts = d["obs_starts"]
    obs_counts = d["obs_counts"]
    obs_fid = d["obs_fid"]
    obs_u = d["obs_u"]
    obs_v = d["obs_v"]
    obs_u = d["obs_u"]
    obs_v = d["obs_v"]

    selected: list[dict[str, Any]] = []
    seen_pids: set[int] = set()

    def _make_entry(wi: int, pt_local_idx: int, pid: int) -> dict[str, Any] | None:
        obs_idx = pid_to_obs_idx[pid]
        s = int(obs_starts[obs_idx])
        c = int(obs_counts[obs_idx])
        fids_raw = obs_fid[s : s + c]
        mask = col_reg[fids_raw]
        fids = fids_raw[mask]
        u = obs_u[s : s + c][mask]
        v = obs_v[s : s + c][mask]
        if len(fids) < 5:
            return None
        order = np.argsort(fids, kind="mergesort")
        fids = fids[order]
        uv = np.column_stack([u[order], v[order]])
        mid = len(fids) // 2
        keep_mask = np.ones(len(fids), dtype=bool)
        keep_mask[mid] = False
        return {
            "wi": wi,
            "pt_local_idx": pt_local_idx,
            "pid": pid,
            "held_fid": int(fids[mid]),
            "held_uv": uv[mid].copy(),
            "rem_fids": fids[keep_mask],
            "rem_uv": uv[keep_mask],
        }

    # On Seq 04, include ALL Wall_X landmarks with n_obs >= 5
    if seq == "04":
        wx_mask = d["corr99_G_id"] == 1
        wx_pids = d["corr99_sfm_pid"][wx_mask]
        wx_wins = d["corr99_win_idx"][wx_mask]
        win_pid_maps = [
            {int(p): i for i, p in enumerate(d[f"win_{wi}_sfm_pid"])} for wi in range(n_windows)
        ]
        for pid, wi in zip(wx_pids, wx_wins):
            pid_i, wi_i = int(pid), int(wi)
            if pid_i in seen_pids:
                continue
            entry = _make_entry(wi_i, win_pid_maps[wi_i][pid_i], pid_i)
            if entry is not None:
                selected.append(entry)
                seen_pids.add(pid_i)

    # Fill remaining quota uniformly across windows
    rem_quota = max(0, target_total - len(selected))
    per_win_quota = max(1, rem_quota // n_windows)
    for wi in range(n_windows):
        win_pids = d[f"win_{wi}_sfm_pid"]
        cands = []
        for pt_local_idx, pid in enumerate(win_pids):
            pid_i = int(pid)
            if pid_i in seen_pids:
                continue
            entry = _make_entry(wi, pt_local_idx, pid_i)
            if entry is not None:
                cands.append(entry)
        q = per_win_quota if wi < n_windows - 1 else max(0, target_total - len(selected))
        if len(cands) > q and q > 0:
            idxs = np.linspace(0, len(cands) - 1, q, dtype=int)
            chosen = [cands[i] for i in idxs]
        else:
            chosen = cands[:q]
        for entry in chosen:
            if entry["pid"] not in seen_pids and len(selected) < target_total:
                selected.append(entry)
                seen_pids.add(entry["pid"])

    return selected


def eval_held_out_reproj(
    K: np.ndarray,
    held_items: list[dict[str, Any]],
    R_cw_by_win: list[np.ndarray],
    t_cw_by_win: list[np.ndarray],
    d: np.lib.npyio.NpzFile,
    is_p0_orig: bool = False,
) -> dict[str, Any]:
    """Evaluate held-out reprojection error across selected landmarks."""
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    errs = []
    n_ok = 0
    for item in held_items:
        wi = item["wi"]
        R_cw = R_cw_by_win[wi]
        t_cw = t_cw_by_win[wi]
        if is_p0_orig:
            anc = int(d[f"win_{wi}_anchor"][0])
            P_c = d[f"win_{wi}_sfm_c"][item["pt_local_idx"]]
            X_w = R_cw[anc].T @ (P_c - t_cw[anc])
            ok = True
        else:
            res = triangulate_multiview_fast(
                K,
                R_cw[item["rem_fids"]],
                t_cw[item["rem_fids"]],
                item["rem_uv"],
                min_views=2,
                min_parallax_deg=0.1,
                rank_ratio_thresh=1e-6,
            )
            ok = bool(res["ok"])
            X_w = res["X_w"]

        if not ok or not np.all(np.isfinite(X_w)):
            continue
        hf = item["held_fid"]
        p_h = R_cw[hf] @ X_w + t_cw[hf]
        if p_h[2] <= 1e-6:
            continue
        u_hat = fx * (p_h[0] / p_h[2]) + cx
        v_hat = fy * (p_h[1] / p_h[2]) + cy
        err = float(np.hypot(u_hat - item["held_uv"][0], v_hat - item["held_uv"][1]))
        errs.append(err)
        n_ok += 1

    errs_arr = np.asarray(errs, dtype=np.float64)
    return {
        "n_eval": len(held_items),
        "n_ok": n_ok,
        "ok_rate": float(n_ok / max(len(held_items), 1)),
        "med_px": float(np.median(errs_arr)) if len(errs_arr) else float("nan"),
        "p90_px": float(np.percentile(errs_arr, 90)) if len(errs_arr) else float("nan"),
    }


def run_sequence(
    seq: str,
    pool: mp.pool.Pool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run Parts A, B, C for one sequence ('04' or '06')."""
    t0_seq = time.time()
    npz_path = CACHE_DIR / f"seq_{seq}_exp100.npz"
    json_path = CACHE_DIR / f"seq_{seq}_exp100.json"
    d = np.load(npz_path, allow_pickle=True)
    meta = json.loads(json_path.read_text())

    n_windows = int(meta["n_windows"])
    s_ref = float(meta["s_ref"])
    K = d["K"]
    T_glim = d["T_glim"]
    col_R_raw = d["col_R_cw_raw"]
    col_t_raw = d["col_t_cw_raw"]
    col_reg = d["col_registered"]
    gt_R = d["gt_R_cw"]
    gt_t = d["gt_t_cw"]
    X_he = d["X_he"]
    X_gt = d["X_gt"]

    # Check dropped observations (should be 0 since col_reg is all True)
    n_obs_total = len(d["obs_fid"])
    n_obs_dropped = int(np.sum(~col_reg[d["obs_fid"]]))
    print(f"[Seq {seq}] n_frames={len(col_reg)}, col_reg={int(col_reg.sum())}/{len(col_reg)}, "
          f"n_obs={n_obs_total}, obs_dropped={n_obs_dropped}")

    # 1. GLIM64 vs BALM2 consistency
    glim_balm = check_glim_vs_balm2(seq, d, n_windows)
    print(
        f"[Seq {seq}] GLIM64 vs BALM2 (stride=2): "
        f"lag1(2f) t_med={glim_balm['lag1_2f_t_med_m']:.4f} m, r_med={glim_balm['lag1_2f_r_med_deg']:.4f} deg | "
        f"lag5(10f) t_med={glim_balm['lag5_10f_t_med_m']:.4f} m, r_med={glim_balm['lag5_10f_r_med_deg']:.4f} deg"
    )

    # 2. Build camera trajectories P0..P5
    R_p0_global, t_p0_global = build_camera_trajectory_p0(col_R_raw, col_t_raw, s_ref)
    R_p1, t_p1, p1_stats = build_camera_trajectory_p1(col_R_raw, col_t_raw, T_glim, col_reg)
    R_p2, t_p2 = build_camera_trajectory_p2(T_glim, X_he[:3, :3], col_reg)
    R_p3, t_p3 = build_camera_trajectory_from_lidar_and_extrinsic(T_glim, X_he, col_reg)
    R_p4, t_p4 = build_camera_trajectory_from_lidar_and_extrinsic(T_glim, X_gt, col_reg)
    R_p5, t_p5 = gt_R.copy(), gt_t.copy()
    print(f"[Seq {seq}] P1 stats: n_steps={p1_stats['n_steps']}, n_near_zero_sfm={p1_stats['n_near_zero_sfm']}")

    # Per-window P0 poses (using win_{wi}_scale_used)
    R_p0_win_list, t_p0_win_list, anc_list, P_c_p0_list = [], [], [], []
    win_f_min_obs = []
    pid_to_obs_idx = {int(p): i for i, p in enumerate(d["uniq_pids"])}
    obs_starts = d["obs_starts"]
    obs_counts = d["obs_counts"]
    obs_fid = d["obs_fid"]
    obs_u = d["obs_u"]
    obs_v = d["obs_v"]

    for wi in range(n_windows):
        sc = float(d[f"win_{wi}_scale_used"][0])
        Rw, tw = build_camera_trajectory_p0(col_R_raw, col_t_raw, sc)
        R_p0_win_list.append(Rw)
        t_p0_win_list.append(tw)
        anc = int(d[f"win_{wi}_anchor"][0])
        anc_list.append(anc)
        P_c_p0_list.append(d[f"win_{wi}_sfm_c"])

        f_min = anc
        for pid in d[f"win_{wi}_sfm_pid"]:
            idx = pid_to_obs_idx[int(pid)]
            s, c = int(obs_starts[idx]), int(obs_counts[idx])
            fids = obs_fid[s : s + c]
            fids = fids[col_reg[fids]]
            if len(fids):
                f_min = min(f_min, int(np.min(fids)))
        win_f_min_obs.append(f_min)

    traj_map = {
        "P0": (R_p0_global, t_p0_global),
        "P0R": (R_p0_global, t_p0_global),
        "P1": (R_p1, t_p1),
        "P2": (R_p2, t_p2),
        "P3": (R_p3, t_p3),
        "P4": (R_p4, t_p4),
        "P5": (R_p5, t_p5),
    }

    # 3. Held-out landmark selection
    held_items = select_held_out_landmarks(seq, d, n_windows, pid_to_obs_idx, target_total=500)
    print(f"[Seq {seq}] Selected {len(held_items)} held-out landmarks (n_obs >= 5)")

    # 4. Part C: Camera Pose Quality (RPE, Anchor-Relative Error, Held-Out Reproj)
    pose_rows: list[dict[str, Any]] = []
    anchor65_save: dict[str, Any] = {"frames": np.arange(66, dtype=np.int64), "anchor": np.array([65], dtype=np.int64)}

    for cond in ("P0", "P0R", "P1", "P2", "P3", "P4", "P5"):
        R_est, t_est = traj_map[cond]
        rpe = compute_rpe_metrics(R_est, t_est, gt_R, gt_t, col_reg, lags=(1, 10, 30, 60))

        # Anchor-relative error across all windows [f_min_obs, anc]
        all_anc_norms = []
        seq04_w0_0_35_xyz = None
        seq04_w0_0_35_norm = None
        for wi in range(n_windows):
            anc = anc_list[wi]
            Rw_est = R_p0_win_list[wi] if cond in ("P0", "P0R") else R_est
            tw_est = t_p0_win_list[wi] if cond in ("P0", "P0R") else t_est
            frames_win = np.arange(win_f_min_obs[wi], anc + 1, dtype=np.int64)
            _, norms_win, _ = compute_anchor_rel_err(Rw_est, tw_est, gt_R, gt_t, anc, frames_win)
            all_anc_norms.append(norms_win)

            if seq == "04" and wi == 0 and cond != "P0R":
                f_0_65 = np.arange(66, dtype=np.int64)
                xyz_65, norm_65, rot_65 = compute_anchor_rel_err(Rw_est, tw_est, gt_R, gt_t, 65, f_0_65)
                anchor65_save[f"err_xyz_{cond}"] = xyz_65
                anchor65_save[f"err_norm_{cond}"] = norm_65
                anchor65_save[f"rot_err_deg_{cond}"] = rot_65
                seq04_w0_0_35_xyz = np.median(xyz_65[:36], axis=0)
                seq04_w0_0_35_norm = float(np.median(norm_65[:36]))
            elif seq == "04" and wi == 0 and cond == "P0R":
                seq04_w0_0_35_xyz = np.median(anchor65_save["err_xyz_P0"][:36], axis=0)
                seq04_w0_0_35_norm = float(np.median(anchor65_save["err_norm_P0"][:36]))

        anc_med_m = float(np.median(np.concatenate(all_anc_norms)))

        # Held-out reprojection
        R_by_win = R_p0_win_list if cond in ("P0", "P0R") else [R_est] * n_windows
        t_by_win = t_p0_win_list if cond in ("P0", "P0R") else [t_est] * n_windows
        held_res = eval_held_out_reproj(K, held_items, R_by_win, t_by_win, d, is_p0_orig=(cond == "P0"))

        row = {
            "seq": seq,
            "condition": cond,
            "rpe1_t_med_m": rpe["lag_1"]["t_rpe_med_m"],
            "rpe1_r_med_deg": rpe["lag_1"]["r_rpe_med_deg"],
            "rpe10_t_med_m": rpe["lag_10"]["t_rpe_med_m"],
            "rpe10_r_med_deg": rpe["lag_10"]["r_rpe_med_deg"],
            "rpe30_t_med_m": rpe["lag_30"]["t_rpe_med_m"],
            "rpe30_r_med_deg": rpe["lag_30"]["r_rpe_med_deg"],
            "rpe60_t_med_m": rpe["lag_60"]["t_rpe_med_m"],
            "rpe60_r_med_deg": rpe["lag_60"]["r_rpe_med_deg"],
            "anc_rel_t_med_m": anc_med_m,
            "seq04_w0_0_35_norm_med_m": seq04_w0_0_35_norm if seq == "04" else float("nan"),
            "seq04_w0_0_35_tx_med_m": float(seq04_w0_0_35_xyz[0]) if seq == "04" else float("nan"),
            "seq04_w0_0_35_ty_med_m": float(seq04_w0_0_35_xyz[1]) if seq == "04" else float("nan"),
            "seq04_w0_0_35_tz_med_m": float(seq04_w0_0_35_xyz[2]) if seq == "04" else float("nan"),
            "held_reproj_med_px": held_res["med_px"],
            "held_reproj_p90_px": held_res["p90_px"],
            "held_ok_rate": held_res["ok_rate"],
            "held_n_eval": held_res["n_eval"],
        }
        pose_rows.append(row)

    if seq == "04":
        np.savez(CACHE_DIR / "seq_04_anchor65_traj_err.npz", **anchor65_save)
        print(f"[Seq 04] Saved {CACHE_DIR / 'seq_04_anchor65_traj_err.npz'}")

    # 5. Part B: Full Window SfM Re-triangulation for P0R, P1, P2, P3, P4, P5
    # Prepare tasks once
    tasks: list[tuple[int, int, int]] = []
    win_n_pts: list[int] = []
    for wi in range(n_windows):
        wpids = d[f"win_{wi}_sfm_pid"]
        win_n_pts.append(len(wpids))
        for pt_local_idx, pid in enumerate(wpids):
            tasks.append((wi, pt_local_idx, pid_to_obs_idx[int(pid)]))

    recon_save: dict[str, Any] = {}
    landmark_rows: list[dict[str, Any]] = []

    # Also log P0 baseline row
    p0_reproj = np.concatenate([d[f"win_{wi}_sfm_reproj_err"] for wi in range(n_windows)])
    p0_behind = int(sum(int(np.sum(d[f"win_{wi}_sfm_c"][:, 2] < 0.0)) for wi in range(n_windows)))
    landmark_rows.append(
        {
            "seq": seq,
            "condition": "P0",
            "n_total": len(tasks),
            "n_ok": len(tasks),
            "ok_rate": 1.0,
            "n_neg_depth_obs": 0,
            "n_small_parallax": 0,
            "n_other_fail": 0,
            "n_behind_anchor": p0_behind,
            "reproj_med_px": float(np.median(p0_reproj)),
            "reproj_p90_px": float(np.percentile(p0_reproj, 90)),
            "triang_deg_med": float("nan"),
            "orig_3d_disp_med_m": 0.0,
            "orig_depth_diff_med_m": 0.0,
            "obs_depth_diff_med_m": 0.0,
        }
    )

    for cond in ("P0R", "P1", "P2", "P3", "P4", "P5"):
        t_cond = time.time()
        R_est, t_est = traj_map[cond]
        if cond != "P0R":
            recon_save[f"R_cw_{cond}"] = R_est
            recon_save[f"t_cw_{cond}"] = t_est

        # Pre-allocate per-window arrays
        sfm_c_list = [np.full((n_pts, 3), np.nan, dtype=np.float64) for n_pts in win_n_pts]
        ok_list = [np.zeros(n_pts, dtype=bool) for n_pts in win_n_pts]
        reproj_list = [np.full(n_pts, np.nan, dtype=np.float64) for n_pts in win_n_pts]
        triang_list = [np.full(n_pts, np.nan, dtype=np.float64) for n_pts in win_n_pts]
        obs_dd_list = [np.full(n_pts, np.nan, dtype=np.float64) for n_pts in win_n_pts]

        n_neg_depth = 0
        n_small_par = 0
        n_other_fail = 0

        if cond == "P0R":
            # P0R has per-window scale_used
            for wi in range(n_windows):
                win_tasks = [t for t in tasks if t[0] == wi]
                ctx = {
                    "K": K,
                    "R_cw": R_p0_win_list[wi],
                    "t_cw": t_p0_win_list[wi],
                    "col_reg": col_reg,
                    "obs_starts": obs_starts,
                    "obs_counts": obs_counts,
                    "obs_fid": obs_fid,
                    "obs_u": obs_u,
                    "obs_v": obs_v,
                    "R_cw_p0_list": R_p0_win_list,
                    "t_cw_p0_list": t_p0_win_list,
                    "anc_list": anc_list,
                    "P_c_p0_list": P_c_p0_list,
                }
                with mp.Pool(processes=12, initializer=_init_worker, initargs=(ctx,)) as wpool:
                    results = wpool.map(_triangulate_one_task, win_tasks, chunksize=200)
                for w_i, pt_i, P_c, ok, status, r_med, t_deg, obs_dd in results:
                    sfm_c_list[w_i][pt_i] = P_c
                    ok_list[w_i][pt_i] = ok
                    reproj_list[w_i][pt_i] = r_med
                    triang_list[w_i][pt_i] = t_deg
                    obs_dd_list[w_i][pt_i] = obs_dd
                    if not ok:
                        if "NEGATIVE_DEPTH" in status:
                            n_neg_depth += 1
                        elif status == "SMALL_PARALLAX":
                            n_small_par += 1
                        else:
                            n_other_fail += 1
        else:
            ctx = {
                "K": K,
                "R_cw": R_est,
                "t_cw": t_est,
                "col_reg": col_reg,
                "obs_starts": obs_starts,
                "obs_counts": obs_counts,
                "obs_fid": obs_fid,
                "obs_u": obs_u,
                "obs_v": obs_v,
                "R_cw_p0_list": R_p0_win_list,
                "t_cw_p0_list": t_p0_win_list,
                "anc_list": anc_list,
                "P_c_p0_list": P_c_p0_list,
            }
            with mp.Pool(processes=12, initializer=_init_worker, initargs=(ctx,)) as wpool:
                results = wpool.map(_triangulate_one_task, tasks, chunksize=400)
            for w_i, pt_i, P_c, ok, status, r_med, t_deg, obs_dd in results:
                sfm_c_list[w_i][pt_i] = P_c
                ok_list[w_i][pt_i] = ok
                reproj_list[w_i][pt_i] = r_med
                triang_list[w_i][pt_i] = t_deg
                obs_dd_list[w_i][pt_i] = obs_dd
                if not ok:
                    if "NEGATIVE_DEPTH" in status:
                        n_neg_depth += 1
                    elif status == "SMALL_PARALLAX":
                        n_small_par += 1
                    else:
                        n_other_fail += 1

        for wi in range(n_windows):
            recon_save[f"win_{wi}_sfm_c_{cond}"] = sfm_c_list[wi]
            recon_save[f"win_{wi}_ok_{cond}"] = ok_list[wi]
            recon_save[f"win_{wi}_reproj_med_{cond}"] = reproj_list[wi]
            recon_save[f"win_{wi}_triang_deg_{cond}"] = triang_list[wi]

        # Aggregate landmark stats over ok landmarks
        ok_all = np.concatenate(ok_list)
        sfm_all = np.vstack(sfm_c_list)[ok_all]
        p0_all = np.vstack(P_c_p0_list)[ok_all]
        reproj_ok = np.concatenate(reproj_list)[ok_all]
        triang_ok = np.concatenate(triang_list)[ok_all]
        obs_dd_ok = np.concatenate(obs_dd_list)[ok_all]

        disp_3d = np.linalg.norm(sfm_all - p0_all, axis=1)
        depth_diff_anc = sfm_all[:, 2] - p0_all[:, 2]
        n_behind_anc = int(np.sum(sfm_all[:, 2] < 0.0))
        n_ok = int(np.sum(ok_all))

        landmark_rows.append(
            {
                "seq": seq,
                "condition": cond,
                "n_total": len(tasks),
                "n_ok": n_ok,
                "ok_rate": float(n_ok / len(tasks)),
                "n_neg_depth_obs": n_neg_depth,
                "n_small_parallax": n_small_par,
                "n_other_fail": n_other_fail,
                "n_behind_anchor": n_behind_anc,
                "reproj_med_px": float(np.median(reproj_ok)),
                "reproj_p90_px": float(np.percentile(reproj_ok, 90)),
                "triang_deg_med": float(np.median(triang_ok)),
                "orig_3d_disp_med_m": float(np.median(disp_3d)),
                "orig_depth_diff_med_m": float(np.median(depth_diff_anc)),
                "obs_depth_diff_med_m": float(np.median(obs_dd_ok)),
            }
        )
        print(
            f"[Seq {seq}] {cond} recon: {n_ok}/{len(tasks)} ok ({100*n_ok/len(tasks):.2f}%), "
            f"reproj_med={np.median(reproj_ok):.3f} px, neg_depth={n_neg_depth}, "
            f"disp_med={np.median(disp_3d):.3f} m ({time.time()-t_cond:.1f}s)"
        )

    recon_out_path = CACHE_DIR / f"seq_{seq}_recon.npz"
    np.savez(recon_out_path, **recon_save)
    print(f"[Seq {seq}] Saved {recon_out_path} in {time.time() - t0_seq:.1f}s")

    return pose_rows, landmark_rows, glim_balm


def run_part_f_sensitivity() -> list[dict[str, Any]]:
    """Part F: Extrinsic perturbation sensitivity on Seq 04's 122 Wall_X landmarks."""
    d = np.load(CACHE_DIR / "seq_04_exp100.npz", allow_pickle=True)
    K = d["K"]
    T_glim = d["T_glim"]
    col_reg = d["col_registered"]
    gt_R = d["gt_R_cw"]
    gt_t = d["gt_t_cw"]
    X_he = d["X_he"].copy()

    wx_mask = d["corr99_G_id"] == 1
    wx_pids = d["corr99_sfm_pid"][wx_mask]
    wx_C_p = d["corr99_C_p"][wx_mask]
    wx_N_p = d["corr99_N_p"][wx_mask]

    pid_to_obs_idx = {int(p): i for i, p in enumerate(d["uniq_pids"])}
    obs_starts = d["obs_starts"]
    obs_counts = d["obs_counts"]
    obs_fid = d["obs_fid"]
    obs_u = d["obs_u"]
    obs_v = d["obs_v"]
    obs_u = d["obs_u"]
    obs_v = d["obs_v"]
    anc = 65

    perturbations: list[tuple[str, np.ndarray, float]] = [
        ("baseline_0", np.eye(4, dtype=np.float64), 0.0),
    ]

    def _make_trans_pert(dx: float, dz: float) -> np.ndarray:
        Xp = X_he.copy()
        Xp[0, 3] += dx
        Xp[2, 3] += dz
        return Xp

    def _make_yaw_pert(dyaw_deg: float) -> np.ndarray:
        """Rotation around LiDAR Z axis (horizontal yaw in KITTI): R_X_pert = R_X @ R_z(dyaw)."""
        Xp = X_he.copy()
        Rz = Rotation.from_euler("z", dyaw_deg, degrees=True).as_matrix()
        Xp[:3, :3] = project_to_so3(X_he[:3, :3] @ Rz)
        return Xp

    X_gt = d["X_gt"]
    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]
    wx_N_oriented = wx_N_p.copy()
    for i in range(len(wx_N_oriented)):
        if (R_gt @ wx_N_oriented[i])[2] < 0:
            wx_N_oriented[i] = -wx_N_oriented[i]

    pert_specs = [
        ("baseline_0", X_he.copy(), 0.0),
        ("tx_+10cm", _make_trans_pert(+0.10, 0.0), 0.10),
        ("tx_-10cm", _make_trans_pert(-0.10, 0.0), 0.10),
        ("tz_+10cm", _make_trans_pert(0.0, +0.10), 0.10),
        ("tz_-10cm", _make_trans_pert(0.0, -0.10), 0.10),
        ("yaw_+0.2deg_lidarZ", _make_yaw_pert(+0.2), float("nan")),
        ("yaw_-0.2deg_lidarZ", _make_yaw_pert(-0.2), float("nan")),
    ]

    P_base = None
    r_gt_base = None
    rpe10_t_base = None
    rpe10_r_base = None
    rows: list[dict[str, Any]] = []

    for label, X_pert, dt_norm_m in pert_specs:
        R_p3, t_p3 = build_camera_trajectory_from_lidar_and_extrinsic(T_glim, X_pert, col_reg)
        rpe = compute_rpe_metrics(R_p3, t_p3, gt_R, gt_t, col_reg, lags=(10,))
        rpe10_t = rpe["lag_10"]["t_rpe_med_m"]
        rpe10_r = rpe["lag_10"]["r_rpe_med_deg"]

        P_pts = np.full((len(wx_pids), 3), np.nan, dtype=np.float64)
        ok_mask = np.zeros(len(wx_pids), dtype=bool)
        for i, pid in enumerate(wx_pids):
            obs_idx = pid_to_obs_idx[int(pid)]
            s, c = int(obs_starts[obs_idx]), int(obs_counts[obs_idx])
            fids = obs_fid[s : s + c]
            m = col_reg[fids]
            fids = fids[m]
            uv = np.column_stack([obs_u[s : s + c][m], obs_v[s : s + c][m]])
            res = triangulate_multiview_fast(K, R_p3[fids], t_p3[fids], uv)
            if res["ok"]:
                P_pts[i] = R_p3[anc] @ res["X_w"] + t_p3[anc]
                ok_mask[i] = True

        P_L = (P_pts - t_gt[None, :]) @ R_gt
        r_gt = np.sum((P_L - wx_C_p) * wx_N_oriented, axis=1)
        if label == "baseline_0":
            P_base = P_pts.copy()
            r_gt_base = r_gt.copy()
            rpe10_t_base = rpe10_t
            rpe10_r_base = rpe10_r

        valid = ok_mask & np.all(np.isfinite(P_base), axis=1)
        dP_cm = np.linalg.norm(P_pts[valid] - P_base[valid], axis=1) * 100.0
        dz_cm = np.abs(P_pts[valid, 2] - P_base[valid, 2]) * 100.0
        r_gt_diff_cm = (r_gt[valid] - r_gt_base[valid]) * 100.0
        r_gt_cm = r_gt[valid] * 100.0
        med_dP_cm = float(np.median(dP_cm))
        sens_ratio = float((med_dP_cm / 100.0) / dt_norm_m) if np.isfinite(dt_norm_m) and dt_norm_m > 0 else float("nan")

        rows.append(
            {
                "perturbation": label,
                "n_ok": int(np.sum(valid)),
                "med_dP_cm": med_dP_cm,
                "med_abs_dz_cm": float(np.median(dz_cm)),
                "med_r_GT_cm": float(np.median(r_gt_cm)),
                "med_r_GT_diff_cm": float(np.median(r_gt_diff_cm)),
                "rpe10_t_med_m": rpe10_t,
                "rpe10_t_diff_mm": (rpe10_t - rpe10_t_base) * 1000.0,
                "rpe10_r_med_deg": rpe10_r,
                "rpe10_r_diff_deg": rpe10_r - rpe10_r_base,
                "sensitivity_ratio_dP_over_dtX": sens_ratio,
            }
        )

    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    t_start = time.time()
    all_pose_rows: list[dict[str, Any]] = []
    all_landmark_rows: list[dict[str, Any]] = []
    glim_balm_summaries: list[dict[str, Any]] = []

    for seq in ("04", "06"):
        pose_rows, landmark_rows, gb = run_sequence(seq, pool=None)  # pool managed per condition
        all_pose_rows.extend(pose_rows)
        all_landmark_rows.extend(landmark_rows)
        glim_balm_summaries.append(gb)

    sens_rows = run_part_f_sensitivity()

    write_csv(OUT_DIR / "camera_pose_quality.csv", all_pose_rows)
    write_csv(OUT_DIR / "landmark_reconstruction_quality.csv", all_landmark_rows)
    write_csv(OUT_DIR / "extrinsic_sensitivity.csv", sens_rows)

    print("\n=== GLIM64 vs BALM2 Consistency ===")
    for gb in glim_balm_summaries:
        print(
            f"Seq {gb['seq']} (stride=2): "
            f"lag1(2f) t_med={gb['lag1_2f_t_med_m']:.4f} m, r_med={gb['lag1_2f_r_med_deg']:.4f} deg | "
            f"lag5(10f) t_med={gb['lag5_10f_t_med_m']:.4f} m, r_med={gb['lag5_10f_r_med_deg']:.4f} deg | "
            f"lag15(30f) t_med={gb['lag15_30f_t_med_m']:.4f} m, r_med={gb['lag15_30f_r_med_deg']:.4f} deg"
        )

    print(f"\nAll done in {time.time() - t_start:.1f}s. Outputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
