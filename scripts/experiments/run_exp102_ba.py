#!/usr/bin/env python3
"""SPADE-EXP-102 Runner: Full-Observation and Held-Out Joint BA on KITTI Seq 04 & 06.

Strictly read-only with respect to EXP-100 caches, src/spade_calib/, and prior results.
Writes ONLY to:
  - <scratch>/exp102_cache/seq_{04,06}_ba_full.npz
  - <scratch>/exp102_cache/seq_04_anchor65_ba_err.npz
  - results/motion_constrained_visual_ba_20261223/*.csv
  - results/motion_constrained_visual_ba_20261223/exp102_meta.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "experiments"))

from analyze_exp100_pose_and_tri import compute_anchor_rel_err, select_held_out_landmarks
from correct_exp100_eval import assign_segments, eval_pair_rpe
from exp102_joint_ba import (
    BAProblem,
    build_motion_edges,
    build_scale_ref_pairs,
    find_fixed_cameras,
    solve_joint_ba,
)

EXP100_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp100_cache"
)
EXP102_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp102_cache"
)
OUT_DIR = REPO_ROOT / "results" / "motion_constrained_visual_ba_20261223"
EXP100_CORR_CSV = REPO_ROOT / "results" / "exp100_evaluation_correction_20261223" / "corrected_heldout_reprojection.csv"

EXPECTED_ANCHORS: dict[str, dict[int, int]] = {
    "04": {0: 65},
    "06": {0: 75, 1: 400, 2: 600, 3: 765},
}
BA_CONDS: tuple[str, ...] = ("V1", "V2", "V3")
ALL_CONDS: tuple[str, ...] = ("V0", "V1", "V2", "V3")
LAGS: tuple[int, ...] = (1, 10, 30, 60)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def build_segment_data(
    seq: str,
    seg_k: int,
    d: np.lib.npyio.NpzFile,
    meta: dict[str, Any],
    exclude_pairs: set[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Assemble initial cameras, world landmarks, observations, and motion edges for segment k."""
    b = np.asarray(meta["boundaries"], dtype=np.int64)
    f0, f1 = int(b[seg_k]), int(b[seg_k + 1])
    n_cam = f1 - f0
    s_ref = float(meta["s_ref"])
    alpha_k = float(meta["alpha_k"][seg_k])
    s_k = s_ref * alpha_k

    col_reg = np.asarray(d["col_registered"], dtype=bool)
    col_R = np.asarray(d["col_R_cw_raw"], dtype=np.float64)
    col_t = np.asarray(d["col_t_cw_raw"], dtype=np.float64)
    R_init = col_R[f0:f1].copy()
    t_init = col_t[f0:f1] * s_k
    reg_seg = col_reg[f0:f1].copy()
    T_glim_seg = np.asarray(d["T_glim"][f0:f1], dtype=np.float64).copy()
    X_he = np.asarray(d["X_he"], dtype=np.float64).copy()
    K = np.asarray(d["K"], dtype=np.float64)

    n_windows = int(meta["n_windows"])
    win_ids = [wi for wi in range(n_windows) if int(d[f"win_{wi}_seg"][0]) == seg_k]
    assert len(win_ids) >= 1, f"No windows in Seq {seq} seg {seg_k}"

    first_anc_abs = int(d[f"win_{win_ids[0]}_anchor"][0])
    assert first_anc_abs == EXPECTED_ANCHORS[seq][seg_k], (
        f"Seq {seq} seg {seg_k}: expected anchor {EXPECTED_ANCHORS[seq][seg_k]}, got {first_anc_abs}"
    )
    anchor_local = first_anc_abs - f0

    pid_to_obs_idx = {int(p): i for i, p in enumerate(d["uniq_pids"])}
    obs_s = d["obs_starts"]
    obs_c = d["obs_counts"]
    obs_fid = d["obs_fid"]
    obs_u = d["obs_u"]
    obs_v = d["obs_v"]

    # Collect unique landmarks in segment k from Surface windows
    seen_pids: set[int] = set()
    pt_pids: list[int] = []
    pt_pw: list[np.ndarray] = []
    pt_win: list[int] = []
    pt_local_idx: list[int] = []
    obs_cam_list: list[np.ndarray] = []
    obs_pt_list: list[np.ndarray] = []
    obs_u_list: list[np.ndarray] = []
    obs_v_list: list[np.ndarray] = []
    max_rt_err = 0.0
    n_excluded = 0

    for wi in win_ids:
        anc_wi = int(d[f"win_{wi}_anchor"][0])
        sc_win = float(d[f"win_{wi}_scale_used"][0])
        assert abs(sc_win - s_k) < 1e-9, f"Scale mismatch win {wi}: {sc_win} vs {s_k}"
        P_c = np.asarray(d[f"win_{wi}_sfm_c"], dtype=np.float64)
        pids = np.asarray(d[f"win_{wi}_sfm_pid"], dtype=np.int64)
        P_w_all = (col_R[anc_wi].T @ (P_c - col_t[anc_wi] * s_k).T).T
        # Verify round-trip < 1e-11 m
        P_c_rt = (col_R[anc_wi] @ P_w_all.T).T + col_t[anc_wi] * s_k
        max_rt_err = max(max_rt_err, float(np.max(np.abs(P_c_rt - P_c))))

        for loc_i, (pid_np, pw) in enumerate(zip(pids, P_w_all)):
            pid = int(pid_np)
            if pid in seen_pids:
                continue
            seen_pids.add(pid)
            oi = pid_to_obs_idx[pid]
            s_i, c_i = int(obs_s[oi]), int(obs_c[oi])
            fids = obs_fid[s_i : s_i + c_i]
            u_arr = obs_u[s_i : s_i + c_i]
            v_arr = obs_v[s_i : s_i + c_i]
            m = (fids >= f0) & (fids < f1) & col_reg[fids]
            f_keep = fids[m]
            u_keep = u_arr[m]
            v_keep = v_arr[m]
            if exclude_pairs is not None and len(f_keep) > 0:
                ex_mask = np.array([(pid, int(f)) in exclude_pairs for f in f_keep], dtype=bool)
                n_excluded += int(np.sum(ex_mask))
                f_keep = f_keep[~ex_mask]
                u_keep = u_keep[~ex_mask]
                v_keep = v_keep[~ex_mask]
            if len(f_keep) >= 2:
                new_idx = len(pt_pids)
                pt_pids.append(pid)
                pt_pw.append(pw)
                pt_win.append(wi)
                pt_local_idx.append(loc_i)
                obs_cam_list.append((f_keep - f0).astype(np.int64))
                obs_pt_list.append(np.full(len(f_keep), new_idx, dtype=np.int64))
                obs_u_list.append(u_keep)
                obs_v_list.append(v_keep)

    assert max_rt_err < 1e-11, f"Seq {seq} seg {seg_k} round-trip error {max_rt_err:.3e} >= 1e-11"

    P_init = np.asarray(pt_pw, dtype=np.float64)
    obs_cam = np.concatenate(obs_cam_list)
    obs_pt = np.concatenate(obs_pt_list)
    obs_uv = np.column_stack([np.concatenate(obs_u_list), np.concatenate(obs_v_list)])

    scale_i, scale_j, L_init, sigma_scale = build_scale_ref_pairs(R_init, t_init, reg_seg, lag=10)
    motion = build_motion_edges(T_glim_seg, X_he, reg_seg, lags=(1, 10))

    return {
        "seq": seq,
        "seg": seg_k,
        "f0": f0,
        "f1": f1,
        "n_cam": n_cam,
        "s_k": s_k,
        "K": K,
        "R_init": R_init,
        "t_init": t_init,
        "P_init": P_init,
        "pt_pids": np.asarray(pt_pids, dtype=np.int64),
        "pt_win": np.asarray(pt_win, dtype=np.int64),
        "pt_local_idx": np.asarray(pt_local_idx, dtype=np.int64),
        "obs_cam": obs_cam,
        "obs_pt": obs_pt,
        "obs_uv": obs_uv,
        "scale_i": scale_i,
        "scale_j": scale_j,
        "L_init": L_init,
        "sigma_scale": sigma_scale,
        "anchor_local": anchor_local,
        "anchor_abs": first_anc_abs,
        "motion": motion,
        "win_ids": win_ids,
        "max_rt_err": max_rt_err,
        "n_excluded_obs": n_excluded,
        "T_glim_seg": T_glim_seg,
        "X_he": X_he,
    }


def make_ba_problem(seg_data: dict[str, Any], cond: str) -> BAProblem:
    motion = seg_data["motion"] if cond in ("V2", "V3") else None
    fixed_cams, n_cc, n_disc = find_fixed_cameras(
        seg_data["n_cam"], seg_data["obs_cam"], seg_data["obs_pt"], seg_data["anchor_local"], motion
    )
    return BAProblem(
        K=seg_data["K"],
        R_init=seg_data["R_init"],
        t_init=seg_data["t_init"],
        P_init=seg_data["P_init"],
        obs_cam=seg_data["obs_cam"],
        obs_pt=seg_data["obs_pt"],
        obs_uv=seg_data["obs_uv"],
        scale_i=seg_data["scale_i"],
        scale_j=seg_data["scale_j"],
        L_init=seg_data["L_init"],
        sigma_scale=seg_data["sigma_scale"],
        anchor_local=seg_data["anchor_local"],
        fixed_cams=fixed_cams,
        motion=motion,
        condition=cond,
        n_cc_total=n_cc,
        n_disconnected_fixed=n_disc,
    )


def compute_landmark_arrays(
    K: np.ndarray,
    R_seg: np.ndarray,
    t_seg: np.ndarray,
    P_seg: np.ndarray,
    obs_cam: np.ndarray,
    obs_pt: np.ndarray,
    obs_uv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-landmark (reproj_med_px, valid_bool, n_neg_depth, min_depth) and per-obs (err_px, z)."""
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    pc = np.einsum("oij,oj->oi", R_seg[obs_cam], P_seg[obs_pt]) + t_seg[obs_cam]
    z = pc[:, 2]
    z_safe = np.where(np.abs(z) > 1e-9, z, np.where(z >= 0, 1e-9, -1e-9))
    uh = fx * pc[:, 0] / z_safe + cx
    vh = fy * pc[:, 1] / z_safe + cy
    err_px = np.hypot(uh - obs_uv[:, 0], vh - obs_uv[:, 1])

    n_p = len(P_seg)
    order = np.argsort(obs_pt, kind="mergesort")
    pts_s = obs_pt[order]
    err_s = err_px[order]
    z_s = z[order]
    splits = np.flatnonzero(np.diff(pts_s) != 0) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(pts_s)]))

    reproj_med = np.full(n_p, np.nan, dtype=np.float64)
    n_neg = np.zeros(n_p, dtype=np.int64)
    min_z = np.full(n_p, np.nan, dtype=np.float64)
    valid = np.zeros(n_p, dtype=bool)
    for s, e in zip(starts, ends):
        pj = int(pts_s[s])
        reproj_med[pj] = float(np.median(err_s[s:e]))
        neg_cnt = int(np.sum(z_s[s:e] <= 0.0))
        n_neg[pj] = neg_cnt
        min_z[pj] = float(np.min(z_s[s:e]))
        valid[pj] = bool(np.all(np.isfinite(P_seg[pj])) and neg_cnt == 0)

    return reproj_med, valid, n_neg, min_z, err_px, z


def run_sequence(
    seq: str,
    *,
    max_iters: int = 25,
    skip_heldout: bool = False,
) -> dict[str, Any]:
    """Run full-observation and held-out Joint BA on one sequence."""
    t_seq = time.perf_counter()
    d = np.load(EXP100_CACHE / f"seq_{seq}_exp100.npz", allow_pickle=True)
    meta = json.loads((EXP100_CACHE / f"seq_{seq}_exp100.json").read_text())
    n_frames = int(meta["n_frames"])
    n_windows = int(meta["n_windows"])
    boundaries = np.asarray(meta["boundaries"], dtype=np.int64)
    n_segs = len(boundaries) - 1
    s_ref = float(meta["s_ref"])
    alpha_k = np.asarray(meta["alpha_k"], dtype=np.float64)
    seg_of_frame = assign_segments(n_frames, boundaries)
    col_reg = np.asarray(d["col_registered"], dtype=bool)
    col_R_raw = np.asarray(d["col_R_cw_raw"], dtype=np.float64)
    col_t_raw = np.asarray(d["col_t_cw_raw"], dtype=np.float64)
    gt_R = np.asarray(d["gt_R_cw"], dtype=np.float64)
    gt_t = np.asarray(d["gt_t_cw"], dtype=np.float64)
    K = np.asarray(d["K"], dtype=np.float64)

    print(f"\n============================================================")
    print(f"[EXP-102] Sequence {seq}: n_frames={n_frames}, n_segs={n_segs}, n_win={n_windows}, boundaries={boundaries.tolist()}")
    print(f"============================================================")

    exec_rows: list[dict[str, Any]] = []
    hist_rows: list[dict[str, Any]] = []
    pose_rows: list[dict[str, Any]] = []
    lm_rows: list[dict[str, Any]] = []
    held_rows: list[dict[str, Any]] = []

    # Prepare full-sequence trajectory containers for V0..V3
    R_full: dict[str, np.ndarray] = {}
    t_full: dict[str, np.ndarray] = {}
    for cond in ALL_CONDS:
        R_full[cond] = np.empty((n_frames, 3, 3), dtype=np.float64)
        t_full[cond] = np.empty((n_frames, 3), dtype=np.float64)

    # V0 passthrough (per-segment s_k = s_ref * alpha_k)
    for sk in range(n_segs):
        f0, f1 = int(boundaries[sk]), int(boundaries[sk + 1])
        s_k = s_ref * float(alpha_k[sk])
        R_full["V0"][f0:f1] = col_R_raw[f0:f1]
        t_full["V0"][f0:f1] = col_t_raw[f0:f1] * s_k

    # Per-window output arrays
    win_sfm_c: dict[tuple[str, int], np.ndarray] = {}
    win_valid: dict[tuple[str, int], np.ndarray] = {}
    win_reproj_med: dict[tuple[str, int], np.ndarray] = {}
    for wi in range(n_windows):
        n_wpts = len(d[f"win_{wi}_sfm_pid"])
        for cond in ALL_CONDS:
            win_sfm_c[(cond, wi)] = np.full((n_wpts, 3), np.nan, dtype=np.float64)
            win_valid[(cond, wi)] = np.zeros(n_wpts, dtype=bool)
            win_reproj_med[(cond, wi)] = np.full(n_wpts, np.nan, dtype=np.float64)

    # Track per-landmark stats for landmark_quality.csv
    all_err_px: dict[str, list[np.ndarray]] = {c: [] for c in ALL_CONDS}
    all_z: dict[str, list[np.ndarray]] = {c: [] for c in ALL_CONDS}
    all_z_diff_vs_v0: dict[str, list[np.ndarray]] = {c: [] for c in ALL_CONDS}
    all_disp_vs_v0: dict[str, list[np.ndarray]] = {c: [] for c in ALL_CONDS}
    all_valid_lm: dict[str, list[np.ndarray]] = {c: [] for c in ALL_CONDS}
    all_reproj_lm: dict[str, list[np.ndarray]] = {c: [] for c in ALL_CONDS}
    all_n_neg_lm: dict[str, list[np.ndarray]] = {c: [] for c in ALL_CONDS}
    all_pids_lm: list[np.ndarray] = []

    # --- Phase A: Full-Observation Joint BA ---
    for sk in range(n_segs):
        sd = build_segment_data(seq, sk, d, meta, exclude_pairs=None)
        f0, f1 = sd["f0"], sd["f1"]
        n_cam, n_pts, n_obs = sd["n_cam"], len(sd["P_init"]), len(sd["obs_cam"])
        print(
            f"\n  [FULL | Seq {seq} seg {sk} [{f0},{f1})] n_cam={n_cam}, n_pts={n_pts}, n_obs={n_obs}, "
            f"anc={sd['anchor_abs']}, L_init={sd['L_init']:.4f} (n_ref={len(sd['scale_i'])}), "
            f"n_motion={len(sd['motion'].i)}, max_rt={sd['max_rt_err']:.2e}"
        )

        # Evaluate V0 reference for this segment
        rm0, val0, neg0, minz0, err0, z0 = compute_landmark_arrays(
            K, sd["R_init"], sd["t_init"], sd["P_init"], sd["obs_cam"], sd["obs_pt"], sd["obs_uv"]
        )
        all_err_px["V0"].append(err0)
        all_z["V0"].append(z0)
        all_z_diff_vs_v0["V0"].append(np.zeros_like(z0))
        all_disp_vs_v0["V0"].append(np.zeros(n_pts, dtype=np.float64))
        all_valid_lm["V0"].append(val0)
        all_reproj_lm["V0"].append(rm0)
        all_n_neg_lm["V0"].append(neg0)
        all_pids_lm.append(sd["pt_pids"])

        for wi in sd["win_ids"]:
            anc_w = int(d[f"win_{wi}_anchor"][0])
            mask_w = sd["pt_win"] == wi
            loc_w = sd["pt_local_idx"][mask_w]
            P_c_w = (R_full["V0"][anc_w] @ sd["P_init"][mask_w].T).T + t_full["V0"][anc_w]
            win_sfm_c[("V0", wi)][loc_w] = P_c_w
            win_valid[("V0", wi)][loc_w] = val0[mask_w]
            win_reproj_med[("V0", wi)][loc_w] = rm0[mask_w]

        for cond in BA_CONDS:
            prob = make_ba_problem(sd, cond)
            print(f"    -> Solving {cond}: free_cams={n_cam - len(prob.fixed_cams)}/{n_cam}, fixed={len(prob.fixed_cams)} (disc={prob.n_disconnected_fixed})")
            res = solve_joint_ba(prob, max_iters=max_iters, verbose=True)

            # Verify immutable inputs
            assert float(np.linalg.norm(res.R_opt[prob.anchor_local] - sd["R_init"][prob.anchor_local])) == 0.0
            assert float(np.linalg.norm(res.t_opt[prob.anchor_local] - sd["t_init"][prob.anchor_local])) == 0.0
            assert np.array_equal(sd["T_glim_seg"], d["T_glim"][f0:f1])
            assert np.array_equal(sd["X_he"], d["X_he"])

            R_full[cond][f0:f1] = res.R_opt
            t_full[cond][f0:f1] = res.t_opt

            # Log execution summary
            last_h = res.history[-1]
            exec_rows.append(
                {
                    "seq": seq,
                    "mode": "full",
                    "seg": sk,
                    "cond": cond,
                    "f0": f0,
                    "f1": f1,
                    "anchor_abs": sd["anchor_abs"],
                    "n_cams_total": n_cam,
                    "n_cams_free": n_cam - len(prob.fixed_cams),
                    "n_cams_fixed": len(prob.fixed_cams),
                    "n_disconnected_fixed": prob.n_disconnected_fixed,
                    "n_cc_total": prob.n_cc_total,
                    "n_pts": n_pts,
                    "n_obs": n_obs,
                    "n_scale_ref": len(sd["scale_i"]),
                    "n_motion_edges": len(prob.motion.i) if prob.motion is not None else 0,
                    "n_iters": res.n_iters,
                    "n_accepted": res.n_accepted,
                    "termination_reason": res.termination_reason,
                    "elapsed_s": res.elapsed_s,
                    "peak_rss_mb": res.peak_rss_mb,
                    "init_cost": res.init_cost,
                    "final_cost": res.final_cost,
                    "cost_reduction_pct": 100.0 * (res.init_cost - res.final_cost) / max(res.init_cost, 1e-12),
                    "final_grad_norm_cam": last_h["grad_norm_cam"],
                    "final_delta_c_inf": last_h["delta_c_inf"],
                    "delta_cam_norm": res.delta_cam_norm,
                    "delta_pts_norm": res.delta_pts_norm,
                    "L_init": res.L_init,
                    "L_final": res.L_final,
                    "scale_ratio": res.scale_ratio,
                    "r_vis_px_med": last_h["r_vis_px_med"],
                    "r_dist_med_m": last_h["r_dist_med_m"],
                    "r_angle_med_deg": last_h["r_angle_med_deg"],
                    "r_R_med_deg": last_h["r_R_med_deg"],
                    "r_t_med_m": last_h["r_t_med_m"],
                    "max_rt_err_m": sd["max_rt_err"],
                }
            )
            for h in res.history:
                hist_rows.append({"seq": seq, "mode": "full", "seg": sk, "cond": cond, **h})

            rm, val, neg, minz, err, z = compute_landmark_arrays(
                K, res.R_opt, res.t_opt, res.P_opt, sd["obs_cam"], sd["obs_pt"], sd["obs_uv"]
            )
            all_err_px[cond].append(err)
            all_z[cond].append(z)
            all_z_diff_vs_v0[cond].append(z - z0)
            all_valid_lm[cond].append(val)
            all_reproj_lm[cond].append(rm)
            all_n_neg_lm[cond].append(neg)

            disp_seg = np.full(n_pts, np.nan, dtype=np.float64)
            for wi in sd["win_ids"]:
                anc_w = int(d[f"win_{wi}_anchor"][0])
                mask_w = sd["pt_win"] == wi
                loc_w = sd["pt_local_idx"][mask_w]
                P_c_w = (R_full[cond][anc_w] @ res.P_opt[mask_w].T).T + t_full[cond][anc_w]
                win_sfm_c[(cond, wi)][loc_w] = P_c_w
                win_valid[(cond, wi)][loc_w] = val[mask_w]
                win_reproj_med[(cond, wi)][loc_w] = rm[mask_w]
                disp_seg[mask_w] = np.linalg.norm(P_c_w - win_sfm_c[("V0", wi)][loc_w], axis=1)
            all_disp_vs_v0[cond].append(disp_seg)

            print(
                f"    <- Done {cond}: {res.termination_reason} in {res.n_iters} iters ({res.elapsed_s:.2f}s), "
                f"cost {res.init_cost:.1f}->{res.final_cost:.1f}, L_ratio={res.scale_ratio:.6f}, "
                f"|dc|={res.delta_cam_norm:.3f}, |dp|={res.delta_pts_norm:.3f}, "
                f"vis_med={last_h['r_vis_px_med']:.4f}px, valid={int(val.sum())}/{n_pts}"
            )

    # --- Camera Pose Quality: within-segment paired RPE (exact correct_exp100_eval.py rule) ---
    print(f"\n  [Seq {seq}] Camera Pose Quality (within-segment paired RPE):")
    for lag in LAGS:
        i_all = np.arange(0, n_frames - lag, dtype=np.int64)
        j_all = i_all + lag
        reg_pair = col_reg[i_all] & col_reg[j_all]
        within_seg = seg_of_frame[i_all] == seg_of_frame[j_all]
        valid_within = reg_pair & within_seg
        pairs_i = i_all[valid_within]
        pairs_j = j_all[valid_within]
        n_within = int(np.sum(valid_within))
        n_crossing = int(np.sum(reg_pair & (~within_seg)))

        v0_m = eval_pair_rpe(R_full["V0"], t_full["V0"], gt_R, gt_t, pairs_i, pairs_j)
        for cond in ALL_CONDS:
            m = eval_pair_rpe(R_full[cond], t_full[cond], gt_R, gt_t, pairs_i, pairs_j)
            pose_rows.append(
                {
                    "seq": seq,
                    "cond": cond,
                    "lag": lag,
                    "n_within_pairs": n_within,
                    "n_crossing_excluded": n_crossing,
                    "t_rpe_rmse_m": m["t_rpe_rmse_m"],
                    "t_rpe_med_m": m["t_rpe_med_m"],
                    "r_rpe_rmse_deg": m["r_rpe_rmse_deg"],
                    "r_rpe_med_deg": m["r_rpe_med_deg"],
                    "mag_err_med_m": m["mag_err_med_m"],
                    "dir_err_med_deg": m["dir_err_med_deg"],
                    "delta_vs_v0_t_med_m": m["t_rpe_med_m"] - v0_m["t_rpe_med_m"],
                    "delta_vs_v0_r_med_deg": m["r_rpe_med_deg"] - v0_m["r_rpe_med_deg"],
                }
            )
            print(
                f"    lag={lag:2d} {cond}: T_med={m['t_rpe_med_m']:.4f}m (rmse={m['t_rpe_rmse_m']:.4f}, Δ={m['t_rpe_med_m']-v0_m['t_rpe_med_m']:+.4f}) | "
                f"R_med={m['r_rpe_med_deg']:.4f}deg (rmse={m['r_rpe_rmse_deg']:.4f}, Δ={m['r_rpe_med_deg']-v0_m['r_rpe_med_deg']:+.4f}) | "
                f"mag={m['mag_err_med_m']:.4f}m dir={m['dir_err_med_deg']:.4f}deg"
            )

    # Seq 04 frame 0..65 anchor-relative error (for Figure 1 + camera_pose_quality.csv)
    anc65_save: dict[str, Any] = {
        "frames": np.arange(66, dtype=np.int64),
        "anchor": np.array([65], dtype=np.int64),
    }
    if seq == "04":
        frames_65 = np.arange(66, dtype=np.int64)
        print("\n  [Seq 04] Anchor f=65 relative error over frames 0..35:")
        for cond in ALL_CONDS:
            exyz, enorm, erot = compute_anchor_rel_err(R_full[cond], t_full[cond], gt_R, gt_t, 65, frames_65)
            anc65_save[f"err_xyz_{cond}"] = exyz
            anc65_save[f"err_norm_{cond}"] = enorm
            anc65_save[f"rot_err_deg_{cond}"] = erot
            med_xyz = np.median(exyz[:36], axis=0)
            med_n = float(np.median(enorm[:36]))
            med_r = float(np.median(erot[:36]))
            print(
                f"    {cond}: f0..35->65 med [tx,ty,tz]=[{med_xyz[0]:+.4f}, {med_xyz[1]:+.4f}, {med_xyz[2]:+.4f}] m, "
                f"norm_med={med_n:.4f} m, rot_med={med_r:.4f} deg"
            )
            # Attach summary row to camera_pose_quality.csv (lag="anc65_0_35")
            pose_rows.append(
                {
                    "seq": seq,
                    "cond": cond,
                    "lag": "anc65_0_35",
                    "n_within_pairs": 36,
                    "n_crossing_excluded": 0,
                    "t_rpe_rmse_m": float(np.sqrt(np.mean(enorm[:36] ** 2))),
                    "t_rpe_med_m": med_n,
                    "r_rpe_rmse_deg": float(np.sqrt(np.mean(erot[:36] ** 2))),
                    "r_rpe_med_deg": med_r,
                    "mag_err_med_m": float(med_xyz[0]),  # signed tx in mag column? Better add explicit cols!
                    "dir_err_med_deg": float(med_xyz[1]),
                    "delta_vs_v0_t_med_m": float(med_xyz[2]),
                    "delta_vs_v0_r_med_deg": float("nan"),
                }
            )
        # Wait: cleaner! Put explicit anchor65 columns on every row instead of overloading columns.
        # Fix immediately below after finishing this block.
        pose_rows = [r for r in pose_rows if r["lag"] != "anc65_0_35"]
        anc65_summary = {}
        for cond in ALL_CONDS:
            exyz = anc65_save[f"err_xyz_{cond}"][:36]
            enorm = anc65_save[f"err_norm_{cond}"][:36]
            erot = anc65_save[f"rot_err_deg_{cond}"][:36]
            anc65_summary[cond] = {
                "anc65_f0_35_tx_med_m": float(np.median(exyz[:, 0])),
                "anc65_f0_35_ty_med_m": float(np.median(exyz[:, 1])),
                "anc65_f0_35_tz_med_m": float(np.median(exyz[:, 2])),
                "anc65_f0_35_norm_med_m": float(np.median(enorm)),
                "anc65_f0_35_rot_med_deg": float(np.median(erot)),
            }
        for r in pose_rows:
            r.update(anc65_summary[r["cond"]])
    else:
        for r in pose_rows:
            r.update(
                {
                    "anc65_f0_35_tx_med_m": float("nan"),
                    "anc65_f0_35_ty_med_m": float("nan"),
                    "anc65_f0_35_tz_med_m": float("nan"),
                    "anc65_f0_35_norm_med_m": float("nan"),
                    "anc65_f0_35_rot_med_deg": float("nan"),
                }
            )

    # --- Landmark Quality Summary ---
    pids_cat = np.concatenate(all_pids_lm)
    wx_set = set(int(p) for p in d["corr99_sfm_pid"][d["corr99_G_id"] == 1]) if seq == "04" else set()
    wx_mask_lm = np.array([int(p) in wx_set for p in pids_cat], dtype=bool)
    print(f"\n  [Seq {seq}] Landmark Quality (n_pts={len(pids_cat)}, n_wx={int(wx_mask_lm.sum())}):")
    for cond in ALL_CONDS:
        err_cat = np.concatenate(all_err_px[cond])
        z_cat = np.concatenate(all_z[cond])
        zd_cat = np.concatenate(all_z_diff_vs_v0[cond])
        disp_cat = np.concatenate(all_disp_vs_v0[cond])
        val_cat = np.concatenate(all_valid_lm[cond])
        rm_cat = np.concatenate(all_reproj_lm[cond])
        neg_cat = np.concatenate(all_n_neg_lm[cond])
        row = {
            "seq": seq,
            "cond": cond,
            "subset": "all",
            "n_pts": int(len(pids_cat)),
            "n_valid": int(np.sum(val_cat)),
            "valid_rate": float(np.mean(val_cat)),
            "n_obs": int(len(err_cat)),
            "neg_depth_obs_count": int(np.sum(z_cat <= 0.0)),
            "min_depth_m": float(np.min(z_cat)),
            "reproj_lm_med_px": float(np.nanmedian(rm_cat)),
            "reproj_lm_p90_px": float(np.nanpercentile(rm_cat, 90)),
            "reproj_obs_med_px": float(np.median(err_cat)),
            "reproj_obs_p90_px": float(np.percentile(err_cat, 90)),
            "reproj_obs_rmse_px": float(np.sqrt(np.mean(err_cat ** 2))),
            "disp_vs_v0_med_m": float(np.nanmedian(disp_cat)),
            "disp_vs_v0_p90_m": float(np.nanpercentile(disp_cat, 90)),
            "obs_depth_diff_vs_v0_med_m": float(np.median(zd_cat)),
            "obs_depth_diff_vs_v0_p90_m": float(np.percentile(np.abs(zd_cat), 90)),
            "n_pts_moved_gt_1mm": int(np.sum(disp_cat > 1e-3)),
            "n_pts_moved_gt_1cm": int(np.sum(disp_cat > 1e-2)),
        }
        lm_rows.append(row)
        print(
            f"    {cond} [all]: valid={row['n_valid']}/{row['n_pts']}, lm_reproj_med={row['reproj_lm_med_px']:.4f}px, "
            f"obs_rmse={row['reproj_obs_rmse_px']:.4f}px, disp_med={row['disp_vs_v0_med_m']:.4f}m, "
            f"p90={row['disp_vs_v0_p90_m']:.4f}m, min_z={row['min_depth_m']:.4f}m, neg_obs={row['neg_depth_obs_count']}"
        )
        if seq == "04" and np.any(wx_mask_lm):
            wx_row = {
                "seq": seq,
                "cond": cond,
                "subset": "Wall_X",
                "n_pts": int(np.sum(wx_mask_lm)),
                "n_valid": int(np.sum(val_cat[wx_mask_lm])),
                "valid_rate": float(np.mean(val_cat[wx_mask_lm])),
                "n_obs": -1,
                "neg_depth_obs_count": int(np.sum(neg_cat[wx_mask_lm])),
                "min_depth_m": float("nan"),
                "reproj_lm_med_px": float(np.nanmedian(rm_cat[wx_mask_lm])),
                "reproj_lm_p90_px": float(np.nanpercentile(rm_cat[wx_mask_lm], 90)),
                "reproj_obs_med_px": float("nan"),
                "reproj_obs_p90_px": float("nan"),
                "reproj_obs_rmse_px": float("nan"),
                "disp_vs_v0_med_m": float(np.nanmedian(disp_cat[wx_mask_lm])),
                "disp_vs_v0_p90_m": float(np.nanpercentile(disp_cat[wx_mask_lm], 90)),
                "obs_depth_diff_vs_v0_med_m": float("nan"),
                "obs_depth_diff_vs_v0_p90_m": float("nan"),
                "n_pts_moved_gt_1mm": int(np.sum(disp_cat[wx_mask_lm] > 1e-3)),
                "n_pts_moved_gt_1cm": int(np.sum(disp_cat[wx_mask_lm] > 1e-2)),
            }
            lm_rows.append(wx_row)
            print(
                f"    {cond} [Wall_X]: valid={wx_row['n_valid']}/{wx_row['n_pts']}, "
                f"lm_reproj_med={wx_row['reproj_lm_med_px']:.4f}px, disp_med={wx_row['disp_vs_v0_med_m']:.4f}m"
            )

    # --- Save full-observation BA cache ---
    EXP102_CACHE.mkdir(parents=True, exist_ok=True)
    save_dict: dict[str, Any] = {
        "boundaries": boundaries,
        "s_ref": np.array([s_ref], dtype=np.float64),
        "alpha_k_per_seg": alpha_k,
    }
    for cond in ALL_CONDS:
        save_dict[f"R_cw_{cond}"] = R_full[cond]
        save_dict[f"t_cw_{cond}"] = t_full[cond]
        for wi in range(n_windows):
            save_dict[f"win_{wi}_sfm_c_{cond}"] = win_sfm_c[(cond, wi)]
            save_dict[f"win_{wi}_valid_{cond}"] = win_valid[(cond, wi)]
            save_dict[f"win_{wi}_reproj_med_{cond}"] = win_reproj_med[(cond, wi)]
    np.savez_compressed(EXP102_CACHE / f"seq_{seq}_ba_full.npz", **save_dict)
    if seq == "04":
        np.savez_compressed(EXP102_CACHE / "seq_04_anchor65_ba_err.npz", **anc65_save)

    # --- Phase B: Separate Held-Out Joint BA (exact EXP-100 n=500 observations excluded from E_vis) ---
    if not skip_heldout:
        pid_to_obs_idx = {int(p): i for i, p in enumerate(d["uniq_pids"])}
        held_items = select_held_out_landmarks(seq, d, n_windows, pid_to_obs_idx, target_total=500)
        exclude_pairs = {(int(it["pid"]), int(it["held_fid"])) for it in held_items}
        print(f"\n  [HELD-OUT | Seq {seq}] Selected {len(held_items)} held-out obs (unique={len(exclude_pairs)})")

        # Load P0R reference from EXP-100 correction CSV if available
        p0r_ref: dict[str, float] | None = None
        if EXP100_CORR_CSV.exists():
            with EXP100_CORR_CSV.open("r", newline="") as f:
                for r in csv.DictReader(f):
                    if r["seq"] == seq and r["cond"] == "P0R":
                        p0r_ref = {
                            "n_eval": int(r["held_n_eval"]),
                            "ok_rate": float(r["held_ok_rate"]),
                            "med_px": float(r["held_reproj_med_px"]),
                            "p90_px": float(r["held_reproj_p90_px"]),
                        }
                        break

        # Evaluate V0 (reference only, saw BA) using original win_{wi}_sfm_c
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        v0_errs = []
        for it in held_items:
            wi, loc_i, hf = int(it["wi"]), int(it["pt_local_idx"]), int(it["held_fid"])
            P_c0 = win_sfm_c[("V0", wi)][loc_i]
            anc_w = int(d[f"win_{wi}_anchor"][0])
            X_w0 = R_full["V0"][anc_w].T @ (P_c0 - t_full["V0"][anc_w])
            p_h = R_full["V0"][hf] @ X_w0 + t_full["V0"][hf]
            if np.all(np.isfinite(p_h)) and p_h[2] > 1e-6:
                uh = fx * p_h[0] / p_h[2] + cx
                vh = fy * p_h[1] / p_h[2] + cy
                v0_errs.append(float(np.hypot(uh - it["held_uv"][0], vh - it["held_uv"][1])))
        v0_arr = np.asarray(v0_errs, dtype=np.float64)

        # Group held-out items by segment
        held_by_seg: dict[int, list[dict[str, Any]]] = {sk: [] for sk in range(n_segs)}
        for it in held_items:
            held_by_seg[int(seg_of_frame[int(it["held_fid"])])].append(it)

        ho_errs: dict[str, list[float]] = {c: [] for c in BA_CONDS}
        ho_ok: dict[str, int] = {c: 0 for c in BA_CONDS}

        for sk in range(n_segs):
            sd_ho = build_segment_data(seq, sk, d, meta, exclude_pairs=exclude_pairs)
            pid_to_local = {int(p): i for i, p in enumerate(sd_ho["pt_pids"])}
            f0 = sd_ho["f0"]
            print(
                f"    [HO | Seq {seq} seg {sk}] n_held_in_seg={len(held_by_seg[sk])}, "
                f"n_obs_excluded={sd_ho['n_excluded_obs']}, n_pts={len(sd_ho['P_init'])}, n_obs={len(sd_ho['obs_cam'])}"
            )
            for cond in BA_CONDS:
                prob_ho = make_ba_problem(sd_ho, cond)
                res_ho = solve_joint_ba(prob_ho, max_iters=max_iters, verbose=False)
                last_h = res_ho.history[-1]
                exec_rows.append(
                    {
                        "seq": seq,
                        "mode": "heldout",
                        "seg": sk,
                        "cond": cond,
                        "f0": sd_ho["f0"],
                        "f1": sd_ho["f1"],
                        "anchor_abs": sd_ho["anchor_abs"],
                        "n_cams_total": sd_ho["n_cam"],
                        "n_cams_free": sd_ho["n_cam"] - len(prob_ho.fixed_cams),
                        "n_cams_fixed": len(prob_ho.fixed_cams),
                        "n_disconnected_fixed": prob_ho.n_disconnected_fixed,
                        "n_cc_total": prob_ho.n_cc_total,
                        "n_pts": len(sd_ho["P_init"]),
                        "n_obs": len(sd_ho["obs_cam"]),
                        "n_scale_ref": len(sd_ho["scale_i"]),
                        "n_motion_edges": len(prob_ho.motion.i) if prob_ho.motion is not None else 0,
                        "n_iters": res_ho.n_iters,
                        "n_accepted": res_ho.n_accepted,
                        "termination_reason": res_ho.termination_reason,
                        "elapsed_s": res_ho.elapsed_s,
                        "peak_rss_mb": res_ho.peak_rss_mb,
                        "init_cost": res_ho.init_cost,
                        "final_cost": res_ho.final_cost,
                        "cost_reduction_pct": 100.0 * (res_ho.init_cost - res_ho.final_cost) / max(res_ho.init_cost, 1e-12),
                        "final_grad_norm_cam": last_h["grad_norm_cam"],
                        "final_delta_c_inf": last_h["delta_c_inf"],
                        "delta_cam_norm": res_ho.delta_cam_norm,
                        "delta_pts_norm": res_ho.delta_pts_norm,
                        "L_init": res_ho.L_init,
                        "L_final": res_ho.L_final,
                        "scale_ratio": res_ho.scale_ratio,
                        "r_vis_px_med": last_h["r_vis_px_med"],
                        "r_dist_med_m": last_h["r_dist_med_m"],
                        "r_angle_med_deg": last_h["r_angle_med_deg"],
                        "r_R_med_deg": last_h["r_R_med_deg"],
                        "r_t_med_m": last_h["r_t_med_m"],
                        "max_rt_err_m": sd_ho["max_rt_err"],
                    }
                )
                print(
                    f"      {cond}: {res_ho.termination_reason} ({res_ho.n_iters} it, {res_ho.elapsed_s:.2f}s), "
                    f"L_ratio={res_ho.scale_ratio:.6f}"
                )
                for it in held_by_seg[sk]:
                    pid_i = int(it["pid"])
                    if pid_i not in pid_to_local:
                        continue
                    pj = pid_to_local[pid_i]
                    hf_loc = int(it["held_fid"]) - f0
                    p_h = res_ho.R_opt[hf_loc] @ res_ho.P_opt[pj] + res_ho.t_opt[hf_loc]
                    if np.all(np.isfinite(p_h)) and p_h[2] > 1e-6:
                        uh = fx * p_h[0] / p_h[2] + cx
                        vh = fy * p_h[1] / p_h[2] + cy
                        ho_errs[cond].append(float(np.hypot(uh - it["held_uv"][0], vh - it["held_uv"][1])))
                        ho_ok[cond] += 1

        # Compute V1 baseline stats for paired delta
        v1_arr = np.asarray(ho_errs["V1"], dtype=np.float64)
        v1_med = float(np.median(v1_arr)) if len(v1_arr) else float("nan")
        p0r_med = p0r_ref["med_px"] if p0r_ref is not None else float("nan")

        def _append_held_row(cond_name: str, role: str, n_ev: int, n_ok_c: int, med_px: float, p90_px: float, note: str) -> None:
            held_rows.append(
                {
                    "seq": seq,
                    "cond": cond_name,
                    "eval_role": role,
                    "held_n_eval": n_ev,
                    "held_n_ok": n_ok_c,
                    "held_ok_rate": float(n_ok_c / max(n_ev, 1)),
                    "held_reproj_med_px": med_px,
                    "held_reproj_p90_px": p90_px,
                    "delta_med_vs_v1_px": med_px - v1_med,
                    "ratio_med_vs_v1": (med_px / v1_med) if (np.isfinite(v1_med) and v1_med > 0) else float("nan"),
                    "delta_med_vs_p0r_px": med_px - p0r_med,
                    "ratio_med_vs_p0r": (med_px / p0r_med) if (np.isfinite(p0r_med) and p0r_med > 0) else float("nan"),
                    "note": note,
                }
            )

        _append_held_row(
            "V0",
            "reference_only_saw_BA",
            len(held_items),
            len(v0_arr),
            float(np.median(v0_arr)),
            float(np.percentile(v0_arr, 90)),
            "Original PyCOLMAP BA poses and 3D landmarks (saw held-out observations).",
        )
        if p0r_ref is not None:
            _append_held_row(
                "P0R",
                "reference_exp100_retri",
                p0r_ref["n_eval"],
                int(round(p0r_ref["n_eval"] * p0r_ref["ok_rate"])),
                p0r_ref["med_px"],
                p0r_ref["p90_px"],
                "EXP-100 P0R reference from corrected_heldout_reprojection.csv (re-triangulated without held_fid).",
            )
        for cond in BA_CONDS:
            arr = np.asarray(ho_errs[cond], dtype=np.float64)
            med = float(np.median(arr)) if len(arr) else float("nan")
            p90 = float(np.percentile(arr, 90)) if len(arr) else float("nan")
            _append_held_row(
                cond,
                "strict_heldout_joint_ba",
                len(held_items),
                ho_ok[cond],
                med,
                p90,
                f"Joint BA {cond} with all {len(exclude_pairs)} held-out (pid, held_fid) obs excluded from E_vis. "
                "Mild init exposure: initialized from PyCOLMAP BA.",
            )

        print(f"\n  [Seq {seq}] Held-Out Reprojection Summary (n={len(held_items)}):")
        for r in held_rows:
            print(
                f"    {r['cond']:4s} [{r['eval_role']:24s}]: ok={r['held_ok_rate']:.4f}, "
                f"med={r['held_reproj_med_px']:.4f}px, p90={r['held_reproj_p90_px']:.4f}px, "
                f"ΔvsV1={r['delta_med_vs_v1_px']:+.4f}px, ΔvsP0R={r['delta_med_vs_p0r_px']:+.4f}px"
            )

    dt_seq = time.perf_counter() - t_seq
    print(f"\n[EXP-102] Finished Sequence {seq} in {dt_seq:.2f}s")

    return {
        "exec_rows": exec_rows,
        "hist_rows": hist_rows,
        "pose_rows": pose_rows,
        "lm_rows": lm_rows,
        "held_rows": held_rows,
        "elapsed_s": dt_seq,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["04", "06"], choices=["04", "06"])
    parser.add_argument("--max-iters", type=int, default=25)
    parser.add_argument("--skip-heldout", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EXP102_CACHE.mkdir(parents=True, exist_ok=True)

    exec_all: list[dict[str, Any]] = []
    hist_all: list[dict[str, Any]] = []
    pose_all: list[dict[str, Any]] = []
    lm_all: list[dict[str, Any]] = []
    held_all: list[dict[str, Any]] = []
    meta_out: dict[str, Any] = {"seqs": args.seqs, "max_iters": args.max_iters, "elapsed_by_seq": {}}

    for seq in args.seqs:
        res = run_sequence(seq, max_iters=args.max_iters, skip_heldout=args.skip_heldout)
        exec_all.extend(res["exec_rows"])
        hist_all.extend(res["hist_rows"])
        pose_all.extend(res["pose_rows"])
        lm_all.extend(res["lm_rows"])
        held_all.extend(res["held_rows"])
        meta_out["elapsed_by_seq"][seq] = res["elapsed_s"]

    write_csv(OUT_DIR / "ba_execution_summary.csv", exec_all)
    write_csv(OUT_DIR / "ba_residual_history.csv", hist_all)
    write_csv(OUT_DIR / "camera_pose_quality.csv", pose_all)
    write_csv(OUT_DIR / "landmark_quality.csv", lm_all)
    if held_all:
        write_csv(OUT_DIR / "heldout_reprojection.csv", held_all)
    (OUT_DIR / "exp102_meta.json").write_text(json.dumps(meta_out, indent=2, default=_json_default))

    print(f"\nWrote all EXP-102 outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
