#!/usr/bin/env python3
"""Phase 1-C: SPADE-EXP-102 All-11 Sparse Schur-Complement LM Joint BA.

Extends V0 (passthrough), V1 (visual-only + metric scale gauge),
V2 (V1 + extrinsic-independent LiDAR motion), and V3 (V1 + full HE LiDAR motion)
across KITTI 00-10, running both FULL BA and a SEPARATE n<=500 HELD-OUT BA.

Reuses/verifies Seq 04 & 06 from exp102_cache/seq_{04,06}_ba_full.npz when present.
Uses --workers 3 (capped for RSS safety on long seqs like 00/02/05/08).

Outputs:
  - <cache_dir>/seq_{seq}_exp102_ba.npz        (scratch only)
  - <cache_dir>/seq_{seq}_exp102_summary.json  (scratch only)
  - results/exp100_102_all11_20261223/ba_execution_summary_all11.csv
  - results/exp100_102_all11_20261223/camera_pose_quality_all11.csv
  - results/exp100_102_all11_20261223/heldout_reprojection_all11.csv
  - results/exp100_102_all11_20261223/landmark_quality_all11.csv
  - results/exp100_102_all11_20261223/anchor_dist_bins_all11.csv
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import concurrent.futures as cf
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from analyze_exp100_pose_and_tri import select_held_out_landmarks
from correct_exp100_eval import assign_segments
from exp102_joint_ba import (
    BAProblem,
    build_motion_edges,
    build_scale_ref_pairs,
    find_fixed_cameras,
    solve_joint_ba,
)
from exp_all11_common import (
    ALL_SEQS,
    DEFAULT_ALL11_CACHE,
    EXP100_CACHE_DIR,
    EXP102_CACHE_DIR,
    LAGS,
    RESULTS_PHASE1,
    compute_anchor_rel_distance_bins,
    eval_within_segment_rpe_all_lags,
    infer_segment_anchors,
    json_default,
    write_csv,
)
from run_exp100_all11 import _select_held_out_generic
from run_exp102_ba import compute_landmark_arrays

BA_CONDS: tuple[str, ...] = ("V1", "V2", "V3")
ALL_CONDS: tuple[str, ...] = ("V0", "V1", "V2", "V3")


def _build_segment_data_generic(
    seq: str,
    seg_k: int,
    d: Any,
    meta: dict[str, Any],
    anchors: dict[int, int],
    *,
    exclude_pairs: set[tuple[int, int]] | None = None,
) -> dict[str, Any] | None:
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
    if not win_ids or seg_k not in anchors:
        return None
    anc_abs = anchors[seg_k]
    anchor_local = anc_abs - f0

    pid_to_obs_idx = {int(p): i for i, p in enumerate(d["uniq_pids"])}
    obs_s, obs_c, obs_fid, obs_u, obs_v = d["obs_starts"], d["obs_counts"], d["obs_fid"], d["obs_u"], d["obs_v"]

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
        P_c = np.asarray(d[f"win_{wi}_sfm_c"], dtype=np.float64)
        pids = np.asarray(d[f"win_{wi}_sfm_pid"], dtype=np.int64)
        if len(pids) == 0:
            continue
        P_w_all = (col_R[anc_wi].T @ (P_c - col_t[anc_wi] * sc_win).T).T
        P_c_rt = (col_R[anc_wi] @ P_w_all.T).T + col_t[anc_wi] * sc_win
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
            in_b = (fids >= f0) & (fids < f1)
            fids_b = fids[in_b]
            reg_m = col_reg[fids_b]
            f_keep = fids_b[reg_m]
            u_keep = u_arr[in_b][reg_m]
            v_keep = v_arr[in_b][reg_m]
            if exclude_pairs is not None and len(f_keep) > 0:
                ex_m = np.array([(pid, int(f)) in exclude_pairs for f in f_keep], dtype=bool)
                n_excluded += int(np.sum(ex_m))
                f_keep = f_keep[~ex_m]
                u_keep = u_keep[~ex_m]
                v_keep = v_keep[~ex_m]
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

    if not pt_pids:
        return None
    P_init = np.asarray(pt_pw, dtype=np.float64)
    obs_cam = np.concatenate(obs_cam_list)
    obs_pt = np.concatenate(obs_pt_list)
    obs_uv = np.column_stack([np.concatenate(obs_u_list), np.concatenate(obs_v_list)])
    scale_i, scale_j, L_init, sigma_scale = build_scale_ref_pairs(R_init, t_init, reg_seg, lag=10)
    motion = build_motion_edges(T_glim_seg, X_he, reg_seg, lags=(1, 10))
    return {
        "seq": seq, "seg": seg_k, "f0": f0, "f1": f1, "n_cam": n_cam, "s_k": s_k, "K": K,
        "R_init": R_init, "t_init": t_init, "P_init": P_init,
        "pt_pids": np.asarray(pt_pids, dtype=np.int64),
        "pt_win": np.asarray(pt_win, dtype=np.int64),
        "pt_local_idx": np.asarray(pt_local_idx, dtype=np.int64),
        "obs_cam": obs_cam, "obs_pt": obs_pt, "obs_uv": obs_uv,
        "scale_i": scale_i, "scale_j": scale_j, "L_init": L_init, "sigma_scale": sigma_scale,
        "anchor_local": anchor_local, "anchor_abs": anc_abs,
        "motion": motion, "win_ids": win_ids, "max_rt_err": max_rt_err, "n_excluded_obs": n_excluded,
    }


def _make_problem(seg_data: dict[str, Any], cond: str) -> BAProblem:
    motion = seg_data["motion"] if cond in ("V2", "V3") else None
    fixed_cams, n_cc, n_disc = find_fixed_cameras(
        seg_data["n_cam"], seg_data["obs_cam"], seg_data["obs_pt"], seg_data["anchor_local"], motion
    )
    return BAProblem(
        K=seg_data["K"], R_init=seg_data["R_init"], t_init=seg_data["t_init"], P_init=seg_data["P_init"],
        obs_cam=seg_data["obs_cam"], obs_pt=seg_data["obs_pt"], obs_uv=seg_data["obs_uv"],
        scale_i=seg_data["scale_i"], scale_j=seg_data["scale_j"], L_init=seg_data["L_init"],
        sigma_scale=seg_data["sigma_scale"], anchor_local=seg_data["anchor_local"],
        fixed_cams=fixed_cams, motion=motion, condition=cond,
        n_cc_total=n_cc, n_disconnected_fixed=n_disc,
    )


def _eval_heldout_reproj_ba(
    K: np.ndarray,
    held_items: list[dict[str, Any]],
    R_full: np.ndarray,
    t_full: np.ndarray,
    P_by_win_pid: dict[tuple[int, int], np.ndarray],
) -> dict[str, Any]:
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    errs: list[float] = []
    n_ok = 0
    for it in held_items:
        wi = int(it["wi"])
        pid = int(it["pid"])
        P_w = P_by_win_pid.get((wi, pid))
        if P_w is None or not np.all(np.isfinite(P_w)):
            continue
        hf = int(it["held_fid"])
        if not (np.all(np.isfinite(R_full[hf])) and np.all(np.isfinite(t_full[hf]))):
            continue
        pc = R_full[hf] @ P_w + t_full[hf]
        if pc[2] <= 0.0:
            continue
        u = fx * pc[0] / pc[2] + cx
        v = fy * pc[1] / pc[2] + cy
        errs.append(float(np.hypot(u - it["held_uv"][0], v - it["held_uv"][1])))
        n_ok += 1
    return {
        "held_n_eval": len(held_items),
        "held_ok": n_ok,
        "held_ok_rate": round(n_ok / max(len(held_items), 1), 5),
        "held_reproj_med_px": round(float(np.median(errs)), 5) if errs else float("nan"),
        "held_reproj_p90_px": round(float(np.percentile(errs, 90)), 5) if errs else float("nan"),
    }


def _load_prev_exec_rows(seq: str) -> list[dict[str, Any]]:
    p = ROOT / "results/motion_constrained_visual_ba_20261223/ba_execution_summary.csv"
    if not p.is_file():
        return []
    out = []
    with p.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["seq"] == seq:
                r = dict(r)
                r["reused_from_exp102"] = True
                out.append(r)
    return out


def _load_prev_held_rows(seq: str) -> list[dict[str, Any]]:
    p = ROOT / "results/motion_constrained_visual_ba_20261223/heldout_reprojection.csv"
    if not p.is_file():
        return []
    out = []
    with p.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["seq"] == seq:
                out.append({
                    "seq": seq, "cond": r["cond"], "eval_role": "exp102_reused",
                    "held_n_eval": int(r["held_n_eval"]),
                    "held_ok": "",
                    "held_ok_rate": float(r["held_ok_rate"]),
                    "held_reproj_med_px": float(r["held_reproj_med_px"]),
                    "held_reproj_p90_px": float(r["held_reproj_p90_px"]),
                    "delta_med_vs_p0r_px": r.get("delta_med_vs_p0r_px", ""),
                    "ratio_med_vs_p0r": r.get("ratio_med_vs_p0r", ""),
                })
    return out


def run_seq(seq: str, cache_dir: Path, *, max_iters: int = 25, skip_existing: bool = False) -> dict[str, Any]:
    out_npz = cache_dir / f"seq_{seq}_exp102_ba.npz"
    out_json = cache_dir / f"seq_{seq}_exp102_summary.json"
    if skip_existing and out_npz.is_file() and out_json.is_file():
        print(f"[EXP-102 skip] Seq {seq} already done.", flush=True)
        return json.loads(out_json.read_text())

    t0 = time.time()
    print(f"\n[EXP-102] Running Seq {seq}...", flush=True)
    d = np.load(cache_dir / f"seq_{seq}_base.npz", allow_pickle=False)
    meta = json.loads((cache_dir / f"seq_{seq}_base.json").read_text())
    n_frames = int(meta["n_frames"])
    n_windows = int(meta["n_windows"])
    boundaries = np.asarray(meta["boundaries"], dtype=np.int64)
    n_segs = len(boundaries) - 1
    s_ref = float(meta["s_ref"])
    alpha_k = np.asarray(meta["alpha_k"], dtype=np.float64)
    per_seg_scales = s_ref * alpha_k
    anchors = infer_segment_anchors(d, meta)
    col_reg = np.asarray(d["col_registered"], dtype=bool)
    col_R = np.asarray(d["col_R_cw_raw"], dtype=np.float64)
    col_t = np.asarray(d["col_t_cw_raw"], dtype=np.float64)
    gt_R = np.asarray(d["gt_R_cw"], dtype=np.float64)
    gt_t = np.asarray(d["gt_t_cw"], dtype=np.float64)
    K = np.asarray(d["K"], dtype=np.float64)
    pid_to_obs_idx = {int(p): i for i, p in enumerate(d["uniq_pids"])}

    R_full: dict[str, np.ndarray] = {c: np.full((n_frames, 3, 3), np.nan, dtype=np.float64) for c in ALL_CONDS}
    t_full: dict[str, np.ndarray] = {c: np.full((n_frames, 3), np.nan, dtype=np.float64) for c in ALL_CONDS}
    for sk in range(n_segs):
        f0, f1 = int(boundaries[sk]), int(boundaries[sk + 1])
        R_full["V0"][f0:f1] = col_R[f0:f1]
        t_full["V0"][f0:f1] = col_t[f0:f1] * float(per_seg_scales[sk])

    exec_rows: list[dict[str, Any]] = []
    lm_rows: list[dict[str, Any]] = []
    held_rows: list[dict[str, Any]] = []
    save_dict: dict[str, np.ndarray] = {}

    prev_ba_p = EXP102_CACHE_DIR / f"seq_{seq}_ba_full.npz"
    reused_ba = False
    if prev_ba_p.is_file():
        pb = np.load(prev_ba_p, allow_pickle=False)
        if all(f"win_0_sfm_c_{c}" in pb.files for c in BA_CONDS) and all(f"R_cw_{c}" in pb.files for c in BA_CONDS):
            reused_ba = True
            for cond in BA_CONDS:
                R_full[cond] = np.asarray(pb[f"R_cw_{cond}"], dtype=np.float64)
                t_full[cond] = np.asarray(pb[f"t_cw_{cond}"], dtype=np.float64)
                save_dict[f"R_cw_{cond}"] = R_full[cond]
                save_dict[f"t_cw_{cond}"] = t_full[cond]
                n_tot = n_ok = 0
                for wi in range(n_windows):
                    pts = np.asarray(pb[f"win_{wi}_sfm_c_{cond}"], dtype=np.float64)
                    vk = f"win_{wi}_valid_{cond}"
                    ok = np.asarray(pb[vk], dtype=bool) if vk in pb.files else np.all(np.isfinite(pts), axis=1)
                    save_dict[f"win_{wi}_sfm_c_{cond}"] = pts
                    save_dict[f"win_{wi}_valid_{cond}"] = ok
                    n_tot += len(ok)
                    n_ok += int(np.sum(ok))
                lm_rows.append({
                    "seq": seq, "cond": cond, "reused_from_exp102": True,
                    "n_total": n_tot, "n_ok": n_ok, "ok_rate": round(n_ok / max(n_tot, 1), 5),
                    "n_neg_depth_pts": np.nan, "reproj_med_px": np.nan, "reproj_p90_px": np.nan,
                })
            exec_rows = _load_prev_exec_rows(seq)
            held_rows = _load_prev_held_rows(seq)
            print(f"  [EXP-102 Seq {seq}] Reused verified full+heldout BA from {prev_ba_p.name}", flush=True)

    if not reused_ba:
        # Pre-allocate per-window arrays
        win_pts_out: dict[str, list[np.ndarray]] = {}
        win_val_out: dict[str, list[np.ndarray]] = {}
        for cond in ALL_CONDS:
            win_pts_out[cond] = [np.asarray(d[f"win_{wi}_sfm_c"], dtype=np.float64).copy() for wi in range(n_windows)]
            win_val_out[cond] = [np.ones(len(d[f"win_{wi}_sfm_pid"]), dtype=bool) for wi in range(n_windows)]

        # Aggregate landmark stats per condition
        lm_acc: dict[str, dict[str, Any]] = {
            c: {"n_tot": 0, "n_ok": 0, "n_neg": 0, "reproj": []} for c in ALL_CONDS
        }

        for sk in range(n_segs):
            sd = _build_segment_data_generic(seq, sk, d, meta, anchors, exclude_pairs=None)
            if sd is None:
                continue
            f0, f1 = sd["f0"], sd["f1"]
            # V0 stats
            rp0, v0, nn0, _, _, _ = compute_landmark_arrays(
                sd["K"], sd["R_init"], sd["t_init"], sd["P_init"], sd["obs_cam"], sd["obs_pt"], sd["obs_uv"]
            )
            lm_acc["V0"]["n_tot"] += len(v0)
            lm_acc["V0"]["n_ok"] += int(np.sum(v0))
            lm_acc["V0"]["n_neg"] += int(np.sum(nn0 > 0))
            lm_acc["V0"]["reproj"].extend(rp0[np.isfinite(rp0)].tolist())

            for cond in BA_CONDS:
                prob = _make_problem(sd, cond)
                res = solve_joint_ba(prob, max_iters=max_iters)
                R_full[cond][f0:f1] = res.R_opt
                t_full[cond][f0:f1] = res.t_opt
                rp, val, nn, _, _, _ = compute_landmark_arrays(
                    sd["K"], res.R_opt, res.t_opt, res.P_opt, sd["obs_cam"], sd["obs_pt"], sd["obs_uv"]
                )
                lm_acc[cond]["n_tot"] += len(val)
                lm_acc[cond]["n_ok"] += int(np.sum(val))
                lm_acc[cond]["n_neg"] += int(np.sum(nn > 0))
                lm_acc[cond]["reproj"].extend(rp[np.isfinite(rp)].tolist())

                # Map back to each window's anchor camera frame
                for p_idx in range(len(sd["pt_pids"])):
                    wi = int(sd["pt_win"][p_idx])
                    li = int(sd["pt_local_idx"][p_idx])
                    anc_local = int(d[f"win_{wi}_anchor"][0]) - f0
                    P_c = res.R_opt[anc_local] @ res.P_opt[p_idx] + res.t_opt[anc_local]
                    win_pts_out[cond][wi][li] = P_c
                    win_val_out[cond][wi][li] = bool(val[p_idx])

                lh = res.history[-1] if res.history else {}
                exec_rows.append({
                    "seq": seq, "mode": "full", "seg": sk, "cond": cond, "reused_from_exp102": False,
                    "f0": f0, "f1": f1, "anchor_abs": sd["anchor_abs"],
                    "n_cams_total": sd["n_cam"], "n_cams_free": sd["n_cam"] - len(res.fixed_cams),
                    "n_cams_fixed": len(res.fixed_cams), "n_disconnected_fixed": prob.n_disconnected_fixed,
                    "n_cc_total": prob.n_cc_total, "n_pts": len(sd["pt_pids"]), "n_obs": len(sd["obs_cam"]),
                    "n_scale_ref": len(sd["scale_i"]),
                    "n_motion_edges": len(prob.motion.i) if prob.motion is not None else 0,
                    "n_iters": res.n_iters, "n_accepted": res.n_accepted,
                    "termination_reason": res.termination_reason,
                    "elapsed_s": round(res.elapsed_s, 3), "peak_rss_mb": round(res.peak_rss_mb, 2),
                    "init_cost": round(res.init_cost, 3), "final_cost": round(res.final_cost, 3),
                    "cost_reduction_pct": round(100.0 * (res.init_cost - res.final_cost) / max(res.init_cost, 1e-12), 4),
                    "scale_ratio": round(res.scale_ratio, 6),
                    "r_vis_px_med": lh.get("r_vis_px_med", float("nan")),
                    "r_dist_med_m": lh.get("r_dist_med_m", float("nan")),
                    "r_angle_med_deg": lh.get("r_angle_med_deg", float("nan")),
                    "r_R_med_deg": lh.get("r_R_med_deg", float("nan")),
                    "r_t_med_m": lh.get("r_t_med_m", float("nan")),
                    "max_rt_err_m": sd["max_rt_err"],
                })

        for cond in BA_CONDS:
            save_dict[f"R_cw_{cond}"] = R_full[cond]
            save_dict[f"t_cw_{cond}"] = t_full[cond]
            for wi in range(n_windows):
                save_dict[f"win_{wi}_sfm_c_{cond}"] = win_pts_out[cond][wi]
                save_dict[f"win_{wi}_valid_{cond}"] = win_val_out[cond][wi]
        for cond in ALL_CONDS:
            ac = lm_acc[cond]
            rp_arr = np.asarray(ac["reproj"], dtype=np.float64)
            lm_rows.append({
                "seq": seq, "cond": cond, "reused_from_exp102": False,
                "n_total": ac["n_tot"], "n_ok": ac["n_ok"],
                "ok_rate": round(ac["n_ok"] / max(ac["n_tot"], 1), 5),
                "n_neg_depth_pts": ac["n_neg"],
                "reproj_med_px": round(float(np.median(rp_arr)), 5) if len(rp_arr) else float("nan"),
                "reproj_p90_px": round(float(np.percentile(rp_arr, 90)), 5) if len(rp_arr) else float("nan"),
            })

        # Separate Held-Out BA (n <= 500, n_obs >= 5)
        held_items = _select_held_out_generic(seq, d, n_windows, pid_to_obs_idx, target_total=500)
        excl_pairs = {(int(it["pid"]), int(it["held_fid"])) for it in held_items}
        R_ho: dict[str, np.ndarray] = {c: np.full((n_frames, 3, 3), np.nan, dtype=np.float64) for c in BA_CONDS}
        t_ho: dict[str, np.ndarray] = {c: np.full((n_frames, 3), np.nan, dtype=np.float64) for c in BA_CONDS}
        P_ho: dict[str, dict[tuple[int, int], np.ndarray]] = {c: {} for c in BA_CONDS}
        for sk in range(n_segs):
            sd_h = _build_segment_data_generic(seq, sk, d, meta, anchors, exclude_pairs=excl_pairs)
            if sd_h is None:
                continue
            f0, f1 = sd_h["f0"], sd_h["f1"]
            for cond in BA_CONDS:
                prob_h = _make_problem(sd_h, cond)
                res_h = solve_joint_ba(prob_h, max_iters=max_iters)
                R_ho[cond][f0:f1] = res_h.R_opt
                t_ho[cond][f0:f1] = res_h.t_opt
                for p_idx in range(len(sd_h["pt_pids"])):
                    P_ho[cond][(int(sd_h["pt_win"][p_idx]), int(sd_h["pt_pids"][p_idx]))] = res_h.P_opt[p_idx]
                lh = res_h.history[-1] if res_h.history else {}
                exec_rows.append({
                    "seq": seq, "mode": "heldout", "seg": sk, "cond": cond, "reused_from_exp102": False,
                    "f0": f0, "f1": f1, "anchor_abs": sd_h["anchor_abs"],
                    "n_cams_total": sd_h["n_cam"], "n_cams_free": sd_h["n_cam"] - len(res_h.fixed_cams),
                    "n_cams_fixed": len(res_h.fixed_cams), "n_disconnected_fixed": prob_h.n_disconnected_fixed,
                    "n_cc_total": prob_h.n_cc_total, "n_pts": len(sd_h["pt_pids"]), "n_obs": len(sd_h["obs_cam"]),
                    "n_scale_ref": len(sd_h["scale_i"]),
                    "n_motion_edges": len(prob_h.motion.i) if prob_h.motion is not None else 0,
                    "n_iters": res_h.n_iters, "n_accepted": res_h.n_accepted,
                    "termination_reason": res_h.termination_reason,
                    "elapsed_s": round(res_h.elapsed_s, 3), "peak_rss_mb": round(res_h.peak_rss_mb, 2),
                    "init_cost": round(res_h.init_cost, 3), "final_cost": round(res_h.final_cost, 3),
                    "cost_reduction_pct": round(100.0 * (res_h.init_cost - res_h.final_cost) / max(res_h.init_cost, 1e-12), 4),
                    "scale_ratio": round(res_h.scale_ratio, 6),
                    "r_vis_px_med": lh.get("r_vis_px_med", float("nan")),
                    "r_dist_med_m": lh.get("r_dist_med_m", float("nan")),
                    "r_angle_med_deg": lh.get("r_angle_med_deg", float("nan")),
                    "r_R_med_deg": lh.get("r_R_med_deg", float("nan")),
                    "r_t_med_m": lh.get("r_t_med_m", float("nan")),
                    "max_rt_err_m": sd_h["max_rt_err"],
                })
        # V0 heldout reference (original BA landmarks — flagged)
        P_v0_map = {}
        for it in held_items:
            wi = int(it["wi"])
            li = int(it["pt_local_idx"])
            anc_w = int(d[f"win_{wi}_anchor"][0])
            sc_w = float(d[f"win_{wi}_scale_used"][0])
            P_v0_map[(wi, int(it["pid"]))] = col_R[anc_w].T @ (d[f"win_{wi}_sfm_c"][li] - col_t[anc_w] * sc_w)
        h_v0 = _eval_heldout_reproj_ba(K, held_items, R_full["V0"], t_full["V0"], P_v0_map)
        held_rows.append({
            "seq": seq, "cond": "V0", "eval_role": "reference_only_saw_BA", **h_v0,
            "delta_med_vs_p0r_px": "", "ratio_med_vs_p0r": "",
        })
        for cond in BA_CONDS:
            hm = _eval_heldout_reproj_ba(K, held_items, R_ho[cond], t_ho[cond], P_ho[cond])
            held_rows.append({
                "seq": seq, "cond": cond, "eval_role": "strict_heldout_ba", **hm,
                "delta_med_vs_p0r_px": "", "ratio_med_vs_p0r": "",
            })

    np.savez_compressed(out_npz, **save_dict)

    # Fair within-segment RPE (both all-valid and common-support masks!)
    p0m_rpe = eval_within_segment_rpe_all_lags(
        col_R, col_t, gt_R, gt_t, col_reg, boundaries, per_seg_scales=per_seg_scales, lags=LAGS
    )
    common_mask = col_reg.copy()
    for cond in BA_CONDS:
        common_mask &= np.all(np.isfinite(R_full[cond]), axis=(1, 2)) & np.all(np.isfinite(t_full[cond]), axis=1)

    pose_rows: list[dict[str, Any]] = []
    for cond in ALL_CONDS:
        for support_name, cmask in [("all_valid", None), ("common_support", common_mask)]:
            if cond == "V0":
                rm = eval_within_segment_rpe_all_lags(
                    col_R, col_t, gt_R, gt_t, col_reg, boundaries,
                    per_seg_scales=per_seg_scales, lags=LAGS, common_valid_mask=cmask,
                )
            else:
                rm = eval_within_segment_rpe_all_lags(
                    R_full[cond], t_full[cond], gt_R, gt_t, col_reg, boundaries,
                    lags=LAGS, common_valid_mask=cmask,
                )
            for lag in LAGS:
                m = rm[lag]
                b0 = p0m_rpe[lag]
                pose_rows.append({
                    "seq": seq, "family": "EXP102", "cond": cond, "support": support_name, "lag": lag,
                    "n_within_pairs": m["n_within_pairs"],
                    "n_crossing_excluded": m["n_crossing_excluded"],
                    "n_total_reg_pairs": m["n_total_reg_pairs"],
                    "t_rpe_rmse_m": m["t_rpe_rmse_m"],
                    "t_rpe_med_m": m["t_rpe_med_m"],
                    "r_rpe_rmse_deg": m["r_rpe_rmse_deg"],
                    "r_rpe_med_deg": m["r_rpe_med_deg"],
                    "mag_err_med_m": m["mag_err_med_m"],
                    "dir_err_med_deg": m["dir_err_med_deg"],
                    "delta_vs_v0_t_med_m": m["t_rpe_med_m"] - b0["t_rpe_med_m"],
                    "delta_vs_v0_r_med_deg": m["r_rpe_med_deg"] - b0["r_rpe_med_deg"],
                })

    # Distance-binned anchor-relative error
    dist_rows: list[dict[str, Any]] = []
    for cond in ALL_CONDS:
        for br in compute_anchor_rel_distance_bins(R_full[cond], t_full[cond], gt_R, gt_t, col_reg, boundaries, anchors):
            dist_rows.append({"seq": seq, "family": "EXP102", "cond": cond, **br})

    summary = {
        "seq": seq, "reused_ba": reused_ba, "elapsed_s": round(time.time() - t0, 2),
        "exec_rows": exec_rows, "pose_rows": pose_rows, "held_rows": held_rows,
        "lm_rows": lm_rows, "dist_rows": dist_rows,
    }
    out_json.write_text(json.dumps(summary, indent=2, default=json_default))
    v0_10 = [r for r in pose_rows if r["cond"] == "V0" and r["support"] == "all_valid" and r["lag"] == 10][0]["t_rpe_med_m"]
    v3_10 = [r for r in pose_rows if r["cond"] == "V3" and r["support"] == "all_valid" and r["lag"] == 10][0]["t_rpe_med_m"]
    v3_ho = [r for r in held_rows if r["cond"] == "V3"]
    ho_str = f"{v3_ho[0]['held_reproj_med_px']:.4f}" if v3_ho else "nan"
    print(
        f"  [EXP-102 Seq {seq}] Done in {summary['elapsed_s']:.1f}s (reused={reused_ba}) | "
        f"RPE10 med (m): V0={v0_10:.4f}, V3={v3_10:.4f} | V3 held={ho_str} px",
        flush=True,
    )
    return summary


def aggregate_phase1_tables(cache_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    exec_all, pose_all, held_all, lm_all, dist_all = [], [], [], [], []
    # Merge EXP-100 and EXP-102 pose/held/lm/dist tables cleanly
    p0r_lookup: dict[str, float] = {}
    for s in ALL_SEQS:
        j100 = cache_dir / f"seq_{s}_exp100_summary.json"
        if j100.is_file():
            o100 = json.loads(j100.read_text())
            for r in o100["pose_rows"]:
                pose_all.append({"seq": r["seq"], "family": "EXP100", "cond": r["cond"], "support": "all_valid",
                                 "lag": r["lag"], "n_within_pairs": r["n_within_pairs"],
                                 "n_crossing_excluded": r["n_crossing_excluded"],
                                 "n_total_reg_pairs": r["n_total_reg_pairs"],
                                 "t_rpe_rmse_m": r["t_rpe_rmse_m"], "t_rpe_med_m": r["t_rpe_med_m"],
                                 "r_rpe_rmse_deg": r["r_rpe_rmse_deg"], "r_rpe_med_deg": r["r_rpe_med_deg"],
                                 "mag_err_med_m": r["mag_err_med_m"], "dir_err_med_deg": r["dir_err_med_deg"],
                                 "delta_vs_base_t_med_m": r["delta_vs_p0_multi_t_med_m"],
                                 "delta_vs_base_r_med_deg": r["delta_vs_p0_multi_r_med_deg"]})
            for r in o100["held_rows"]:
                if r["cond"] == "P0R":
                    p0r_lookup[s] = float(r["held_reproj_med_px"])
                held_all.append({"family": "EXP100", **r})
            for r in o100["lm_rows"]:
                lm_all.append({"family": "EXP100", **r})
            dist_all.extend(o100["dist_rows"])

        j102 = cache_dir / f"seq_{s}_exp102_summary.json"
        if j102.is_file():
            o102 = json.loads(j102.read_text())
            exec_all.extend(o102["exec_rows"])
            for r in o102["pose_rows"]:
                pose_all.append({"seq": r["seq"], "family": "EXP102", "cond": r["cond"], "support": r["support"],
                                 "lag": r["lag"], "n_within_pairs": r["n_within_pairs"],
                                 "n_crossing_excluded": r["n_crossing_excluded"],
                                 "n_total_reg_pairs": r["n_total_reg_pairs"],
                                 "t_rpe_rmse_m": r["t_rpe_rmse_m"], "t_rpe_med_m": r["t_rpe_med_m"],
                                 "r_rpe_rmse_deg": r["r_rpe_rmse_deg"], "r_rpe_med_deg": r["r_rpe_med_deg"],
                                 "mag_err_med_m": r["mag_err_med_m"], "dir_err_med_deg": r["dir_err_med_deg"],
                                 "delta_vs_base_t_med_m": r["delta_vs_v0_t_med_m"],
                                 "delta_vs_base_r_med_deg": r["delta_vs_v0_r_med_deg"]})
            for r in o102["held_rows"]:
                row = {"family": "EXP102", **r}
                if s in p0r_lookup and p0r_lookup[s] > 0 and row["held_reproj_med_px"] != "":
                    v = float(row["held_reproj_med_px"])
                    row["delta_med_vs_p0r_px"] = round(v - p0r_lookup[s], 5)
                    row["ratio_med_vs_p0r"] = round(v / p0r_lookup[s], 4)
                held_all.append(row)
            for r in o102["lm_rows"]:
                lm_all.append({"family": "EXP102", **r})
            dist_all.extend(o102["dist_rows"])

    write_csv(out_dir / "ba_execution_summary_all11.csv", exec_all)
    write_csv(out_dir / "camera_pose_quality_all11.csv", pose_all)
    write_csv(out_dir / "heldout_reprojection_all11.csv", held_all)
    write_csv(out_dir / "landmark_quality_all11.csv", lm_all)
    write_csv(out_dir / "anchor_dist_bins_all11.csv", dist_all)
    print(f"[EXP-102 All-11] Wrote aggregated CSVs ({len(exec_all)} BA exec rows, {len(pose_all)} pose rows).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_ALL11_CACHE)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_PHASE1)
    parser.add_argument("--max-iters", type=int, default=25)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    skip = args.skip_existing or args.resume
    t0 = time.time()
    if args.workers <= 1 or len(args.seqs) <= 1:
        for s in args.seqs:
            run_seq(s, args.cache_dir, max_iters=args.max_iters, skip_existing=skip)
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_seq, s, args.cache_dir, max_iters=args.max_iters, skip_existing=skip) for s in args.seqs]
            for fut in cf.as_completed(futs):
                fut.result()
    aggregate_phase1_tables(args.cache_dir, args.out_dir)
    print(f"[EXP-102 All-11] Done in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
