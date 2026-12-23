#!/usr/bin/env python3
"""Phase 1-A: SPADE-EXP-100 All-11 extension (with 629ce9a evaluation correction).

Extends P0 (P0_Global/P0_Multi), P0R (strict held-out baseline), P1, P2, P3,
P4 (Oracle), and P5 (Oracle) across KITTI 00-10 using shared all11_cache.
Reuses/verifies Seq 04 & 06 from exp100_cache when present.

All pose/triangulation RPE evaluation strictly uses within-segment pairs
(crossing pairs excluded and counted). Held-out reprojection (n <= 500, n_obs >= 5)
uses P0R as the strict baseline (P0 flagged as reference_only_saw_BA).

Outputs:
  - <cache_dir>/seq_{seq}_exp100_recon.npz   (scratch only)
  - results/exp100_102_all11_20261223/exp100_pose_quality_all11.csv
  - results/exp100_102_all11_20261223/exp100_heldout_all11.csv
  - results/exp100_102_all11_20261223/exp100_landmark_quality_all11.csv
  - results/exp100_102_all11_20261223/exp100_anchor_dist_bins_all11.csv
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from analyze_exp100_pose_and_tri import select_held_out_landmarks
from correct_exp100_eval import assign_segments, eval_pair_rpe
from exp100_motion_and_tri import (
    build_camera_trajectory_from_lidar_and_extrinsic,
    build_camera_trajectory_p0,
    build_camera_trajectory_p1,
    build_camera_trajectory_p2,
    triangulate_multiview_fast,
)
from exp_all11_common import (
    ALL_SEQS,
    DEFAULT_ALL11_CACHE,
    EXP100_CACHE_DIR,
    LAGS,
    RESULTS_PHASE1,
    compute_anchor_rel_distance_bins,
    eval_within_segment_rpe_all_lags,
    infer_segment_anchors,
    json_default,
    write_csv,
)

POSE_CONDS: tuple[str, ...] = ("P1", "P2", "P3", "P4", "P5")


def _build_all_trajectories(
    d: Any,
    meta: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    col_reg = np.asarray(d["col_registered"], dtype=bool)
    col_R = np.asarray(d["col_R_cw_raw"], dtype=np.float64)
    col_t = np.asarray(d["col_t_cw_raw"], dtype=np.float64)
    T_glim = np.asarray(d["T_glim"], dtype=np.float64)
    X_he = np.asarray(d["X_he"], dtype=np.float64)
    X_gt = np.asarray(d["X_gt"], dtype=np.float64)
    gt_R = np.asarray(d["gt_R_cw"], dtype=np.float64)
    gt_t = np.asarray(d["gt_t_cw"], dtype=np.float64)
    s_ref = float(meta["s_ref"])

    R_p0g, t_p0g = build_camera_trajectory_p0(col_R, col_t, s_ref)
    R_p1, t_p1, _ = build_camera_trajectory_p1(col_R, col_t, T_glim, col_reg)
    R_p2, t_p2 = build_camera_trajectory_p2(T_glim, X_he[:3, :3], col_reg)
    R_p3, t_p3 = build_camera_trajectory_from_lidar_and_extrinsic(T_glim, X_he, col_reg)
    R_p4, t_p4 = build_camera_trajectory_from_lidar_and_extrinsic(T_glim, X_gt, col_reg)
    R_p5 = gt_R.copy()
    t_p5 = gt_t.copy()

    return (
        {"P0_Global": R_p0g, "P1": R_p1, "P2": R_p2, "P3": R_p3, "P4": R_p4, "P5": R_p5},
        {"P0_Global": t_p0g, "P1": t_p1, "P2": t_p2, "P3": t_p3, "P4": t_p4, "P5": t_p5},
    )


def _triangulate_windows_for_cond(
    K: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    col_reg: np.ndarray,
    d: Any,
    n_windows: int,
    pid_to_obs_idx: dict[int, int],
    *,
    R_cw_p0_win: list[np.ndarray] | None = None,
    t_cw_p0_win: list[np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    obs_s = d["obs_starts"]
    obs_c = d["obs_counts"]
    obs_fid = d["obs_fid"]
    obs_u = d["obs_u"]
    obs_v = d["obs_v"]

    out_arrays: dict[str, np.ndarray] = {}
    all_reproj: list[float] = []
    all_par: list[float] = []
    all_ddiff: list[float] = []
    n_total = n_ok = n_neg = n_low_par = n_other_fail = 0

    for wi in range(n_windows):
        anc = int(d[f"win_{wi}_anchor"][0])
        pids = d[f"win_{wi}_sfm_pid"]
        P_c_p0 = d[f"win_{wi}_sfm_c"]
        n_w = len(pids)
        P_out = np.full((n_w, 3), np.nan, dtype=np.float64)
        ok_out = np.zeros(n_w, dtype=bool)
        reproj_out = np.full(n_w, np.nan, dtype=np.float64)

        R_w = R_cw_p0_win[wi] if R_cw_p0_win is not None else R_cw
        t_w = t_cw_p0_win[wi] if t_cw_p0_win is not None else t_cw
        R_anc = R_w[anc]
        t_anc = t_w[anc]

        for li, pid_np in enumerate(pids):
            n_total += 1
            oi = pid_to_obs_idx[int(pid_np)]
            s, c = int(obs_s[oi]), int(obs_c[oi])
            fr = obs_fid[s : s + c]
            in_b = (fr >= 0) & (fr < len(col_reg))
            fr = fr[in_b]
            m = col_reg[fr]
            fids = fr[m]
            uv = np.column_stack([obs_u[s : s + c][in_b][m], obs_v[s : s + c][in_b][m]])
            res = triangulate_multiview_fast(
                K, R_w[fids], t_w[fids], uv, min_views=2, min_parallax_deg=0.1, rank_ratio_thresh=1e-6
            )
            X_w = res["X_w"]
            if np.all(np.isfinite(X_w)):
                P_out[li] = R_anc @ X_w + t_anc
            ok = bool(res["ok"])
            ok_out[li] = ok
            reproj_out[li] = float(res["reproj_med_px"])
            if ok:
                n_ok += 1
                if np.isfinite(res["reproj_med_px"]):
                    all_reproj.append(float(res["reproj_med_px"]))
                if np.isfinite(res["max_parallax_deg"]):
                    all_par.append(float(res["max_parallax_deg"]))
                if R_cw_p0_win is not None and t_cw_p0_win is not None:
                    sc_w = float(d[f"win_{wi}_scale_used"][0])
                    Xw_p0 = d["col_R_cw_raw"][anc].T @ (P_c_p0[li] - d["col_t_cw_raw"][anc] * sc_w)
                    z_c = (R_w[fids] @ X_w + t_w[fids])[:, 2]
                    z_0 = (d["col_R_cw_raw"][fids] @ Xw_p0 + d["col_t_cw_raw"][fids] * sc_w)[:, 2]
                    all_ddiff.append(float(np.median(z_c - z_0)))
            else:
                st = str(res["status"])
                if "NEGATIVE" in st:
                    n_neg += 1
                elif "PARALLAX" in st:
                    n_low_par += 1
                else:
                    n_other_fail += 1

        out_arrays[f"win_{wi}_sfm_c"] = P_out
        out_arrays[f"win_{wi}_ok"] = ok_out
        out_arrays[f"win_{wi}_reproj"] = reproj_out

    stats = {
        "n_total": n_total,
        "n_ok": n_ok,
        "ok_rate": round(n_ok / max(n_total, 1), 5),
        "n_neg_depth": n_neg,
        "n_low_parallax": n_low_par,
        "n_other_fail": n_other_fail,
        "reproj_med_px": round(float(np.median(all_reproj)), 5) if all_reproj else float("nan"),
        "reproj_p90_px": round(float(np.percentile(all_reproj, 90)), 5) if all_reproj else float("nan"),
        "parallax_med_deg": round(float(np.median(all_par)), 4) if all_par else float("nan"),
        "obs_depth_diff_med_m": round(float(np.median(all_ddiff)), 5) if all_ddiff else float("nan"),
        "obs_depth_diff_abs_med_m": round(float(np.median(np.abs(all_ddiff))), 5) if all_ddiff else float("nan"),
    }
    return out_arrays, stats


def _eval_heldout_for_cond(
    K: np.ndarray,
    held_items: list[dict[str, Any]],
    R_cw_by_win: list[np.ndarray],
    t_cw_by_win: list[np.ndarray],
    d: Any,
    *,
    is_p0_orig: bool = False,
) -> dict[str, Any]:
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    errs: list[float] = []
    n_ok = 0
    for item in held_items:
        wi = item["wi"]
        R_cw = R_cw_by_win[wi]
        t_cw = t_cw_by_win[wi]
        if is_p0_orig:
            anc = int(d[f"win_{wi}_anchor"][0])
            P_c = d[f"win_{wi}_sfm_c"][item["pt_local_idx"]]
            X_w = R_cw[anc].T @ (P_c - t_cw[anc])
            ok = bool(np.all(np.isfinite(X_w)))
        else:
            rf = item["rem_fids"]
            res = triangulate_multiview_fast(
                K, R_cw[rf], t_cw[rf], item["rem_uv"],
                min_views=2, min_parallax_deg=0.1, rank_ratio_thresh=1e-6,
            )
            ok = bool(res["ok"])
            X_w = res["X_w"]
        if not ok or not np.all(np.isfinite(X_w)):
            continue
        hf = item["held_fid"]
        pc = R_cw[hf] @ X_w + t_cw[hf]
        if pc[2] <= 0.0:
            continue
        u = fx * pc[0] / pc[2] + cx
        v = fy * pc[1] / pc[2] + cy
        errs.append(float(np.hypot(u - item["held_uv"][0], v - item["held_uv"][1])))
        n_ok += 1
    return {
        "held_n_eval": len(held_items),
        "held_ok": n_ok,
        "held_ok_rate": round(n_ok / max(len(held_items), 1), 5),
        "held_reproj_med_px": round(float(np.median(errs)), 5) if errs else float("nan"),
        "held_reproj_p90_px": round(float(np.percentile(errs, 90)), 5) if errs else float("nan"),
    }


def _select_held_out_generic(seq: str, d: Any, n_windows: int, pid_to_obs_idx: dict[int, int], target_total: int = 500) -> list[dict[str, Any]]:
    """Use exact EXP-100 selector for Seq 04 (with Wall_X) and uniform window selector otherwise."""
    if seq == "04" and "corr99_G_id" in d.files:
        return select_held_out_landmarks(seq, d, n_windows, pid_to_obs_idx, target_total=target_total)
    col_reg = d["col_registered"]
    obs_s, obs_c, obs_fid, obs_u, obs_v = d["obs_starts"], d["obs_counts"], d["obs_fid"], d["obs_u"], d["obs_v"]
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    per_win_q = max(1, target_total // max(n_windows, 1))
    for wi in range(n_windows):
        cands = []
        for li, pid_np in enumerate(d[f"win_{wi}_sfm_pid"]):
            pid = int(pid_np)
            if pid in seen:
                continue
            oi = pid_to_obs_idx[pid]
            s, c = int(obs_s[oi]), int(obs_c[oi])
            fr = obs_fid[s : s + c]
            in_b = (fr >= 0) & (fr < len(col_reg))
            fr = fr[in_b]
            m = col_reg[fr]
            fids = fr[m]
            if len(fids) < 5:
                continue
            order = np.argsort(fids, kind="mergesort")
            fids = fids[order]
            uv = np.column_stack([obs_u[s : s + c][in_b][m][order], obs_v[s : s + c][in_b][m][order]])
            mid = len(fids) // 2
            km = np.ones(len(fids), dtype=bool)
            km[mid] = False
            cands.append({
                "wi": wi, "pt_local_idx": li, "pid": pid,
                "held_fid": int(fids[mid]), "held_uv": uv[mid].copy(),
                "rem_fids": fids[km], "rem_uv": uv[km],
            })
        q = per_win_q if wi < n_windows - 1 else max(0, target_total - len(selected))
        if len(cands) > q and q > 0:
            idxs = np.linspace(0, len(cands) - 1, q, dtype=int)
            chosen = [cands[i] for i in idxs]
        else:
            chosen = cands[:q]
        for entry in chosen:
            if entry["pid"] not in seen and len(selected) < target_total:
                selected.append(entry)
                seen.add(entry["pid"])
    return selected


def run_seq(seq: str, cache_dir: Path, *, skip_existing: bool = False) -> dict[str, Any]:
    out_npz = cache_dir / f"seq_{seq}_exp100_recon.npz"
    out_json = cache_dir / f"seq_{seq}_exp100_summary.json"
    if skip_existing and out_npz.is_file() and out_json.is_file():
        print(f"[EXP-100 skip] Seq {seq} already done.", flush=True)
        return json.loads(out_json.read_text())

    t0 = time.time()
    print(f"\n[EXP-100] Running Seq {seq}...", flush=True)
    d = np.load(cache_dir / f"seq_{seq}_base.npz", allow_pickle=False)
    meta = json.loads((cache_dir / f"seq_{seq}_base.json").read_text())
    n_frames = int(meta["n_frames"])
    n_windows = int(meta["n_windows"])
    boundaries = np.asarray(meta["boundaries"], dtype=np.int64)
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

    # Build trajectories (reuse exp100_cache/seq_{seq}_recon.npz for 04/06 if exists)
    R_trajs, t_trajs = _build_all_trajectories(d, meta)
    prev_recon_p = EXP100_CACHE_DIR / f"seq_{seq}_recon.npz"
    reused_tri = False
    save_dict: dict[str, np.ndarray] = {}
    lm_rows: list[dict[str, Any]] = []

    if prev_recon_p.is_file():
        pr = np.load(prev_recon_p, allow_pickle=False)
        ok_all = all(f"win_0_sfm_c_{c}" in pr.files for c in ("P0R", "P1", "P2", "P3", "P4", "P5"))
        if ok_all:
            reused_tri = True
            for cond in POSE_CONDS:
                R_trajs[cond] = np.asarray(pr[f"R_cw_{cond}"], dtype=np.float64)
                t_trajs[cond] = np.asarray(pr[f"t_cw_{cond}"], dtype=np.float64)
                save_dict[f"R_cw_{cond}"] = R_trajs[cond]
                save_dict[f"t_cw_{cond}"] = t_trajs[cond]
            for cond in ("P0R", "P1", "P2", "P3", "P4", "P5"):
                n_tot = n_ok = 0
                for wi in range(n_windows):
                    pts = np.asarray(pr[f"win_{wi}_sfm_c_{cond}"], dtype=np.float64)
                    ok = np.asarray(pr[f"win_{wi}_ok_{cond}"], dtype=bool)
                    save_dict[f"win_{wi}_sfm_c_{cond}"] = pts
                    save_dict[f"win_{wi}_ok_{cond}"] = ok
                    n_tot += len(ok)
                    n_ok += int(np.sum(ok))
                lm_rows.append({
                    "seq": seq, "cond": cond, "reused_from_exp100": True,
                    "n_total": n_tot, "n_ok": n_ok, "ok_rate": round(n_ok / max(n_tot, 1), 5),
                    "n_neg_depth": np.nan, "n_low_parallax": np.nan, "n_other_fail": np.nan,
                    "reproj_med_px": np.nan, "reproj_p90_px": np.nan, "parallax_med_deg": np.nan,
                    "obs_depth_diff_med_m": np.nan, "obs_depth_diff_abs_med_m": np.nan,
                })
            print(f"  [Seq {seq}] Reused verified triangulation from {prev_recon_p.name}", flush=True)

    if not reused_tri:
        # Per-window P0_Multi poses for P0R triangulation
        R_p0_win = [col_R for _ in range(n_windows)]
        t_p0_win = [col_t * float(d[f"win_{wi}_scale_used"][0]) for wi in range(n_windows)]
        # P0R
        arr_p0r, st_p0r = _triangulate_windows_for_cond(
            K, col_R, col_t, col_reg, d, n_windows, pid_to_obs_idx,
            R_cw_p0_win=R_p0_win, t_cw_p0_win=t_p0_win,
        )
        for k, v in arr_p0r.items():
            save_dict[f"{k}_P0R"] = v
        lm_rows.append({"seq": seq, "cond": "P0R", "reused_from_exp100": False, **st_p0r})
        # P1..P5
        for cond in POSE_CONDS:
            save_dict[f"R_cw_{cond}"] = R_trajs[cond]
            save_dict[f"t_cw_{cond}"] = t_trajs[cond]
            arr_c, st_c = _triangulate_windows_for_cond(
                K, R_trajs[cond], t_trajs[cond], col_reg, d, n_windows, pid_to_obs_idx
            )
            for k, v in arr_c.items():
                save_dict[f"{k}_{cond}"] = v
            lm_rows.append({"seq": seq, "cond": cond, "reused_from_exp100": False, **st_c})

    np.savez_compressed(out_npz, **save_dict)

    # Corrected within-segment paired RPE (629ce9a) across ALL lags
    p0m_rpe = eval_within_segment_rpe_all_lags(
        col_R, col_t, gt_R, gt_t, col_reg, boundaries, per_seg_scales=per_seg_scales, lags=LAGS
    )
    pose_rows: list[dict[str, Any]] = []
    for cond in ("P0_Global", "P0_Multi", "P1", "P2", "P3", "P4", "P5"):
        if cond == "P0_Multi":
            rm = p0m_rpe
        else:
            rm = eval_within_segment_rpe_all_lags(
                R_trajs[cond], t_trajs[cond], gt_R, gt_t, col_reg, boundaries, lags=LAGS
            )
        for lag in LAGS:
            m = rm[lag]
            b0 = p0m_rpe[lag]
            pose_rows.append({
                "seq": seq, "cond": cond, "lag": lag,
                "n_within_pairs": m["n_within_pairs"],
                "n_crossing_excluded": m["n_crossing_excluded"],
                "n_total_reg_pairs": m["n_total_reg_pairs"],
                "t_rpe_rmse_m": m["t_rpe_rmse_m"],
                "t_rpe_med_m": m["t_rpe_med_m"],
                "r_rpe_rmse_deg": m["r_rpe_rmse_deg"],
                "r_rpe_med_deg": m["r_rpe_med_deg"],
                "mag_err_med_m": m["mag_err_med_m"],
                "dir_err_med_deg": m["dir_err_med_deg"],
                "delta_vs_p0_multi_t_med_m": m["t_rpe_med_m"] - b0["t_rpe_med_m"],
                "delta_vs_p0_multi_r_med_deg": m["r_rpe_med_deg"] - b0["r_rpe_med_deg"],
            })

    # Distance-binned anchor-relative error (using P0_Multi poses per segment)
    t_p0m_seg = np.full_like(col_t, np.nan)
    seg_arr = assign_segments(n_frames, boundaries)
    for sk in range(len(alpha_k)):
        m = seg_arr == sk
        t_p0m_seg[m] = col_t[m] * float(per_seg_scales[sk])
    dist_rows: list[dict[str, Any]] = []
    for cond, R_c, t_c in [("P0_Multi", col_R, t_p0m_seg)] + [(c, R_trajs[c], t_trajs[c]) for c in POSE_CONDS]:
        for br in compute_anchor_rel_distance_bins(R_c, t_c, gt_R, gt_t, col_reg, boundaries, anchors):
            dist_rows.append({"seq": seq, "family": "EXP100", "cond": cond, **br})

    # Held-out reprojection (n <= 500, P0R strict baseline)
    # Use exp100_cache for Seq 04 Wall_X selection if available so numbers match 629ce9a
    sel_src = np.load(EXP100_CACHE_DIR / f"seq_{seq}_exp100.npz", allow_pickle=False) if (seq == "04" and (EXP100_CACHE_DIR / f"seq_{seq}_exp100.npz").is_file()) else d
    held_items = _select_held_out_generic(seq, sel_src, n_windows, pid_to_obs_idx, target_total=500)
    R_p0_win = [col_R for _ in range(n_windows)]
    t_p0_win = [col_t * float(d[f"win_{wi}_scale_used"][0]) for wi in range(n_windows)]
    h_p0r = _eval_heldout_for_cond(K, held_items, R_p0_win, t_p0_win, d, is_p0_orig=False)
    held_rows: list[dict[str, Any]] = []
    for cond, is_p0, role in [
        ("P0", True, "reference_only_saw_BA"),
        ("P0R", False, "strict_heldout_baseline"),
    ] + [(c, False, "re_triangulated") for c in POSE_CONDS]:
        if cond == "P0":
            hm = _eval_heldout_for_cond(K, held_items, R_p0_win, t_p0_win, d, is_p0_orig=True)
        elif cond == "P0R":
            hm = h_p0r
        else:
            hm = _eval_heldout_for_cond(
                K, held_items, [R_trajs[cond]] * n_windows, [t_trajs[cond]] * n_windows, d, is_p0_orig=False
            )
        held_rows.append({
            "seq": seq, "cond": cond, "eval_role": role,
            **hm,
            "delta_med_vs_p0r_px": round(hm["held_reproj_med_px"] - h_p0r["held_reproj_med_px"], 5),
            "ratio_med_vs_p0r": round(hm["held_reproj_med_px"] / max(h_p0r["held_reproj_med_px"], 1e-12), 4),
        })

    summary = {
        "seq": seq, "reused_tri": reused_tri, "elapsed_s": round(time.time() - t0, 2),
        "pose_rows": pose_rows, "held_rows": held_rows, "lm_rows": lm_rows, "dist_rows": dist_rows,
    }
    out_json.write_text(json.dumps(summary, indent=2, default=json_default))
    p0m10 = [r for r in pose_rows if r["cond"] == "P0_Multi" and r["lag"] == 10][0]["t_rpe_med_m"]
    p110 = [r for r in pose_rows if r["cond"] == "P1" and r["lag"] == 10][0]["t_rpe_med_m"]
    p310 = [r for r in pose_rows if r["cond"] == "P3" and r["lag"] == 10][0]["t_rpe_med_m"]
    print(
        f"  [EXP-100 Seq {seq}] Done in {summary['elapsed_s']:.1f}s (reused={reused_tri}) | "
        f"RPE10 med (m): P0_Multi={p0m10:.4f}, P1={p110:.4f}, P3={p310:.4f} | "
        f"P0R held={h_p0r['held_reproj_med_px']:.4f} px (n={h_p0r['held_n_eval']})",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_ALL11_CACHE)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_PHASE1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    skip = args.skip_existing or args.resume
    t0 = time.time()
    if args.workers <= 1 or len(args.seqs) <= 1:
        for s in args.seqs:
            run_seq(s, args.cache_dir, skip_existing=skip)
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_seq, s, args.cache_dir, skip_existing=skip) for s in args.seqs]
            for fut in cf.as_completed(futs):
                fut.result()

    # Aggregate all available seq summaries into Phase 1 CSVs
    pose_all, held_all, lm_all, dist_all = [], [], [], []
    for s in ALL_SEQS:
        jp = args.cache_dir / f"seq_{s}_exp100_summary.json"
        if jp.is_file():
            obj = json.loads(jp.read_text())
            pose_all.extend(obj["pose_rows"])
            held_all.extend(obj["held_rows"])
            lm_all.extend(obj["lm_rows"])
            dist_all.extend(obj["dist_rows"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "exp100_pose_quality_all11.csv", pose_all)
    write_csv(args.out_dir / "exp100_heldout_all11.csv", held_all)
    write_csv(args.out_dir / "exp100_landmark_quality_all11.csv", lm_all)
    write_csv(args.out_dir / "exp100_anchor_dist_bins_all11.csv", dist_all)
    print(f"[EXP-100 All-11] Aggregated {len(pose_all)} pose rows in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
