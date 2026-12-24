#!/usr/bin/env python3
"""SPADE-EXP-104B: Fair LiDAR Trajectory Evaluation via Window-level and
Segment-level SE(3) Umeyama Alignment (scale=1).

Strictly reuses existing EXP-104 caches (395 W2 BALM2 windows + All-11 base npz).
Zero BALM2 CLI executions, zero plane extractions, zero calibration/DT re-runs.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp104_map_and_calib import DEFAULT_EXP104_CACHE, KITTI, load_gt_lidar_poses
from exp104_window_and_pgo import (
    generate_windows_w2,
    se3_inv,
    so3_log,
    solve_segment_pgo,
)
from exp104b_metrics import (
    FRAME_DIST_BINS,
    PATH_DIST_BINS,
    RPE_LAGS,
    check_se3_orthonormality,
    common_frame_intersection,
    compute_path_length_m,
    dedup_window_pairs_closest_anchor,
    eval_anchor_relative,
    eval_ate_se3,
    eval_common_pair_rpe,
    eval_first_frame_aligned,
    segment_length_bin,
)
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE, json_default, write_csv
from run_balm2_p2plane_calib import G64_PATTERN

OUT_DIR = ROOT / "results/exp104b_trajectory_audit_20261224"
METHODS: tuple[str, ...] = ("L0_GLIM", "L1_BALM_LOCAL", "L2_BALM_PGO")
SEG_METHODS: tuple[str, ...] = ("L0_GLIM", "L2_BALM_PGO")


def _load_cached_w2_window(spec, cache_dir: Path, seq: str) -> dict[str, Any]:
    """Load cached W2 BALM2 poses directly without ever invoking balm2_cli."""
    wdir = cache_dir / "balm2_windows" / f"seq_{seq}" / "W2"
    prefix = f"s{spec.seg_id:02d}_w{spec.win_id:02d}_{spec.frame_ids[0]:05d}_{spec.frame_ids[-1]:05d}_"
    matches = sorted(wdir.glob(f"{prefix}*.npz"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 cached W2 npz matching {prefix}* in {wdir}, found {len(matches)}")
    npz_path = matches[0]
    meta_path = npz_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text())
    z = np.load(npz_path)
    fids = tuple(int(x) for x in z["frame_ids"])
    if fids != tuple(spec.frame_ids):
        raise ValueError(f"Frame ID mismatch in {npz_path}: cache={fids[:5]}.. vs spec={spec.frame_ids[:5]}..")
    return {
        "spec": spec,
        "meta": meta,
        "poses_world_lidar": np.asarray(z["poses_balm"], dtype=np.float64),
        "T_glim_win": np.asarray(z["T_glim"], dtype=np.float64),
    }


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    if len(vals) == 0:
        return (float("nan"), float("nan"))
    if len(vals) == 1:
        return (float(vals[0]), float(vals[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = np.mean(vals[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def _wilcoxon_p(vals: np.ndarray) -> float:
    if len(vals) == 0 or not np.any(np.abs(vals) > 1e-12):
        return 1.0
    try:
        return float(wilcoxon(vals).pvalue)
    except Exception:
        return 1.0


def _phase0_audit_seq(seq: str, T_glim: np.ndarray, T_gt: np.ndarray, boundaries: np.ndarray, w2_by_seg: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    gp = Path(str(G64_PATTERN).format(seq=seq)).expanduser()
    tp = KITTI / f"data_odometry_calib/sequences/{seq}/times.txt"
    t_kitti = np.loadtxt(tp, dtype=np.float64)
    g_raw = np.loadtxt(gp, dtype=np.float64, ndmin=2)
    t_glim = g_raw[:, 0]
    t_k1 = t_kitti + 1.0

    # Nearest timestamp diff across all KITTI frames and across valid GLIM-covered frames
    idx = np.clip(np.searchsorted(t_glim, t_k1), 0, len(t_glim) - 1)
    idx_prev = np.clip(idx - 1, 0, len(t_glim) - 1)
    dt_all = np.minimum(np.abs(t_glim[idx] - t_k1), np.abs(t_glim[idx_prev] - t_k1))
    min_len = min(len(t_glim), len(t_k1))
    dt_direct = np.abs(t_glim[:min_len] - t_k1[:min_len])

    # Orthonormality of GLIM, GT, and all W2 BALM2 poses
    o_glim = check_se3_orthonormality(T_glim)
    o_gt = check_se3_orthonormality(T_gt)
    all_balm = np.concatenate([wr["poses_world_lidar"] for sw in w2_by_seg.values() for wr in sw], axis=0)
    o_balm = check_se3_orthonormality(all_balm)

    # Check stride=2 parity and duplicate frame IDs
    bad_parity = 0
    bad_dup = 0
    bad_oob = 0
    for sk, sw in w2_by_seg.items():
        a, b = int(boundaries[sk]), int(boundaries[sk + 1])
        for wr in sw:
            fids = wr["spec"].frame_ids
            if len(fids) != len(set(fids)):
                bad_dup += 1
            if any((f - a) % 2 != 0 for f in fids):
                bad_parity += 1
            if any(f < 0 or f >= len(T_glim) or f >= len(T_gt) for f in fids):
                bad_oob += 1

    return {
        "seq": seq,
        "n_kitti": int(len(t_kitti)),
        "n_gt": int(len(T_gt)),
        "n_glim": int(len(t_glim)),
        "n_missing_tail": int(len(t_kitti) - len(t_glim)),
        "max_seg_bound": int(boundaries[-1]),
        "bound_within_glim": bool(int(boundaries[-1]) <= len(t_glim)),
        "nearest_dt_all_med_ms": round(float(np.median(dt_all) * 1e3), 4),
        "nearest_dt_all_p90_ms": round(float(np.percentile(dt_all, 90) * 1e3), 4),
        "nearest_dt_all_max_ms": round(float(np.max(dt_all) * 1e3), 4),
        "direct_dt_med_ms": round(float(np.median(dt_direct) * 1e3), 4),
        "direct_dt_max_ms": round(float(np.max(dt_direct) * 1e3), 4),
        "glim_ortho_err": o_glim["max_ortho_err"],
        "glim_det_range": [o_glim["min_det"], o_glim["max_det"]],
        "glim_nonfinite": o_glim["n_nonfinite"],
        "gt_ortho_err": o_gt["max_ortho_err"],
        "gt_det_range": [o_gt["min_det"], o_gt["max_det"]],
        "balm_ortho_err": o_balm["max_ortho_err"],
        "balm_det_range": [o_balm["min_det"], o_balm["max_det"]],
        "balm_nonfinite": o_balm["n_nonfinite"],
        "bad_parity": bad_parity,
        "bad_dup": bad_dup,
        "bad_oob": bad_oob,
    }


def _bin_agg(items: list[dict[str, Any]], val_key: str) -> dict[str, float]:
    if not items:
        return {"n": 0, "rmse": float("nan"), "med": float("nan"), "p90": float("nan"), "mean": float("nan")}
    arr = np.asarray([x[val_key] for x in items], dtype=np.float64)
    return {
        "n": int(len(arr)),
        "rmse": float(np.sqrt(np.mean(arr * arr))),
        "med": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "mean": float(np.mean(arr)),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    audit_rows: list[dict[str, Any]] = []
    win_ate_rows: list[dict[str, Any]] = []
    win_anc_rows: list[dict[str, Any]] = []
    win_rpe_rows: list[dict[str, Any]] = []
    seg_ate_rows: list[dict[str, Any]] = []
    seg_rpe_rows: list[dict[str, Any]] = []
    glim_full_seq_ate: dict[str, dict[str, Any]] = {}

    # Collectors for anchor distance bins (per method)
    fdist_samples: dict[tuple[str, str], list[dict[str, Any]]] = {
        (m, lbl): [] for m in METHODS for lbl, _, _ in FRAME_DIST_BINS
    }
    pdist_samples: dict[tuple[str, str], list[dict[str, Any]]] = {
        (m, lbl): [] for m in METHODS for lbl, _, _ in PATH_DIST_BINS
    }
    # Collectors for pooled unique window pairs (per method, lag)
    win_pair_pool: dict[tuple[str, int], list[dict[str, Any]]] = {
        (m, lg): [] for m in METHODS for lg in RPE_LAGS
    }
    # Collectors for Seq 01 seg 0 deep diagnosis
    seq01_seg0_trace: dict[str, Any] = {}
    seq01_outlier_rows: list[dict[str, Any]] = []
    seq01_contrib: dict[str, Any] = {}

    pgo_check_all: list[dict[str, Any]] = []

    for seq in ALL_SEQS:
        base_npz = DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz"
        z_base = np.load(base_npz)
        T_glim = np.asarray(z_base["T_glim"], dtype=np.float64)
        boundaries = np.asarray(z_base["boundaries"], dtype=np.int64)
        T_gt = load_gt_lidar_poses(seq)
        n_segs = len(boundaries) - 1

        # Exact same W2 specs and cached BALM2 poses
        w2_by_seg: dict[int, list[dict[str, Any]]] = {}
        pgo_by_seg: dict[int, dict[str, Any]] = {}
        for sk in range(n_segs):
            a, b = int(boundaries[sk]), int(boundaries[sk + 1])
            specs = generate_windows_w2(sk, a, b, win_size=81, nom_step=60, scan_stride=2)
            sw = [_load_cached_w2_window(sp, DEFAULT_EXP104_CACHE, seq) for sp in specs]
            w2_by_seg[sk] = sw
            pgo = solve_segment_pgo(sw, T_glim, steps=(1, 5, 15), max_iters=20)
            pgo_by_seg[sk] = pgo
            pgo_check_all.append({"seq": seq, "seg_id": sk, **pgo["meta"]})

        # Phase 0 audit
        audit_rows.append(_phase0_audit_seq(seq, T_glim, T_gt, boundaries, w2_by_seg))

        # Reference full-sequence GLIM64 ATE (PGO is N/A because segments are disconnected)
        n_glim_seq = len(T_glim)
        glim_full_seq_ate[seq] = eval_ate_se3(T_glim, T_gt[:n_glim_seq])

        # Load timestamps for Seq 01 outlier table
        t_kitti = np.loadtxt(KITTI / f"data_odometry_calib/sequences/{seq}/times.txt", dtype=np.float64) if seq == "01" else None

        # Phase 1 & 2: Window-level comparison (all 395 windows)
        for sk in range(n_segs):
            sw = w2_by_seg[sk]
            pgo = pgo_by_seg[sk]
            pgo_map = {int(f): pgo["T_opt"][i] for i, f in enumerate(pgo["frame_ids"])}

            for wr in sw:
                sp = wr["spec"]
                d_l0 = {int(f): T_glim[int(f)] for f in sp.frame_ids}
                d_l1 = {int(f): wr["poses_world_lidar"][i] for i, f in enumerate(sp.frame_ids)}
                d_l2 = {int(f): pgo_map[int(f)] for f in sp.frame_ids}
                common_fids = common_frame_intersection([d_l0, d_l1, d_l2], requested_fids=sp.frame_ids)
                assert common_fids == sorted(sp.frame_ids), f"Incomplete frame intersection in Seq {seq} s{sk} w{sp.win_id}"
                assert sp.anchor_frame in common_fids

                T_gt_win = T_gt[common_fids]
                m_dicts = {"L0_GLIM": d_l0, "L1_BALM_LOCAL": d_l1, "L2_BALM_PGO": d_l2}
                pairs_by_lag = {
                    lg: [(f, f + lg) for f in common_fids if (f + lg) in d_l0]
                    for lg in RPE_LAGS
                }
                path_len = compute_path_length_m(T_gt, common_fids)

                for mname in METHODS:
                    md = m_dicts[mname]
                    T_arr = np.array([md[f] for f in common_fids], dtype=np.float64)
                    ate = eval_ate_se3(T_arr, T_gt_win)
                    ff = eval_first_frame_aligned(T_arr, T_gt_win)
                    win_ate_rows.append({
                        "seq": seq, "seg_id": sk, "win_id": sp.win_id,
                        "w_start": sp.w_start, "w_stop": sp.w_stop, "anchor_frame": sp.anchor_frame,
                        "path_len_m": round(path_len, 3), "method": mname,
                        **ate, **ff,
                    })

                    anc_sum, anc_pf = eval_anchor_relative(md, T_gt, sp.anchor_frame, common_fids)
                    win_anc_rows.append({
                        "seq": seq, "seg_id": sk, "win_id": sp.win_id,
                        "anchor_frame": sp.anchor_frame, "method": mname, **anc_sum,
                    })
                    for pf in anc_pf:
                        fd = pf["frame_dist"]
                        pd = pf["gt_path_dist_m"]
                        if fd >= 1:
                            for lbl, lo, hi in FRAME_DIST_BINS:
                                if lo <= fd <= hi:
                                    fdist_samples[(mname, lbl)].append(pf)
                                    break
                        if pf["fid"] != sp.anchor_frame:
                            for lbl, lo, hi in PATH_DIST_BINS:
                                if lo <= pd < hi:
                                    pdist_samples[(mname, lbl)].append(pf)
                                    break

                    rpe_res = eval_common_pair_rpe(md, T_gt, pairs_by_lag, return_per_pair=True)
                    for lg in RPE_LAGS:
                        rr = rpe_res[lg]
                        win_rpe_rows.append({
                            "seq": seq, "seg_id": sk, "win_id": sp.win_id,
                            "anchor_frame": sp.anchor_frame, "method": mname, "lag_frames": lg,
                            "n_pairs": rr["n_pairs"],
                            "rpe_t_rmse_cm": rr["rpe_t_rmse_cm"],
                            "rpe_t_mean_cm": rr["rpe_t_mean_cm"],
                            "rpe_t_med_cm": rr["rpe_t_med_cm"],
                            "rpe_t_p90_cm": rr["rpe_t_p90_cm"],
                            "rpe_t_max_cm": rr["rpe_t_max_cm"],
                            "rpe_r_rmse_deg": rr["rpe_r_rmse_deg"],
                            "rpe_r_mean_deg": rr["rpe_r_mean_deg"],
                            "rpe_r_med_deg": rr["rpe_r_med_deg"],
                            "rpe_r_p90_deg": rr["rpe_r_p90_deg"],
                            "rpe_r_max_deg": rr["rpe_r_max_deg"],
                        })
                        for pr in rr["pairs"]:
                            win_pair_pool[(mname, lg)].append({
                                "seq": seq, "win_id": sp.win_id, "anchor_frame": sp.anchor_frame, **pr
                            })

            # Phase 3: Segment-level comparison (L0_GLIM vs L2_BALM_PGO)
            grid_fids = [int(f) for f in pgo["frame_ids"]]
            anc_seg = grid_fids[len(grid_fids) // 2]
            seg_len = int(boundaries[sk + 1]) - int(boundaries[sk])
            seg_path_len = compute_path_length_m(T_gt, grid_fids)
            seg_l0 = {f: T_glim[f] for f in grid_fids}
            seg_l2 = {f: pgo_map[f] for f in grid_fids}
            seg_common = common_frame_intersection([seg_l0, seg_l2], requested_fids=grid_fids)
            seg_pairs_by_lag = {
                lg: [(f, f + lg) for f in seg_common if (f + lg) in seg_l0]
                for lg in RPE_LAGS
            }
            for mname, md in (("L0_GLIM", seg_l0), ("L2_BALM_PGO", seg_l2)):
                T_arr = np.array([md[f] for f in seg_common], dtype=np.float64)
                T_gt_seg = T_gt[seg_common]
                ate = eval_ate_se3(T_arr, T_gt_seg)
                ff = eval_first_frame_aligned(T_arr, T_gt_seg)
                anc_s, _ = eval_anchor_relative(md, T_gt, anc_seg, seg_common)
                ep_drift_pct = 100.0 * (ff["end_t_cm"] / 100.0) / max(seg_path_len, 1e-9)
                ate_drift_pct = 100.0 * (ate["ate_t_rmse_cm"] / 100.0) / max(seg_path_len, 1e-9)
                seg_ate_rows.append({
                    "seq": seq, "seg_id": sk, "seg_len": seg_len,
                    "seg_len_bin": segment_length_bin(seg_len),
                    "path_len_m": round(seg_path_len, 3),
                    "anchor_frame": anc_seg, "method": mname,
                    **ate, **ff,
                    "anc_t_rmse_cm": anc_s["anc_t_rmse_cm"],
                    "anc_r_rmse_deg": anc_s["anc_r_rmse_deg"],
                    "endpoint_drift_pct": ep_drift_pct,
                    "ate_drift_pct": ate_drift_pct,
                })
                rpe_s = eval_common_pair_rpe(md, T_gt, seg_pairs_by_lag, return_per_pair=False)
                for lg in RPE_LAGS:
                    seg_rpe_rows.append({
                        "seq": seq, "seg_id": sk, "seg_len": seg_len,
                        "seg_len_bin": segment_length_bin(seg_len),
                        "method": mname, "lag_frames": lg, **rpe_s[lg],
                    })

            # Phase 4: Seq 01 Segment 0 Deep Outlier Diagnosis
            if seq == "01" and sk == 0:
                # Map each frame to covering windows
                fid_to_wins: dict[int, list[int]] = {}
                win_pose_map: dict[int, dict[int, np.ndarray]] = {}
                win_anchor_map: dict[int, int] = {}
                win_bounds: list[list[int]] = []
                for wr in sw:
                    sp = wr["spec"]
                    win_bounds.append([int(sp.win_id), int(sp.w_start), int(sp.w_stop), int(sp.anchor_frame)])
                    win_anchor_map[sp.win_id] = sp.anchor_frame
                    win_pose_map[sp.win_id] = {int(f): wr["poses_world_lidar"][i] for i, f in enumerate(sp.frame_ids)}
                    for f in sp.frame_ids:
                        fid_to_wins.setdefault(int(f), []).append(int(sp.win_id))

                # Build first-frame aligned and Umeyama aligned trajectories for plotting
                T_gt_s = T_gt[seg_common]
                T_l0_s = np.array([seg_l0[f] for f in seg_common])
                T_l2_s = np.array([seg_l2[f] for f in seg_common])
                from exp104b_metrics import se3_umeyama_align
                Ta_l0, _ = se3_umeyama_align(T_l0_s[:, :3, 3], T_gt_s[:, :3, 3])
                Ta_l2, _ = se3_umeyama_align(T_l2_s[:, :3, 3], T_gt_s[:, :3, 3])
                T_l0_ff = np.einsum("ij,njk->nik", T_gt_s[0] @ se3_inv(T_l0_s[0]), T_l0_s)
                T_l2_ff = np.einsum("ij,njk->nik", T_gt_s[0] @ se3_inv(T_l2_s[0]), T_l2_s)
                T_l0_um = np.einsum("ij,njk->nik", Ta_l0, T_l0_s)
                T_l2_um = np.einsum("ij,njk->nik", Ta_l2, T_l2_s)

                e_t_l0_ff = (np.linalg.norm(T_gt_s[:, :3, 3] - T_l0_ff[:, :3, 3], axis=1)).tolist()
                e_t_l2_ff = (np.linalg.norm(T_gt_s[:, :3, 3] - T_l2_ff[:, :3, 3], axis=1)).tolist()
                e_r_l0_ff = [math.degrees(float(np.linalg.norm(so3_log(T_gt_s[i, :3, :3].T @ T_l0_ff[i, :3, :3])))) for i in range(len(seg_common))]
                e_r_l2_ff = [math.degrees(float(np.linalg.norm(so3_log(T_gt_s[i, :3, :3].T @ T_l2_ff[i, :3, :3])))) for i in range(len(seg_common))]

                # Per-pair RPE2 & RPE10 errors
                rpe2_l0 = eval_common_pair_rpe(seg_l0, T_gt, {2: seg_pairs_by_lag[2]}, return_per_pair=True)[2]["pairs"]
                rpe2_l2 = eval_common_pair_rpe(seg_l2, T_gt, {2: seg_pairs_by_lag[2]}, return_per_pair=True)[2]["pairs"]
                rpe10_l0 = eval_common_pair_rpe(seg_l0, T_gt, {10: seg_pairs_by_lag[10]}, return_per_pair=True)[10]["pairs"]
                rpe10_l2 = eval_common_pair_rpe(seg_l2, T_gt, {10: seg_pairs_by_lag[10]}, return_per_pair=True)[10]["pairs"]

                # Compute PGO vs BALM2 local pose diff per frame (relative step correction)
                pgo_corr_m = []
                for idx_f, f in enumerate(seg_common):
                    if idx_f == 0:
                        pgo_corr_m.append(0.0)
                        continue
                    fp = seg_common[idx_f - 1]
                    # Check if a single window covers both fp and f
                    cand_w = sorted(set(fid_to_wins.get(fp, [])) & set(fid_to_wins.get(f, [])))
                    if cand_w:
                        w_best = min(cand_w, key=lambda wid: abs(win_anchor_map[wid] - 0.5 * (fp + f)))
                        Zb = se3_inv(win_pose_map[w_best][fp]) @ win_pose_map[w_best][f]
                        Zp = se3_inv(seg_l2[fp]) @ seg_l2[f]
                        pgo_corr_m.append(float(np.linalg.norm((se3_inv(Zb) @ Zp)[:3, 3])))
                    else:
                        pgo_corr_m.append(0.0)

                # Top 20 outlier pairs in RPE10 (sorted by PGO error descending)
                map10_l0 = {(p["fi"], p["fj"]): p for p in rpe10_l0}
                sorted_l2 = sorted(rpe10_l2, key=lambda p: -p["e_t_cm"])
                sq_all = np.array([p["e_t_cm"] ** 2 for p in sorted_l2], dtype=np.float64)
                tot_sq = float(np.sum(sq_all))
                l0_sq_all = np.array([p["e_t_cm"] ** 2 for p in rpe10_l0], dtype=np.float64)
                seq01_contrib = {
                    "n_pairs": len(sorted_l2),
                    "pgo_rpe10_med_cm": float(np.median([p["e_t_cm"] for p in sorted_l2])),
                    "pgo_rpe10_rmse_cm": float(np.sqrt(np.mean(sq_all))),
                    "glim_rpe10_med_cm": float(np.median([p["e_t_cm"] for p in rpe10_l0])),
                    "glim_rpe10_rmse_cm": float(np.sqrt(np.mean(l0_sq_all))),
                    "top1_sq_pct": round(100.0 * float(np.sum(sq_all[:1])) / tot_sq, 2),
                    "top5_sq_pct": round(100.0 * float(np.sum(sq_all[:5])) / tot_sq, 2),
                    "top10_sq_pct": round(100.0 * float(np.sum(sq_all[:10])) / tot_sq, 2),
                    "top20_sq_pct": round(100.0 * float(np.sum(sq_all[:20])) / tot_sq, 2),
                    "glim_top1_sq_pct": round(100.0 * float(np.sum(np.sort(l0_sq_all)[::-1][:1])) / float(np.sum(l0_sq_all)), 2),
                    "glim_top5_sq_pct": round(100.0 * float(np.sum(np.sort(l0_sq_all)[::-1][:5])) / float(np.sum(l0_sq_all)), 2),
                    "glim_top10_sq_pct": round(100.0 * float(np.sum(np.sort(l0_sq_all)[::-1][:10])) / float(np.sum(l0_sq_all)), 2),
                    "pgo_rmse_excl_top5_cm": float(np.sqrt(np.mean(sq_all[5:]))),
                    "pgo_rmse_excl_top10_cm": float(np.sqrt(np.mean(sq_all[10:]))),
                    "glim_rmse_excl_top5_cm": float(np.sqrt(np.mean(np.sort(l0_sq_all)[::-1][5:]))),
                    "glim_rmse_excl_top10_cm": float(np.sqrt(np.mean(np.sort(l0_sq_all)[::-1][10:]))),
                    "max_gt_rel_t_m": float(max(p["gt_rel_t_m"] for p in sorted_l2)),
                    "med_gt_rel_t_m": float(np.median([p["gt_rel_t_m"] for p in sorted_l2])),
                    "n_overlap_in_top20": 0,
                    "n_boundary_in_top20": 0,
                }
                for rank, p2 in enumerate(sorted_l2[:20], start=1):
                    fi, fj = p2["fi"], p2["fj"]
                    p0 = map10_l0[(fi, fj)]
                    wi_set = set(fid_to_wins.get(fi, []))
                    wj_set = set(fid_to_wins.get(fj, []))
                    common_w = sorted(wi_set & wj_set)
                    is_ov = bool(len(wi_set) > 1 or len(wj_set) > 1)
                    is_bnd = bool(len(common_w) == 0)
                    if is_ov:
                        seq01_contrib["n_overlap_in_top20"] += 1
                    if is_bnd:
                        seq01_contrib["n_boundary_in_top20"] += 1
                    if common_w:
                        wb = min(common_w, key=lambda wid: abs(win_anchor_map[wid] - 0.5 * (fi + fj)))
                        Zb = se3_inv(win_pose_map[wb][fi]) @ win_pose_map[wb][fj]
                        Zg = se3_inv(T_gt[fi]) @ T_gt[fj]
                        Eb = se3_inv(Zg) @ Zb
                        balm_rel_m = float(np.linalg.norm(Zb[:3, 3]))
                        balm_et_cm = float(np.linalg.norm(Eb[:3, 3])) * 100.0
                        balm_er_deg = math.degrees(float(np.linalg.norm(so3_log(Eb[:3, :3]))))
                        win_id_str = str(wb)
                    else:
                        balm_rel_m = float("nan")
                        balm_et_cm = float("nan")
                        balm_er_deg = float("nan")
                        win_id_str = f"cross:{sorted(wi_set)[0]}->{sorted(wj_set)[-1]}"
                    seq01_outlier_rows.append({
                        "rank": rank, "frame_i": fi, "frame_j": fj,
                        "timestamp_i": round(float(t_kitti[fi] + 1.0), 6),
                        "timestamp_j": round(float(t_kitti[fj] + 1.0), 6),
                        "window_id": win_id_str,
                        "is_overlap": is_ov, "is_boundary": is_bnd,
                        "gt_rel_t_m": round(p2["gt_rel_t_m"], 4),
                        "glim_rel_t_m": round(p0["est_rel_t_m"], 4),
                        "balm_rel_t_m": round(balm_rel_m, 4) if np.isfinite(balm_rel_m) else "N/A",
                        "pgo_rel_t_m": round(p2["est_rel_t_m"], 4),
                        "glim_t_err_cm": round(p0["e_t_cm"], 3),
                        "glim_r_err_deg": round(p0["e_r_deg"], 4),
                        "balm_t_err_cm": round(balm_et_cm, 3) if np.isfinite(balm_et_cm) else "N/A",
                        "balm_r_err_deg": round(balm_er_deg, 4) if np.isfinite(balm_er_deg) else "N/A",
                        "pgo_t_err_cm": round(p2["e_t_cm"], 3),
                        "pgo_r_err_deg": round(p2["e_r_deg"], 4),
                    })

                seq01_seg0_trace = {
                    "frame_ids": seg_common,
                    "win_bounds": win_bounds,
                    "gt_xy": T_gt_s[:, :2, 3].tolist(),
                    "glim_ff_xy": T_l0_ff[:, :2, 3].tolist(),
                    "pgo_ff_xy": T_l2_ff[:, :2, 3].tolist(),
                    "glim_um_xy": T_l0_um[:, :2, 3].tolist(),
                    "pgo_um_xy": T_l2_um[:, :2, 3].tolist(),
                    "e_t_glim_ff_m": e_t_l0_ff,
                    "e_t_pgo_ff_m": e_t_l2_ff,
                    "e_r_glim_ff_deg": e_r_l0_ff,
                    "e_r_pgo_ff_deg": e_r_l2_ff,
                    "rpe2_fi": [p["fi"] for p in rpe2_l2],
                    "rpe2_glim_cm": [p["e_t_cm"] for p in rpe2_l0],
                    "rpe2_pgo_cm": [p["e_t_cm"] for p in rpe2_l2],
                    "rpe10_fi": [p["fi"] for p in rpe10_l2],
                    "rpe10_glim_cm": [p["e_t_cm"] for p in rpe10_l0],
                    "rpe10_pgo_cm": [p["e_t_cm"] for p in rpe10_l2],
                    "rpe10_gt_rel_m": [p["gt_rel_t_m"] for p in rpe10_l2],
                    "pgo_step_corr_m": pgo_corr_m,
                    "contrib": seq01_contrib,
                }

    # Build anchor_distance_error.csv
    adist_rows: list[dict[str, Any]] = []
    for lbl, _, _ in FRAME_DIST_BINS:
        for mname in METHODS:
            st_t = _bin_agg(fdist_samples[(mname, lbl)], "e_t_cm")
            st_r = _bin_agg(fdist_samples[(mname, lbl)], "e_r_deg")
            adist_rows.append({
                "bin_type": "frame_dist", "bin_label": lbl, "method": mname,
                "n_samples": st_t["n"],
                "t_rmse_cm": st_t["rmse"], "t_med_cm": st_t["med"], "t_p90_cm": st_t["p90"], "t_mean_cm": st_t["mean"],
                "r_rmse_deg": st_r["rmse"], "r_med_deg": st_r["med"], "r_p90_deg": st_r["p90"], "r_mean_deg": st_r["mean"],
            })
    for lbl, _, _ in PATH_DIST_BINS:
        for mname in METHODS:
            st_t = _bin_agg(pdist_samples[(mname, lbl)], "e_t_cm")
            st_r = _bin_agg(pdist_samples[(mname, lbl)], "e_r_deg")
            adist_rows.append({
                "bin_type": "gt_path_dist_m", "bin_label": lbl, "method": mname,
                "n_samples": st_t["n"],
                "t_rmse_cm": st_t["rmse"], "t_med_cm": st_t["med"], "t_p90_cm": st_t["p90"], "t_mean_cm": st_t["mean"],
                "r_rmse_deg": st_r["rmse"], "r_med_deg": st_r["med"], "r_p90_deg": st_r["p90"], "r_mean_deg": st_r["mean"],
            })

    # Build per_sequence_summary.csv (sequence-level mean & median over windows + segments)
    pseq_rows: list[dict[str, Any]] = []
    seq_win_metrics: dict[tuple[str, str], dict[str, float]] = {}
    for seq in ALL_SEQS:
        for mname in METHODS:
            wa = [r for r in win_ate_rows if r["seq"] == seq and r["method"] == mname]
            wc = [r for r in win_anc_rows if r["seq"] == seq and r["method"] == mname]
            wr2 = [r for r in win_rpe_rows if r["seq"] == seq and r["method"] == mname and r["lag_frames"] == 2]
            wr10 = [r for r in win_rpe_rows if r["seq"] == seq and r["method"] == mname and r["lag_frames"] == 10]
            wr40 = [r for r in win_rpe_rows if r["seq"] == seq and r["method"] == mname and r["lag_frames"] == 40]
            rec = {
                "seq": seq, "method": mname, "n_windows": len(wa),
                "win_ate_t_rmse_mean_cm": float(np.mean([x["ate_t_rmse_cm"] for x in wa])),
                "win_ate_t_rmse_med_cm": float(np.median([x["ate_t_rmse_cm"] for x in wa])),
                "win_ate_r_rmse_mean_deg": float(np.mean([x["ate_r_rmse_deg"] for x in wa])),
                "win_ate_r_rmse_med_deg": float(np.median([x["ate_r_rmse_deg"] for x in wa])),
                "win_anc_t_rmse_mean_cm": float(np.mean([x["anc_t_rmse_cm"] for x in wc])),
                "win_anc_t_rmse_med_cm": float(np.median([x["anc_t_rmse_cm"] for x in wc])),
                "win_anc_r_rmse_mean_deg": float(np.mean([x["anc_r_rmse_deg"] for x in wc])),
                "win_anc_r_rmse_med_deg": float(np.median([x["anc_r_rmse_deg"] for x in wc])),
                "win_rpe2_t_rmse_med_cm": float(np.median([x["rpe_t_rmse_cm"] for x in wr2])),
                "win_rpe2_r_rmse_med_deg": float(np.median([x["rpe_r_rmse_deg"] for x in wr2])),
                "win_rpe10_t_rmse_med_cm": float(np.median([x["rpe_t_rmse_cm"] for x in wr10])),
                "win_rpe10_r_rmse_med_deg": float(np.median([x["rpe_r_rmse_deg"] for x in wr10])),
                "win_rpe40_t_rmse_med_cm": float(np.median([x["rpe_t_rmse_cm"] for x in wr40 if np.isfinite(x["rpe_t_rmse_cm"])])) if any(np.isfinite(x["rpe_t_rmse_cm"]) for x in wr40) else float("nan"),
                "win_rpe40_r_rmse_med_deg": float(np.median([x["rpe_r_rmse_deg"] for x in wr40 if np.isfinite(x["rpe_r_rmse_deg"])])) if any(np.isfinite(x["rpe_r_rmse_deg"]) for x in wr40) else float("nan"),
            }
            pseq_rows.append(rec)
            seq_win_metrics[(seq, mname)] = rec

    # Sequence-level paired comparisons (n=11 independent sequences, NOT 395 overlapping windows!)
    pair_rows: list[dict[str, Any]] = []
    contrasts = [("L1_BALM_LOCAL", "L0_GLIM", "L1-L0"), ("L2_BALM_PGO", "L0_GLIM", "L2-L0"), ("L2_BALM_PGO", "L1_BALM_LOCAL", "L2-L1")]
    metric_keys = [
        ("win_ate_t_rmse_mean_cm", "cm"),
        ("win_ate_t_rmse_med_cm", "cm"),
        ("win_anc_t_rmse_mean_cm", "cm"),
        ("win_anc_r_rmse_mean_deg", "deg"),
        ("win_rpe2_t_rmse_med_cm", "cm"),
        ("win_rpe10_t_rmse_med_cm", "cm"),
    ]
    for ca, cb, lbl in contrasts:
        for mk, unit in metric_keys:
            va = np.array([seq_win_metrics[(s, ca)][mk] for s in ALL_SEQS], dtype=np.float64)
            vb = np.array([seq_win_metrics[(s, cb)][mk] for s in ALL_SEQS], dtype=np.float64)
            d = va - vb
            rel_pct = 100.0 * float(np.mean(d)) / max(float(np.mean(vb)), 1e-12)
            lo, hi = _bootstrap_ci(d)
            tol = 1e-3 if unit == "cm" else 1e-4
            pair_rows.append({
                "level": "sequence_mean_of_windows_n11", "contrast": lbl, "metric": mk, "unit": unit,
                "n": len(ALL_SEQS),
                "mean_a": float(np.mean(va)), "mean_b": float(np.mean(vb)),
                "abs_diff_mean": float(np.mean(d)), "abs_diff_med": float(np.median(d)),
                "rel_change_pct": rel_pct,
                "ci95_lo": lo, "ci95_hi": hi,
                "wilcoxon_p": _wilcoxon_p(d),
                "n_imp": int(np.sum(d < -tol)), "n_deg": int(np.sum(d > tol)), "n_tie": int(np.sum(np.abs(d) <= tol)),
            })

    # Segment-level paired comparison L2-L0 (n=11 sequences balanced)
    seg_by_seq: dict[tuple[str, str], dict[str, float]] = {}
    for seq in ALL_SEQS:
        for mname in SEG_METHODS:
            rs = [r for r in seg_ate_rows if r["seq"] == seq and r["method"] == mname]
            rr10 = [r for r in seg_rpe_rows if r["seq"] == seq and r["method"] == mname and r["lag_frames"] == 10]
            seg_by_seq[(seq, mname)] = {
                "seg_ate_t_rmse_cm": float(np.mean([x["ate_t_rmse_cm"] for x in rs])),
                "seg_anc_t_rmse_cm": float(np.mean([x["anc_t_rmse_cm"] for x in rs])),
                "seg_end_t_cm": float(np.mean([x["end_t_cm"] for x in rs])),
                "seg_rpe10_t_rmse_cm": float(np.mean([x["rpe_t_rmse_cm"] for x in rr10 if np.isfinite(x["rpe_t_rmse_cm"])])),
            }
    for mk in ("seg_ate_t_rmse_cm", "seg_anc_t_rmse_cm", "seg_end_t_cm", "seg_rpe10_t_rmse_cm"):
        va = np.array([seg_by_seq[(s, "L2_BALM_PGO")][mk] for s in ALL_SEQS])
        vb = np.array([seg_by_seq[(s, "L0_GLIM")][mk] for s in ALL_SEQS])
        d = va - vb
        lo, hi = _bootstrap_ci(d)
        pair_rows.append({
            "level": "sequence_mean_of_segments_n11", "contrast": "L2-L0", "metric": mk, "unit": "cm",
            "n": len(ALL_SEQS),
            "mean_a": float(np.mean(va)), "mean_b": float(np.mean(vb)),
            "abs_diff_mean": float(np.mean(d)), "abs_diff_med": float(np.median(d)),
            "rel_change_pct": 100.0 * float(np.mean(d)) / max(float(np.mean(vb)), 1e-12),
            "ci95_lo": lo, "ci95_hi": hi,
            "wilcoxon_p": _wilcoxon_p(d),
            "n_imp": int(np.sum(d < -1e-3)), "n_deg": int(np.sum(d > 1e-3)), "n_tie": int(np.sum(np.abs(d) <= 1e-3)),
        })

    # Pooled unique window-pair RPE (GT-free closest-anchor dedup!)
    pooled_unique_rpe: dict[str, dict[str, Any]] = {}
    for mname in METHODS:
        pooled_unique_rpe[mname] = {}
        for lg in RPE_LAGS:
            dedup = dedup_window_pairs_closest_anchor(win_pair_pool[(mname, lg)])
            ta = np.array([x["e_t_cm"] for x in dedup], dtype=np.float64)
            ra = np.array([x["e_r_deg"] for x in dedup], dtype=np.float64)
            pooled_unique_rpe[mname][str(lg)] = {
                "n_unique_pairs": len(dedup),
                "t_rmse_cm": float(np.sqrt(np.mean(ta * ta))) if len(ta) else float("nan"),
                "t_med_cm": float(np.median(ta)) if len(ta) else float("nan"),
                "r_rmse_deg": float(np.sqrt(np.mean(ra * ra))) if len(ra) else float("nan"),
                "r_med_deg": float(np.median(ra)) if len(ra) else float("nan"),
            }

    # Global Table 1 & Table 2 summaries (All 395 windows, Seq-balanced 11, All 117 segments)
    win_summary: dict[str, Any] = {}
    for mname in METHODS:
        wa = [r for r in win_ate_rows if r["method"] == mname]
        wc = [r for r in win_anc_rows if r["method"] == mname]
        degen_n = sum(1 for r in wa if r["is_degenerate"])
        win_summary[mname] = {
            "n_windows": len(wa),
            "n_degenerate_umeyama": degen_n,
            "ate_t_rmse_med_cm": float(np.median([x["ate_t_rmse_cm"] for x in wa])),
            "ate_t_rmse_mean_cm": float(np.mean([x["ate_t_rmse_cm"] for x in wa])),
            "ate_t_rmse_seqbal_cm": float(np.mean([seq_win_metrics[(s, mname)]["win_ate_t_rmse_mean_cm"] for s in ALL_SEQS])),
            "ate_r_rmse_med_deg": float(np.median([x["ate_r_rmse_deg"] for x in wa])),
            "ate_r_rmse_mean_deg": float(np.mean([x["ate_r_rmse_deg"] for x in wa])),
            "anc_t_rmse_med_cm": float(np.median([x["anc_t_rmse_cm"] for x in wc])),
            "anc_t_rmse_mean_cm": float(np.mean([x["anc_t_rmse_cm"] for x in wc])),
            "anc_t_rmse_seqbal_cm": float(np.mean([seq_win_metrics[(s, mname)]["win_anc_t_rmse_mean_cm"] for s in ALL_SEQS])),
            "anc_r_rmse_med_deg": float(np.median([x["anc_r_rmse_deg"] for x in wc])),
            "anc_r_rmse_mean_deg": float(np.mean([x["anc_r_rmse_deg"] for x in wc])),
            "ff_t_rmse_med_cm": float(np.median([x["ff_t_rmse_cm"] for x in wa])),
            "ff_r_rmse_med_deg": float(np.median([x["ff_r_rmse_deg"] for x in wa])),
            "rpe_win_med": {
                str(lg): {
                    "t_rmse_cm": float(np.median([x["rpe_t_rmse_cm"] for x in win_rpe_rows if x["method"] == mname and x["lag_frames"] == lg and np.isfinite(x["rpe_t_rmse_cm"])])),
                    "t_med_cm": float(np.median([x["rpe_t_med_cm"] for x in win_rpe_rows if x["method"] == mname and x["lag_frames"] == lg and np.isfinite(x["rpe_t_med_cm"])])),
                    "r_rmse_deg": float(np.median([x["rpe_r_rmse_deg"] for x in win_rpe_rows if x["method"] == mname and x["lag_frames"] == lg and np.isfinite(x["rpe_r_rmse_deg"])])),
                    "r_med_deg": float(np.median([x["rpe_r_med_deg"] for x in win_rpe_rows if x["method"] == mname and x["lag_frames"] == lg and np.isfinite(x["rpe_r_med_deg"])])),
                }
                for lg in RPE_LAGS
            },
        }

    seg_summary: dict[str, Any] = {}
    seg_by_len: dict[str, Any] = {}
    for mname in SEG_METHODS:
        rs = [r for r in seg_ate_rows if r["method"] == mname]
        seg_summary[mname] = {
            "n_segments": len(rs),
            "ate_t_rmse_med_cm": float(np.median([x["ate_t_rmse_cm"] for x in rs])),
            "ate_t_rmse_mean_cm": float(np.mean([x["ate_t_rmse_cm"] for x in rs])),
            "ate_r_rmse_med_deg": float(np.median([x["ate_r_rmse_deg"] for x in rs])),
            "ate_r_rmse_mean_deg": float(np.mean([x["ate_r_rmse_deg"] for x in rs])),
            "anc_t_rmse_med_cm": float(np.median([x["anc_t_rmse_cm"] for x in rs])),
            "anc_r_rmse_med_deg": float(np.median([x["anc_r_rmse_deg"] for x in rs])),
            "end_t_med_cm": float(np.median([x["end_t_cm"] for x in rs])),
            "end_t_mean_cm": float(np.mean([x["end_t_cm"] for x in rs])),
            "end_r_med_deg": float(np.median([x["end_r_deg"] for x in rs])),
            "end_r_mean_deg": float(np.mean([x["end_r_deg"] for x in rs])),
            "ff_t_rmse_med_cm": float(np.median([x["ff_t_rmse_cm"] for x in rs])),
            "endpoint_drift_med_pct": float(np.median([x["endpoint_drift_pct"] for x in rs])),
            "ate_drift_med_pct": float(np.median([x["ate_drift_pct"] for x in rs])),
            "seq_ate_full": "N/A (segments disconnected)" if mname == "L2_BALM_PGO" else "see glim_full_seq_ate",
        }
        seg_by_len[mname] = {}
        for bl in ("<=100", "101-200", "201-400", ">=401"):
            bs = [x for x in rs if x["seg_len_bin"] == bl]
            seg_by_len[mname][bl] = {
                "n": len(bs),
                "ate_t_rmse_med_cm": float(np.median([x["ate_t_rmse_cm"] for x in bs])) if bs else float("nan"),
                "end_t_med_cm": float(np.median([x["end_t_cm"] for x in bs])) if bs else float("nan"),
                "end_drift_med_pct": float(np.median([x["endpoint_drift_pct"] for x in bs])) if bs else float("nan"),
            }

    # Write all required CSV / JSON deliverables
    write_csv(OUT_DIR / "window_ate.csv", win_ate_rows)
    write_csv(OUT_DIR / "window_anchor_error.csv", win_anc_rows)
    write_csv(OUT_DIR / "window_rpe.csv", win_rpe_rows)
    write_csv(OUT_DIR / "anchor_distance_error.csv", adist_rows)
    write_csv(OUT_DIR / "segment_ate.csv", seg_ate_rows)
    write_csv(OUT_DIR / "segment_rpe.csv", seg_rpe_rows)
    write_csv(OUT_DIR / "per_sequence_summary.csv", pseq_rows)
    write_csv(OUT_DIR / "paired_comparison.csv", pair_rows)
    write_csv(OUT_DIR / "seq01_outlier_pairs.csv", seq01_outlier_rows)

    summary_obj = {
        "n_windows": len(win_ate_rows) // len(METHODS),
        "n_segments": len(seg_ate_rows) // len(SEG_METHODS),
        "n_sequences": len(ALL_SEQS),
        "pgo_health": {
            "n_segments": len(pgo_check_all),
            "n_cc_eq_1": sum(1 for x in pgo_check_all if x["n_cc"] == 1),
            "used_glim_prior": sum(1 for x in pgo_check_all if x["used_glim_prior"]),
            "n_converged": sum(1 for x in pgo_check_all if x["converged"]),
            "max_gauge_err": max(float(x["gauge_err"]) for x in pgo_check_all),
        },
        "phase0_audit": audit_rows,
        "window_summary": win_summary,
        "pooled_unique_window_rpe": pooled_unique_rpe,
        "segment_summary": seg_summary,
        "segment_by_length_bin": seg_by_len,
        "glim_full_seq_ate_ref": {
            s: {
                "ate_t_rmse_m": round(glim_full_seq_ate[s]["ate_t_rmse_cm"] / 100.0, 3),
                "ate_r_rmse_deg": round(glim_full_seq_ate[s]["ate_r_rmse_deg"], 3),
                "is_degenerate": glim_full_seq_ate[s]["is_degenerate"],
            }
            for s in ALL_SEQS
        },
        "seq01_seg0_outlier_summary": seq01_contrib,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "exp104b_summary.json").write_text(json.dumps(summary_obj, indent=2, default=json_default))
    (DEFAULT_EXP104_CACHE / "seq01_seg0_exp104b_trace.json").write_text(json.dumps(seq01_seg0_trace, default=json_default))

    print(f"[EXP-104B] DONE in {summary_obj['elapsed_s']:.2f}s -> {OUT_DIR}")
    print(f"  Windows: {summary_obj['n_windows']}, Segments: {summary_obj['n_segments']}, PGO converged: {summary_obj['pgo_health']['n_converged']}/{summary_obj['pgo_health']['n_segments']}")
    for m in METHODS:
        d = win_summary[m]
        print(f"  WIN {m:14s}: ATE_T med={d['ate_t_rmse_med_cm']:5.2f}cm (mean={d['ate_t_rmse_mean_cm']:5.2f}, seqbal={d['ate_t_rmse_seqbal_cm']:5.2f}) | ATE_R med={d['ate_r_rmse_med_deg']:.3f}° | ANC_T med={d['anc_t_rmse_med_cm']:5.2f}cm | ANC_R med={d['anc_r_rmse_med_deg']:.3f}° | degen={d['n_degenerate_umeyama']}/{d['n_windows']}")
    for m in SEG_METHODS:
        d = seg_summary[m]
        print(f"  SEG {m:14s}: ATE_T med={d['ate_t_rmse_med_cm']:5.2f}cm (mean={d['ate_t_rmse_mean_cm']:6.2f}) | ANC_T med={d['anc_t_rmse_med_cm']:5.2f}cm | END_T med={d['end_t_med_cm']:6.2f}cm | drift={d['endpoint_drift_med_pct']:.3f}%")
    print("  SEQ 01 SEG 0:", json.dumps(seq01_contrib, indent=2))


if __name__ == "__main__":
    main()
