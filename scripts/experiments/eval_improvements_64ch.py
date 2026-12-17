#!/usr/bin/env python3
"""Controlled ablation of principled fixes for Scale Segmentation and HARD_T
on clock-matched 64ch GLIM (batch64_times) for KITTI 07, 09, 10.

All methods are 100% GT-free; GT is used ONLY for evaluation and diagnostic comparison.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from diagnose_seq09_he import compute_translation_observability
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import (
    ScalePartition,
    ScaleSegmentationSettings,
    adaptive_partition,
    estimate_pair_scales,
)


def exact_within_dp_partition(
    pairs,
    n_frames: int,
    X0: np.ndarray,
    ss: ScaleSegmentationSettings,
    *,
    lag: int = 10,
    max_k_cap: int = 12,
    use_eff_bic: bool = True,
) -> tuple[ScalePartition, list[dict]]:
    """DP using EXACT within-segment SSE (2D integral image, excluding crossing pairs)
    and optional lag-corrected effective-sample-size BIC.
    """
    ij = pairs.indices
    ev = estimate_pair_scales(pairs, X0, ss)
    valid = ev.valid
    N = int(valid.sum())
    cuts = np.r_[np.arange(0, n_frames, ss.bin_frames), n_frames]
    B = len(cuts) - 1
    starts = np.searchsorted(cuts[1:], ij[valid, 0], side="right")
    ends = np.searchsorted(cuts[1:], ij[valid, 1], side="right")

    tb = pairs.tb[valid]
    c = ev.target_m[valid]
    w_val = np.sum(tb * tb, axis=1)
    v_val = np.sum(tb * c, axis=1)
    c_val = np.sum(c * c, axis=1)

    # 2D integral tables for exact within-segment [a, b) sums (both start and end in [a, b))
    def integral_2d(vals):
        grid = np.zeros((B, B), dtype=np.float64)
        np.add.at(grid, (starts, ends), vals)
        return np.pad(grid, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    I_cnt = integral_2d(np.ones(N, dtype=np.float64))
    I_W = integral_2d(w_val)
    I_V = integral_2d(v_val)
    I_C = integral_2d(c_val)

    def box(I, a, b):
        return float(I[b, b] - I[a, b] - I[b, a] + I[a, a])

    costs = np.full((B + 1, B + 1), np.inf)
    counts_ab = np.zeros((B + 1, B + 1), dtype=np.int64)
    for a in range(B):
        for b in range(a + 1, B + 1):
            if cuts[b] - cuts[a] < ss.min_segment_frames:
                continue
            cnt = int(round(box(I_cnt, a, b)))
            W = box(I_W, a, b)
            V = box(I_V, a, b)
            C = box(I_C, a, b)
            if cnt >= ss.min_pairs and W > 1e-12 and V > 0:
                costs[a, b] = max(0.0, C - V * V / W)
                counts_ab[a, b] = cnt

    max_k = min(max_k_cap, n_frames // ss.min_segment_frames)
    dp = np.full((max_k + 1, B + 1), np.inf)
    prev = np.full((max_k + 1, B + 1), -1, dtype=int)
    dp[0, 0] = 0.0
    cands = []
    for k in range(1, max_k + 1):
        for b in range(1, B + 1):
            opts = dp[k - 1, :b] + costs[:b, b]
            a = int(np.argmin(opts))
            if np.isfinite(opts[a]):
                dp[k, b], prev[k, b] = opts[a], a
        if not np.isfinite(dp[k, B]):
            continue
        last, bounds = B, [n_frames]
        n_within = 0
        for _ in range(k):
            a_prev = prev[k - len(bounds) + 1, last]
            n_within += int(counts_ab[a_prev, last])
            last = a_prev
            bounds.append(int(cuts[last]))
        bounds.reverse()
        sse = float(dp[k, B])
        if use_eff_bic:
            # Effective independent pairs accounting for lag overlap: N_eff = n_within / lag
            # Parameters: k scales + (k-1) boundaries = 2k - 1
            n_eff = max(n_within / float(lag), 1.0)
            mse = max(sse, 1e-12) / max(3 * n_within, 1)
            score = float(n_eff * np.log(mse) + (2 * k - 1) * np.log(n_eff))
        else:
            score = float(3 * n_within * np.log(max(sse, 1e-12) / max(3 * n_within, 1)) + k * np.log(max(3 * n_within, 1)))
        cands.append(dict(k=k, boundaries=bounds, within_sse=sse, n_within=n_within, bic=score))
    best = min(cands, key=lambda x: x["bic"])
    return ScalePartition(tuple(best["boundaries"])), cands


def build_windows_improved(
    part: ScalePartition,
    pairs,
    base_mask: np.ndarray,
    Xref: np.ndarray,
    ref_scales: np.ndarray,
    ss: ScaleSegmentationSettings,
    *,
    width: int = 40,
    stride: int = 10,
    use_base_ref: bool = True,
):
    he = estimate_pair_scales(pairs, Xref, ss)
    dist = np.linalg.norm(pairs.tb, axis=1)
    target = np.sum(pairs.tb * he.target_m, axis=1) / np.maximum(dist, 1e-15)
    ws = w.windows(part, pairs, base_mask, dist, target, width, stride)
    if use_base_ref:
        for win in ws:
            if win["supported"]:
                s_ref = float(ref_scales[win["segment"]])
                win["reference"] = s_ref
                win["delta_pct"] = 100.0 * (win["scale"] / s_ref - 1.0)
    return ws


def reject_pairs(
    part: ScalePartition,
    pairs,
    base_mask: np.ndarray,
    ws: list[dict],
    tau: float,
    ss: ScaleSegmentationSettings,
    *,
    drop_unsupported: bool = False,
    midpoint_only: bool = False,
) -> np.ndarray:
    bad = np.zeros(part.n_frames, dtype=bool)
    sup_frame = np.zeros(part.n_frames, dtype=bool)
    for win in ws:
        if win["supported"]:
            sup_frame[win["start"]:win["stop"]] = True
            if abs(win["delta_pct"]) > tau:
                bad[win["start"]:win["stop"]] = True
    if drop_unsupported:
        bad |= ~sup_frame
    i, j = pairs.indices.T
    if midpoint_only:
        mid = (i + j) // 2
        keep = base_mask & ~bad[mid]
    else:
        pref = np.r_[0, np.cumsum(bad)]
        keep = base_mask & ((pref[j + 1] - pref[i]) == 0)
    g = part.groups(pairs)
    counts = np.bincount(g[keep], minlength=part.count)
    keep &= np.isin(g, np.flatnonzero(counts >= ss.min_pairs))
    return keep


def reject_obs_guarded(
    part: ScalePartition,
    pairs,
    base_mask: np.ndarray,
    ws: list[dict],
    Xref: np.ndarray,
    ref_scales: np.ndarray,
    tau: float,
    ss: ScaleSegmentationSettings,
    hs,
    *,
    min_x_info_ratio: float = 0.15,
    min_lmin_ratio: float = 0.25,
    midpoint_only: bool = False,
) -> tuple[np.ndarray, dict]:
    """Reject flagged windows in descending order of |delta_pct|, skipping any window
    whose removal would push Camera-X marginalized info or lambda_min below the floor.
    """
    ob_base = compute_translation_observability(
        pairs, part, Xref, ref_scales, base_mask, base_mask, hs, apply_soft_l1=False
    )
    x_floor = ob_base["full_marg_info_xyz_m2"][0] * min_x_info_ratio
    lmin_floor = ob_base["lambda_min_m2"] * min_lmin_ratio

    flagged = [win for win in ws if win["supported"] and abs(win["delta_pct"]) > tau]
    flagged.sort(key=lambda x: abs(x["delta_pct"]), reverse=True)

    bad = np.zeros(part.n_frames, dtype=bool)
    i, j = pairs.indices.T
    g = part.groups(pairs)
    accepted_flags = 0
    skipped_flags = 0

    def mask_from_bad(b_arr):
        if midpoint_only:
            mid = (i + j) // 2
            m = base_mask & ~b_arr[mid]
        else:
            pref = np.r_[0, np.cumsum(b_arr)]
            m = base_mask & ((pref[j + 1] - pref[i]) == 0)
        cnts = np.bincount(g[m], minlength=part.count)
        m &= np.isin(g, np.flatnonzero(cnts >= ss.min_pairs))
        return m

    for win in flagged:
        cand_bad = bad.copy()
        cand_bad[win["start"]:win["stop"]] = True
        cand_mask = mask_from_bad(cand_bad)
        if cand_mask.sum() < 20:
            skipped_flags += 1
            continue
        ob = compute_translation_observability(
            pairs, part, Xref, ref_scales, base_mask, cand_mask, hs, apply_soft_l1=False
        )
        if ob["rank_t"] == 3 and ob["full_marg_info_xyz_m2"][0] >= x_floor and ob["lambda_min_m2"] >= lmin_floor:
            bad = cand_bad
            accepted_flags += 1
        else:
            skipped_flags += 1

    final_mask = mask_from_bad(bad)
    ob_final = compute_translation_observability(
        pairs, part, Xref, ref_scales, base_mask, final_mask, hs, apply_soft_l1=False
    )
    return final_mask, dict(
        flagged_total=len(flagged),
        accepted_flags=accepted_flags,
        skipped_flags=skipped_flags,
        x_info_ratio=ob_final["full_marg_info_xyz_m2"][0] / max(ob_base["full_marg_info_xyz_m2"][0], 1e-12),
        lmin_ratio=ob_final["lambda_min_m2"] / max(ob_base["lambda_min_m2"], 1e-12),
    )


def eval_arm(pairs, part, base_mask, wt_mask, X0, Xref, ref_scales, ss, hs, xgt):
    ev = estimate_pair_scales(pairs, X0, ss)
    fit, _, _, act, _ = w.model(pairs, part, base_mask, base_mask, wt_mask, X0, ev, ss, hs)
    e = evaluate_camera_lidar(fit.T_camera_lidar, xgt)
    ob_b = compute_translation_observability(pairs, part, Xref, ref_scales, base_mask, base_mask, hs, apply_soft_l1=False)
    ob_m = compute_translation_observability(pairs, part, Xref, ref_scales, base_mask, wt_mask, hs, apply_soft_l1=False)
    return dict(
        t_m=e["translation_error_total_m"],
        r_deg=e["rotation_error_total_deg"],
        xyz=e["translation_error_vector_camera_m"],
        n_t=int(wt_mask.sum()),
        K_act=int(len(act)),
        K_tot=part.count,
        x_info_pct=100.0 * ob_m["full_marg_info_xyz_m2"][0] / max(ob_b["full_marg_info_xyz_m2"][0], 1e-12),
        lmin_pct=100.0 * ob_m["lambda_min_m2"] / max(ob_b["lambda_min_m2"], 1e-12),
        fit=fit,
    )


def main():
    out = ROOT / "outputs/eval_improvements_64ch_20261217"
    out.mkdir(parents=True, exist_ok=False)
    g64_pattern = "~/PROJECT/glim/batch64_times/result_kitti{seq}_64/odom_lidar.txt"

    results = {}
    for seq in ("07", "09", "10"):
        print(f"\n==================== SEQUENCE {seq} (batch64_times) ====================")
        cmp_args = NS(
            archive="outputs/scale_glim64_all",
            kitti=Path("/media/myungw00/256GB_SSD/kitti"),
            sfm=None, g16=None, g64=g64_pattern,
            only64=True, allow_clock_difference=False, lag=10,
        )
        d = cmp_he.inputs(cmp_args, seq)
        p = d.pairs["64"]
        n_frames = len(d.ids)
        init = w.fit_full_trajectory(d.samples["64"], d.hs)
        X0_nat = np.array(init.to_dict()["T_camera_lidar"])
        X0_t0 = X0_nat.copy()
        X0_t0[:3, 3] = 0.0

        # --- Diagnostic: Why did Seq 07 t0=0 blow up to 1.09m? ---
        part_nat, _ = adaptive_partition(p, n_frames, X0_nat, d.ss)
        part_t0_orig, _ = adaptive_partition(p, n_frames, X0_t0, d.ss)
        part_t0_eff, cands_eff = exact_within_dp_partition(p, n_frames, X0_t0, d.ss, lag=10, max_k_cap=12, use_eff_bic=True)

        print(f"  [Partitions] nat_orig(K={part_nat.count}): {list(part_nat.boundaries)}")
        print(f"               t0_orig (K={part_t0_orig.count}): {list(part_t0_orig.boundaries)}")
        print(f"               t0_eff  (K={part_t0_eff.count}): {list(part_t0_eff.boundaries)}")
        print("               eff_BIC table:", [(c["k"], round(c["within_sse"], 1), round(c["bic"], 1)) for c in cands_eff[:10]])

        # Build BASE fits for each partition
        ev_nat = estimate_pair_scales(p, X0_nat, d.ss)
        ev_t0 = estimate_pair_scales(p, X0_t0, d.ss)
        base_nat = w.fit_segmented_motion_pairs(p, part_nat, X0_nat, d.hs, segmentation_settings=d.ss)
        base_t0_orig = w.fit_segmented_motion_pairs(p, part_t0_orig, X0_t0, d.hs, segmentation_settings=d.ss)
        base_t0_eff = w.fit_segmented_motion_pairs(p, part_t0_eff, X0_t0, d.hs, segmentation_settings=d.ss)

        mask_nat = ev_nat.valid & (part_nat.groups(p) >= 0)
        mask_t0_orig = ev_t0.valid & (part_t0_orig.groups(p) >= 0)
        mask_t0_eff = ev_t0.valid & (part_t0_eff.groups(p) >= 0)

        arms = {}
        # 0) ORIG BASE & HARD_T
        ws_orig = build_windows_improved(part_nat, p, mask_nat, base_nat.T_camera_lidar, base_nat.scales, d.ss, use_base_ref=False)
        ht_orig = reject_pairs(part_nat, p, mask_nat, ws_orig, 1.0, d.ss)
        arms["0_ORIG_BASE"] = eval_arm(p, part_nat, mask_nat, mask_nat, X0_nat, base_nat.T_camera_lidar, base_nat.scales, d.ss, d.hs, d.xgt)
        arms["0_ORIG_HARD_T"] = eval_arm(p, part_nat, mask_nat, ht_orig, X0_nat, base_nat.T_camera_lidar, base_nat.scales, d.ss, d.hs, d.xgt)

        # 1) t0=0 + orig DP (to inspect 07 1.09m obs!)
        ws_t0o = build_windows_improved(part_t0_orig, p, mask_t0_orig, base_t0_orig.T_camera_lidar, base_t0_orig.scales, d.ss, use_base_ref=False)
        ht_t0o = reject_pairs(part_t0_orig, p, mask_t0_orig, ws_t0o, 1.0, d.ss)
        arms["1_t0_origDP_BASE"] = eval_arm(p, part_t0_orig, mask_t0_orig, mask_t0_orig, X0_t0, base_t0_orig.T_camera_lidar, base_t0_orig.scales, d.ss, d.hs, d.xgt)
        arms["1_t0_origDP_HARD_T"] = eval_arm(p, part_t0_orig, mask_t0_orig, ht_t0o, X0_t0, base_t0_orig.T_camera_lidar, base_t0_orig.scales, d.ss, d.hs, d.xgt)

        # 2) t0=0 + exact within-seg DP + eff_BIC
        ws_eff = build_windows_improved(part_t0_eff, p, mask_t0_eff, base_t0_eff.T_camera_lidar, base_t0_eff.scales, d.ss, use_base_ref=True)
        ht_eff = reject_pairs(part_t0_eff, p, mask_t0_eff, ws_eff, 1.0, d.ss, drop_unsupported=True)
        arms["2_t0_effDP_BASE"] = eval_arm(p, part_t0_eff, mask_t0_eff, mask_t0_eff, X0_t0, base_t0_eff.T_camera_lidar, base_t0_eff.scales, d.ss, d.hs, d.xgt)
        arms["2_t0_effDP_HARD_T"] = eval_arm(p, part_t0_eff, mask_t0_eff, ht_eff, X0_t0, base_t0_eff.T_camera_lidar, base_t0_eff.scales, d.ss, d.hs, d.xgt)

        # 3) Midpoint rejection (reduced blast radius) on t0_effDP + BASE_ref
        ht_mid = reject_pairs(part_t0_eff, p, mask_t0_eff, ws_eff, 1.0, d.ss, drop_unsupported=True, midpoint_only=True)
        arms["3_effDP_midpoint"] = eval_arm(p, part_t0_eff, mask_t0_eff, ht_mid, X0_t0, base_t0_eff.T_camera_lidar, base_t0_eff.scales, d.ss, d.hs, d.xgt)

        # 4) Observability-guarded HARD_T (X_info >= 15%, lmin >= 25%) on BOTH t0_origDP and t0_effDP
        ht_guard_orig, gd_orig = reject_obs_guarded(
            part_t0_orig, p, mask_t0_orig, ws_t0o, base_t0_orig.T_camera_lidar, base_t0_orig.scales, 1.0, d.ss, d.hs,
            min_x_info_ratio=0.15, min_lmin_ratio=0.25,
        )
        arms["4a_t0_origDP_obsGuard"] = eval_arm(p, part_t0_orig, mask_t0_orig, ht_guard_orig, X0_t0, base_t0_orig.T_camera_lidar, base_t0_orig.scales, d.ss, d.hs, d.xgt)

        ht_guard_eff, gd_eff = reject_obs_guarded(
            part_t0_eff, p, mask_t0_eff, ws_eff, base_t0_eff.T_camera_lidar, base_t0_eff.scales, 1.0, d.ss, d.hs,
            min_x_info_ratio=0.15, min_lmin_ratio=0.25,
        )
        arms["4b_t0_effDP_obsGuard"] = eval_arm(p, part_t0_eff, mask_t0_eff, ht_guard_eff, X0_t0, base_t0_eff.T_camera_lidar, base_t0_eff.scales, d.ss, d.hs, d.xgt)

        # 5) 2-pass Iterated Selection (use pass-1 HARD_T X to recompute windows & refit!)
        # 5a: on t0_effDP + obsGuard
        fit_p1 = arms["4b_t0_effDP_obsGuard"]["fit"]
        # Fill NaN scales from base_t0_eff for inactive segments if any
        s_p1 = np.where(np.isfinite(fit_p1.scales), fit_p1.scales, base_t0_eff.scales)
        ws_p2 = build_windows_improved(part_t0_eff, p, mask_t0_eff, fit_p1.T_camera_lidar, s_p1, d.ss, use_base_ref=True)
        ht_p2, gd_p2 = reject_obs_guarded(
            part_t0_eff, p, mask_t0_eff, ws_p2, fit_p1.T_camera_lidar, s_p1, 1.0, d.ss, d.hs,
            min_x_info_ratio=0.15, min_lmin_ratio=0.25,
        )
        arms["5a_effDP_obsGuard_2pass"] = eval_arm(p, part_t0_eff, mask_t0_eff, ht_p2, X0_t0, base_t0_eff.T_camera_lidar, base_t0_eff.scales, d.ss, d.hs, d.xgt)

        # 5b: on t0_effDP + midpoint + 2-pass + obsGuard
        ht_p1m, _ = reject_obs_guarded(
            part_t0_eff, p, mask_t0_eff, ws_eff, base_t0_eff.T_camera_lidar, base_t0_eff.scales, 1.0, d.ss, d.hs,
            min_x_info_ratio=0.15, min_lmin_ratio=0.25, midpoint_only=True,
        )
        fit_p1m = eval_arm(p, part_t0_eff, mask_t0_eff, ht_p1m, X0_t0, base_t0_eff.T_camera_lidar, base_t0_eff.scales, d.ss, d.hs, d.xgt)["fit"]
        s_p1m = np.where(np.isfinite(fit_p1m.scales), fit_p1m.scales, base_t0_eff.scales)
        ws_p2m = build_windows_improved(part_t0_eff, p, mask_t0_eff, fit_p1m.T_camera_lidar, s_p1m, d.ss, use_base_ref=True)
        ht_p2m, _ = reject_obs_guarded(
            part_t0_eff, p, mask_t0_eff, ws_p2m, fit_p1m.T_camera_lidar, s_p1m, 1.0, d.ss, d.hs,
            min_x_info_ratio=0.15, min_lmin_ratio=0.25, midpoint_only=True,
        )
        arms["5b_effDP_mid_guard_2pass"] = eval_arm(p, part_t0_eff, mask_t0_eff, ht_p2m, X0_t0, base_t0_eff.T_camera_lidar, base_t0_eff.scales, d.ss, d.hs, d.xgt)

        # 6) 2-pass WITHOUT obsGuard (on nat_orig and t0_effDP) to separate 2-pass effect from obsGuard effect
        fit_orig_p1 = arms["0_ORIG_HARD_T"]["fit"]
        s_orig_p1 = np.where(np.isfinite(fit_orig_p1.scales), fit_orig_p1.scales, base_nat.scales)
        ws_orig_p2 = build_windows_improved(part_nat, p, mask_nat, fit_orig_p1.T_camera_lidar, s_orig_p1, d.ss, use_base_ref=True)
        ht_orig_p2 = reject_pairs(part_nat, p, mask_nat, ws_orig_p2, 1.0, d.ss, drop_unsupported=True)
        arms["6_ORIG_2pass_noGuard"] = eval_arm(p, part_nat, mask_nat, ht_orig_p2, X0_nat, base_nat.T_camera_lidar, base_nat.scales, d.ss, d.hs, d.xgt)

        print(f"  {'Arm':26s} | {'t_err':>7s} | {'xyz (m)':>23s} | {'r_deg':>6s} | {'n_t':>4s} | {'K':>3s} | {'X_inf%':>6s} | {'lmin%':>6s}")
        print("  " + "-" * 98)
        for name, a in arms.items():
            xyz_s = f"[{a['xyz'][0]:+6.3f},{a['xyz'][1]:+6.3f},{a['xyz'][2]:+6.3f}]"
            print(f"  {name:26s} | {a['t_m']:7.4f} | {xyz_s} | {a['r_deg']:6.3f} | {a['n_t']:4d} | {a['K_act']}/{a['K_tot']} | {a['x_info_pct']:6.1f} | {a['lmin_pct']:6.1f}")

        # --- Robustness Test: Shift internal boundaries by -20, 0, +20 frames ---
        print("\n  [Boundary-Shift Robustness (-20 / 0 / +20 frames)]")
        rob_rows = {}
        for shift in (-20, 0, 20):
            b_orig = list(part_nat.boundaries)
            b_eff = list(part_t0_eff.boundaries)
            def shift_bounds(b):
                nb = [0] + [max(ss_min, min(n_frames - ss_min, x + shift)) for x in b[1:-1]] + [n_frames]
                # Ensure strictly increasing with min gap >= 40
                for idx in range(1, len(nb) - 1):
                    if nb[idx] <= nb[idx - 1] + 40:
                        nb[idx] = nb[idx - 1] + 40
                return ScalePartition(tuple(nb))
            ss_min = 40
            p_o_s = shift_bounds(b_orig)
            p_e_s = shift_bounds(b_eff)

            # ORIG HARD_T on shifted orig boundaries
            bo_s = w.fit_segmented_motion_pairs(p, p_o_s, X0_nat, d.hs, segmentation_settings=d.ss)
            mo_s = ev_nat.valid & (p_o_s.groups(p) >= 0)
            wso_s = build_windows_improved(p_o_s, p, mo_s, bo_s.T_camera_lidar, bo_s.scales, d.ss, use_base_ref=False)
            hto_s = reject_pairs(p_o_s, p, mo_s, wso_s, 1.0, d.ss)
            eo_s = eval_arm(p, p_o_s, mo_s, hto_s, X0_nat, bo_s.T_camera_lidar, bo_s.scales, d.ss, d.hs, d.xgt)

            # Improved (obsGuard 2-pass) on shifted eff boundaries
            be_s = w.fit_segmented_motion_pairs(p, p_e_s, X0_t0, d.hs, segmentation_settings=d.ss)
            me_s = ev_t0.valid & (p_e_s.groups(p) >= 0)
            wse_s = build_windows_improved(p_e_s, p, me_s, be_s.T_camera_lidar, be_s.scales, d.ss, use_base_ref=True)
            hte1_s, _ = reject_obs_guarded(p_e_s, p, me_s, wse_s, be_s.T_camera_lidar, be_s.scales, 1.0, d.ss, d.hs, min_x_info_ratio=0.15, min_lmin_ratio=0.25)
            f1_s = eval_arm(p, p_e_s, me_s, hte1_s, X0_t0, be_s.T_camera_lidar, be_s.scales, d.ss, d.hs, d.xgt)["fit"]
            s1_s = np.where(np.isfinite(f1_s.scales), f1_s.scales, be_s.scales)
            wse2_s = build_windows_improved(p_e_s, p, me_s, f1_s.T_camera_lidar, s1_s, d.ss, use_base_ref=True)
            hte2_s, _ = reject_obs_guarded(p_e_s, p, me_s, wse2_s, f1_s.T_camera_lidar, s1_s, 1.0, d.ss, d.hs, min_x_info_ratio=0.15, min_lmin_ratio=0.25)
            ee_s = eval_arm(p, p_e_s, me_s, hte2_s, X0_t0, be_s.T_camera_lidar, be_s.scales, d.ss, d.hs, d.xgt)

            rob_rows[str(shift)] = dict(
                orig_t_m=eo_s["t_m"], orig_x_inf=eo_s["x_info_pct"], orig_lmin=eo_s["lmin_pct"],
                imp_t_m=ee_s["t_m"], imp_x_inf=ee_s["x_info_pct"], imp_lmin=ee_s["lmin_pct"],
            )
            print(
                f"    shift={shift:+3d}: ORIG_HARD_T={eo_s['t_m']:.4f}m (X_inf={eo_s['x_info_pct']:5.1f}%, lmin={eo_s['lmin_pct']:5.1f}%)  |  "
                f"effDP+Guard+2pass={ee_s['t_m']:.4f}m (X_inf={ee_s['x_info_pct']:5.1f}%, lmin={ee_s['lmin_pct']:5.1f}%)"
            )

        # Strip non-serializable fit objects
        arms_clean = {k: {kk: vv for kk, vv in v.items() if kk != "fit"} for k, v in arms.items()}
        results[seq] = dict(
            partitions=dict(nat_orig=list(part_nat.boundaries), t0_orig=list(part_t0_orig.boundaries), t0_eff=list(part_t0_eff.boundaries)),
            arms=arms_clean,
            boundary_shift_robustness=rob_rows,
        )

    # Print 3-sequence mean summary
    print("\n==================== 3-SEQUENCE MEAN SUMMARY (07, 09, 10, batch64_times) ====================")
    arm_names = list(results["07"]["arms"].keys())
    for name in arm_names:
        ts = [results[s]["arms"][name]["t_m"] for s in ("07", "09", "10")]
        rs = [results[s]["arms"][name]["r_deg"] for s in ("07", "09", "10")]
        xs = [results[s]["arms"][name]["x_info_pct"] for s in ("07", "09", "10")]
        ls = [results[s]["arms"][name]["lmin_pct"] for s in ("07", "09", "10")]
        print(
            f"  {name:26s} | mean_t={np.mean(ts):.4f}m ({ts[0]:.3f}/{ts[1]:.3f}/{ts[2]:.3f}) "
            f"| mean_r={np.mean(rs):.3f}deg | min_X_inf={min(xs):5.1f}% | min_lmin={min(ls):5.1f}%"
        )

    (out / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out / 'summary.json'}")


if __name__ == "__main__":
    main()
