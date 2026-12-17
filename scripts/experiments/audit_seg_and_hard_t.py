#!/usr/bin/env python3
"""Deep audit of Scale Segmentation (adaptive_partition) and HARD_T selection criteria
on clock-matched 64ch GLIM (batch64_times) for KITTI 07, 09, 10.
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
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import (
    ScalePartition,
    ScaleSegmentationSettings,
    adaptive_partition,
    estimate_pair_scales,
)


def run_pipeline_with_X0(p, n_frames, X0, ss, hs, xgt, *, use_base_scale_ref=False):
    ev = estimate_pair_scales(p, X0, ss)
    part, cands = adaptive_partition(p, n_frames, X0, ss)
    base = w.fit_segmented_motion_pairs(p, part, X0, hs, segmentation_settings=ss)
    g = part.groups(p)
    mask = ev.valid & (g >= 0)
    he = estimate_pair_scales(p, base.T_camera_lidar, ss)
    dist = np.linalg.norm(p.tb, axis=1)
    target = np.sum(p.tb * he.target_m, axis=1) / np.maximum(dist, 1e-15)
    ws = w.windows(part, p, mask, dist, target, w.WIDTH, w.STRIDE)
    if use_base_scale_ref:
        for win in ws:
            if win["supported"]:
                s_ref = float(base.scales[win["segment"]])
                win["reference"] = s_ref
                win["delta_pct"] = 100.0 * (win["scale"] / s_ref - 1.0)
    hard, bad = w.reject(part, p, mask, ws, w.TAU)
    counts = np.bincount(g[hard], minlength=part.count)
    hard &= np.isin(g, np.flatnonzero(counts >= ss.min_pairs))
    fit_ht, _, _, act_ht, _ = w.model(p, part, mask, mask, hard, X0, ev, ss, hs)
    eb = evaluate_camera_lidar(base.T_camera_lidar, xgt)
    eh = evaluate_camera_lidar(fit_ht.T_camera_lidar, xgt)
    return dict(
        ev=ev, part=part, cands=cands, base=base, mask=mask, ws=ws, hard=hard, bad=bad,
        fit_ht=fit_ht, act_ht=act_ht, eb=eb, eh=eh,
    )


def main():
    out = ROOT / "outputs/audit_seg_hardt_20261217"
    out.mkdir(parents=True, exist_ok=False)

    g64_pattern = "~/PROJECT/glim/batch64_times/result_kitti{seq}_64/odom_lidar.txt"
    full_report = {}

    for seq in ("07", "09", "10"):
        print(f"\n==================== SEQUENCE {seq} (batch64_times) ====================")
        cmp_args = NS(
            archive="outputs/scale_glim64_all",
            kitti=Path("/media/myungw00/256GB_SSD/kitti"),
            sfm=None,
            g16=None,
            g64=g64_pattern,
            only64=True,
            allow_clock_difference=False,
            lag=10,
        )
        d = cmp_he.inputs(cmp_args, seq)
        p64 = d.pairs["64"]
        pgt = d.pairs["GT"]
        n_frames = len(d.ids)

        # 0. Trajectory accuracy of new batch64_times
        err64 = cmp_he.errors(p64, pgt)
        ate64 = cmp_he.ate(d.samples["64"].lidar_t_world_m, d.samples["GT"].lidar_t_world_m)
        m64 = cmp_he.metrics(err64, np.ones(p64.count, bool))
        print(f"[Traj batch64_times] ATE={ate64:.4f}m RPE_t={m64['rpe_t_m_rmse']:.4f}m RPE_r={m64['rpe_r_deg_rmse']:.4f}deg")

        # 1. Native GLOBAL_INIT vs t0=0 vs 2-pass vs GT X0
        init64 = w.fit_full_trajectory(d.samples["64"], d.hs)
        X0_nat = np.array(init64.to_dict()["T_camera_lidar"])
        X0_t0 = X0_nat.copy()
        X0_t0[:3, 3] = 0.0  # GT-free: keep rotation estimate R0, zero out unreliable t0!

        res_nat = run_pipeline_with_X0(p64, n_frames, X0_nat, d.ss, d.hs, d.xgt)
        res_t0 = run_pipeline_with_X0(p64, n_frames, X0_t0, d.ss, d.hs, d.xgt)
        res_2pass = run_pipeline_with_X0(p64, n_frames, res_nat["base"].T_camera_lidar, d.ss, d.hs, d.xgt)
        res_t0_2pass = run_pipeline_with_X0(p64, n_frames, res_t0["base"].T_camera_lidar, d.ss, d.hs, d.xgt)
        res_gtX0 = run_pipeline_with_X0(p64, n_frames, d.xgt, d.ss, d.hs, d.xgt)
        res_base_ref = run_pipeline_with_X0(p64, n_frames, X0_nat, d.ss, d.hs, d.xgt, use_base_scale_ref=True)

        print("\n[Audit 1: X0 effect on Gating, DP Boundaries, BASE, and HARD_T]")
        x0_table = []
        for label, r in [
            ("native_X0", res_nat),
            ("R0_t0=0 (GT-free)", res_t0),
            ("2pass_from_nat (GT-free)", res_2pass),
            ("2pass_from_t0 (GT-free)", res_t0_2pass),
            ("GT_X0 (oracle)", res_gtX0),
            ("nat_X0 + BASE_scale_ref", res_base_ref),
        ]:
            n_val = int(r["ev"].valid.sum())
            cos_fail = int(np.sum((r["ev"].baseline_sfm > d.ss.min_sfm_baseline) & (r["ev"].cosine <= d.ss.min_cosine)))
            rec = dict(
                label=label,
                ev_valid=n_val,
                cos_fail=cos_fail,
                boundaries=list(r["part"].boundaries),
                n_base=int(r["mask"].sum()),
                n_hard=int(r["hard"].sum()),
                n_active=int(len(r["act_ht"])),
                base_t_m=r["eb"]["translation_error_total_m"],
                base_r_deg=r["eb"]["rotation_error_total_deg"],
                hardt_t_m=r["eh"]["translation_error_total_m"],
                hardt_r_deg=r["eh"]["rotation_error_total_deg"],
                hardt_xyz=r["eh"]["translation_error_vector_camera_m"],
            )
            x0_table.append(rec)
            print(
                f"  {label:25s}: valid={n_val:4d} (cos_fail={cos_fail:3d}) bounds={rec['boundaries']} "
                f"BASE={rec['base_t_m']:.4f}m/{rec['base_r_deg']:.3f}deg "
                f"HARD_T={rec['hardt_t_m']:.4f}m/{rec['hardt_r_deg']:.3f}deg (n_t={rec['n_hard']}, K={rec['n_active']})"
            )

        # 2. Audit pseudo-BIC & Kmax=8 saturation (check K=1..10)
        ss12 = ScaleSegmentationSettings(
            bin_frames=d.ss.bin_frames, min_segment_frames=d.ss.min_segment_frames,
            max_segments=10, min_pairs=d.ss.min_pairs,
            min_sfm_baseline=d.ss.min_sfm_baseline, min_cosine=d.ss.min_cosine,
            min_scale=d.ss.min_scale, max_scale=d.ss.max_scale,
        )
        _, cands12 = adaptive_partition(p64, n_frames, X0_nat, ss12)
        print("\n[Audit 2: DP pseudo-BIC saturation (K=1..10)]")
        for c in cands12:
            print(f"  K={c['k']:2d}: start_bin_sse={c['start_bin_sse']:10.2f}  pseudo_bic={c['pseudo_bic']:10.2f}")

        # Also check how many crossing pairs were counted in DP's start_bin_sse
        part = res_nat["part"]
        g = part.groups(p64)
        crossing_valid = int(np.sum(res_nat["ev"].valid & (g < 0)))
        print(f"  Valid pairs included in DP start_bin_sse but dropped in fit (crossing): {crossing_valid}/{int(res_nat['ev'].valid.sum())}")

        # 3. Audit HARD_T windows:
        #    (a) unsupported windows silent-pass
        #    (b) OLS ref vs BASE soft_l1 scale diff
        #    (c) blast radius collateral damage (clean pairs dropped)
        #    (d) decompose delta_pct: HE (Xref) vs GT_X (GLIM64) vs GT_traj (true SfM drift)
        ws = res_nat["ws"]
        base_m = res_nat["mask"]
        hard_m = res_nat["hard"]
        Xref = res_nat["base"].T_camera_lidar
        base_scales = res_nat["base"].scales

        # Compute GT_X and GT_traj window profiles on the EXACT same partition & base_m
        d_tb = np.linalg.norm(p64.tb, axis=1)
        he_Xref = estimate_pair_scales(p64, Xref, d.ss)
        he_Xgt = estimate_pair_scales(p64, d.xgt, d.ss)
        he_gt_traj = estimate_pair_scales(pgt, d.xgt, d.ss)

        t_Xref = np.sum(p64.tb * he_Xref.target_m, axis=1) / np.maximum(d_tb, 1e-15)
        t_Xgt = np.sum(p64.tb * he_Xgt.target_m, axis=1) / np.maximum(d_tb, 1e-15)
        t_gt_traj = np.sum(pgt.tb * he_gt_traj.target_m, axis=1) / np.maximum(d_tb, 1e-15)

        ws_Xgt = w.windows(part, p64, base_m, d_tb, t_Xgt, w.WIDTH, w.STRIDE)
        ws_gt_traj = w.windows(part, pgt, base_m, d_tb, t_gt_traj, w.WIDTH, w.STRIDE)

        # Rotation energy per window
        rot_deg = np.rad2deg(Rotation.from_matrix(p64.Rb).magnitude())
        i_idx, j_idx = p64.indices.T

        n_unsup = sum(1 for x in ws if not x["supported"])
        n_flagged_he = sum(1 for x in ws if x["supported"] and abs(x["delta_pct"]) > w.TAU)
        n_flagged_gtX = sum(1 for x in ws_Xgt if x["supported"] and abs(x["delta_pct"]) > w.TAU)
        n_flagged_gtTraj = sum(1 for x in ws_gt_traj if x["supported"] and abs(x["delta_pct"]) > w.TAU)

        # False flags due to Xref error: flagged by HE (>1%) but NOT by GT_X (<=1%), and vice versa
        false_pos_Xref = 0
        false_neg_Xref = 0
        win_rot_e = []
        win_d_he = []
        win_d_gtX = []
        win_d_gtTraj = []
        win_diff_Xref_gtX = []
        for w_he, w_gx, w_gt in zip(ws, ws_Xgt, ws_gt_traj):
            if w_he["supported"]:
                v = base_m & (i_idx >= w_he["start"]) & (j_idx < w_he["stop"])
                re = float(np.sum(rot_deg[v] ** 2))
                win_rot_e.append(re)
                win_d_he.append(abs(w_he["delta_pct"]))
                win_d_gtX.append(abs(w_gx["delta_pct"]))
                win_d_gtTraj.append(abs(w_gt["delta_pct"]))
                win_diff_Xref_gtX.append(abs(w_he["delta_pct"] - w_gx["delta_pct"]))
                f_he = abs(w_he["delta_pct"]) > w.TAU
                f_gx = abs(w_gx["delta_pct"]) > w.TAU
                if f_he and not f_gx:
                    false_pos_Xref += 1
                if not f_he and f_gx:
                    false_neg_Xref += 1

        corr_rot_he = float(np.corrcoef(win_rot_e, win_d_he)[0, 1]) if len(win_rot_e) > 2 else np.nan
        corr_rot_gtTraj = float(np.corrcoef(win_rot_e, win_d_gtTraj)[0, 1]) if len(win_rot_e) > 2 else np.nan
        corr_rot_XrefErr = float(np.corrcoef(win_rot_e, win_diff_Xref_gtX)[0, 1]) if len(win_rot_e) > 2 else np.nan

        # OLS reference vs BASE soft_l1 scale diff per segment
        ols_vs_base_pct = []
        for k in range(part.count):
            win_k = next((x for x in ws if x["segment"] == k), None)
            if win_k is not None:
                ols_vs_base_pct.append(100.0 * (win_k["reference"] / base_scales[k] - 1.0))

        # Check collateral damage of frame-union blast radius:
        # Pair-level scale deviation from BASE scale using Xref (and GT_traj)
        pair_dev_he = np.full(p64.count, np.nan)
        pair_dev_gt = np.full(p64.count, np.nan)
        for k in range(part.count):
            mk = base_m & (g == k)
            pair_dev_he[mk] = 100.0 * np.abs(he_Xref.scale[mk] / base_scales[k] - 1.0)
            s_gt_k = float(d_tb[mk] @ t_gt_traj[mk] / (d_tb[mk] @ d_tb[mk]))
            pair_dev_gt[mk] = 100.0 * np.abs(he_gt_traj.scale[mk] / s_gt_k - 1.0)

        dropped = base_m & ~hard_m
        clean_dropped_he = int(np.sum(dropped & (pair_dev_he <= 1.0)))
        clean_dropped_gt = int(np.sum(dropped & (pair_dev_gt <= 1.0)))
        dirty_kept_gt = int(np.sum(hard_m & (pair_dev_gt > 2.0)))

        # Check unsupported pairs that silently passed HARD_T
        _, supported_pair = w.profile_scores(part, p64, ws)
        unsup_kept = int(np.sum(hard_m & ~supported_pair))
        unsup_base = int(np.sum(base_m & ~supported_pair))

        # Test: what if we reject pairs DIRECTLY by pair-level |s_pair / s_base - 1| <= 1% (no 40-frame blast radius)?
        pair_direct_1pct = base_m & (pair_dev_he <= 1.0)
        cnt_pd = np.bincount(g[pair_direct_1pct], minlength=part.count)
        pair_direct_1pct &= np.isin(g, np.flatnonzero(cnt_pd >= d.ss.min_pairs))
        fit_pd1, _, _, act_pd1, _ = w.model(p64, part, base_m, base_m, pair_direct_1pct, X0_nat, res_nat["ev"], d.ss, d.hs)
        e_pd1 = evaluate_camera_lidar(fit_pd1.T_camera_lidar, d.xgt)

        # Test: what if we reject unsupported windows too (i.e. keep only supported_pair & delta <= 1%)?
        hard_no_unsup = hard_m & supported_pair
        cnt_nu = np.bincount(g[hard_no_unsup], minlength=part.count)
        hard_no_unsup &= np.isin(g, np.flatnonzero(cnt_nu >= d.ss.min_pairs))
        fit_nu, _, _, act_nu, _ = w.model(p64, part, base_m, base_m, hard_no_unsup, X0_nat, res_nat["ev"], d.ss, d.hs)
        e_nu = evaluate_camera_lidar(fit_nu.T_camera_lidar, d.xgt)

        print("\n[Audit 3: HARD_T Window & Rejection Criteria]")
        print(f"  Windows total={len(ws)}, unsupported={n_unsup}, flagged(HE/GT_X/GT_traj)={n_flagged_he}/{n_flagged_gtX}/{n_flagged_gtTraj}")
        print(f"  Xref-induced flag mismatch vs GT_X: false_pos={false_pos_Xref}, false_neg={false_neg_Xref}, max|d_HE-d_GTX|={max(win_diff_Xref_gtX):.3f}%")
        print(f"  Corr(window_rot_energy, |delta_pct|): HE={corr_rot_he:+.3f}, GT_traj={corr_rot_gtTraj:+.3f}, |d_HE-d_GTX|={corr_rot_XrefErr:+.3f}")
        print(f"  OLS-ref vs BASE-soft_l1-scale diff (%): {[round(x, 3) for x in ols_vs_base_pct]}")
        print(f"  Unsupported pairs silently passing HARD_T: {unsup_kept}/{unsup_base}")
        print(f"  Dropped pairs ({int(dropped.sum())}): pair-level<=1% (HE)={clean_dropped_he}, (GT_traj)={clean_dropped_gt}; Kept pairs ({int(hard_m.sum())}) with GT_traj>2%={dirty_kept_gt}")
        print(f"  Ablation - HARD_T (orig):            t_err={res_nat['eh']['translation_error_total_m']:.4f}m (n_t={int(hard_m.sum())}, K={len(res_nat['act_ht'])})")
        print(f"  Ablation - HARD_T + drop unsup:      t_err={e_nu['translation_error_total_m']:.4f}m (n_t={int(hard_no_unsup.sum())}, K={len(act_nu)})")
        print(f"  Ablation - Pair-direct <=1% (no win): t_err={e_pd1['translation_error_total_m']:.4f}m (n_t={int(pair_direct_1pct.sum())}, K={len(act_pd1)})")

        full_report[seq] = dict(
            traj=dict(ate_m=ate64, **m64),
            x0_ablation=x0_table,
            bic_k1_10=cands12,
            crossing_valid=crossing_valid,
            window_audit=dict(
                total=len(ws), unsupported=n_unsup,
                flagged_he=n_flagged_he, flagged_gtX=n_flagged_gtX, flagged_gtTraj=n_flagged_gtTraj,
                false_pos_Xref=false_pos_Xref, false_neg_Xref=false_neg_Xref,
                max_diff_Xref_gtX_pct=float(max(win_diff_Xref_gtX)),
                corr_rot_he=corr_rot_he, corr_rot_gtTraj=corr_rot_gtTraj, corr_rot_XrefErr=corr_rot_XrefErr,
                ols_vs_base_pct=ols_vs_base_pct,
                unsup_base=unsup_base, unsup_kept=unsup_kept,
                dropped_total=int(dropped.sum()), clean_dropped_he=clean_dropped_he, clean_dropped_gt=clean_dropped_gt,
                dirty_kept_gt=dirty_kept_gt,
                pair_direct_1pct_t_m=e_pd1["translation_error_total_m"],
                pair_direct_1pct_n=int(pair_direct_1pct.sum()),
                drop_unsup_t_m=e_nu["translation_error_total_m"],
                drop_unsup_n=int(hard_no_unsup.sum()),
            ),
        )

    (out / "summary.json").write_text(json.dumps(full_report, indent=2))
    print(f"\nSaved audit report to {out / 'summary.json'}")


if __name__ == "__main__":
    main()
