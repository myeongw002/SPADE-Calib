#!/usr/bin/env python3
"""EXP-1: Scale Consistency vs Scale Accuracy across KITTI 00-10 (unified GLIM64 batch64_times).

Fixes the existing Adaptive DP (exact_within_dp_partition + eff_BIC) segment boundaries and compares:
  - s_k_HE        : Multi-scale Hand-Eye estimated segment scale
  - s_k_GT_robust : Robust nonlinear least-squares oracle scale aligning SfM t_Bi to GT Camera2 t_Bi
  - s_k_GT_median : Pairwise norm ratio median(||t_Bi_GT|| / ||t_Bi_SfM||)
  - s_i_GT        : Per-pair norm ratio ||t_Bi_GT|| / ||t_Bi_SfM||

Strictly GT-only for evaluation/oracle analysis; zero changes to HE solver or baseline outputs.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from eval_c3_degguard_all11 import get_git_commit
from eval_improvements_64ch import exact_within_dp_partition
from run_balm2_p2plane_calib import G64_PATTERN, KITTI
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def compute_gt_cam2_relative_translations(
    seq: str,
    ids: np.ndarray,
    pair_indices: np.ndarray,
    kitti_root: Path = KITTI,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Camera2 world poses T_W_C2(t) = T_W_C0(t) @ T_C0_L @ inv(T_C2_L)
    and Camera2 local-frame relative translations t_Bi_GT = R_W_C2(i)^T (t_W_C2(j) - t_W_C2(i))."""
    seq_dir = kitti_root / "data_odometry_calib/sequences" / seq
    cal = seq_dir / "calib.txt"
    gt_path = kitti_root / "data_odometry_poses/poses" / f"{seq}.txt"

    poses = np.loadtxt(gt_path, ndmin=2)
    T_W_C0 = np.tile(np.eye(4, dtype=np.float64), (len(poses), 1, 1))
    T_W_C0[:, :3] = poses.reshape(-1, 3, 4)

    T_C0_L = w.kitti_gt_camera_lidar(cal, 0)
    T_C2_L = w.kitti_gt_camera_lidar(cal, 2)
    T_C0_C2 = T_C0_L @ np.linalg.inv(T_C2_L)

    T_W_C2_all = T_W_C0 @ T_C0_C2
    T_W_C2_all[:, :3, :3] = Rotation.from_matrix(T_W_C2_all[:, :3, :3]).as_matrix()

    T_W_C2 = T_W_C2_all[ids]
    i_idx = pair_indices[:, 0]
    j_idx = pair_indices[:, 1]
    R_i = T_W_C2[i_idx, :3, :3]
    dt_w = T_W_C2[j_idx, :3, 3] - T_W_C2[i_idx, :3, 3]
    t_Bi_GT = np.einsum("nji,nj->ni", R_i, dt_w)
    return t_Bi_GT, T_W_C2


def estimate_robust_segment_scale(
    tb_sfm: np.ndarray,
    tb_gt: np.ndarray,
    *,
    loss: str = "cauchy",
    f_scale_m: float = 0.25,
) -> tuple[float, float, dict]:
    """Solve s_k^GT = argmin_{s>0} sum_i rho(||s * t_Bi^SfM - t_Bi^GT||^2) + median norm ratio."""
    norm_sfm = np.linalg.norm(tb_sfm, axis=1)
    norm_gt = np.linalg.norm(tb_gt, axis=1)
    valid_n = (norm_sfm > 1e-8) & (norm_gt > 1e-8) & np.isfinite(norm_sfm) & np.isfinite(norm_gt)
    if not np.any(valid_n):
        return float("nan"), float("nan"), {"opt_success": False, "n_valid_norm": 0}

    s_pairs = norm_gt[valid_n] / norm_sfm[valid_n]
    s_med = float(np.median(s_pairs))
    s0 = float(np.clip(s_med, 1e-2, 1e4))

    tb_s = tb_sfm[valid_n]
    tb_g = tb_gt[valid_n]

    # Scalar per-pair norm of residual vector -> Cauchy loss on ||s*tb_s - tb_g||^2
    def fun_vec(s_arr: np.ndarray) -> np.ndarray:
        return (s_arr[0] * tb_s - tb_g).ravel()

    # Exact ||s*tb_s - tb_g|| residual (1 scalar per pair so Cauchy acts on 3D vector norm)
    def fun_norm(s_arr: np.ndarray) -> np.ndarray:
        diff = s_arr[0] * tb_s - tb_g
        return np.linalg.norm(diff, axis=1)

    res = least_squares(
        fun_norm,
        np.array([s0], dtype=np.float64),
        bounds=(1e-3, 1e5),
        loss=loss,
        f_scale=f_scale_m,
        method="trf",
        ftol=1e-10,
        xtol=1e-10,
    )
    s_rob = float(res.x[0]) if (res.success and np.isfinite(res.x[0])) else s_med

    # Also compute Huber/soft_l1 check for robustness comparison
    res_soft = least_squares(
        fun_norm,
        np.array([s0], dtype=np.float64),
        bounds=(1e-3, 1e5),
        loss="soft_l1",
        f_scale=f_scale_m,
        method="trf",
        ftol=1e-10,
        xtol=1e-10,
    )
    s_soft = float(res_soft.x[0]) if (res_soft.success and np.isfinite(res_soft.x[0])) else s_med

    # Weighted linear LS closed-form on non-outlier pairs (diagnostic)
    res_vec_med = np.linalg.norm(s_med * tb_s - tb_g, axis=1)
    diag = {
        "opt_success": bool(res.success),
        "opt_status": int(res.status),
        "n_valid_norm": int(np.sum(valid_n)),
        "s_gt_soft_l1": round(s_soft, 6),
        "rob_vs_med_pct": round(float((s_rob - s_med) / max(s_med, 1e-12) * 100.0), 4),
        "rob_vs_soft_pct": round(float((s_rob - s_soft) / max(s_soft, 1e-12) * 100.0), 4),
        "med_vec_res_m": round(float(np.median(res_vec_med)), 5),
    }
    return s_rob, s_med, diag


def run_seq(seq: str, g64_pattern: str = G64_PATTERN) -> tuple[list[dict], dict, dict]:
    t0 = time.time()
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI,
        sfm=None,
        g16=None,
        g64=g64_pattern,
        only64=True,
        allow_clock_difference=True,
        lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64 = d.pairs["64"]
    n_frames = len(d.ids)
    max_k_cap = max(12, n_frames // 100)

    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0
    ev = estimate_pair_scales(p64, X0_t0, d.ss)

    part_multi, _ = exact_within_dp_partition(
        p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True
    )
    groups = part_multi.groups(p64)
    mask_multi = ev.valid & (groups >= 0)
    fit_multi, _, _, _, _ = w.model(p64, part_multi, mask_multi, mask_multi, mask_multi, X0_t0, ev, d.ss, d.hs)
    scales_he = np.asarray(fit_multi.scales, dtype=np.float64)

    # Exact GT Camera2 local relative translations
    t_Bi_GT, _ = compute_gt_cam2_relative_translations(seq, d.ids, p64.indices)
    norm_sfm = np.linalg.norm(p64.tb, axis=1)
    norm_gt = np.linalg.norm(t_Bi_GT, axis=1)
    denom = norm_sfm * norm_gt
    cos_gt_sfm = np.divide(np.einsum("ni,ni->n", p64.tb, t_Bi_GT), denom, out=np.full(p64.count, np.nan), where=denom > 1e-16)
    s_i_gt = np.divide(norm_gt, norm_sfm, out=np.full(p64.count, np.nan), where=norm_sfm > 1e-8)

    valid_cos = cos_gt_sfm[mask_multi]
    med_cos = float(np.nanmedian(valid_cos)) if len(valid_cos) else float("nan")
    p10_cos = float(np.nanpercentile(valid_cos, 10)) if len(valid_cos) else float("nan")

    # Sanity check: coordinate/sign convention alignment (re-plan if < 0.98 on normal seqs)
    if np.isfinite(med_cos) and med_cos < 0.98:
        print(f"[WARNING] seq {seq} median cos(t_Bi_GT, t_Bi_SfM) = {med_cos:.5f} < 0.98!", flush=True)

    rows = []
    for k, (a, b) in enumerate(part_multi.intervals):
        sel = mask_multi & (groups == k)
        n_pairs = int(np.sum(sel))
        s_he = float(scales_he[k])
        f_start = int(d.ids[a])
        f_end = int(d.ids[b - 1])

        if n_pairs == 0:
            rows.append({
                "seq": seq, "seg": k, "idx_start": a, "idx_end": b,
                "fid_start": f_start, "fid_end": f_end, "n_pairs": 0,
                "s_he": s_he, "s_gt_robust": np.nan, "s_gt_median": np.nan, "s_gt_soft_l1": np.nan,
                "consistency_mad_pct": np.nan, "cv_pct": np.nan,
                "accuracy_err_pct": np.nan, "bias_pct": np.nan,
                "accuracy_err_vs_med_pct": np.nan, "bias_vs_med_pct": np.nan,
                "cos_med": np.nan, "cos_min": np.nan,
                "rob_vs_med_pct": np.nan, "med_vec_res_m": np.nan,
                "flag_hc_la_1pct": False, "flag_hc_la_05pct": False,
                "s_gt_pair_min": np.nan, "s_gt_pair_p90": np.nan, "s_gt_pair_max": np.nan,
            })
            continue

        s_pairs_k = s_i_gt[sel]
        s_pairs_k = s_pairs_k[np.isfinite(s_pairs_k)]
        s_med_raw = float(np.median(s_pairs_k))
        mad_raw = float(np.median(np.abs(s_pairs_k - s_med_raw)))
        c_mad_pct = float(1.4826 * mad_raw / max(s_med_raw, 1e-12) * 100.0)
        cv_pct = float(np.std(s_pairs_k) / max(float(np.mean(s_pairs_k)), 1e-12) * 100.0)

        s_gt_rob, s_gt_med, diag = estimate_robust_segment_scale(p64.tb[sel], t_Bi_GT[sel])
        err_pct = float(abs(s_he - s_gt_rob) / max(s_gt_rob, 1e-12) * 100.0)
        bias_pct = float((s_he - s_gt_rob) / max(s_gt_rob, 1e-12) * 100.0)
        err_med_pct = float(abs(s_he - s_gt_med) / max(s_gt_med, 1e-12) * 100.0)
        bias_med_pct = float((s_he - s_gt_med) / max(s_gt_med, 1e-12) * 100.0)
        cos_k = cos_gt_sfm[sel]

        rows.append({
            "seq": seq,
            "seg": k,
            "idx_start": a,
            "idx_end": b,
            "fid_start": f_start,
            "fid_end": f_end,
            "n_pairs": n_pairs,
            "s_he": round(s_he, 6),
            "s_gt_robust": round(s_gt_rob, 6),
            "s_gt_median": round(s_gt_med, 6),
            "s_gt_soft_l1": diag["s_gt_soft_l1"],
            "consistency_mad_pct": round(c_mad_pct, 4),
            "cv_pct": round(cv_pct, 4),
            "accuracy_err_pct": round(err_pct, 4),
            "bias_pct": round(bias_pct, 4),
            "accuracy_err_vs_med_pct": round(err_med_pct, 4),
            "bias_vs_med_pct": round(bias_med_pct, 4),
            "cos_med": round(float(np.nanmedian(cos_k)), 6),
            "cos_min": round(float(np.nanmin(cos_k)), 6),
            "rob_vs_med_pct": diag["rob_vs_med_pct"],
            "med_vec_res_m": diag["med_vec_res_m"],
            "flag_hc_la_1pct": bool((c_mad_pct < 1.0) and (err_pct > 1.0)),
            "flag_hc_la_05pct": bool((c_mad_pct < 1.0) and (err_pct > 0.5)),
            "s_gt_pair_min": round(float(np.min(s_pairs_k)), 6),
            "s_gt_pair_p90": round(float(np.percentile(s_pairs_k, 90)), 6),
            "s_gt_pair_max": round(float(np.max(s_pairs_k)), 6),
        })

    pair_pack = {
        "ids": d.ids,
        "pair_indices": p64.indices,
        "groups": groups,
        "ev_valid": ev.valid,
        "mask_multi": mask_multi,
        "boundaries": np.asarray(part_multi.boundaries, dtype=np.int64),
        "scales_he": scales_he,
        "scales_gt_robust": np.array([r["s_gt_robust"] for r in rows], dtype=np.float64),
        "scales_gt_median": np.array([r["s_gt_median"] for r in rows], dtype=np.float64),
        "s_i_gt": s_i_gt,
        "s_i_he_ev": ev.scale,
        "cos_gt_sfm": cos_gt_sfm,
        "norm_gt": norm_gt,
        "norm_sfm": norm_sfm,
    }
    seq_meta = {
        "seq": seq,
        "glim_path": str(Path(g64_pattern.format(seq=seq)).expanduser().resolve()),
        "glim_clocks": d.meta["clocks"],
        "n_frames_matched": n_frames,
        "n_segments": len(part_multi.intervals),
        "boundaries_idx": [int(v) for v in part_multi.boundaries],
        "med_cos_gt_sfm": round(med_cos, 6),
        "p10_cos_gt_sfm": round(p10_cos, 6),
        "n_pairs_used": int(np.sum(mask_multi)),
        "he_multi_eval": {
            "T_camera_lidar": fit_multi.T_camera_lidar.tolist(),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }

    errs = [r["accuracy_err_pct"] for r in rows if np.isfinite(r["accuracy_err_pct"])]
    cons = [r["consistency_mad_pct"] for r in rows if np.isfinite(r["consistency_mad_pct"])]
    hc_la = sum(1 for r in rows if r["flag_hc_la_1pct"])
    print(
        f"[EXP-1 seq {seq}] K={len(rows):2d} pairs={seq_meta['n_pairs_used']:4d} "
        f"med_cos={med_cos:.5f} | C_med={np.median(cons):.3f}% E_med={np.median(errs):.3f}% "
        f"E_max={np.max(errs):.3f}% | HC(<1%)+LA(>1%)={hc_la}/{len(rows)} ({seq_meta['elapsed_s']}s)",
        flush=True,
    )
    return rows, pair_pack, seq_meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--out", type=Path, default=ROOT / "results/scale_oracle_and_refinement_20261222")
    parser.add_argument("--g64-pattern", type=str, default=G64_PATTERN)
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    pair_save: dict[str, np.ndarray] = {}
    seq_metas: dict[str, dict] = {}
    for seq in args.seqs:
        rows, pp, meta = run_seq(seq, args.g64_pattern)
        all_rows.extend(rows)
        seq_metas[seq] = meta
        for k, v in pp.items():
            pair_save[f"{seq}__{k}"] = v

    csv_path = out_dir / "exp1_segment_scales.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    npz_path = out_dir / "exp1_pair_scales.npz"
    np.savez_compressed(npz_path, **pair_save)

    valid_rows = [r for r in all_rows if np.isfinite(r["accuracy_err_pct"])]
    c_arr = np.array([r["consistency_mad_pct"] for r in valid_rows], dtype=np.float64)
    cv_arr = np.array([r["cv_pct"] for r in valid_rows], dtype=np.float64)
    e_arr = np.array([r["accuracy_err_pct"] for r in valid_rows], dtype=np.float64)
    b_arr = np.array([r["bias_pct"] for r in valid_rows], dtype=np.float64)
    n_hc_la_1 = sum(1 for r in valid_rows if r["flag_hc_la_1pct"])
    n_hc_la_05 = sum(1 for r in valid_rows if r["flag_hc_la_05pct"])

    # Correlation between consistency and accuracy error
    from scipy.stats import spearmanr, pearsonr
    rho_all, p_rho_all = spearmanr(c_arr, e_arr)
    pr_all, p_pr_all = pearsonr(c_arr, e_arr)

    normal9_rows = [r for r in valid_rows if r["seq"] not in ("01", "04")]
    e9 = np.array([r["accuracy_err_pct"] for r in normal9_rows])
    c9 = np.array([r["consistency_mad_pct"] for r in normal9_rows])
    b9 = np.array([r["bias_pct"] for r in normal9_rows])

    summary = {
        "git_commit": get_git_commit(),
        "g64_pattern": args.g64_pattern,
        "seqs": args.seqs,
        "n_segments_total": len(all_rows),
        "n_segments_valid": len(valid_rows),
        "all_11_segments": {
            "consistency_mad_med_pct": round(float(np.median(c_arr)), 4),
            "consistency_mad_p90_pct": round(float(np.percentile(c_arr, 90)), 4),
            "cv_med_pct": round(float(np.median(cv_arr)), 4),
            "accuracy_err_mean_pct": round(float(np.mean(e_arr)), 4),
            "accuracy_err_med_pct": round(float(np.median(e_arr)), 4),
            "accuracy_err_p90_pct": round(float(np.percentile(e_arr, 90)), 4),
            "accuracy_err_max_pct": round(float(np.max(e_arr)), 4),
            "bias_mean_pct": round(float(np.mean(b_arr)), 4),
            "bias_med_pct": round(float(np.median(b_arr)), 4),
            "n_err_gt_05pct": int(np.sum(e_arr > 0.5)),
            "n_err_gt_1pct": int(np.sum(e_arr > 1.0)),
            "n_err_gt_2pct": int(np.sum(e_arr > 2.0)),
            "n_err_gt_5pct": int(np.sum(e_arr > 5.0)),
            "n_hc_la_1pct": int(n_hc_la_1),
            "n_hc_la_05pct": int(n_hc_la_05),
            "frac_hc_la_1pct": round(float(n_hc_la_1 / len(valid_rows)), 4),
            "frac_hc_la_05pct": round(float(n_hc_la_05 / len(valid_rows)), 4),
            "spearman_c_vs_e": round(float(rho_all), 4),
            "spearman_p": float(p_rho_all),
            "pearson_c_vs_e": round(float(pr_all), 4),
            "pearson_p": float(p_pr_all),
        },
        "normal_9_segments": {
            "n": len(normal9_rows),
            "consistency_mad_med_pct": round(float(np.median(c9)), 4),
            "accuracy_err_mean_pct": round(float(np.mean(e9)), 4),
            "accuracy_err_med_pct": round(float(np.median(e9)), 4),
            "accuracy_err_p90_pct": round(float(np.percentile(e9, 90)), 4),
            "accuracy_err_max_pct": round(float(np.max(e9)), 4),
            "bias_mean_pct": round(float(np.mean(b9)), 4),
            "bias_med_pct": round(float(np.median(b9)), 4),
            "n_hc_la_1pct": int(sum(1 for r in normal9_rows if r["flag_hc_la_1pct"])),
            "n_hc_la_05pct": int(sum(1 for r in normal9_rows if r["flag_hc_la_05pct"])),
        },
        "top_10_worst_segments": sorted(valid_rows, key=lambda r: -r["accuracy_err_pct"])[:10],
        "seq_meta": seq_metas,
    }
    json_path = out_dir / "exp1_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))

    print("\n=== EXP-1 SUMMARY (ALL 11 SEQS, UNIFIED batch64_times) ===")
    print(f"Total segments: {len(valid_rows)} | C_MAD med={summary['all_11_segments']['consistency_mad_med_pct']:.3f}% | "
          f"E_med={summary['all_11_segments']['accuracy_err_med_pct']:.3f}% | E_p90={summary['all_11_segments']['accuracy_err_p90_pct']:.3f}% | "
          f"E_max={summary['all_11_segments']['accuracy_err_max_pct']:.3f}% | Bias_med={summary['all_11_segments']['bias_med_pct']:+.3f}%")
    print(f"High-Consistency(<1%) + Low-Accuracy(>1%): {n_hc_la_1}/{len(valid_rows)} ({n_hc_la_1/len(valid_rows)*100:.1f}%)")
    print(f"High-Consistency(<1%) + Low-Accuracy(>0.5%): {n_hc_la_05}/{len(valid_rows)} ({n_hc_la_05/len(valid_rows)*100:.1f}%)")
    print(f"Saved: {csv_path}\n       {npz_path}\n       {json_path}")


if __name__ == "__main__":
    main()
