#!/usr/bin/env python3
"""All-11 KITTI Core Ablation Study (Conditions A through F2):
Controlled verification of every pipeline component under identical BALM2 windows & R3 DT frames:

  - A_GlobHE_DT            : Global HE (single scale) -> Stage-2 DT (No Surface, No Joint)
  - B_MultiHE_DT           : Multi-Scale HE (eff_DP)  -> Stage-2 DT (No Surface, No Joint)
  - C_GlobHE_Surf_DT       : Global HE -> GndPre + C3_Schur_M3 (s_glob) -> Stage-2 DT (No Joint)
  - D_MultiHE_Surf_DT      : Multi-Scale HE -> GndPre + C3_Schur_M3 -> Stage-2 DT (No Joint)
  - E1_MultiHE_Surf_J1     : Multi-Scale HE -> GndPre + C3_Schur_M3 -> J1_JointSat (No DT)
  - E2_MultiHE_Surf_J5     : Multi-Scale HE -> GndPre + C3_Schur_M3 -> J5_LatentTriD (No DT)
  - F1_Full_JointSat_DT    : Multi-Scale HE -> GndPre + C3_Schur_M3 -> J1_JointSat -> Stage-2 DT
  - F2_Full_J5Latent_DT    : Multi-Scale HE -> GndPre + C3_Schur_M3 -> J5_LatentTriD -> Stage-2 DT

Reports All-11 Mean/Median, <5cm & <10cm success rates, Non-Hwy 10, Normal 9, Urban 8,
plus full 4x4 extrinsics and diagnostics.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import get_git_commit, solve_dt_rfixed, solve_p2plane_twostage_degguard
from eval_exp_c_tridepth_joint import solve_latent_depth_schur_ba
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_improvements_64ch import exact_within_dp_partition
from eval_normal_c2f_calib import attach_sfm_normals
from eval_p1_ablation_all11 import extract_dt_frames_angular, pack_eval, solve_dt_refine_v2
from eval_pbacalib_rayplane import extract_window_with_poses, solve_pbacalib
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.scale_segmentation import ScalePartition, estimate_pair_scales


def rescale_items_to_global(multi_items: list[dict], s_glob: float) -> list[dict]:
    """Create a controlled copy of multi_items using identical BALM2 planes/trees
    but rescaling each window's SfM 3D points from segment scale s_k to global scale s_glob."""
    out = []
    for it in multi_items:
        ratio = float(s_glob) / float(it["scale"])
        cp = dict(it)
        cp["scale"] = float(s_glob)
        cp["sfm_c"] = it["sfm_c"] * ratio
        out.append(cp)
    attach_sfm_normals(out)
    return out


def run_seq(seq: str, g64_pattern: str) -> dict:
    t0 = time.time()
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=g64_pattern,
        only64=True, allow_clock_difference=True, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64 = d.pairs["64"]
    n_frames = len(d.ids)
    max_k_cap = max(12, n_frames // 100)

    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy(); X0_t0[:3, 3] = 0.0
    ev = estimate_pair_scales(p64, X0_t0, d.ss)

    # 1. Global HE (K=1)
    part_glob = ScalePartition(boundaries=(0, n_frames))
    mask_glob = ev.valid & (part_glob.groups(p64) >= 0)
    fit_glob, _, _, _, _ = w.model(p64, part_glob, mask_glob, mask_glob, mask_glob, X0_t0, ev, d.ss, d.hs)
    X_he_glob, s_glob = fit_glob.T_camera_lidar, float(fit_glob.scales[0])

    # 2. Multi-Scale HE (exact_within_dp + eff_BIC)
    part_multi, _ = exact_within_dp_partition(p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True)
    mask_multi = ev.valid & (part_multi.groups(p64) >= 0)
    fit_multi, _, _, _, _ = w.model(p64, part_multi, mask_multi, mask_multi, mask_multi, X0_t0, ev, d.ss, d.hs)
    X_he_multi, scales_multi = fit_multi.T_camera_lidar, fit_multi.scales

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    T_glim = load_glim_se3(Path(g64_pattern.format(seq=seq)).expanduser().resolve())
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"
    K = load_kitti_K2(seq)

    multi_items = []
    for k, (a, b) in enumerate(part_multi.intervals):
        s_k = float(scales_multi[k])
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            it = extract_window_with_poses(k, max(sa, smid - 40), min(sb, smid + 41), s_k, d, T_glim, lidar_dir, images_2d, tracks)
            if it is not None:
                multi_items.append(it)

    attach_anchor_raw_trees(seq, multi_items)
    attach_sfm_normals(multi_items)
    glob_items = rescale_items_to_global(multi_items, s_glob)
    dt_frames, _ = extract_dt_frames_angular(n_frames, lidar_dir, img_dir, n_keyframes=24, max_adj_deg=1.5)

    # Condition A: Global HE -> DT directly
    X_A, _ = solve_dt_refine_v2(X_he_glob, dt_frames, K, rot_prior_deg=None, oob_penalty=True)

    # Condition B: Multi-Scale HE -> DT directly
    X_B, _ = solve_dt_refine_v2(X_he_multi, dt_frames, K, rot_prior_deg=None, oob_penalty=True)

    # Condition C: Global HE -> GndPre + C3_Schur_M3 (glob_items) -> DT
    X_pre_g, _ = estimate_ground_offset_prealign(X_he_glob, glob_items)
    X_c3_g, c3_g_diag = solve_p2plane_twostage_degguard(
        X_pre_g, glob_items, eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True, legacy_c3_fine_match=True
    )
    if c3_g_diag["degenerate"]:
        X_C, _ = solve_dt_rfixed(X_c3_g, dt_frames, K, oob_penalty=True)
    else:
        X_C, _ = solve_dt_refine_v2(X_c3_g, dt_frames, K, rot_prior_deg=None, oob_penalty=True)

    # Multi-Scale Surface stage (shared by D, E1, E2, F1, F2)
    X_pre_m, _ = estimate_ground_offset_prealign(X_he_multi, multi_items)
    X_c3_m, c3_m_diag = solve_p2plane_twostage_degguard(
        X_pre_m, multi_items, eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True, legacy_c3_fine_match=True
    )
    deg_m = bool(c3_m_diag["degenerate"])

    # Condition D: Multi-Scale HE -> Surface (C3) -> DT (No Joint)
    if deg_m:
        X_D, _ = solve_dt_rfixed(X_c3_m, dt_frames, K, oob_penalty=True)
    else:
        X_D, _ = solve_dt_refine_v2(X_c3_m, dt_frames, K, rot_prior_deg=None, oob_penalty=True)

    # Conditions E1/F1 (J1_JointSat) & E2/F2 (J5_LatentTriD, guarded)
    if deg_m:
        X_E1 = X_c3_m.copy()
        X_E2 = X_c3_m.copy()
        j5_diag = {"skipped": True, "reason": c3_m_diag["status"]}
        X_F1, _ = solve_dt_rfixed(X_E1, dt_frames, K, oob_penalty=True)
        X_F2, _ = solve_dt_rfixed(X_E2, dt_frames, K, oob_penalty=True)
    else:
        X_E1, _ = solve_pbacalib(X_c3_m, multi_items, images_2d, K, mode="Joint_C3_PBALid_Sat")
        X_E2, j5_diag = solve_latent_depth_schur_ba(
            X_c3_m, multi_items, images_2d, K, use_tridepth_weights=True, min_tracks=50, min_obs=500, min_t_marg_eig=1.0
        )
        X_F1, _ = solve_dt_refine_v2(X_E1, dt_frames, K, rot_prior_deg=None, oob_penalty=True)
        X_F2, _ = solve_dt_refine_v2(X_E2, dt_frames, K, rot_prior_deg=None, oob_penalty=True)

    results_map = {
        "HE_Global": X_he_glob,
        "HE_Multi": X_he_multi,
        "C3_Global": X_c3_g,
        "C3_Multi": X_c3_m,
        "A_GlobHE_DT": X_A,
        "B_MultiHE_DT": X_B,
        "C_GlobHE_Surf_DT": X_C,
        "D_MultiHE_Surf_DT": X_D,
        "E1_Multi_Surf_J1": X_E1,
        "E2_Multi_Surf_J5": X_E2,
        "F1_Full_J1_DT": X_F1,
        "F2_Full_J5_DT": X_F2,
    }
    packed = {k: pack_eval(Xm, d.xgt) for k, Xm in results_map.items()}
    packed["meta"] = {
        "n_segments_multi": len(part_multi.intervals),
        "n_windows": len(multi_items),
        "deg_glob": bool(c3_g_diag["degenerate"]),
        "deg_multi": deg_m,
        "j5_diag": j5_diag,
        "elapsed_s": round(time.time() - t0, 1),
    }

    print(
        f"\n=== KITTI {seq} (K={len(part_multi.intervals)}, win={len(multi_items)}, {time.time()-t0:.1f}s) ===",
        flush=True,
    )
    print(
        f"  HE: Glob={packed['HE_Global']['t_cm']:6.2f}cm  Multi={packed['HE_Multi']['t_cm']:6.2f}cm | "
        f"C3: Glob={packed['C3_Global']['t_cm']:6.2f}cm  Multi={packed['C3_Multi']['t_cm']:6.2f}cm",
        flush=True,
    )
    print(
        f"  A(G->DT)={packed['A_GlobHE_DT']['t_cm']:6.2f} | B(M->DT)={packed['B_MultiHE_DT']['t_cm']:6.2f} | "
        f"C(G+S->DT)={packed['C_GlobHE_Surf_DT']['t_cm']:6.2f} | D(M+S->DT)={packed['D_MultiHE_Surf_DT']['t_cm']:6.2f}",
        flush=True,
    )
    print(
        f"  E1(J1)={packed['E1_Multi_Surf_J1']['t_cm']:6.2f}/{packed['E1_Multi_Surf_J1']['r_deg']:.3f}d | "
        f"E2(J5)={packed['E2_Multi_Surf_J5']['t_cm']:6.2f}/{packed['E2_Multi_Surf_J5']['r_deg']:.3f}d | "
        f"F1(J1+DT)={packed['F1_Full_J1_DT']['t_cm']:6.2f}/{packed['F1_Full_J1_DT']['r_deg']:.3f}d | "
        f"F2(J5+DT)={packed['F2_Full_J5_DT']['t_cm']:6.2f}/{packed['F2_Full_J5_DT']['r_deg']:.3f}d",
        flush=True,
    )
    return packed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_core_ablation_af_all11_20261221")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"git_commit": get_git_commit(), "seqs": args.seqs, "results": {}}
    for seq in args.seqs:
        g64_pat = "~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt" if seq == "00" else G64_PATTERN
        summary["results"][seq] = run_seq(seq, g64_pat)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    non01 = [s for s in args.seqs if s != "01"]
    normal9 = [s for s in ("00", "02", "03", "05", "06", "07", "08", "09", "10") if s in summary["results"]]
    urban8 = [s for s in ("00", "02", "05", "06", "07", "08", "09", "10") if s in summary["results"]]
    conds = (
        "HE_Global", "HE_Multi", "C3_Global", "C3_Multi",
        "A_GlobHE_DT", "B_MultiHE_DT", "C_GlobHE_Surf_DT", "D_MultiHE_Surf_DT",
        "E1_Multi_Surf_J1", "E2_Multi_Surf_J5", "F1_Full_J1_DT", "F2_Full_J5_DT",
    )

    print("\n==================== ALL-11 CORE ABLATION (A -> F2) SUMMARY ====================")
    for label, sub in [
        ("ALL 11 (00-10)", args.seqs),
        ("NON-HWY 10", non01),
        ("NORMAL 9", normal9),
        ("URBAN 8", urban8),
    ]:
        if not sub:
            continue
        print(f"\n--- {label} ---")
        for c in conds:
            ts = np.array([summary["results"][s][c]["t_cm"] for s in sub])
            rs = np.array([summary["results"][s][c]["r_deg"] for s in sub])
            s5 = int(np.sum(ts < 5.0))
            s10 = int(np.sum(ts < 10.0))
            print(
                f"  {c:18s} | MEAN={np.mean(ts):6.2f}cm med={np.median(ts):5.2f}cm | "
                f"r={np.mean(rs):.3f}deg | <5cm={s5:2d}/{len(sub)} <10cm={s10:2d}/{len(sub)}"
            )
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
