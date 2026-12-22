#!/usr/bin/env python3
"""Audit s_ref baseline sensitivity (0.2, 0.5, 1.0 m) and exact Scale Gauge Invariance
(beta in [0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0]) on real KITTI sequences (GLIM64 batch64_times).

Verifies:
  - N2_METRIC, N3_METRIC_RELATIVE, N4_LIDAR_BASELINE: exact mask, exact K/boundaries,
    normalized coordinate match, HE t diff < 1e-5 m, HE R diff < 1e-5 deg across beta sweep
    (plus end-to-end Surface C3 + R3 DT invariance on seq 04 and 07).
  - N0_LEGACY vs N1_EQUIVALENT exact equivalence at beta = 1.0 and 2.0 (while N0 drifts with beta!).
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
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import get_git_commit, solve_dt_rfixed, solve_p2plane_twostage_degguard
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_normal_c2f_calib import attach_sfm_normals
from eval_p1_ablation_all11 import extract_dt_frames_angular, solve_dt_refine_v2
from eval_pbacalib_rayplane import extract_window_with_poses
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.metric_normalization import (
    estimate_pair_scales_mode,
    estimate_reference_scale,
    exact_within_dp_partition_with_ev,
    normalize_colmap_images_and_tracks,
    normalize_matched_trajectories,
    normalize_motion_pairs,
)

BETAS = [0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0]


def load_bundle(seq: str):
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=G64_PATTERN,
        only64=True, allow_clock_difference=True, lag=10,
    )
    return cmp_he.inputs(cmp_args, seq)


def run_he_mode(d, mode: str, beta: float = 1.0, lidar_min_bl: float = 0.5):
    samples_raw = replace(
        d.samples["64"],
        camera_t_world_sfm=d.samples["64"].camera_t_world_sfm * beta,
    )
    p64_raw = d.pairs["64"]
    p64_b = replace(p64_raw, tb=p64_raw.tb * beta)
    n_frames = len(d.ids)
    max_k_cap = max(12, n_frames // 100)

    X0_nat = np.array(w.fit_full_trajectory(samples_raw, d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0

    if mode == "N0_LEGACY":
        s_ref = 1.0
        p_use = p64_b
        ev = estimate_pair_scales_mode(p_use, X0_t0, d.ss, mode=mode)
    else:
        ref = estimate_reference_scale(p64_b, lidar_min_baseline_m=lidar_min_bl)
        assert ref.valid, f"s_ref failed on {d.s}: {ref.failure_reason}"
        s_ref = ref.s_ref
        p_use = normalize_motion_pairs(p64_b, s_ref).pairs
        ev = estimate_pair_scales_mode(p_use, X0_t0, d.ss, mode=mode, s_ref=s_ref, lidar_min_baseline_m=lidar_min_bl)

    part, _ = exact_within_dp_partition_with_ev(
        p_use, ev, n_frames, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True
    )
    mask = ev.valid & (part.groups(p_use) >= 0)
    fit, _, _, _, _ = w.model(p_use, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    return {
        "beta": beta,
        "s_ref": s_ref,
        "tb_norm": p_use.tb,
        "valid_mask": ev.valid,
        "n_valid": int(np.sum(ev.valid)),
        "K": len(part.intervals),
        "boundaries": part.boundaries,
        "part": part,
        "alpha": np.asarray(fit.scales, dtype=np.float64),
        "s_raw": np.asarray(fit.scales, dtype=np.float64) * s_ref,
        "X_he": fit.T_camera_lidar,
        "samples_raw": samples_raw,
    }


def run_surface_dt_from_he(d, seq: str, res_he: dict, beta: float, images_2d_raw, tracks_raw, T_glim, dt_frames, K_mat):
    s_ref = res_he["s_ref"]
    # Scale raw COLMAP by beta (simulating arbitrary gauge), then normalize in-memory by s_ref
    imgs_b = {k: {**v, "t_cw": v["t_cw"] * beta} for k, v in images_2d_raw.items()}
    trks_b = [replace(tr, xyz=tr.xyz * beta) for tr in tracks_raw]
    norm_scene = normalize_colmap_images_and_tracks(imgs_b, trks_b, s_ref)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"

    items = []
    for k, (a, b) in enumerate(res_he["part"].intervals):
        alpha_k = float(res_he["alpha"][k])
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            it = extract_window_with_poses(
                k, max(sa, smid - 40), min(sb, smid + 41), alpha_k, d, T_glim,
                lidar_dir, norm_scene.images_2d, norm_scene.tracks,
            )
            if it is not None:
                items.append(it)
    attach_anchor_raw_trees(seq, items)
    attach_sfm_normals(items)
    pts_concat = np.vstack([it["sfm_c"] for it in items])
    X_pre, _ = estimate_ground_offset_prealign(res_he["X_he"], items)
    X_c3, dg = solve_p2plane_twostage_degguard(
        X_pre, items, eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True, legacy_c3_fine_match=True
    )
    if dg["degenerate"]:
        X_dt, _ = solve_dt_rfixed(X_c3, dt_frames, K_mat, oob_penalty=True)
    else:
        X_dt, _ = solve_dt_refine_v2(X_c3, dt_frames, K_mat, rot_prior_deg=None, oob_penalty=True)
    return pts_concat, X_c3, X_dt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--gauge-seqs", nargs="+", default=["01", "04", "07", "08"])
    parser.add_argument("--e2e-seqs", nargs="+", default=["04", "07"])
    parser.add_argument("--out", type=Path, default=ROOT / "results/sfm_metric_normalization_20261222")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bundles = {s: load_bundle(s) for s in sorted(set(args.all_seqs) | set(args.gauge_seqs))}

    # 1. s_ref baseline sensitivity (0.2, 0.5, 1.0 m) across all 11 sequences
    sens_rows = []
    for s in args.all_seqs:
        p64 = bundles[s].pairs["64"]
        for bl in (0.2, 0.5, 1.0):
            r = estimate_reference_scale(p64, lidar_min_baseline_m=bl)
            sens_rows.append({
                "seq": s,
                "lidar_min_baseline_m": bl,
                "valid": r.valid,
                "failure_reason": r.failure_reason or "",
                "s_ref": round(r.s_ref, 6) if r.valid else np.nan,
                "n_candidate": r.n_candidate_pairs,
                "n_valid": r.n_valid_pairs,
                "n_rejected": r.n_rejected_pairs,
                "ratio_mad": round(r.ratio_mad, 6) if r.valid else np.nan,
                "ratio_p05": round(r.ratio_p05, 6) if r.valid else np.nan,
                "ratio_p95": round(r.ratio_p95, 6) if r.valid else np.nan,
            })
    with (out_dir / "s_ref_sensitivity.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        wr.writeheader()
        wr.writerows(sens_rows)
    print("[1/3] Saved s_ref_sensitivity.csv", flush=True)

    # 2. N0 vs N1 equivalence at beta=1.0 and 2.0 + N0 beta sensitivity
    eq_report = {}
    for s in args.gauge_seqs:
        eq_report[s] = {}
        for beta in (1.0, 2.0):
            r0 = run_he_mode(bundles[s], "N0_LEGACY", beta=beta)
            r1 = run_he_mode(bundles[s], "N1_EQUIVALENT", beta=beta)
            dt_m = float(np.linalg.norm(r0["X_he"][:3, 3] - r1["X_he"][:3, 3]))
            dr_d = float(np.degrees(Rotation.from_matrix(r0["X_he"][:3, :3].T @ r1["X_he"][:3, :3]).magnitude()))
            eq_report[s][f"beta_{beta}"] = {
                "mask_exact": bool(np.array_equal(r0["valid_mask"], r1["valid_mask"])),
                "boundaries_exact": bool(r0["boundaries"] == r1["boundaries"]),
                "s_raw_max_rel_diff": float(np.max(np.abs(r0["s_raw"] - r1["s_raw"]) / np.maximum(np.abs(r0["s_raw"]), 1e-12))),
                "he_t_diff_m": dt_m,
                "he_r_diff_deg": dr_d,
                "n0_valid": r0["n_valid"],
                "n0_K": r0["K"],
            }
            print(f"  [N0==N1 seq {s} beta={beta}] mask={eq_report[s][f'beta_{beta}']['mask_exact']} "
                  f"bnd={eq_report[s][f'beta_{beta}']['boundaries_exact']} dt={dt_m:.2e}m dr={dr_d:.2e}deg "
                  f"(N0 valid={r0['n_valid']} K={r0['K']})", flush=True)

    # 3. Full gauge invariance sweep across beta in BETAS for N2, N3, N4 (+ N0 drift record)
    gi_report = {}
    for s in args.gauge_seqs:
        gi_report[s] = {}
        for mode in ("N0_LEGACY", "N2_METRIC", "N3_METRIC_RELATIVE", "N4_LIDAR_BASELINE"):
            runs = []
            errors_by_beta = {}
            for b in BETAS:
                try:
                    runs.append(run_he_mode(bundles[s], mode, beta=b))
                except ValueError as exc:
                    if mode == "N0_LEGACY":
                        errors_by_beta[str(b)] = str(exc)
                        runs.append(None)
                    else:
                        raise
            ref1 = [r for r in runs if r is not None and r["beta"] == 1.0][0]
            max_sref_rel = max_tb = max_alpha = max_dt = max_dr = 0.0
            all_mask_ok = all_bnd_ok = True
            n_valid_list = []
            k_list = []
            for b, r in zip(BETAS, runs):
                if r is None:
                    n_valid_list.append(0)
                    k_list.append(None)
                    all_mask_ok = False
                    all_bnd_ok = False
                    continue
                n_valid_list.append(r["n_valid"])
                k_list.append(r["K"])
                if mode != "N0_LEGACY":
                    max_sref_rel = max(max_sref_rel, float(abs(r["s_ref"] * r["beta"] - ref1["s_ref"]) / ref1["s_ref"]))
                    max_tb = max(max_tb, float(np.max(np.abs(r["tb_norm"] - ref1["tb_norm"]))))
                all_mask_ok = all_mask_ok and bool(np.array_equal(r["valid_mask"], ref1["valid_mask"]))
                all_bnd_ok = all_bnd_ok and bool(r["boundaries"] == ref1["boundaries"])
                if r["boundaries"] == ref1["boundaries"]:
                    max_alpha = max(max_alpha, float(np.max(np.abs(r["alpha"] - ref1["alpha"]))))
                max_dt = max(max_dt, float(np.linalg.norm(r["X_he"][:3, 3] - ref1["X_he"][:3, 3])))
                max_dr = max(max_dr, float(np.degrees(Rotation.from_matrix(r["X_he"][:3, :3].T @ ref1["X_he"][:3, :3]).magnitude())))
            passed = (mode != "N0_LEGACY") and all_mask_ok and all_bnd_ok and (max_dt < 1e-5) and (max_dr < 1e-5)
            gi_report[s][mode] = {
                "passed": passed,
                "mask_exact_all_beta": all_mask_ok,
                "boundaries_exact_all_beta": all_bnd_ok,
                "max_sref_beta_rel_err": max_sref_rel,
                "max_tb_norm_abs_err": max_tb,
                "max_alpha_abs_err": max_alpha,
                "max_he_t_diff_m": max_dt,
                "max_he_r_diff_deg": max_dr,
                "n_valid_by_beta": dict(zip([str(b) for b in BETAS], n_valid_list)),
                "K_by_beta": dict(zip([str(b) for b in BETAS], k_list)),
                "errors_by_beta": errors_by_beta,
            }
            print(f"  [GI seq {s} {mode:18s}] pass={str(passed):5s} mask={all_mask_ok} bnd={all_bnd_ok} "
                  f"max_dt={max_dt:.2e}m max_dr={max_dr:.2e}deg K={set(k_list)} errs={list(errors_by_beta.keys())}", flush=True)

    # 4. End-to-end Surface C3 + R3 DT gauge invariance check on 04 and 07 (beta=0.1, 1.0, 10.0)
    e2e_report = {}
    for s in args.e2e_seqs:
        e2e_report[s] = {}
        d = bundles[s]
        sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{s}_ov5/sparse/0")
        imgs_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
        trks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
        T_glim = load_glim_se3(Path(G64_PATTERN.format(seq=s)).expanduser().resolve())
        lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{s}/velodyne"
        img_dir = KITTI / f"data_odometry_color/sequences/{s}/image_2"
        K_mat = load_kitti_K2(s)
        dt_frames, _ = extract_dt_frames_angular(len(d.ids), lidar_dir, img_dir, n_keyframes=24, max_adj_deg=1.5)
        for mode in ("N2_METRIC", "N3_METRIC_RELATIVE", "N4_LIDAR_BASELINE"):
            ref_pts = ref_c3 = ref_dt = None
            max_pts = max_c3_t = max_c3_r = max_dt_t = max_dt_r = 0.0
            for beta in (0.1, 1.0, 10.0):
                rhe = run_he_mode(d, mode, beta=beta)
                pts, Xc3, Xdt = run_surface_dt_from_he(d, s, rhe, beta, imgs_raw, trks_raw, T_glim, dt_frames, K_mat)
                if beta == 0.1:
                    ref_pts, ref_c3, ref_dt = pts, Xc3, Xdt
                else:
                    max_pts = max(max_pts, float(np.max(np.abs(pts - ref_pts))) if pts.shape == ref_pts.shape else float("inf"))
                    max_c3_t = max(max_c3_t, float(np.linalg.norm(Xc3[:3, 3] - ref_c3[:3, 3])))
                    max_c3_r = max(max_c3_r, float(np.degrees(Rotation.from_matrix(Xc3[:3, :3].T @ ref_c3[:3, :3]).magnitude())))
                    max_dt_t = max(max_dt_t, float(np.linalg.norm(Xdt[:3, 3] - ref_dt[:3, 3])))
                    max_dt_r = max(max_dt_r, float(np.degrees(Rotation.from_matrix(Xdt[:3, :3].T @ ref_dt[:3, :3]).magnitude())))
            e2e_report[s][mode] = {
                "max_surface_pts_diff_m": max_pts,
                "max_c3_t_diff_m": max_c3_t,
                "max_c3_r_diff_deg": max_c3_r,
                "max_dt_t_diff_m": max_dt_t,
                "max_dt_r_diff_deg": max_dt_r,
            }
            print(f"  [E2E GI seq {s} {mode:18s}] pts={max_pts:.2e}m C3_dt={max_c3_t:.2e}m "
                  f"DT_dt={max_dt_t:.2e}m DT_dr={max_dt_r:.2e}deg", flush=True)

    report = {
        "git_commit": get_git_commit(),
        "betas": BETAS,
        "n0_vs_n1_equivalence": eq_report,
        "he_gauge_invariance": gi_report,
        "e2e_surface_dt_gauge_invariance": e2e_report,
    }
    out_json = out_dir / "gauge_invariance_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[3/3] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
