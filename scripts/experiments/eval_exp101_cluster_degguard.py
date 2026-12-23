#!/usr/bin/env python3
"""SPADE-EXP-101 Evaluation: Cluster-Aware Surface Observability Guard.

Phase 1: KITTI 01, 04, 06, 07 x (B0, B1, B2, B3) with Always 6-DoF DT refinement.
Phase 2 (conditional): Run remaining 7 sequences (00, 02, 03, 05, 08, 09, 10) for
B0 + 1 winning candidate ONLY if Phase 1 objectively improves Seq 04 while keeping
01 divergence prevented and 06, 07 healthy without excessive normal-DoF loss.

Strictly does NOT modify any existing solver, threshold, or prior result directory.
GT is used strictly for post-hoc evaluation (100% GT-free grouping & optimization).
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
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import eval_degguard_consistency as dg_mod
import run_scale_weighting_final as w
from diagnose_surface_c3_failure import extract_window_with_meta
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import get_git_commit
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_normal_c2f_calib import attach_sfm_normals
from eval_p1_ablation_all11 import extract_dt_frames_angular, pack_eval
from exp101_cluster_guard import (
    ALL_MODES,
    CLUSTER_CENTROID_M,
    CLUSTER_NORM_DEG,
    CLUSTER_OFFSET_M,
    DEFAULT_EIG_THRESH,
    DEFAULT_F_SCALE,
    DEFAULT_RCOND,
    DEFAULT_ROT_EIG_THRESH,
    build_window_plane_groups,
    solve_p2plane_cluster_degguard,
)
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.metric_normalization import (
    estimate_pair_scales_mode,
    estimate_reference_scale,
    exact_within_dp_partition_with_ev,
    normalize_colmap_images_and_tracks,
    normalize_motion_pairs,
)

ALL_SEQS = dg_mod.ALL_SEQS
PHASE1_SEQS = dg_mod.PHASE1_SEQS
REMAINING_SEQS = tuple(s for s in ALL_SEQS if s not in PHASE1_SEQS)
EXP098_CSV = ROOT / "results/dt_decoupling_rotation_coupling_20261223/dt_mode_ablation_per_seq.csv"
DEFAULT_OUT = ROOT / "results/cluster_aware_degguard_20261223"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames)
        wr.writeheader()
        wr.writerows(rows)


def _load_exp098_a2() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    if not EXP098_CSV.is_file():
        return out
    with EXP098_CSV.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("condition") == "A2":
                out[r["seq"]] = {
                    "c3_t_cm": float(r["c3_t_cm"]),
                    "c3_r_deg": float(r["c3_r_deg"]),
                    "dt_t_cm": float(r["dt_t_cm"]),
                    "dt_r_deg": float(r["dt_r_deg"]),
                }
    return out


def prepare_seq_bundle_exp101(seq: str) -> dict[str, Any]:
    """Identical math to eval_degguard_consistency.prepare_seq_bundle, plus plane_voxel_id & T_glim."""
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=G64_PATTERN,
        only64=True, allow_clock_difference=True, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64_raw = d.pairs["64"]
    n_frames = len(d.ids)
    max_k_cap = max(12, n_frames // 100)

    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0

    ref = estimate_reference_scale(p64_raw, lidar_min_baseline_m=0.5)
    assert ref.valid, f"s_ref failed on {seq}: {ref.failure_reason}"
    p64_metric = normalize_motion_pairs(p64_raw, ref.s_ref).pairs

    ev = estimate_pair_scales_mode(
        p64_metric, X0_t0, d.ss, mode="N3_METRIC_RELATIVE", s_ref=ref.s_ref, lidar_min_baseline_m=0.5
    )
    part, _ = exact_within_dp_partition_with_ev(
        p64_metric, ev, n_frames, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True
    )
    mask = ev.valid & (part.groups(p64_metric) >= 0)
    fit, _, _, _, _ = w.model(p64_metric, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    X_he = fit.T_camera_lidar
    alpha_k = np.asarray(fit.scales, dtype=np.float64)

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    norm_scene = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, ref.s_ref)
    T_glim = load_glim_se3(Path(G64_PATTERN.format(seq=seq)).expanduser().resolve())
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"
    K_mat = load_kitti_K2(seq)

    items = []
    empty_tri: dict[int, float] = {}
    for k, (a, b) in enumerate(part.intervals):
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            it = extract_window_with_meta(
                k, max(sa, smid - 40), min(sb, smid + 41), float(alpha_k[k]), d, T_glim,
                lidar_dir, norm_scene.images_2d, norm_scene.tracks, empty_tri,
            )
            if it is not None:
                items.append(it)
    attach_anchor_raw_trees(seq, items)
    attach_sfm_normals(items)

    X_pre, gnd_diag = estimate_ground_offset_prealign(X_he, items)
    dt_frames, _ = extract_dt_frames_angular(n_frames, lidar_dir, img_dir, n_keyframes=24, max_adj_deg=1.5)
    return {
        "seq": seq, "s_ref": float(ref.s_ref), "K_seg": len(part.intervals),
        "X_gt": d.xgt, "X_he": X_he, "X_pre": X_pre, "gnd_diag": gnd_diag,
        "items": items, "dt_frames": dt_frames, "K_mat": K_mat, "T_glim": T_glim,
    }


def _evaluate_phase1_gate(
    cal_rows: list[dict[str, Any]],
) -> tuple[bool, str | None, dict[str, dict[str, Any]]]:
    """Objective Phase 1 -> Phase 2 criterion (Section 5)."""
    by = {(r["seq"], r["mode"]): r for r in cal_rows}
    checks: dict[str, dict[str, Any]] = {}
    passing: list[tuple[float, int, str]] = []
    tie_pref = {"B2": 0, "B1": 1, "B3": 2}

    for m in ("B1", "B2", "B3"):
        r04_b0, r04 = by[("04", "B0")], by[("04", m)]
        r01_b0, r01 = by[("01", "B0")], by[("01", m)]
        r06_b0, r06 = by[("06", "B0")], by[("06", m)]
        r07_b0, r07 = by[("07", "B0")], by[("07", m)]

        imp_04_c3 = (r04["c3_t_cm"] - r04_b0["c3_t_cm"]) < -1.0
        imp_04_dt = (r04["dt_t_cm"] - r04_b0["dt_t_cm"]) < -1.0
        improves_04 = bool(imp_04_c3 or imp_04_dt)
        keeps_01_safe = bool((r01["c3_t_cm"] < 30.0) and (r01["dt_t_cm"] < 15.0))
        keeps_06_healthy = bool((r06["c3_t_cm"] <= r06_b0["c3_t_cm"] + 2.0) and (r06["dt_t_cm"] <= r06_b0["dt_t_cm"] + 1.5))
        keeps_07_healthy = bool((r07["c3_t_cm"] <= r07_b0["c3_t_cm"] + 2.0) and (r07["dt_t_cm"] <= r07_b0["dt_t_cm"] + 1.5))
        dof_06_ok = bool(r06["c3_obs_dim"] >= 2)
        dof_07_ok = bool(r07["c3_obs_dim"] >= 2)

        passed = improves_04 and keeps_01_safe and keeps_06_healthy and keeps_07_healthy and dof_06_ok and dof_07_ok
        checks[m] = {
            "passed": passed,
            "improves_04": improves_04,
            "d_c3_04_cm": round(r04["c3_t_cm"] - r04_b0["c3_t_cm"], 2),
            "d_dt_04_cm": round(r04["dt_t_cm"] - r04_b0["dt_t_cm"], 2),
            "keeps_01_safe": keeps_01_safe,
            "c3_01_cm": r01["c3_t_cm"],
            "dt_01_cm": r01["dt_t_cm"],
            "keeps_06_healthy": keeps_06_healthy,
            "keeps_07_healthy": keeps_07_healthy,
            "dof_06_ok": dof_06_ok,
            "dof_07_ok": dof_07_ok,
            "c3_obs_dim_06": int(r06["c3_obs_dim"]),
            "c3_obs_dim_07": int(r07["c3_obs_dim"]),
        }
        if passed:
            passing.append((float(r04["dt_t_cm"]), tie_pref[m], m))

    if not passing:
        return False, None, checks
    passing.sort()
    return True, passing[0][2], checks


def _compute_summaries_and_paired(
    cal_rows: list[dict[str, Any]],
    modes_run: list[str],
    subsets: dict[str, list[str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    by = {(r["mode"], r["seq"]): r for r in cal_rows}
    subset_summary: dict[str, Any] = {}
    paired_rows: list[dict[str, Any]] = []

    for sname, sseqs in subsets.items():
        avail_modes = [m for m in modes_run if all((m, s) in by for s in sseqs)]
        if not sseqs or not avail_modes:
            continue
        subset_summary[sname] = {}
        for m in avail_modes:
            c3_t = np.array([by[(m, s)]["c3_t_cm"] for s in sseqs], dtype=np.float64)
            c3_r = np.array([by[(m, s)]["c3_r_deg"] for s in sseqs], dtype=np.float64)
            dt_t = np.array([by[(m, s)]["dt_t_cm"] for s in sseqs], dtype=np.float64)
            dt_r = np.array([by[(m, s)]["dt_r_deg"] for s in sseqs], dtype=np.float64)
            obs_f = np.array([by[(m, s)]["c3_obs_dim"] for s in sseqs], dtype=np.float64)
            subset_summary[sname][m] = {
                "n_seqs": len(sseqs),
                "c3_t_mean_cm": round(float(np.mean(c3_t)), 2),
                "c3_t_med_cm": round(float(np.median(c3_t)), 2),
                "c3_r_mean_deg": round(float(np.mean(c3_r)), 3),
                "dt_t_mean_cm": round(float(np.mean(dt_t)), 2),
                "dt_t_med_cm": round(float(np.median(dt_t)), 2),
                "dt_r_mean_deg": round(float(np.mean(dt_r)), 3),
                "dt_r_med_deg": round(float(np.median(dt_r)), 3),
                "obs_dim_mean": round(float(np.mean(obs_f)), 2),
                "lt5": f"{int(np.sum(dt_t < 5.0))}/{len(sseqs)}",
                "lt10": f"{int(np.sum(dt_t < 10.0))}/{len(sseqs)}",
            }
            if m != "B0" and "B0" in avail_modes:
                for stg, tkey, rkey in [("C3", "c3_t_cm", "c3_r_deg"), ("DT", "dt_t_cm", "dt_r_deg")]:
                    t0 = np.array([by[("B0", s)][tkey] for s in sseqs], dtype=np.float64)
                    t1 = np.array([by[(m, s)][tkey] for s in sseqs], dtype=np.float64)
                    r0 = np.array([by[("B0", s)][rkey] for s in sseqs], dtype=np.float64)
                    r1 = np.array([by[(m, s)][rkey] for s in sseqs], dtype=np.float64)
                    diff = t1 - t0
                    paired_rows.append({
                        "subset": sname,
                        "n_seqs": len(sseqs),
                        "stage": stg,
                        "compare": f"B0->{m}",
                        "dt_mean_cm": round(float(np.mean(diff)), 3),
                        "dt_med_cm": round(float(np.median(diff)), 3),
                        "dr_mean_deg": round(float(np.mean(r1 - r0)), 4),
                        "imp": int(np.sum(diff < -0.05)),
                        "deg": int(np.sum(diff > 0.05)),
                        "same": int(np.sum(np.abs(diff) <= 0.05)),
                    })
    return subset_summary, paired_rows


def _run_sequence(
    seq: str,
    modes: tuple[str, ...],
    phase_tag: str,
    exp098_a2: dict[str, dict[str, float]],
    inv_rows: list[dict[str, Any]],
    dir_rows: list[dict[str, Any]],
    trace_rows: list[dict[str, Any]],
    cal_rows: list[dict[str, Any]],
    cluster_summaries: dict[str, Any],
    b0_regression: dict[str, Any],
) -> None:
    t0 = time.time()
    b = prepare_seq_bundle_exp101(seq)
    gp = build_window_plane_groups(b["items"], T_glim=b["T_glim"])
    cluster_summaries[seq] = gp["summary"]
    for pr in gp["plane_records"]:
        inv_rows.append({"seq": seq, "phase": phase_tag, **pr})

    e_he = pack_eval(b["X_he"], b["X_gt"])
    e_pre = pack_eval(b["X_pre"], b["X_gt"])

    cs = gp["summary"]
    g_sem = cs["by_semantic_group"]
    print(
        f"[{phase_tag} seq {seq}] win={cs['n_windows']} planes={cs['n_planes_total']} "
        f"B1={cs['n_b1_voxel_groups']} B2_xw={cs['n_b2_xwin_clusters']} (within={cs['n_b2_within_clusters']}) "
        f"B3={cs['n_b3_window_groups']} mixed={cs['n_mixed_label_clusters_xwin']} "
        f"gnd_1cl={cs['ground_merged_single_cluster']} "
        f"[G:{g_sem['Ground']['n_b2_xwin']} WX:{g_sem['Wall_X']['n_b2_xwin']} WY:{g_sem['Wall_Y']['n_b2_xwin']}]",
        flush=True,
    )

    for mode in modes:
        X_c3, c3_dg, irows, drows = solve_p2plane_cluster_degguard(
            b["X_pre"], b["items"], gp, mode=mode, X_gt=b["X_gt"],
            f_scale=DEFAULT_F_SCALE, eig_thresh=DEFAULT_EIG_THRESH,
            rot_eig_thresh=DEFAULT_ROT_EIG_THRESH, use_schur_deg=True,
            legacy_c3_fine_match=True, rcond=DEFAULT_RCOND,
        )
        for r in irows:
            trace_rows.append({"seq": seq, "phase": phase_tag, **r})
        for r in drows:
            dir_rows.append({"seq": seq, "phase": phase_tag, **r})

        # Always 6-DoF DT refinement (EXP-098 A2 protocol)
        X_dt, dt_dg = dg_mod._run_dt_with_nfev(X_c3, b["dt_frames"], b["K_mat"], "6dof")
        ec3 = pack_eval(X_c3, b["X_gt"])
        edt = pack_eval(X_dt, b["X_gt"])

        if mode == "B0" and seq in exp098_a2:
            ref = exp098_a2[seq]
            dc3 = ec3["t_cm"] - ref["c3_t_cm"]
            ddt = edt["t_cm"] - ref["dt_t_cm"]
            b0_regression[seq] = {
                "b0_c3_t_cm": ec3["t_cm"], "exp098_a2_c3_t_cm": ref["c3_t_cm"], "diff_c3_cm": round(dc3, 3),
                "b0_dt_t_cm": edt["t_cm"], "exp098_a2_dt_t_cm": ref["dt_t_cm"], "diff_dt_cm": round(ddt, 3),
                "c3_pass": abs(dc3) <= 0.05,
                "dt_pass": abs(ddt) <= 0.15,
            }
            if abs(dc3) > 0.05:
                print(f"  [WARN] seq {seq} B0 C3={ec3['t_cm']:.2f} vs EXP-098 A2={ref['c3_t_cm']:.2f} (diff={dc3:+.2f}cm)", flush=True)
            if abs(ddt) > 0.15:
                print(f"  [WARN] seq {seq} B0 DT={edt['t_cm']:.2f} vs EXP-098 A2={ref['dt_t_cm']:.2f} (diff={ddt:+.2f}cm)", flush=True)

        obs_by_iter = [int(r["obs_dim"]) for r in irows]
        dof_by_iter = [int(r["opt_dof"]) for r in irows]
        cal_rows.append({
            "phase": phase_tag,
            "seq": seq,
            "mode": mode,
            "s_ref": round(b["s_ref"], 6),
            "K_seg": b["K_seg"],
            "n_win": cs["n_windows"],
            "he_t_cm": e_he["t_cm"], "he_r_deg": e_he["r_deg"],
            "pre_t_cm": e_pre["t_cm"], "pre_r_deg": e_pre["r_deg"],
            "c3_t_cm": ec3["t_cm"], "c3_tx_cm": ec3["xyz_cm"][0], "c3_ty_cm": ec3["xyz_cm"][1], "c3_tz_cm": ec3["xyz_cm"][2],
            "c3_r_deg": ec3["r_deg"],
            "c3_status": c3_dg["status"],
            "c3_deg": bool(c3_dg["degenerate"]),
            "c3_obs_dim": int(c3_dg["obs_dim"]),
            "c3_obs_dim_d1": int(c3_dg.get("obs_dim_d1", c3_dg["obs_dim"])),
            "c3_obs_dim_htt_loo": int(c3_dg.get("obs_dim_htt_loo", 0)),
            "c3_opt_dof": int(c3_dg.get("opt_dof", 0)),
            "c3_target_matrix": c3_dg.get("target_matrix", ""),
            "c3_subspace_min_loo": c3_dg.get("subspace_min_loo"),
            "c3_n_total": int(c3_dg["n_total"]),
            "c3_n_loo_groups": int(c3_dg.get("n_loo_groups", 0)),
            "obs_dim_trace": ";".join(str(v) for v in obs_by_iter),
            "opt_dof_trace": ";".join(str(v) for v in dof_by_iter),
            "dt_mode": "6dof",
            "dt_t_cm": edt["t_cm"], "dt_tx_cm": edt["xyz_cm"][0], "dt_ty_cm": edt["xyz_cm"][1], "dt_tz_cm": edt["xyz_cm"][2],
            "dt_r_deg": edt["r_deg"],
            "dt_opt_ok": bool(dt_dg.get("opt_success", False)),
            "dt_nfev": int(dt_dg.get("dt_nfev_total", 0)),
            "dt_med_px": dt_dg.get("med_dt_px"),
            "dt_oob_ratio": dt_dg.get("oob_ratio"),
        })
        print(
            f"  [{seq} {mode}] C3={ec3['t_cm']:6.2f}/{ec3['r_deg']:.3f}d "
            f"(obs={c3_dg['obs_dim']}, dof={c3_dg.get('opt_dof',0)}, trace={obs_by_iter}, "
            f"st={c3_dg['status'][:7]}, minLOO={c3_dg.get('subspace_min_loo')}) "
            f"| DT(6dof)={edt['t_cm']:6.2f}/{edt['r_deg']:.3f}d nfev={dt_dg['dt_nfev_total']:3d}",
            flush=True,
        )
    print(f"  -> seq {seq} done in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-phase2", action="store_true")
    parser.add_argument("--force-phase2-mode", choices=["B1", "B2", "B3"], default=None)
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    exp098_a2 = _load_exp098_a2()

    inv_rows: list[dict[str, Any]] = []
    dir_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    cluster_summaries: dict[str, Any] = {}
    b0_regression: dict[str, Any] = {}

    print("=== SPADE-EXP-101 PHASE 1: KITTI 01, 04, 06, 07 x (B0, B1, B2, B3) ===", flush=True)
    for seq in PHASE1_SEQS:
        _run_sequence(
            seq, ALL_MODES, "phase1", exp098_a2,
            inv_rows, dir_rows, trace_rows, cal_rows, cluster_summaries, b0_regression,
        )

    # Print Seq 04 Coarse_it0 comparison
    print("\n=== SEQ 04 Coarse_it0 COMPARISON ===", flush=True)
    for m in ALL_MODES:
        tr = [r for r in trace_rows if r["seq"] == "04" and r["mode"] == m and r["iter"] == 0]
        dr = [r for r in dir_rows if r["seq"] == "04" and r["mode"] == m and r["iter"] == 0 and r["matrix"] == "H_tt"]
        if tr:
            r = tr[0]
            print(
                f"  {m}: target={r['target_matrix']} n_grp={r['n_loo_groups']} "
                f"lam_min={r['htt_eig0']:.4f} obs_dim={r['obs_dim']} opt_dof={r['opt_dof']} "
                f"dtz={r['acc_dtz_cm']:+.2f}cm sub_min_loo={r['subspace_min_loo']} "
                f"L2={r['t_l2_cm']:.2f}cm"
            )
            for d in dr:
                print(
                    f"      dir{d['dir_idx']} v=[{d['vec_x']:+.3f},{d['vec_y']:+.3f},{d['vec_z']:+.3f}] "
                    f"lam={d['lambda_j']:.4f} I_loo={d['I_loo_j']:.4f} dom={d['dominance_htt']:.3f} "
                    f"N_eff={d['N_eff_htt']:.2f} ret={d['retained_active']}"
                )

    # Check Phase 2 gate
    gate_passed, winner_mode, gate_checks = _evaluate_phase1_gate(cal_rows)
    if args.force_phase2_mode is not None:
        run_phase2 = True
        p2_mode = args.force_phase2_mode
        p2_reason = f"forced via --force-phase2-mode={p2_mode}"
    elif args.skip_phase2:
        run_phase2 = False
        p2_mode = None
        p2_reason = "skipped via --skip-phase2"
    elif gate_passed and winner_mode is not None:
        run_phase2 = True
        p2_mode = winner_mode
        p2_reason = f"Phase 1 gate PASSED; selected {p2_mode}"
    else:
        run_phase2 = False
        p2_mode = None
        p2_reason = "Phase 1 gate NOT MET (no candidate improved Seq 04 while keeping 01 safe and 06/07 healthy without DoF loss)"

    print(f"\n=== PHASE 2 DECISION: run={run_phase2} mode={p2_mode} ({p2_reason}) ===", flush=True)
    for m, ck in gate_checks.items():
        print(f"  Gate {m}: {ck}", flush=True)

    if run_phase2 and p2_mode is not None:
        print(f"\n=== SPADE-EXP-101 PHASE 2: Remaining 7 seqs x (B0, {p2_mode}) ===", flush=True)
        for seq in REMAINING_SEQS:
            _run_sequence(
                seq, ("B0", p2_mode), "phase2", exp098_a2,
                inv_rows, dir_rows, trace_rows, cal_rows, cluster_summaries, b0_regression,
            )

    subsets = {
        "Phase1_4": list(PHASE1_SEQS),
        "All_11": list(ALL_SEQS),
        "NonHwy_10": [s for s in ALL_SEQS if s != "01"],
        "Normal_9": [s for s in ALL_SEQS if s not in ("01", "04")],
        "Remaining_7": list(REMAINING_SEQS),
    }
    subset_summary, paired_rows = _compute_summaries_and_paired(cal_rows, list(ALL_MODES), subsets)

    # Save strictly required 6 output files
    _write_csv(out_dir / "cluster_inventory.csv", inv_rows)
    _write_csv(out_dir / "directional_information.csv", dir_rows)
    _write_csv(out_dir / "loo_iteration_trace.csv", trace_rows)
    _write_csv(out_dir / "calibration_per_condition.csv", cal_rows)
    _write_csv(out_dir / "paired_comparison.csv", paired_rows)

    summary_json = {
        "git_commit": get_git_commit(),
        "gt_free_grouping": True,
        "uses_glim64_world_transform": True,
        "cluster_thresholds": {
            "norm_deg": CLUSTER_NORM_DEG,
            "offset_m": CLUSTER_OFFSET_M,
            "centroid_m": CLUSTER_CENTROID_M,
        },
        "solver_params": {
            "f_scale": DEFAULT_F_SCALE,
            "c_scale": DEFAULT_F_SCALE,
            "eig_thresh": DEFAULT_EIG_THRESH,
            "rot_eig_thresh": DEFAULT_ROT_EIG_THRESH,
            "rcond": DEFAULT_RCOND,
            "dt_mode": "always_6dof_solve_dt_refine_v2_oob",
        },
        "phase2": {
            "ran": run_phase2,
            "selected_mode": p2_mode,
            "reason": p2_reason,
            "gate_checks": gate_checks,
        },
        "b0_regression_vs_exp098_a2": b0_regression,
        "cluster_summaries": cluster_summaries,
        "subset_summary": subset_summary,
        "paired_comparison": paired_rows,
        "per_condition": cal_rows,
    }
    (out_dir / "exp101_summary.json").write_text(
        json.dumps(summary_json, indent=2, default=_json_default),
        encoding="utf-8",
    )

    print("\n=== SUBSET SUMMARY ===", flush=True)
    for sname in ("Phase1_4", "All_11", "NonHwy_10", "Normal_9", "Remaining_7"):
        if sname not in subset_summary:
            continue
        print(f"\n--- {sname} ---")
        for m, st in subset_summary[sname].items():
            print(
                f"  {m}: C3={st['c3_t_mean_cm']:6.2f}/{st['c3_t_med_cm']:5.2f}cm ({st['c3_r_mean_deg']:.3f}d) "
                f"| DT={st['dt_t_mean_cm']:6.2f}/{st['dt_t_med_cm']:5.2f}cm ({st['dt_r_mean_deg']:.3f}d) "
                f"obs={st['obs_dim_mean']:.2f} <5={st['lt5']} <10={st['lt10']}"
            )
    print(f"\nSaved all 6 outputs -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
