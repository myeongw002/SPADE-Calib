#!/usr/bin/env python3
"""Phase 1 Reconstruction & Calibration Evaluation across KITTI 00-10.

Evaluates ALL EXP-100 (P0, P0R, P1..P5) and EXP-102 (V0..V3) reconstructions with:
  1. Fresh local PCA & normal transitions (P->P, P->NP, NP->P, NP->NP, Jaccard, theta diff)
  2. Fixed Coarse_it0 plane residuals (Ground, Wall_X, Wall_Y) reporting BOTH
     point-level medians AND cluster/window-level medians + N_eff (Kish)
  3. Full re-matching calibration: HE -> GndPre -> C3 (D1) -> Always 6-DoF DT (EXP-098 A2)

Outputs:
  - results/exp100_102_all11_20261223/pca_normal_transition_all11.csv
  - results/exp100_102_all11_20261223/plane_residual_fixed_all11.csv
  - results/exp100_102_all11_20261223/calibration_all11.csv
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import concurrent.futures as cf
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from analyze_exp100_pca_and_calib import K_NN, MAX_PLANARITY, MAX_RAD, MIN_L1, compute_local_pca
from eval_c3_degguard_all11 import solve_p2plane_twostage_degguard
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_p1_ablation_all11 import pack_eval, solve_dt_refine_v2
from exp_all11_common import (
    ALL_SEQS,
    DEFAULT_ALL11_CACHE,
    RESULTS_PHASE1,
    build_surface_items_for_cond,
    compute_fixed_corr_residuals_with_clusters,
    load_base_seq,
    write_csv,
)


def _load_cond_windows(
    cache_dir: Path,
    seq: str,
    base_windows: list[dict[str, Any]],
) -> list[tuple[str, str, list[dict[str, np.ndarray]]]]:
    out: list[tuple[str, str, list[dict[str, np.ndarray]]]] = []
    p0_wins = [
        {"sfm_c": w["sfm_c_p0"], "ok": np.ones(len(w["sfm_c_p0"]), dtype=bool)}
        for w in base_windows
    ]

    # EXP-100
    p100 = cache_dir / f"seq_{seq}_exp100_recon.npz"
    if p100.is_file():
        d = np.load(p100, allow_pickle=False)
        out.append(("EXP100", "P0", p0_wins))
        for cond in ("P0R", "P1", "P2", "P3", "P4", "P5"):
            if f"win_0_sfm_c_{cond}" not in d.files:
                continue
            wins = []
            for wi in range(len(base_windows)):
                pts = np.asarray(d[f"win_{wi}_sfm_c_{cond}"], dtype=np.float64)
                ok = np.asarray(d[f"win_{wi}_ok_{cond}"], dtype=bool) & np.all(np.isfinite(pts), axis=1)
                wins.append({"sfm_c": pts, "ok": ok})
            out.append(("EXP100", cond, wins))

    # EXP-102
    p102 = cache_dir / f"seq_{seq}_exp102_ba.npz"
    if p102.is_file():
        d = np.load(p102, allow_pickle=False)
        out.append(("EXP102", "V0", p0_wins))
        for cond in ("V1", "V2", "V3"):
            if f"win_0_sfm_c_{cond}" not in d.files:
                continue
            wins = []
            for wi in range(len(base_windows)):
                pts = np.asarray(d[f"win_{wi}_sfm_c_{cond}"], dtype=np.float64)
                vk = f"win_{wi}_valid_{cond}"
                ok = np.asarray(d[vk], dtype=bool) if vk in d.files else np.all(np.isfinite(pts), axis=1)
                ok = ok & np.all(np.isfinite(pts), axis=1)
                wins.append({"sfm_c": pts, "ok": ok})
            out.append(("EXP102", cond, wins))
    return out


def eval_seq(seq: str, cache_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    t0 = time.time()
    scalars, base_windows, dt_frames, meta = load_base_seq(cache_dir, seq)
    cond_list = _load_cond_windows(cache_dir, seq, base_windows)
    if not cond_list:
        return [], [], []

    X_gt = scalars["X_gt"]
    X_he = scalars["X_he"]
    X_pre_ref = scalars["X_pre"]
    K = scalars["K"]
    ev_he = pack_eval(X_he, X_gt)

    # Fresh baseline P0 PCA per window
    n_win = len(base_windows)
    p0_pcas = [
        compute_local_pca(bw["sfm_c_p0"], k_nn=K_NN, max_rad=MAX_RAD, max_planarity=MAX_PLANARITY, min_l1=MIN_L1)
        for bw in base_windows
    ]

    pca_rows: list[dict[str, Any]] = []
    res_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []

    for fam, cond, wins_c in cond_list:
        tc = time.time()
        # 1. Fresh PCA & normal transition vs P0/V0
        n_tot = n_val = n_pp = n_p_np = n_np_p = n_np_np = 0
        jacc_vals: list[float] = []
        theta_vals: list[np.ndarray] = []
        plan_diffs: list[np.ndarray] = []

        items_fresh: list[dict[str, Any]] = []
        for wi, bw in enumerate(base_windows):
            pts_full = wins_c[wi]["sfm_c"]
            ok_c = wins_c[wi]["ok"] & np.all(np.isfinite(pts_full), axis=1)
            vidx = np.flatnonzero(ok_c)
            n_tot += len(pts_full)
            n_val += len(vidx)
            pca_c = compute_local_pca(
                pts_full[vidx], k_nn=K_NN, max_rad=MAX_RAD, max_planarity=MAX_PLANARITY, min_l1=MIN_L1
            )
            p0 = p0_pcas[wi]
            p0_hn = p0["has_n"][vidx]
            c_hn = pca_c["has_n"]
            pp = p0_hn & c_hn
            n_pp += int(np.sum(pp))
            n_p_np += int(np.sum(p0_hn & (~c_hn)))
            n_np_p += int(np.sum((~p0_hn) & c_hn))
            n_np_np += int(np.sum((~p0_hn) & (~c_hn)))
            if np.any(pp):
                dots = np.clip(np.abs(np.einsum("ij,ij->i", p0["normals"][vidx][pp], pca_c["normals"][pp])), 0.0, 1.0)
                theta_vals.append(np.degrees(np.arccos(dots)))
            dp = pca_c["planarity"] - p0["planarity"][vidx]
            dp = dp[np.isfinite(dp)]
            if len(dp):
                plan_diffs.append(dp)
            if len(vidx) >= K_NN and p0["knn_idxs"].shape[1] >= K_NN:
                # Sample up to 300 points per window for fast Jaccard
                sub = np.linspace(0, len(vidx) - 1, min(300, len(vidx)), dtype=int)
                for ii in sub:
                    s0 = set(p0["knn_idxs"][vidx[ii]].tolist())
                    sc = set(vidx[pca_c["knn_idxs"][ii]].tolist())
                    jacc_vals.append(len(s0 & sc) / max(len(s0 | sc), 1))

            items_fresh.append({
                "win_idx": wi, "seg": bw["seg"], "anchor_frame": bw["anchor_frame"],
                "frame_ids": bw["frame_ids"], "plane_c": bw["plane_c"], "plane_n": bw["plane_n"],
                "plane_grp": bw["plane_grp"], "plane_th": bw["plane_th"],
                "plane_voxel_id": bw["plane_voxel_id"], "tree": bw["tree"],
                "raw_g_xyz": bw["raw_g_xyz"], "raw_g_tree2d": bw["raw_g_tree2d"],
                "raw_obs_xyz": bw["raw_obs_xyz"], "raw_obs_tree2d": bw["raw_obs_tree2d"],
                "sfm_c": pts_full[vidx], "sfm_pid": bw["sfm_pid_p0"][vidx], "sfm_w": bw["sfm_w_p0"][vidx],
                "sfm_n": pca_c["normals"], "sfm_has_n": pca_c["has_n"], "sfm_planarity": pca_c["planarity"],
            })

        th_cat = np.concatenate(theta_vals) if theta_vals else np.empty(0)
        dp_cat = np.concatenate(plan_diffs) if plan_diffs else np.empty(0)
        pca_rows.append({
            "seq": seq, "family": fam, "cond": cond,
            "n_total": n_tot, "n_valid": n_val, "valid_rate": round(n_val / max(n_tot, 1), 5),
            "n_pp": n_pp, "n_p_np": n_p_np, "n_np_p": n_np_p, "n_np_np": n_np_np,
            "p_to_np_pct": round(100.0 * n_p_np / max(n_pp + n_p_np, 1), 2),
            "np_to_p_pct": round(100.0 * n_np_p / max(n_np_p + n_np_np, 1), 2),
            "has_n_cond_pct": round(100.0 * (n_pp + n_np_p) / max(n_val, 1), 2),
            "knn_jaccard_mean": round(float(np.mean(jacc_vals)), 4) if jacc_vals else float("nan"),
            "d_planarity_med": round(float(np.median(dp_cat)), 5) if len(dp_cat) else float("nan"),
            "theta_pp_med_deg": round(float(np.median(th_cat)), 3) if len(th_cat) else float("nan"),
            "theta_pp_p90_deg": round(float(np.percentile(th_cat, 90)), 3) if len(th_cat) else float("nan"),
        })

        # 2. Fixed Coarse_it0 plane residuals with cluster/window medians + N_eff
        for rr in compute_fixed_corr_residuals_with_clusters(X_gt, X_pre_ref, base_windows, scalars, wins_c, mode_cluster="B2"):
            res_rows.append({"seq": seq, "family": fam, "cond": cond, **rr})

        # 3. Full re-matching calibration (GndPre -> D1 C3 -> Always 6-DoF DT)
        X_pre, _ = estimate_ground_offset_prealign(X_he, items_fresh)
        X_c3, c3_dg = solve_p2plane_twostage_degguard(
            X_pre, items_fresh, eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True,
            legacy_c3_fine_match=True, legacy_coarse_c_scale=False,
        )
        X_dt, dt_dg = solve_dt_refine_v2(X_c3, dt_frames, K, rot_prior_deg=None, oob_penalty=True)
        ev_pre = pack_eval(X_pre, X_gt)
        ev_c3 = pack_eval(X_c3, X_gt)
        ev_dt = pack_eval(X_dt, X_gt)
        cal_rows.append({
            "seq": seq, "family": fam, "cond": cond,
            "he_t_cm": round(ev_he["t_cm"], 2), "he_r_deg": round(ev_he["r_deg"], 3),
            "gndpre_t_cm": round(ev_pre["t_cm"], 2), "gndpre_r_deg": round(ev_pre["r_deg"], 3),
            "c3_t_cm": round(ev_c3["t_cm"], 2),
            "c3_tx_cm": round(ev_c3["xyz_cm"][0], 2), "c3_ty_cm": round(ev_c3["xyz_cm"][1], 2), "c3_tz_cm": round(ev_c3["xyz_cm"][2], 2),
            "c3_r_deg": round(ev_c3["r_deg"], 3),
            "c3_deg": bool(c3_dg["degenerate"]), "c3_status": str(c3_dg["status"]),
            "c3_obs_dim": int(c3_dg["obs_dim"]), "c3_n_total": int(c3_dg["n_total"]),
            "c3_n_g": int(c3_dg["n_groups"][0]), "c3_n_wx": int(c3_dg["n_groups"][1]), "c3_n_wy": int(c3_dg["n_groups"][2]),
            "dt_t_cm": round(ev_dt["t_cm"], 2),
            "dt_tx_cm": round(ev_dt["xyz_cm"][0], 2), "dt_ty_cm": round(ev_dt["xyz_cm"][1], 2), "dt_tz_cm": round(ev_dt["xyz_cm"][2], 2),
            "dt_r_deg": round(ev_dt["r_deg"], 3),
            "dt_opt_ok": bool(dt_dg.get("opt_success", False)),
            "dt_med_px": round(float(dt_dg.get("med_px", float("nan"))), 2),
            "elapsed_s": round(time.time() - tc, 2),
        })

    print(f"  [Eval Recon Seq {seq}] Evaluated {len(cond_list)} conditions in {time.time() - t0:.1f}s", flush=True)
    return pca_rows, res_rows, cal_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_ALL11_CACHE)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_PHASE1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    pca_all, res_all, cal_all = [], [], []
    if args.workers <= 1 or len(args.seqs) <= 1:
        for s in args.seqs:
            p, r, c = eval_seq(s, args.cache_dir)
            pca_all.extend(p); res_all.extend(r); cal_all.extend(c)
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(eval_seq, s, args.cache_dir) for s in args.seqs]
            for fut in cf.as_completed(futs):
                p, r, c = fut.result()
                pca_all.extend(p); res_all.extend(r); cal_all.extend(c)

    fam_ord = {"EXP100": 0, "EXP102": 1}
    cond_ord = {"P0": 0, "P0R": 1, "P1": 2, "P2": 3, "P3": 4, "P4": 5, "P5": 6, "V0": 0, "V1": 1, "V2": 2, "V3": 3}
    pca_all.sort(key=lambda r: (fam_ord[r["family"]], r["seq"], cond_ord[r["cond"]]))
    res_all.sort(key=lambda r: (fam_ord[r["family"]], r["seq"], cond_ord[r["cond"]], r["group"]))
    cal_all.sort(key=lambda r: (fam_ord[r["family"]], r["seq"], cond_ord[r["cond"]]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "pca_normal_transition_all11.csv", pca_all)
    write_csv(args.out_dir / "plane_residual_fixed_all11.csv", res_all)
    write_csv(args.out_dir / "calibration_all11.csv", cal_all)
    print(f"[Eval Recon All-11] Done in {time.time() - t0:.1f}s ({len(cal_all)} calib rows).", flush=True)


if __name__ == "__main__":
    main()
