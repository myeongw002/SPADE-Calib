#!/usr/bin/env python3
"""Phase 1-B: Complete SPADE-EXP-101 across KITTI 00-10 (B0, B1, B2, B3).

Reuses verified B0/B2 All-11 and B1/B3 on Seq 01, 04, 06, 07 from EXP-101 (24bbfa2)
and runs missing B1 (voxel_loo) & B3 (window_loo) on Seq 00, 02, 03, 05, 08, 09, 10
using the shared all11_cache (no recomputation of BALM2/HE/SfM).

Writes compact per-(seq, mode) summary (NO 24MB plane dumps):
  - results/exp100_102_all11_20261223/cluster_guard_all11.csv
  - results/exp100_102_all11_20261223/cluster_guard_summary.json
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

from eval_p1_ablation_all11 import pack_eval
from exp101_cluster_guard import (
    DEFAULT_EIG_THRESH,
    DEFAULT_F_SCALE,
    DEFAULT_ROT_EIG_THRESH,
    build_window_plane_groups,
    solve_p2plane_cluster_degguard,
)
from exp_all11_common import (
    ALL_SEQS,
    DEFAULT_ALL11_CACHE,
    RESULTS_PHASE1,
    SUBSETS,
    json_default,
    load_base_seq,
    write_csv,
)
from eval_p1_ablation_all11 import solve_dt_refine_v2

EXP101_PREV_CSV = ROOT / "results/cluster_aware_degguard_20261223/calibration_per_condition.csv"
ALL_MODES: tuple[str, ...] = ("B0", "B1", "B2", "B3")


def _load_prev_exp101() -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if not EXP101_PREV_CSV.is_file():
        return out
    with EXP101_PREV_CSV.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[(r["seq"], r["mode"])] = r
    return out


def run_seq_missing(seq: str, cache_dir: Path, modes: tuple[str, ...]) -> list[dict[str, Any]]:
    scalars, base_windows, dt_frames, meta = load_base_seq(cache_dir, seq)
    X_gt = scalars["X_gt"]
    X_he = scalars["X_he"]
    X_pre = scalars["X_pre"]
    T_glim = scalars["T_glim"]
    K = scalars["K"]

    items = []
    for bw in base_windows:
        items.append({
            "win_idx": bw["win_idx"],
            "seg": bw["seg"],
            "anchor_frame": bw["anchor_frame"],
            "frame_ids": bw["frame_ids"],
            "plane_c": bw["plane_c"],
            "plane_n": bw["plane_n"],
            "plane_grp": bw["plane_grp"],
            "plane_th": bw["plane_th"],
            "plane_voxel_id": bw["plane_voxel_id"],
            "tree": bw["tree"],
            "raw_g_xyz": bw["raw_g_xyz"],
            "raw_g_tree2d": bw["raw_g_tree2d"],
            "raw_obs_xyz": bw["raw_obs_xyz"],
            "raw_obs_tree2d": bw["raw_obs_tree2d"],
            "sfm_c": bw["sfm_c_p0"],
            "sfm_pid": bw["sfm_pid_p0"],
            "sfm_w": bw["sfm_w_p0"],
            "sfm_n": bw["sfm_n_p0"],
            "sfm_has_n": bw["sfm_has_n_p0"],
        })

    grp_info = build_window_plane_groups(items, T_glim=T_glim)
    gsum = grp_info["summary"]
    ev_he = pack_eval(X_he, X_gt)
    ev_pre = pack_eval(X_pre, X_gt)

    rows: list[dict[str, Any]] = []
    for mode in modes:
        t0 = time.time()
        X_c3, dg, iter_rows, _dir_rows = solve_p2plane_cluster_degguard(
            X_pre,
            items,
            group_plan=grp_info,
            mode=mode,
            eig_thresh=DEFAULT_EIG_THRESH,
            rot_eig_thresh=DEFAULT_ROT_EIG_THRESH,
            f_scale=DEFAULT_F_SCALE,
            use_schur_deg=True,
            legacy_c3_fine_match=True,
        )
        X_dt, dt_dg = solve_dt_refine_v2(X_c3, dt_frames, K, rot_prior_deg=None, oob_penalty=True)
        ev_c3 = pack_eval(X_c3, X_gt)
        ev_dt = pack_eval(X_dt, X_gt)
        ilogs = iter_rows
        obs_trace = ";".join(str(x.get("obs_dim", "")) for x in ilogs)
        dof_trace = ";".join(str(x.get("opt_dof", x.get("obs_dim", ""))) for x in ilogs)
        rows.append({
            "seq": seq, "mode": mode, "source": "new_all11",
            "s_ref": round(float(scalars["s_ref"]), 6),
            "K_seg": int(meta["n_segs"]), "n_win": int(meta["n_windows"]),
            "n_planes_total": int(gsum["n_planes_total"]),
            "n_b1_groups": int(gsum["n_b1_voxel_groups"]),
            "n_b2_clusters": int(gsum["n_b2_xwin_clusters"]),
            "n_b3_windows": int(gsum["n_b3_window_groups"]),
            "n_mixed_gnd_wall": int(gsum["n_mixed_gnd_wall_clusters_xwin"]),
            "gnd_merged_single": bool(gsum["ground_merged_single_cluster"]),
            "he_t_cm": round(ev_he["t_cm"], 2), "he_r_deg": round(ev_he["r_deg"], 3),
            "pre_t_cm": round(ev_pre["t_cm"], 2), "pre_r_deg": round(ev_pre["r_deg"], 3),
            "c3_t_cm": round(ev_c3["t_cm"], 2),
            "c3_tx_cm": round(ev_c3["xyz_cm"][0], 2), "c3_ty_cm": round(ev_c3["xyz_cm"][1], 2), "c3_tz_cm": round(ev_c3["xyz_cm"][2], 2),
            "c3_r_deg": round(ev_c3["r_deg"], 3),
            "c3_status": str(dg["status"]), "c3_deg": bool(dg["degenerate"]),
            "c3_obs_dim": int(dg["obs_dim"]), "c3_obs_dim_d1": int(dg.get("obs_dim_d1", dg["obs_dim"])),
            "c3_obs_dim_htt_loo": int(dg.get("obs_dim_htt_loo", -1)),
            "c3_subspace_min_loo": round(float(dg.get("subspace_min_loo", float("nan"))), 6),
            "c3_n_total": int(dg["n_total"]),
            "c3_n_loo_groups": int(dg.get("n_loo_groups", 0)),
            "obs_dim_trace": obs_trace, "opt_dof_trace": dof_trace,
            "dt_t_cm": round(ev_dt["t_cm"], 2),
            "dt_tx_cm": round(ev_dt["xyz_cm"][0], 2), "dt_ty_cm": round(ev_dt["xyz_cm"][1], 2), "dt_tz_cm": round(ev_dt["xyz_cm"][2], 2),
            "dt_r_deg": round(ev_dt["r_deg"], 3),
            "dt_opt_ok": bool(dt_dg.get("opt_success", False)),
            "dt_med_px": round(float(dt_dg.get("med_px", float("nan"))), 2),
            "elapsed_s": round(time.time() - t0, 2),
        })
        print(
            f"  [EXP-101 Seq {seq} {mode}] C3={ev_c3['t_cm']:.2f}/{ev_c3['r_deg']:.3f} (obs={dg['obs_dim']}, d1={dg.get('obs_dim_d1')}) -> "
            f"DT6={ev_dt['t_cm']:.2f}/{ev_dt['r_deg']:.3f} ({rows[-1]['elapsed_s']:.1f}s)",
            flush=True,
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_ALL11_CACHE)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_PHASE1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-prev", action="store_true", help="Re-run all 4 modes on all 11 seqs instead of reusing 24bbfa2")
    args = parser.parse_args()

    t0 = time.time()
    prev = _load_prev_exp101()
    rows: list[dict[str, Any]] = []
    todo: list[tuple[str, tuple[str, ...]]] = []

    for s in ALL_SEQS:
        if args.verify_prev:
            todo.append((s, ALL_MODES))
            continue
        missing = tuple(m for m in ALL_MODES if (s, m) not in prev)
        present = tuple(m for m in ALL_MODES if (s, m) in prev)
        for m in present:
            pr = prev[(s, m)]
            rows.append({
                "seq": s, "mode": m, "source": "reused_exp101_24bbfa2",
                "s_ref": float(pr["s_ref"]), "K_seg": int(pr["K_seg"]), "n_win": int(pr["n_win"]),
                "n_planes_total": "", "n_b1_groups": "", "n_b2_clusters": "", "n_b3_windows": "",
                "n_mixed_gnd_wall": "", "gnd_merged_single": "",
                "he_t_cm": float(pr["he_t_cm"]), "he_r_deg": float(pr["he_r_deg"]),
                "pre_t_cm": float(pr["pre_t_cm"]), "pre_r_deg": float(pr["pre_r_deg"]),
                "c3_t_cm": float(pr["c3_t_cm"]),
                "c3_tx_cm": float(pr["c3_tx_cm"]), "c3_ty_cm": float(pr["c3_ty_cm"]), "c3_tz_cm": float(pr["c3_tz_cm"]),
                "c3_r_deg": float(pr["c3_r_deg"]),
                "c3_status": pr["c3_status"], "c3_deg": pr["c3_deg"],
                "c3_obs_dim": int(pr["c3_obs_dim"]), "c3_obs_dim_d1": int(pr["c3_obs_dim_d1"]),
                "c3_obs_dim_htt_loo": int(pr["c3_obs_dim_htt_loo"]),
                "c3_subspace_min_loo": float(pr["c3_subspace_min_loo"]),
                "c3_n_total": int(pr["c3_n_total"]), "c3_n_loo_groups": int(pr["c3_n_loo_groups"]),
                "obs_dim_trace": pr["obs_dim_trace"], "opt_dof_trace": pr["opt_dof_trace"],
                "dt_t_cm": float(pr["dt_t_cm"]),
                "dt_tx_cm": float(pr["dt_tx_cm"]), "dt_ty_cm": float(pr["dt_ty_cm"]), "dt_tz_cm": float(pr["dt_tz_cm"]),
                "dt_r_deg": float(pr["dt_r_deg"]), "dt_opt_ok": pr["dt_opt_ok"],
                "dt_med_px": float(pr["dt_med_px"]), "elapsed_s": "",
            })
        if missing:
            todo.append((s, missing))

    if todo:
        print(f"[EXP-101 Complete] Running missing modes: {todo}", flush=True)
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_seq_missing, s, args.cache_dir, ms) for s, ms in todo]
            for fut in cf.as_completed(futs):
                rows.extend(fut.result())

    # Sort deterministically
    mode_ord = {m: i for i, m in enumerate(ALL_MODES)}
    rows.sort(key=lambda r: (r["seq"], mode_ord[r["mode"]]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "cluster_guard_all11.csv", rows)

    # Subset summary
    by = {(r["seq"], r["mode"]): r for r in rows}
    summary: dict[str, Any] = {"elapsed_s": round(time.time() - t0, 2), "subsets": {}}
    for sname, sseqs in SUBSETS.items():
        if not all((s, m) in by for s in sseqs for m in ALL_MODES):
            continue
        summary["subsets"][sname] = {}
        for m in ALL_MODES:
            c3_t = np.array([float(by[(s, m)]["c3_t_cm"]) for s in sseqs])
            dt_t = np.array([float(by[(s, m)]["dt_t_cm"]) for s in sseqs])
            dt_r = np.array([float(by[(s, m)]["dt_r_deg"]) for s in sseqs])
            obs_loss = sum(1 for s in sseqs if int(by[(s, m)]["c3_obs_dim"]) < int(by[(s, m)]["c3_obs_dim_d1"]))
            summary["subsets"][sname][m] = {
                "c3_mean_cm": round(float(np.mean(c3_t)), 2),
                "c3_med_cm": round(float(np.median(c3_t)), 2),
                "dt_mean_cm": round(float(np.mean(dt_t)), 2),
                "dt_med_cm": round(float(np.median(dt_t)), 2),
                "dt_r_mean_deg": round(float(np.mean(dt_r)), 3),
                "dt_lt5": int(np.sum(dt_t < 5.0)),
                "dt_lt10": int(np.sum(dt_t < 10.0)),
                "n_seqs_obs_dim_reduced_vs_d1": obs_loss,
            }
    (args.out_dir / "cluster_guard_summary.json").write_text(json.dumps(summary, indent=2, default=json_default))
    print(f"[EXP-101 Complete] Wrote {len(rows)} rows to {args.out_dir / 'cluster_guard_all11.csv'}", flush=True)
    for m in ALL_MODES:
        a = summary["subsets"].get("All 11", {}).get(m, {})
        nh = summary["subsets"].get("Non-Hwy 10", {}).get(m, {})
        n9 = summary["subsets"].get("Normal 9", {}).get(m, {})
        print(
            f"  {m}: All11 DT={a.get('dt_mean_cm')}/{a.get('dt_med_cm')}cm (<5:{a.get('dt_lt5')}/11, <10:{a.get('dt_lt10')}/11) | "
            f"NonHwy10={nh.get('dt_mean_cm')}cm | Norm9={n9.get('dt_mean_cm')}cm | obs_drop={a.get('n_seqs_obs_dim_reduced_vs_d1')}/11",
            flush=True,
        )


if __name__ == "__main__":
    main()
