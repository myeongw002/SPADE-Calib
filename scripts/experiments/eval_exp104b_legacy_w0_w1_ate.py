#!/usr/bin/env python3
"""Evaluate rigid SE(3) Umeyama ATE, Anchor-relative error, and Common-pair RPE
on legacy W0_LEGACY (163 windows) and W1_FULL_NONOVERLAP (344 windows),
comparing each against its exact matched L0_GLIM baseline and against EXP-104B W2/PGO.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp104_map_and_calib import DEFAULT_EXP104_CACHE, load_gt_lidar_poses
from exp104_window_and_pgo import generate_windows_w0, generate_windows_w1
from exp104b_metrics import (
    common_frame_intersection,
    compute_path_length_m,
    eval_anchor_relative,
    eval_ate_se3,
    eval_common_pair_rpe,
    eval_first_frame_aligned,
)
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE, json_default, write_csv

OUT_DIR = ROOT / "results/exp104b_trajectory_audit_20261224"
EVAL_LAGS: tuple[int, ...] = (2, 10, 40)


def _load_cached_window(spec, cache_dir: Path, seq: str, tag: str) -> dict[str, Any]:
    wdir = cache_dir / "balm2_windows" / f"seq_{seq}" / tag
    prefix = f"s{spec.seg_id:02d}_w{spec.win_id:02d}_{spec.frame_ids[0]:05d}_{spec.frame_ids[-1]:05d}_"
    matches = sorted(wdir.glob(f"{prefix}*.npz"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 cached {tag} npz matching {prefix}* in {wdir}, found {len(matches)}")
    npz_path = matches[0]
    z = np.load(npz_path)
    fids = tuple(int(x) for x in z["frame_ids"])
    if fids != tuple(spec.frame_ids):
        raise ValueError(f"Frame ID mismatch in {npz_path}: cache={fids[:5]}.. vs spec={spec.frame_ids[:5]}..")
    return {
        "spec": spec,
        "poses_world_lidar": np.asarray(z["poses_balm"], dtype=np.float64),
    }


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    lo, hi = np.percentile(np.mean(vals[idx], axis=1), [2.5, 97.5])
    return (float(lo), float(hi))


def _wilcoxon_p(vals: np.ndarray) -> float:
    if not np.any(np.abs(vals) > 1e-12):
        return 1.0
    try:
        return float(wilcoxon(vals).pvalue)
    except Exception:
        return 1.0


def main() -> None:
    t0 = time.perf_counter()
    win_rows: list[dict[str, Any]] = []
    per_seq_rows: list[dict[str, Any]] = []
    summary_schemes: dict[str, Any] = {}
    paired_stats: dict[str, Any] = {}
    top_slips: dict[str, list[dict[str, Any]]] = {}

    for tag, gen_fn in (("W0", generate_windows_w0), ("W1", generate_windows_w1)):
        scheme_rows: list[dict[str, Any]] = []
        for seq in ALL_SEQS:
            z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
            T_glim = np.asarray(z_base["T_glim"], dtype=np.float64)
            boundaries = np.asarray(z_base["boundaries"], dtype=np.int64)
            T_gt = load_gt_lidar_poses(seq)
            n_segs = len(boundaries) - 1

            for sk in range(n_segs):
                a, b = int(boundaries[sk]), int(boundaries[sk + 1])
                specs = gen_fn(sk, a, b, max_len=81, scan_stride=2) if tag == "W1" else gen_fn(sk, a, b, scan_stride=2)
                for sp in specs:
                    wr = _load_cached_window(sp, DEFAULT_EXP104_CACHE, seq, tag)
                    d_g = {int(f): T_glim[int(f)] for f in sp.frame_ids}
                    d_b = {int(f): wr["poses_world_lidar"][i] for i, f in enumerate(sp.frame_ids)}
                    common = common_frame_intersection([d_g, d_b], requested_fids=sp.frame_ids)
                    assert common == sorted(sp.frame_ids)
                    assert sp.anchor_frame in common
                    T_gt_w = T_gt[common]
                    path_len = compute_path_length_m(T_gt, common)
                    pairs = {lg: [(f, f + lg) for f in common if (f + lg) in d_g] for lg in EVAL_LAGS}

                    for mname, md in (("L0_GLIM", d_g), ("L1_BALM", d_b)):
                        T_arr = np.array([md[f] for f in common], dtype=np.float64)
                        ate = eval_ate_se3(T_arr, T_gt_w)
                        ff = eval_first_frame_aligned(T_arr, T_gt_w)
                        anc, _ = eval_anchor_relative(md, T_gt, sp.anchor_frame, common)
                        rpe = eval_common_pair_rpe(md, T_gt, pairs, return_per_pair=False)
                        row = {
                            "scheme": tag, "seq": seq, "seg_id": sk, "win_id": sp.win_id,
                            "w_start": sp.w_start, "w_stop": sp.w_stop, "anchor_frame": sp.anchor_frame,
                            "path_len_m": round(path_len, 3), "method": mname,
                            **ate, **ff,
                            "anc_t_rmse_cm": anc["anc_t_rmse_cm"],
                            "anc_r_rmse_deg": anc["anc_r_rmse_deg"],
                            "rpe2_t_rmse_cm": rpe[2]["rpe_t_rmse_cm"],
                            "rpe2_r_rmse_deg": rpe[2]["rpe_r_rmse_deg"],
                            "rpe10_t_rmse_cm": rpe[10]["rpe_t_rmse_cm"],
                            "rpe10_r_rmse_deg": rpe[10]["rpe_r_rmse_deg"],
                            "rpe40_t_rmse_cm": rpe[40]["rpe_t_rmse_cm"],
                            "rpe40_r_rmse_deg": rpe[40]["rpe_r_rmse_deg"],
                        }
                        win_rows.append(row)
                        scheme_rows.append(row)

        # Per-sequence summary & paired stats (n=11 sequences)
        seq_map: dict[tuple[str, str], dict[str, float]] = {}
        for seq in ALL_SEQS:
            for mname in ("L0_GLIM", "L1_BALM"):
                rs = [r for r in scheme_rows if r["seq"] == seq and r["method"] == mname]
                rec = {
                    "scheme": tag, "seq": seq, "method": mname, "n_windows": len(rs),
                    "ate_t_rmse_med_cm": float(np.median([x["ate_t_rmse_cm"] for x in rs])),
                    "ate_t_rmse_mean_cm": float(np.mean([x["ate_t_rmse_cm"] for x in rs])),
                    "ate_r_rmse_med_deg": float(np.median([x["ate_r_rmse_deg"] for x in rs])),
                    "anc_t_rmse_med_cm": float(np.median([x["anc_t_rmse_cm"] for x in rs])),
                    "anc_t_rmse_mean_cm": float(np.mean([x["anc_t_rmse_cm"] for x in rs])),
                    "anc_r_rmse_med_deg": float(np.median([x["anc_r_rmse_deg"] for x in rs])),
                    "rpe2_t_rmse_med_cm": float(np.median([x["rpe2_t_rmse_cm"] for x in rs if np.isfinite(x["rpe2_t_rmse_cm"])])),
                    "rpe10_t_rmse_med_cm": float(np.median([x["rpe10_t_rmse_cm"] for x in rs if np.isfinite(x["rpe10_t_rmse_cm"])])),
                }
                per_seq_rows.append(rec)
                seq_map[(seq, mname)] = rec

        summary_schemes[tag] = {}
        for mname in ("L0_GLIM", "L1_BALM"):
            rs = [r for r in scheme_rows if r["method"] == mname]
            r40_t = [x["rpe40_t_rmse_cm"] for x in rs if np.isfinite(x["rpe40_t_rmse_cm"])]
            r40_r = [x["rpe40_r_rmse_deg"] for x in rs if np.isfinite(x["rpe40_r_rmse_deg"])]
            summary_schemes[tag][mname] = {
                "n_windows": len(rs),
                "n_degenerate": sum(1 for x in rs if x["is_degenerate"]),
                "ate_t_med_cm": float(np.median([x["ate_t_rmse_cm"] for x in rs])),
                "ate_t_mean_cm": float(np.mean([x["ate_t_rmse_cm"] for x in rs])),
                "ate_t_seqbal_cm": float(np.mean([seq_map[(s, mname)]["ate_t_rmse_mean_cm"] for s in ALL_SEQS])),
                "ate_r_med_deg": float(np.median([x["ate_r_rmse_deg"] for x in rs])),
                "anc_t_med_cm": float(np.median([x["anc_t_rmse_cm"] for x in rs])),
                "anc_t_mean_cm": float(np.mean([x["anc_t_rmse_cm"] for x in rs])),
                "anc_r_med_deg": float(np.median([x["anc_r_rmse_deg"] for x in rs])),
                "rpe2_t_med_cm": float(np.median([x["rpe2_t_rmse_cm"] for x in rs if np.isfinite(x["rpe2_t_rmse_cm"])])),
                "rpe2_r_med_deg": float(np.median([x["rpe2_r_rmse_deg"] for x in rs if np.isfinite(x["rpe2_r_rmse_deg"])])),
                "rpe10_t_med_cm": float(np.median([x["rpe10_t_rmse_cm"] for x in rs if np.isfinite(x["rpe10_t_rmse_cm"])])),
                "rpe10_r_med_deg": float(np.median([x["rpe10_r_rmse_deg"] for x in rs if np.isfinite(x["rpe10_r_rmse_deg"])])),
                "rpe40_t_med_cm": float(np.median(r40_t)) if r40_t else float("nan"),
                "rpe40_r_med_deg": float(np.median(r40_r)) if r40_r else float("nan"),
            }

        paired_stats[tag] = {}
        for mk, tol in [("ate_t_rmse_mean_cm", 1e-3), ("ate_t_rmse_med_cm", 1e-3), ("anc_t_rmse_mean_cm", 1e-3), ("rpe2_t_rmse_med_cm", 1e-3), ("rpe10_t_rmse_med_cm", 1e-3)]:
            va = np.array([seq_map[(s, "L1_BALM")][mk] for s in ALL_SEQS])
            vb = np.array([seq_map[(s, "L0_GLIM")][mk] for s in ALL_SEQS])
            d = va - vb
            lo, hi = _bootstrap_ci(d)
            paired_stats[tag][mk] = {
                "mean_diff": float(np.mean(d)),
                "rel_pct": 100.0 * float(np.mean(d)) / max(float(np.mean(vb)), 1e-12),
                "ci95": [lo, hi],
                "wilcoxon_p": _wilcoxon_p(d),
                "imp": int(np.sum(d < -tol)),
                "deg": int(np.sum(d > tol)),
                "tie": int(np.sum(np.abs(d) <= tol)),
            }

        # Top 8 slip windows in BALM2
        by_w = {(r["seq"], r["seg_id"], r["win_id"], r["method"]): r for r in scheme_rows}
        b_rows = [r for r in scheme_rows if r["method"] == "L1_BALM"]
        b_rows.sort(key=lambda r: -float(r["ate_t_rmse_cm"]))
        top_slips[tag] = [
            {
                "seq": r["seq"], "seg_id": r["seg_id"], "win_id": r["win_id"],
                "range": f"[{r['w_start']},{r['w_stop']})",
                "glim_ate_cm": round(float(by_w[(r["seq"], r["seg_id"], r["win_id"], "L0_GLIM")]["ate_t_rmse_cm"]), 2),
                "balm_ate_cm": round(float(r["ate_t_rmse_cm"]), 2),
            }
            for r in b_rows[:8]
        ]

    write_csv(OUT_DIR / "legacy_w0_w1_window_ate.csv", win_rows)
    write_csv(OUT_DIR / "legacy_w0_w1_per_seq.csv", per_seq_rows)
    summary_obj = {
        "schemes": summary_schemes,
        "paired_n11_balm_minus_glim": paired_stats,
        "top_balm_slips": top_slips,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "legacy_w0_w1_summary.json").write_text(json.dumps(summary_obj, indent=2, default=json_default))

    # Print comparison including W2/PGO from EXP-104B summary
    s104b = json.loads((OUT_DIR / "exp104b_summary.json").read_text())
    print(f"[LEGACY W0/W1 ATE] DONE in {summary_obj['elapsed_s']:.2f}s")
    print("\n=== SIDE-BY-SIDE SUMMARY (each vs matched L0_GLIM) ===")
    for tag in ("W0", "W1"):
        for m in ("L0_GLIM", "L1_BALM"):
            d = summary_schemes[tag][m]
            print(f"  {tag} {m:14s} (n={d['n_windows']:3d}, deg={d['n_degenerate']:3d}): "
                  f"ATE_T med={d['ate_t_med_cm']:5.2f} mean={d['ate_t_mean_cm']:5.2f} seqbal={d['ate_t_seqbal_cm']:5.2f} | "
                  f"ANC_T med={d['anc_t_med_cm']:5.2f} mean={d['anc_t_mean_cm']:5.2f} | ANC_R med={d['anc_r_med_deg']:.3f}° | "
                  f"RPE2={d['rpe2_t_med_cm']:4.2f}/{d['rpe2_r_med_deg']:.3f}° | RPE10={d['rpe10_t_med_cm']:5.2f}/{d['rpe10_r_med_deg']:.3f}° | RPE40={d['rpe40_t_med_cm']:5.2f}/{d['rpe40_r_med_deg']:.3f}°")
    for m in ("L0_GLIM", "L1_BALM_LOCAL", "L2_BALM_PGO"):
        d = s104b["window_summary"][m]
        print(f"  W2 {m:14s} (n={d['n_windows']:3d}, deg={d['n_degenerate_umeyama']:3d}): "
              f"ATE_T med={d['ate_t_rmse_med_cm']:5.2f} mean={d['ate_t_rmse_mean_cm']:5.2f} seqbal={d['ate_t_rmse_seqbal_cm']:5.2f} | "
              f"ANC_T med={d['anc_t_rmse_med_cm']:5.2f} mean={d['anc_t_rmse_mean_cm']:5.2f} | ANC_R med={d['anc_r_rmse_med_deg']:.3f}° | "
              f"RPE2={d['rpe_win_med']['2']['t_rmse_cm']:4.2f}/{d['rpe_win_med']['2']['r_rmse_deg']:.3f}° | "
              f"RPE10={d['rpe_win_med']['10']['t_rmse_cm']:5.2f}/{d['rpe_win_med']['10']['r_rmse_deg']:.3f}° | "
              f"RPE40={d['rpe_win_med']['40']['t_rmse_cm']:5.2f}/{d['rpe_win_med']['40']['r_rmse_deg']:.3f}°")

    print("\n=== PAIRED n=11 (BALM - GLIM) ===")
    for tag in ("W0", "W1"):
        for mk, st in paired_stats[tag].items():
            print(f"  {tag} {mk:20s}: d={st['mean_diff']:+6.3f} ({st['rel_pct']:+6.2f}%) CI95=[{st['ci95'][0]:+.3f},{st['ci95'][1]:+.3f}] p={st['wilcoxon_p']:.4f} i/d/t={st['imp']}/{st['deg']}/{st['tie']}")

    print("\n=== PER-SEQ W0_LEGACY vs W2 (Med / Mean ATE_T cm) ===")
    p104b = list(csv.DictReader((OUT_DIR / "per_sequence_summary.csv").open()))
    b104b = {(r["seq"], r["method"]): r for r in p104b}
    bw0 = {(r["seq"], r["method"]): r for r in per_seq_rows if r["scheme"] == "W0"}
    bw1 = {(r["seq"], r["method"]): r for r in per_seq_rows if r["scheme"] == "W1"}
    for s in ALL_SEQS:
        print(f"  {s}: W0_n={bw0[(s,'L0_GLIM')]['n_windows']:2d} GLIM={bw0[(s,'L0_GLIM')]['ate_t_rmse_med_cm']:5.2f}/{bw0[(s,'L0_GLIM')]['ate_t_rmse_mean_cm']:5.2f} "
              f"W0_BALM={bw0[(s,'L1_BALM')]['ate_t_rmse_med_cm']:5.2f}/{bw0[(s,'L1_BALM')]['ate_t_rmse_mean_cm']:6.2f} | "
              f"W1_BALM={bw1[(s,'L1_BALM')]['ate_t_rmse_med_cm']:5.2f}/{bw1[(s,'L1_BALM')]['ate_t_rmse_mean_cm']:6.2f} | "
              f"W2_BALM={float(b104b[(s,'L1_BALM_LOCAL')]['win_ate_t_rmse_med_cm']):5.2f}/{float(b104b[(s,'L1_BALM_LOCAL')]['win_ate_t_rmse_mean_cm']):6.2f} | "
              f"PGO={float(b104b[(s,'L2_BALM_PGO')]['win_ate_t_rmse_med_cm']):5.2f}/{float(b104b[(s,'L2_BALM_PGO')]['win_ate_t_rmse_mean_cm']):5.2f}")

    print("\n=== TOP SLIP WINDOWS (W0 & W1) ===")
    for tag in ("W0", "W1"):
        print(f"  -- {tag} --")
        for x in top_slips[tag][:6]:
            print(f"    Seq {x['seq']} s{x['seg_id']} w{x['win_id']} {x['range']}: GLIM={x['glim_ate_cm']:6.2f}cm -> BALM={x['balm_ate_cm']:7.2f}cm")


if __name__ == "__main__":
    main()
