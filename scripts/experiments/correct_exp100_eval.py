#!/usr/bin/env python3
"""SPADE-EXP-100 Evaluation Audit & Correction (Part A).

Strictly read-only with respect to existing EXP-100 caches and outputs.
Reads ONLY from:
  - <exp100_cache>/seq_{04,06}_exp100.npz & .json
  - <exp100_cache>/seq_{04,06}_recon.npz
  - results/lidar_guided_sfm_reconstruction_20261223/camera_pose_quality.csv

Writes ONLY to:
  - results/exp100_evaluation_correction_20261223/corrected_camera_pose_quality.csv
  - results/exp100_evaluation_correction_20261223/corrected_heldout_reprojection.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "experiments"))

from exp100_motion_and_tri import build_camera_trajectory_p0, compute_rpe_metrics

CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp100_cache"
)
ORIG_OUT_DIR = REPO_ROOT / "results" / "lidar_guided_sfm_reconstruction_20261223"
CORR_OUT_DIR = REPO_ROOT / "results" / "exp100_evaluation_correction_20261223"

LAGS: tuple[int, ...] = (1, 10, 30, 60)


def assign_segments(n_frames: int, boundaries: np.ndarray) -> np.ndarray:
    """Assign each frame f in 0..n_frames-1 to segment k with boundaries[k] <= f < boundaries[k+1].

    Matches src/spade_calib/selection/scale_segmentation.py::ScalePartition.groups().
    """
    b = np.asarray(boundaries, dtype=np.int64)
    assert b[0] == 0 and b[-1] == n_frames and np.all(np.diff(b) > 0), (
        f"Unexpected boundaries {b} for n_frames={n_frames}"
    )
    fids = np.arange(n_frames, dtype=np.int64)
    seg = np.searchsorted(b[1:], fids, side="right").astype(np.int64)
    assert int(seg.min()) == 0 and int(seg.max()) == len(b) - 2
    return seg


def eval_pair_rpe(
    R_est: np.ndarray,
    t_est: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    pairs_i: np.ndarray,
    pairs_j: np.ndarray,
    per_pair_scale: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact RPE metrics on a fixed list of frame pairs (i, j).

    Uses identical convention to exp100_motion_and_tri.compute_rpe_metrics:
      R_e = R_est[j] @ R_est[i].T
      t_e = scale * (t_est[j] - R_e @ t_est[i])
      R_g = R_gt[j] @ R_gt[i].T
      t_g = t_gt[j] - R_g @ t_gt[i]
    """
    n_pairs = len(pairs_i)
    if n_pairs == 0:
        return {
            "t_rpe_rmse_m": float("nan"),
            "t_rpe_med_m": float("nan"),
            "r_rpe_rmse_deg": float("nan"),
            "r_rpe_med_deg": float("nan"),
            "mag_err_med_m": float("nan"),
            "dir_err_med_deg": float("nan"),
        }

    t_errs = np.empty(n_pairs, dtype=np.float64)
    r_errs = np.empty(n_pairs, dtype=np.float64)
    mag_errs: list[float] = []
    dir_errs: list[float] = []

    for idx in range(n_pairs):
        i = int(pairs_i[idx])
        j = int(pairs_j[idx])
        R_e = R_est[j] @ R_est[i].T
        t_e_raw = t_est[j] - R_e @ t_est[i]
        if per_pair_scale is not None:
            t_e = float(per_pair_scale[idx]) * t_e_raw
        else:
            t_e = t_e_raw

        R_g = R_gt[j] @ R_gt[i].T
        t_g = t_gt[j] - R_g @ t_gt[i]

        t_errs[idx] = float(np.linalg.norm(t_e - t_g))
        r_errs[idx] = float(np.degrees(Rotation.from_matrix(R_e @ R_g.T).magnitude()))

        ne = float(np.linalg.norm(t_e))
        ng = float(np.linalg.norm(t_g))
        if ng > 1e-6 and ne > 1e-6:
            mag_errs.append(float(abs(ne - ng)))
            cos_d = float(np.clip(np.dot(t_e, t_g) / (ne * ng), -1.0, 1.0))
            dir_errs.append(float(np.degrees(np.arccos(cos_d))))

    return {
        "t_rpe_rmse_m": float(np.sqrt(np.mean(np.square(t_errs)))),
        "t_rpe_med_m": float(np.median(t_errs)),
        "r_rpe_rmse_deg": float(np.sqrt(np.mean(np.square(r_errs)))),
        "r_rpe_med_deg": float(np.median(r_errs)),
        "mag_err_med_m": float(np.median(mag_errs)) if mag_errs else float("nan"),
        "dir_err_med_deg": float(np.median(dir_errs)) if dir_errs else float("nan"),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def audit_rpe() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Part A-2: Fair within-segment paired RPE + reproduction check of original P0_Global."""
    # Load original CSV for reproduction check
    orig_rows: dict[tuple[str, str], dict[str, str]] = {}
    with (ORIG_OUT_DIR / "camera_pose_quality.csv").open("r", newline="") as f:
        for r in csv.DictReader(f):
            orig_rows[(r["seq"], r["condition"])] = r

    out_rows: list[dict[str, Any]] = []
    repro_summary: dict[str, Any] = {}

    for seq in ("04", "06"):
        d = np.load(CACHE_DIR / f"seq_{seq}_exp100.npz", allow_pickle=True)
        meta = json.loads((CACHE_DIR / f"seq_{seq}_exp100.json").read_text())
        recon = np.load(CACHE_DIR / f"seq_{seq}_recon.npz", allow_pickle=True)

        n_frames = int(meta["n_frames"])
        s_ref = float(meta["s_ref"])
        s_ref_npz = float(d["s_ref"][0])
        assert abs(s_ref - s_ref_npz) < 1e-12
        alpha_k = np.asarray(d["alpha_k_per_seg"], dtype=np.float64)
        boundaries = np.asarray(d["boundaries"], dtype=np.int64)
        assert np.allclose(alpha_k, np.asarray(meta["alpha_k"], dtype=np.float64), rtol=0, atol=1e-15)
        assert np.array_equal(boundaries, np.asarray(meta["boundaries"], dtype=np.int64))

        seg = assign_segments(n_frames, boundaries)
        col_reg = np.asarray(d["col_registered"], dtype=bool)
        col_R_raw = np.asarray(d["col_R_cw_raw"], dtype=np.float64)
        col_t_raw = np.asarray(d["col_t_cw_raw"], dtype=np.float64)
        gt_R = np.asarray(d["gt_R_cw"], dtype=np.float64)
        gt_t = np.asarray(d["gt_t_cw"], dtype=np.float64)

        # Verify win_{wi}_scale_used == s_ref * alpha_k[seg[anchor]]
        n_windows = int(meta["n_windows"])
        for wi in range(n_windows):
            anc = int(d[f"win_{wi}_anchor"][0])
            sc_win = float(d[f"win_{wi}_scale_used"][0])
            sc_exp = s_ref * float(alpha_k[seg[anc]])
            assert abs(sc_win - sc_exp) < 1e-9, f"Seq {seq} win {wi}: {sc_win} vs {sc_exp}"

        # Unfiltered global-all-pairs P0_Global reproduction check
        R_p0_global, t_p0_global = build_camera_trajectory_p0(col_R_raw, col_t_raw, s_ref)
        rpe_orig_check = compute_rpe_metrics(R_p0_global, t_p0_global, gt_R, gt_t, col_reg, lags=LAGS)
        repro_summary[seq] = {}
        print(f"\n=== [Seq {seq}] Boundaries={boundaries.tolist()}, s_ref={s_ref:.6f}, alpha_k={alpha_k.round(6).tolist()} ===")
        print(f"  per-seg scales = {(s_ref * alpha_k).round(6).tolist()}")
        print(f"  Unfiltered P0_Global reproduction vs original camera_pose_quality.csv:")
        for lag in LAGS:
            orig_t = float(orig_rows[(seq, "P0")][f"rpe{lag}_t_med_m"])
            orig_r = float(orig_rows[(seq, "P0")][f"rpe{lag}_r_med_deg"])
            calc_t = rpe_orig_check[f"lag_{lag}"]["t_rpe_med_m"]
            calc_r = rpe_orig_check[f"lag_{lag}"]["r_rpe_med_deg"]
            dt = abs(calc_t - orig_t)
            dr = abs(calc_r - orig_r)
            repro_summary[seq][f"lag_{lag}"] = {
                "n_pairs": rpe_orig_check[f"lag_{lag}"]["n_pairs"],
                "orig_t_med_m": orig_t,
                "calc_t_med_m": calc_t,
                "abs_diff_t_m": dt,
                "orig_r_med_deg": orig_r,
                "calc_r_med_deg": calc_r,
                "abs_diff_r_deg": dr,
            }
            print(f"    lag={lag:2d}: orig={orig_t:.6f} m, calc={calc_t:.6f} m (diff={dt:.2e} m) | "
                  f"R orig={orig_r:.6f} deg, calc={calc_r:.6f} deg (diff={dr:.2e} deg)")

        # Verify P1..P5 exist in seq_{seq}_recon.npz
        for cond in ("P1", "P2", "P3", "P4", "P5"):
            assert f"R_cw_{cond}" in recon.files and f"t_cw_{cond}" in recon.files, (
                f"Missing {cond} in seq_{seq}_recon.npz"
            )
            assert recon[f"R_cw_{cond}"].shape == (n_frames, 3, 3)
            assert recon[f"t_cw_{cond}"].shape == (n_frames, 3)

        # Evaluate ALL conditions on the EXACT identical within-segment pair set per lag
        for lag in LAGS:
            i_all = np.arange(0, n_frames - lag, dtype=np.int64)
            j_all = i_all + lag
            reg_pair = col_reg[i_all] & col_reg[j_all]
            within_seg = seg[i_all] == seg[j_all]

            valid_within = reg_pair & within_seg
            crossing_excl = reg_pair & (~within_seg)

            pairs_i = i_all[valid_within]
            pairs_j = j_all[valid_within]
            pair_segs = seg[pairs_i]
            scales_multi = s_ref * alpha_k[pair_segs]

            n_within = int(np.sum(valid_within))
            n_crossing = int(np.sum(crossing_excl))
            n_total_reg = int(np.sum(reg_pair))
            assert n_within + n_crossing == n_total_reg

            # Per-segment pair counts
            seg_counts = {int(k): int(np.sum(pair_segs == k)) for k in range(len(alpha_k))}

            # First evaluate P0_Multi so we can compute exact paired deltas
            p0_multi_m = eval_pair_rpe(
                col_R_raw, col_t_raw, gt_R, gt_t, pairs_i, pairs_j, per_pair_scale=scales_multi
            )
            p0_global_m = eval_pair_rpe(
                R_p0_global, t_p0_global, gt_R, gt_t, pairs_i, pairs_j, per_pair_scale=None
            )

            cond_metrics: list[tuple[str, dict[str, float]]] = [
                ("P0_Global", p0_global_m),
                ("P0_Multi", p0_multi_m),
            ]
            for cond in ("P1", "P2", "P3", "P4", "P5"):
                R_c = np.asarray(recon[f"R_cw_{cond}"], dtype=np.float64)
                t_c = np.asarray(recon[f"t_cw_{cond}"], dtype=np.float64)
                cond_metrics.append(
                    (cond, eval_pair_rpe(R_c, t_c, gt_R, gt_t, pairs_i, pairs_j, per_pair_scale=None))
                )

            print(
                f"\n  [Seq {seq} | lag={lag:2d}] within={n_within}, crossing_excl={n_crossing}, "
                f"total_reg={n_total_reg}, per_seg={seg_counts}"
            )
            for cond, m in cond_metrics:
                d_t = m["t_rpe_med_m"] - p0_multi_m["t_rpe_med_m"]
                d_r = m["r_rpe_med_deg"] - p0_multi_m["r_rpe_med_deg"]
                out_rows.append(
                    {
                        "seq": seq,
                        "cond": cond,
                        "lag": lag,
                        "n_within_pairs": n_within,
                        "n_crossing_excluded": n_crossing,
                        "n_total_reg_pairs": n_total_reg,
                        "t_rpe_rmse_m": m["t_rpe_rmse_m"],
                        "t_rpe_med_m": m["t_rpe_med_m"],
                        "r_rpe_rmse_deg": m["r_rpe_rmse_deg"],
                        "r_rpe_med_deg": m["r_rpe_med_deg"],
                        "mag_err_med_m": m["mag_err_med_m"],
                        "dir_err_med_deg": m["dir_err_med_deg"],
                        "delta_vs_p0_multi_t_med_m": d_t,
                        "delta_vs_p0_multi_r_med_deg": d_r,
                    }
                )
                print(
                    f"    {cond:10s}: T_med={m['t_rpe_med_m']:.4f} m (rmse={m['t_rpe_rmse_m']:.4f}, Δ={d_t:+.4f}), "
                    f"R_med={m['r_rpe_med_deg']:.4f} deg (rmse={m['r_rpe_rmse_deg']:.4f}, Δ={d_r:+.4f}), "
                    f"mag={m['mag_err_med_m']:.4f} m, dir={m['dir_err_med_deg']:.4f} deg"
                )

        # Also check Seq 06 segment-level breakdown for lag=10 so report explains P0_Global vs P0_Multi
        if seq == "06":
            lag = 10
            i_all = np.arange(0, n_frames - lag, dtype=np.int64)
            j_all = i_all + lag
            valid_within = col_reg[i_all] & col_reg[j_all] & (seg[i_all] == seg[j_all])
            print(f"\n  [Seq 06 lag=10 per-segment breakdown (P0_Global vs P0_Multi vs P1)]")
            R_p1 = np.asarray(recon["R_cw_P1"], dtype=np.float64)
            t_p1 = np.asarray(recon["t_cw_P1"], dtype=np.float64)
            for k in range(len(alpha_k)):
                mk = valid_within & (seg[i_all] == k)
                pi, pj = i_all[mk], j_all[mk]
                mg = eval_pair_rpe(R_p0_global, t_p0_global, gt_R, gt_t, pi, pj)
                mm = eval_pair_rpe(
                    col_R_raw, col_t_raw, gt_R, gt_t, pi, pj,
                    per_pair_scale=np.full(len(pi), s_ref * alpha_k[k]),
                )
                mp1 = eval_pair_rpe(R_p1, t_p1, gt_R, gt_t, pi, pj)
                print(
                    f"    seg {k} [{boundaries[k]:4d},{boundaries[k+1]:4d}) n={len(pi):3d} alpha={alpha_k[k]:.4f}: "
                    f"P0_G={mg['t_rpe_med_m']:.4f} m | P0_M={mm['t_rpe_med_m']:.4f} m | P1={mp1['t_rpe_med_m']:.4f} m"
                )

    return out_rows, repro_summary


def audit_heldout_reprojection() -> list[dict[str, Any]]:
    """Part A-3: Build corrected_heldout_reprojection.csv anchored to P0R."""
    eval_role_map = {
        "P0": "reference_only_saw_BA",
        "P0R": "strict_heldout_baseline",
        "P1": "strict_heldout",
        "P2": "strict_heldout",
        "P3": "strict_heldout",
        "P4": "strict_heldout",
        "P5": "strict_heldout",
    }
    leakage_notes = {
        "P0": (
            "Direct 3D point leakage: eval_held_out_reproj(is_p0_orig=True) projects the original "
            "PyCOLMAP BA 3D point win_{wi}_sfm_c optimized using ALL observations including held_fid; "
            "poses also come from that BA."
        ),
        "P0R": (
            "No direct 3D point leakage: re-triangulated using only rem_fids (excluding held_fid) "
            "with per-window scale_used = s_ref * alpha_k. Mild indirect pose exposure: camera R_cw "
            "and unscaled t_cw directions come from PyCOLMAP BA which included the held-out 2D track obs."
        ),
        "P1": (
            "No direct 3D point leakage: re-triangulated excluding held_fid. Mild indirect pose "
            "exposure: relative R_B and translation direction come from PyCOLMAP BA (step length from GLIM64)."
        ),
        "P2": (
            "Zero BA leakage on 3D point and pose: re-triangulated excluding held_fid using "
            "GLIM64 motion + R_HE (no lever-arm term)."
        ),
        "P3": (
            "Zero BA leakage on 3D point and pose: re-triangulated excluding held_fid using "
            "GLIM64 motion + full X_HE."
        ),
        "P4": (
            "Zero BA leakage on 3D point and pose (Oracle extrinsic): re-triangulated excluding "
            "held_fid using GLIM64 motion + X_GT."
        ),
        "P5": (
            "Zero BA leakage on 3D point and pose (Oracle camera pose): re-triangulated excluding "
            "held_fid using KITTI GT Camera2 poses."
        ),
    }

    rows_by_seq: dict[str, list[dict[str, str]]] = {"04": [], "06": []}
    with (ORIG_OUT_DIR / "camera_pose_quality.csv").open("r", newline="") as f:
        for r in csv.DictReader(f):
            rows_by_seq[r["seq"]].append(r)

    out_rows: list[dict[str, Any]] = []
    print("\n=== Held-out Reprojection Audit (P0R-anchored) ===")
    for seq in ("04", "06"):
        p0r_row = next(r for r in rows_by_seq[seq] if r["condition"] == "P0R")
        base_med = float(p0r_row["held_reproj_med_px"])
        base_p90 = float(p0r_row["held_reproj_p90_px"])
        print(f"\n  [Seq {seq}] P0R baseline: med={base_med:.4f} px, p90={base_p90:.4f} px")
        for r in rows_by_seq[seq]:
            cond = r["condition"]
            med = float(r["held_reproj_med_px"])
            p90 = float(r["held_reproj_p90_px"])
            d_med = med - base_med
            ratio_med = med / base_med
            d_p90 = p90 - base_p90
            out_rows.append(
                {
                    "seq": seq,
                    "cond": cond,
                    "eval_role": eval_role_map[cond],
                    "held_n_eval": int(r["held_n_eval"]),
                    "held_ok_rate": float(r["held_ok_rate"]),
                    "held_reproj_med_px": med,
                    "held_reproj_p90_px": p90,
                    "delta_med_vs_p0r_px": d_med,
                    "ratio_med_vs_p0r": ratio_med,
                    "delta_p90_vs_p0r_px": d_p90,
                    "ba_pose_leakage_note": leakage_notes[cond],
                }
            )
            print(
                f"    {cond:4s} [{eval_role_map[cond]:23s}]: med={med:.4f} px (Δ={d_med:+.4f}, {ratio_med:.3f}x), "
                f"p90={p90:.4f} px (Δ={d_p90:+.4f})"
            )
    return out_rows


def audit_heldout_composition() -> None:
    """Confirm exact count of held-out Wall_X vs uniform fill landmarks on Seq 04 & 06."""
    from analyze_exp100_pose_and_tri import select_held_out_landmarks

    print("\n=== Held-out Sampling Composition Check ===")
    for seq in ("04", "06"):
        d = np.load(CACHE_DIR / f"seq_{seq}_exp100.npz", allow_pickle=True)
        meta = json.loads((CACHE_DIR / f"seq_{seq}_exp100.json").read_text())
        n_windows = int(meta["n_windows"])
        pid_to_obs_idx = {int(p): i for i, p in enumerate(d["uniq_pids"])}
        items = select_held_out_landmarks(seq, d, n_windows, pid_to_obs_idx, target_total=500)
        wx_set = set(int(p) for p in d["corr99_sfm_pid"][d["corr99_G_id"] == 1]) if seq == "04" else set()
        n_wx = sum(1 for it in items if it["pid"] in wx_set)
        per_win = [sum(1 for it in items if it["wi"] == wi) for wi in range(n_windows)]
        print(f"  Seq {seq}: n_eval={len(items)}, n_unique_pids={len({it['pid'] for it in items})}, "
              f"n_wallx={n_wx}, per_win={per_win}")


def main() -> None:
    rpe_rows, repro_summary = audit_rpe()
    held_rows = audit_heldout_reprojection()
    audit_heldout_composition()

    write_csv(CORR_OUT_DIR / "corrected_camera_pose_quality.csv", rpe_rows)
    write_csv(CORR_OUT_DIR / "corrected_heldout_reprojection.csv", held_rows)
    print(f"\nWrote {CORR_OUT_DIR / 'corrected_camera_pose_quality.csv'} ({len(rpe_rows)} rows)")
    print(f"Wrote {CORR_OUT_DIR / 'corrected_heldout_reprojection.csv'} ({len(held_rows)} rows)")


if __name__ == "__main__":
    main()
