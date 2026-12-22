#!/usr/bin/env python3
"""Full KITTI 00-10 Evaluation of SfM Metric Normalization (N0-N4).

Runs:
  - Phase 1/2: N0_LEGACY, N1_EQUIVALENT, N2_METRIC, N3_METRIC_RELATIVE, N4_LIDAR_BASELINE
               at HE + Scale Segmentation level across all 11 seqs (GLIM64 batch64_times).
  - Phase 3:   End-to-end BALM2 + GndPre + Two-Stage C3 + Schur DegGuard + R3 DT
               for N0_LEGACY (regression check) and N2/N3/N4 across all 11 seqs.

Zero changes to BIC formula, DP structure, Surface correspondence, or DT optimizer.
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
from eval_p1_ablation_all11 import extract_dt_frames_angular, pack_eval, solve_dt_refine_v2
from eval_pbacalib_rayplane import extract_window_with_poses
from eval_scale_consistency_vs_accuracy import compute_gt_cam2_relative_translations, estimate_robust_segment_scale
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.metric_normalization import (
    ALL_GATE_MODES,
    estimate_pair_scales_mode,
    estimate_reference_scale,
    exact_within_dp_partition_with_ev,
    normalize_colmap_images_and_tracks,
    normalize_motion_pairs,
    pack_scale_metadata,
)


def rebuild_window_sfm_points(it_base: dict, images_2d: dict, tracks: list, scale: float, max_cam_dist: float = 35.0) -> dict | None:
    """Recompute anchor-frame SfM points, distance weights, and [2.0, 35.0]m range gate
    using the exact mode scale (matching eval_pbacalib_rayplane.extract_window_with_poses).
    """
    anc_frame = it_base["anchor_frame"]
    frame_ids = it_base["frame_ids"]
    anc_img = images_2d[anc_frame]
    R_cw_anc, t_cw_anc = anc_img["R_cw"], anc_img["t_cw"]
    win_img_ids = {images_2d[f]["image_id"] for f in range(frame_ids[0], frame_ids[-1] + 1) if f in images_2d}

    pts_c, pts_w_sfm, pts_pid = [], [], []
    for tr in tracks:
        if len(tr.image_ids) < 4 or tr.error_px > 1.5:
            continue
        if sum(1 for iid in tr.image_ids if iid in win_img_ids) < 3:
            continue
        pc = scale * (R_cw_anc @ tr.xyz + t_cw_anc)
        rng = float(np.linalg.norm(pc))
        if 2.0 <= rng <= max_cam_dist:
            pts_c.append(pc)
            pts_w_sfm.append(1.0 / np.sqrt(1.0 + (rng / 20.0) ** 2))
            pts_pid.append(tr.point_id)
    if not pts_c:
        return None
    cp = dict(it_base)
    cp["sfm_c"] = np.asarray(pts_c, dtype=np.float64)
    cp["sfm_w"] = np.asarray(pts_w_sfm, dtype=np.float64)
    cp["sfm_pid"] = np.asarray(pts_pid, dtype=np.int64)
    return cp


def compute_he_obs(pairs, part, mask, X_he, scales, hs):
    """Same-state translation marginal eigenvalues & weakest direction (rotation marginalized)."""
    try:
        wr = mask.astype(float)
        wt = mask.astype(float)
        info = w.weighted_info(pairs, part, X_he, scales, wr, wt, hs)
        H_t = np.asarray(info["H_t_marg"], dtype=np.float64) if "H_t_marg" in info else None
        if H_t is None:
            return [np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan]
        eigvals, eigvecs = np.linalg.eigh(0.5 * (H_t + H_t.T))
        return [round(float(v), 4) for v in eigvals], [round(float(v), 4) for v in eigvecs[:, 0]]
    except Exception:
        return [np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan]


def compute_oracle_scale_metrics(p64_raw, t_Bi_GT, part, mask, s_raw_est):
    groups = part.groups(p64_raw)
    ns = np.linalg.norm(p64_raw.tb, axis=1)
    ng = np.linalg.norm(t_Bi_GT, axis=1)
    s_i_gt = np.divide(ng, ns, out=np.full(p64_raw.count, np.nan), where=ns > 1e-8)
    errs, cons = [], []
    for k in range(part.count):
        sel = mask & (groups == k)
        if np.sum(sel) < 1:
            continue
        sp = s_i_gt[sel]
        sp = sp[np.isfinite(sp)]
        if len(sp) == 0:
            continue
        s_med = float(np.median(sp))
        cons.append(float(1.4826 * np.median(np.abs(sp - s_med)) / max(s_med, 1e-12) * 100.0))
        s_gt_rob, _, _ = estimate_robust_segment_scale(p64_raw.tb[sel], t_Bi_GT[sel])
        if np.isfinite(s_gt_rob) and np.isfinite(s_raw_est[k]):
            errs.append(float(abs(s_raw_est[k] - s_gt_rob) / max(s_gt_rob, 1e-12) * 100.0))
    return (
        round(float(np.median(cons)), 4) if cons else np.nan,
        round(float(np.median(errs)), 4) if errs else np.nan,
        round(float(np.max(errs)), 4) if errs else np.nan,
    )


def run_seq(seq: str, e2e_modes: tuple[str, ...]) -> tuple[list[dict], list[dict], dict]:
    t0_seq = time.time()
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=G64_PATTERN,
        only64=True, allow_clock_difference=True, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64_raw = d.pairs["64"]
    n_frames = len(d.ids)
    max_k_cap = max(12, n_frames // 100)
    t_Bi_GT, _ = compute_gt_cam2_relative_translations(seq, d.ids, p64_raw.indices)

    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0

    ref = estimate_reference_scale(p64_raw, lidar_min_baseline_m=0.5)
    assert ref.valid, f"s_ref failed on {seq}: {ref.failure_reason}"
    p64_metric = normalize_motion_pairs(p64_raw, ref.s_ref).pairs

    # Rotation-rich pairs (>= 5 deg LiDAR rotation)
    rot_deg_a = np.degrees(Rotation.from_matrix(p64_raw.Ra).magnitude())
    n_rot5_total = int(np.sum(rot_deg_a >= 5.0))

    # Load COLMAP/GLIM/DT once for Phase 3
    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    norm_scene = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, ref.s_ref)
    T_glim = load_glim_se3(Path(G64_PATTERN.format(seq=seq)).expanduser().resolve())
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"
    K_mat = load_kitti_K2(seq)
    dt_frames, _ = extract_dt_frames_angular(n_frames, lidar_dir, img_dir, n_keyframes=24, max_adj_deg=1.5)

    # Cache BALM2 windows keyed by (boundaries_tuple, norm_flag) — identical window geometry!
    win_cache: dict[tuple, list[dict]] = {}

    he_rows, e2e_rows = [], []
    seq_pack: dict = {
        "seq": seq,
        "s_ref": ref.s_ref,
        "s_ref_stats": {
            "n_cand": ref.n_candidate_pairs,
            "n_valid": ref.n_valid_pairs,
            "ratio_mad": ref.ratio_mad,
            "ratio_p05": ref.ratio_p05,
            "ratio_p95": ref.ratio_p95,
        },
        "n_rot5_total": n_rot5_total,
        "modes": {},
    }

    for mode in ALL_GATE_MODES:
        tm0 = time.time()
        enabled = mode != "N0_LEGACY"
        s_ref_m = ref.s_ref if enabled else 1.0
        p_use = p64_metric if enabled else p64_raw

        ev = estimate_pair_scales_mode(p_use, X0_t0, d.ss, mode=mode, s_ref=ref.s_ref, lidar_min_baseline_m=0.5)
        part, _ = exact_within_dp_partition_with_ev(
            p_use, ev, n_frames, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True
        )
        groups = part.groups(p_use)
        mask = ev.valid & (groups >= 0)
        n_crossing = int(np.sum(ev.valid & (groups == -1)))
        n_valid_ev = int(np.sum(ev.valid))
        n_valid_used = int(np.sum(mask))
        n_rot5_kept = int(np.sum(mask & (rot_deg_a >= 5.0)))

        # Extreme alpha outliers (relative to s_ref, computed for ALL modes for apples-to-apples comparison)
        alpha_ev_all = ev.scale if enabled else (ev.scale / ref.s_ref)
        n_ext_01_10 = int(np.sum(ev.valid & ((alpha_ev_all < 0.1) | (alpha_ev_all > 10.0))))
        n_ext_02_5 = int(np.sum(ev.valid & ((alpha_ev_all < 0.2) | (alpha_ev_all > 5.0))))
        alpha_used = alpha_ev_all[mask]
        a_min = float(np.min(alpha_used)) if len(alpha_used) else np.nan
        a_max = float(np.max(alpha_used)) if len(alpha_used) else np.nan

        fit, _, _, _, opt_info = w.model(p_use, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
        X_he = fit.T_camera_lidar
        alpha_k = np.asarray(fit.scales, dtype=np.float64)
        s_meta = pack_scale_metadata(ref.s_ref, alpha_k, enabled=enabled)
        s_raw_k = np.asarray(s_meta["scales"], dtype=np.float64)
        if not enabled:
            alpha_k_disp = s_raw_k / ref.s_ref
        else:
            alpha_k_disp = alpha_k

        e_he = pack_eval(X_he, d.xgt)
        c_mad_med, e_k_med, e_k_max = compute_oracle_scale_metrics(p64_raw, t_Bi_GT, part, mask, s_raw_k)
        he_eig, he_wvec = compute_he_obs(p_use, part, mask, X_he, fit.scales, d.hs)

        he_row = {
            "method": mode, "seq": seq,
            "s_ref": round(s_ref_m, 6),
            "n_valid_ev": n_valid_ev, "n_valid_used": n_valid_used,
            "n_rejected_ev": int(p_use.count - n_valid_ev),
            "n_crossing": n_crossing,
            "n_rot5_kept": n_rot5_kept, "n_rot5_total": n_rot5_total,
            "n_ext_alpha_01_10": n_ext_01_10, "n_ext_alpha_02_5": n_ext_02_5,
            "alpha_pair_min": round(a_min, 4), "alpha_pair_max": round(a_max, 4),
            "K": len(part.intervals),
            "c_mad_med_pct": c_mad_med, "e_k_med_pct": e_k_med, "e_k_max_pct": e_k_max,
            "he_t_cm": e_he["t_cm"], "he_tx_cm": e_he["xyz_cm"][0], "he_ty_cm": e_he["xyz_cm"][1], "he_tz_cm": e_he["xyz_cm"][2],
            "he_r_deg": e_he["r_deg"],
            "he_opt_cost": round(float(opt_info["cost"]), 4),
            "he_elapsed_s": round(time.time() - tm0, 2),
        }
        he_rows.append(he_row)

        mode_pack = {
            "he": e_he, "he_row": he_row, "boundaries": [int(x) for x in part.boundaries],
            "scale_meta": s_meta, "he_eig": he_eig, "he_wvec": he_wvec,
        }

        if mode in e2e_modes:
            te0 = time.time()
            # Cache BALM2 window geometry once per partition boundary (identical scans & planes).
            # Then recompute SfM points, distance weights, and [2, 35]m gate with the EXACT mode scale!
            bnd_key = part.boundaries
            if bnd_key not in win_cache:
                base_items = []
                for k, (a, b) in enumerate(part.intervals):
                    n_win = max(1, int(round((b - a) / 150.0)))
                    edges = np.linspace(a, b, n_win + 1).round().astype(int)
                    for j in range(n_win):
                        sa, sb = int(edges[j]), int(edges[j + 1])
                        smid = (sa + sb) // 2
                        # Extract BALM2 window with raw s_raw_k[k] as initial reference; we check pts_c != empty per mode below.
                        it = extract_window_with_poses(
                            k, max(sa, smid - 40), min(sb, smid + 41), float(s_raw_k[k]), d, T_glim,
                            lidar_dir, images_2d_raw, tracks_raw,
                        )
                        if it is not None:
                            base_items.append(it)
                attach_anchor_raw_trees(seq, base_items)
                win_cache[bnd_key] = base_items

            # Construct mode-specific items with EXACT scale (no stale [2,35]m gate or sfm_w!)
            # N0_LEGACY uses raw scene * s_raw_k; N2/N3/N4 use normalized scene * alpha_k
            items = []
            max_rt_diff = 0.0
            for it in win_cache[bnd_key]:
                k = int(it["seg"])
                if enabled:
                    cp = rebuild_window_sfm_points(it, norm_scene.images_2d, norm_scene.tracks, float(alpha_k[k]))
                    if cp is not None:
                        cp["scale"] = float(s_raw_k[k])
                        # Round-trip check against raw_scene * s_raw_k[k]
                        cp_raw = rebuild_window_sfm_points(it, images_2d_raw, tracks_raw, float(s_raw_k[k]))
                        if cp_raw is not None and cp["sfm_c"].shape == cp_raw["sfm_c"].shape:
                            max_rt_diff = max(max_rt_diff, float(np.max(np.abs(cp["sfm_c"] - cp_raw["sfm_c"]))))
                else:
                    cp = rebuild_window_sfm_points(it, images_2d_raw, tracks_raw, float(s_raw_k[k]))
                    if cp is not None:
                        cp["scale"] = float(s_raw_k[k])
                if cp is not None:
                    items.append(cp)
            attach_sfm_normals(items)
            mode_pack["surface_roundtrip_max_diff_m"] = max_rt_diff

            X_pre, _ = estimate_ground_offset_prealign(X_he, items)
            X_c3, c3_dg = solve_p2plane_twostage_degguard(
                X_pre, items, eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True, legacy_c3_fine_match=True
            )
            deg = bool(c3_dg["degenerate"])
            if deg:
                X_dt, dt_dg = solve_dt_rfixed(X_c3, dt_frames, K_mat, oob_penalty=True)
            else:
                X_dt, dt_dg = solve_dt_refine_v2(X_c3, dt_frames, K_mat, rot_prior_deg=None, oob_penalty=True)

            ec3 = pack_eval(X_c3, d.xgt)
            edt = pack_eval(X_dt, d.xgt)
            e2e_row = {
                "method": mode, "seq": seq, "s_ref": round(s_ref_m, 6),
                "valid_pairs": n_valid_used, "K": len(part.intervals),
                "he_t_cm": e_he["t_cm"], "he_r_deg": e_he["r_deg"],
                "c3_t_cm": ec3["t_cm"], "c3_tx_cm": ec3["xyz_cm"][0], "c3_ty_cm": ec3["xyz_cm"][1], "c3_tz_cm": ec3["xyz_cm"][2],
                "c3_r_deg": ec3["r_deg"], "c3_deg": deg, "c3_n_total": int(c3_dg["n_total"]),
                "dt_t_cm": edt["t_cm"], "dt_tx_cm": edt["xyz_cm"][0], "dt_ty_cm": edt["xyz_cm"][1], "dt_tz_cm": edt["xyz_cm"][2],
                "dt_r_deg": edt["r_deg"], "dt_opt_ok": bool(dt_dg.get("opt_success", False)),
                "dt_med_px": dt_dg.get("med_dt_px"),
                "e2e_elapsed_s": round(time.time() - te0, 2),
            }
            e2e_rows.append(e2e_row)
            mode_pack["c3"] = ec3
            mode_pack["dt"] = edt
            mode_pack["c3_deg"] = deg
            mode_pack["dt_opt_ok"] = bool(dt_dg.get("opt_success", False))

        seq_pack["modes"][mode] = mode_pack
        extra = ""
        if "dt" in mode_pack:
            extra = f" | C3={mode_pack['c3']['t_cm']:.2f}({mode_pack['c3_deg']}) DT={mode_pack['dt']['t_cm']:.2f}/{mode_pack['dt']['r_deg']:.3f}d"
        print(
            f"[seq {seq} {mode:18s}] s_ref={s_ref_m:6.3f} val={n_valid_used:4d} (ext={n_ext_01_10:2d}, r5={n_rot5_kept:3d}/{n_rot5_total:3d}) "
            f"K={len(part.intervals):2d} E_med={e_k_med:.3f}% | HE={e_he['t_cm']:6.2f}/{e_he['r_deg']:.3f}d{extra}",
            flush=True,
        )
    seq_pack["elapsed_s"] = round(time.time() - t0_seq, 1)
    return he_rows, e2e_rows, seq_pack


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--e2e-modes", nargs="+", default=["N0_LEGACY", "N2_METRIC", "N3_METRIC_RELATIVE", "N4_LIDAR_BASELINE"])
    parser.add_argument("--out", type=Path, default=ROOT / "results/sfm_metric_normalization_20261222")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    e2e_modes = tuple(args.e2e_modes)

    all_he, all_e2e, all_packs = [], [], {}
    for seq in args.seqs:
        hr, er, pk = run_seq(seq, e2e_modes)
        all_he.extend(hr)
        all_e2e.extend(er)
        all_packs[seq] = pk

    with (out_dir / "metric_norm_he_all11.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(all_he[0].keys()))
        wr.writeheader()
        wr.writerows(all_he)

    if all_e2e:
        with (out_dir / "metric_norm_end2end_all11.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(all_e2e[0].keys()))
            wr.writeheader()
            wr.writerows(all_e2e)

    subsets = {
        "All_11": list(args.seqs),
        "NonHwy_10": [s for s in args.seqs if s != "01"],
        "Normal_9": [s for s in ("00", "02", "03", "05", "06", "07", "08", "09", "10") if s in all_packs],
    }

    summary_subs = {}
    for sname, sseqs in subsets.items():
        if not sseqs:
            continue
        summary_subs[sname] = {"HE": {}, "C3": {}, "DT": {}}
        for mode in ALL_GATE_MODES:
            ht = np.array([all_packs[s]["modes"][mode]["he"]["t_cm"] for s in sseqs])
            hr_ = np.array([all_packs[s]["modes"][mode]["he"]["r_deg"] for s in sseqs])
            summary_subs[sname]["HE"][mode] = {
                "t_mean_cm": round(float(np.mean(ht)), 2),
                "t_med_cm": round(float(np.median(ht)), 2),
                "r_mean_deg": round(float(np.mean(hr_)), 3),
            }
            if mode in e2e_modes:
                ct = np.array([all_packs[s]["modes"][mode]["c3"]["t_cm"] for s in sseqs])
                cr = np.array([all_packs[s]["modes"][mode]["c3"]["r_deg"] for s in sseqs])
                dt = np.array([all_packs[s]["modes"][mode]["dt"]["t_cm"] for s in sseqs])
                dr = np.array([all_packs[s]["modes"][mode]["dt"]["r_deg"] for s in sseqs])
                summary_subs[sname]["C3"][mode] = {
                    "t_mean_cm": round(float(np.mean(ct)), 2),
                    "t_med_cm": round(float(np.median(ct)), 2),
                    "r_mean_deg": round(float(np.mean(cr)), 3),
                    "lt5": f"{int(np.sum(ct < 5.0))}/{len(sseqs)}",
                }
                summary_subs[sname]["DT"][mode] = {
                    "t_mean_cm": round(float(np.mean(dt)), 2),
                    "t_med_cm": round(float(np.median(dt)), 2),
                    "r_mean_deg": round(float(np.mean(dr)), 3),
                    "lt5": f"{int(np.sum(dt < 5.0))}/{len(sseqs)}",
                }

    # Paired comparisons vs N0_LEGACY
    paired_rows = []
    for sname, sseqs in subsets.items():
        for mode in ("N1_EQUIVALENT", "N2_METRIC", "N3_METRIC_RELATIVE", "N4_LIDAR_BASELINE"):
            stages = ["he"] + (["c3", "dt"] if mode in e2e_modes else [])
            for st in stages:
                t0 = np.array([all_packs[s]["modes"]["N0_LEGACY"][st]["t_cm"] for s in sseqs])
                t1 = np.array([all_packs[s]["modes"][mode][st]["t_cm"] for s in sseqs])
                r0 = np.array([all_packs[s]["modes"]["N0_LEGACY"][st]["r_deg"] for s in sseqs])
                r1 = np.array([all_packs[s]["modes"][mode][st]["r_deg"] for s in sseqs])
                diff = t1 - t0
                paired_rows.append({
                    "subset": sname, "stage": st.upper(), "compare": f"N0->{mode}",
                    "dt_mean_cm": round(float(np.mean(diff)), 3),
                    "dt_med_cm": round(float(np.median(diff)), 3),
                    "dr_mean_deg": round(float(np.mean(r1 - r0)), 4),
                    "imp": int(np.sum(diff < -0.05)),
                    "deg": int(np.sum(diff > 0.05)),
                    "same": int(np.sum(np.abs(diff) <= 0.05)),
                })
    with (out_dir / "paired_comparisons.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        wr.writeheader()
        wr.writerows(paired_rows)

    (out_dir / "metric_norm_summary.json").write_text(json.dumps({
        "git_commit": get_git_commit(),
        "seqs": args.seqs,
        "e2e_modes": list(e2e_modes),
        "subsets": summary_subs,
        "paired": paired_rows,
        "results": all_packs,
    }, indent=2))

    print("\n=== SUBSET SUMMARY (KITTI 00-10) ===")
    for sname in ("All_11", "NonHwy_10", "Normal_9"):
        if sname not in summary_subs:
            continue
        print(f"\n--- {sname} ---")
        for st in ("HE", "C3", "DT"):
            print(f"  [{st}]")
            for mode, m in summary_subs[sname][st].items():
                lt5 = f" <5cm={m['lt5']}" if "lt5" in m else ""
                print(f"    {mode:18s}: mean={m['t_mean_cm']:6.2f} med={m['t_med_cm']:5.2f}cm | r={m['r_mean_deg']:.3f}deg{lt5}")


if __name__ == "__main__":
    main()
