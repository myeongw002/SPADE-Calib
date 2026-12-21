#!/usr/bin/env python3
"""EXP-A (Three-Depth Diagnostic: d^S vs d^M vs d^P) & EXP-B (Translation Perturbation Sensitivity of d^M)
across KITTI 03, 04, 05, 06, 07, 01.

Verifies two core hypotheses before designing a new Joint Optimizer:
  1. EXP-A: For each matched feature track observed in a BALM2 subwindow, compare:
       - d^S: Metric-scaled PyCOLMAP SfM ray distance ||s_k * P_sfm_c||
       - d^M(X): BALM2 LiDAR-relative-motion triangulated ray distance (no SfM scale, no SfM poses, no planes)
       - d^P(X): BALM2 Ray-Plane intersection distance (no SfM scale, no SfM poses)
     Checks whether (d^S - d^M, d^M - d^P, d^S - d^P) cleanly separate:
       * KITTI 03 wall_X (foliage/surface mismatch: d^S ~ d^M != d^P ?)
       * KITTI 05 segment scale error (d^M ~ d^P != d^S ?)
       * KITTI 04 / 01 straight-motion parallax behavior
  2. EXP-B: Perturb extrinsic translation t by +/-0.5, +/-1.0, +/-2.0, +/-5.0 m (with R fixed)
     and measure |d^M(R, t + dt) - d^M(R, t)| stratified by track rotation (<2 deg vs >=5 deg).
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
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_improvements_64ch import exact_within_dp_partition
from eval_normal_c2f_calib import attach_sfm_normals
from eval_pbacalib_rayplane import extract_window_with_poses
from m3_ground_filter import filter_ground_correspondences
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def build_tridepth_tracks(
    X_assoc: np.ndarray,
    multi_items: list[dict],
    images_2d: dict,
    K_inv: np.ndarray,
    *,
    rad: float = 0.9,
    mp_w: float = 0.25,
    mp_g: float = 0.15,
    min_frame_gap: int = 3,
    min_baseline_m: float = 0.5,
) -> list[dict]:
    """Build per-feature multi-view track records attached to M3+Normal-filtered BALM2 planes."""
    T_lc = np.linalg.inv(X_assoc)
    R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
    R_cl = X_assoc[:3, :3]

    records = []
    for win_idx, item in enumerate(multi_items):
        anc_f = item["anchor_frame"]
        if anc_f not in images_2d or item["tree"] is None or len(item["sfm_c"]) == 0:
            continue

        pc = item["sfm_c"]
        pl = pc @ R_lc.T + t_lc
        n_planes = len(item["plane_c"])
        k_cand = min(8, n_planes)
        dists, nn = item["tree"].query(pl, k=k_cand, distance_upper_bound=rad)
        if k_cand == 1:
            dists, nn = dists[:, None], nn[:, None]
        valid_cand = np.isfinite(dists) & (nn < n_planes)
        if not np.any(valid_cand):
            continue

        n_sfm_l = item["sfm_n"] @ R_cl
        has_n = item["sfm_has_n"]
        ray_c = pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-9)
        ray_l = ray_c @ R_cl
        nn_safe = np.where(valid_cand, nn, 0)
        cand_n = item["plane_n"][nn_safe]
        ndot = np.abs(np.einsum("ni,nki->nk", n_sfm_l, cand_n))
        rdot = np.einsum("ni,nki->nk", ray_l, cand_n)
        cand_ok = valid_cand & np.where(has_n[:, None], ndot >= 0.866, rdot <= -0.174)
        any_ok = np.any(cand_ok, axis=1)
        if not np.any(any_ok):
            continue

        first_k = np.argmax(cand_ok[any_ok], axis=1)
        sel_pts = np.flatnonzero(any_ok)
        sel_pln = nn[sel_pts, first_k]
        c_m = item["plane_c"][sel_pln]
        n_m = item["plane_n"][sel_pln]
        th_m = item["plane_th"][sel_pln]
        g_m = item["plane_grp"][sel_pln]
        pl_m = pl[sel_pts]
        perp = np.abs(np.einsum("ij,ij->i", pl_m - c_m, n_m))
        keep = np.where(g_m == 0, perp <= mp_g, perp <= mp_w)
        if np.any(keep & (g_m == 0)):
            keep, _ = filter_ground_correspondences(
                pl_m, c_m, g_m, keep,
                raw_g_tree2d=item.get("raw_g_tree2d"), raw_g_xyz=item.get("raw_g_xyz"),
                raw_obs_tree2d=item.get("raw_obs_tree2d"), raw_obs_xyz=item.get("raw_obs_xyz"),
            )
        if not np.any(keep):
            continue

        # Map pid -> anchor 2D observation
        anc_img = images_2d[anc_f]
        anc_pid_to_uv = {int(pid): xy for pid, xy in zip(anc_img["pid"], anc_img["xy"])}
        T_wl_anc = item["balm_poses"][anc_f]

        # Pre-index other frames in this window
        other_frames = []
        for f_j in item["frame_ids"]:
            if abs(f_j - anc_f) < min_frame_gap or f_j not in images_2d or f_j not in item["balm_poses"]:
                continue
            T_wl_j = item["balm_poses"][f_j]
            A_ji = np.linalg.inv(T_wl_j) @ T_wl_anc  # LiDAR relative motion i -> j
            base_m = float(np.linalg.norm(A_ji[:3, 3]))
            if base_m < min_baseline_m:
                continue
            rot_deg = float(np.rad2deg(Rotation.from_matrix(A_ji[:3, :3]).magnitude()))
            im_j = images_2d[f_j]
            pid_map_j = {int(pid): xy for pid, xy in zip(im_j["pid"], im_j["xy"])}
            other_frames.append((f_j, A_ji, base_m, rot_deg, pid_map_j))

        if not other_frames:
            continue

        for k_loc in np.flatnonzero(keep):
            pt_idx = int(sel_pts[k_loc])
            pid = int(item["sfm_pid"][pt_idx])
            uv_i = anc_pid_to_uv.get(pid)
            if uv_i is None:
                continue
            q_i = K_inv @ np.array([uv_i[0], uv_i[1], 1.0], dtype=np.float64)
            q_i /= np.linalg.norm(q_i)

            obs_j = []
            for f_j, A_ji, base_m, rot_deg, pid_map_j in other_frames:
                uv_j = pid_map_j.get(pid)
                if uv_j is None:
                    continue
                q_j = K_inv @ np.array([uv_j[0], uv_j[1], 1.0], dtype=np.float64)
                q_j /= np.linalg.norm(q_j)
                obs_j.append((q_j, A_ji, base_m, rot_deg))
            if not obs_j:
                continue

            d_sfm = float(np.linalg.norm(pc[pt_idx]))
            records.append(
                dict(
                    win_idx=win_idx,
                    seg=item["seg"],
                    scale=item["scale"],
                    grp=int(g_m[k_loc]),
                    c_l=c_m[k_loc].copy(),
                    n_l=n_m[k_loc].copy(),
                    th=float(th_m[k_loc]),
                    q_i=q_i,
                    d_sfm=d_sfm,
                    obs_j=obs_j,
                )
            )
    return records


def eval_tridepth_at_X(records: list[dict], X: np.ndarray, *, min_parallax_deg: float = 1.0) -> list[dict]:
    """Evaluate (d_sfm, d_motion, d_plane, parallax, rot, baseline) for every record at given X."""
    R_x = X[:3, :3]
    t_x = X[:3, 3]
    X_inv = np.linalg.inv(X)
    rows = []
    for rec in records:
        q_i = rec["q_i"]
        n_l = rec["n_l"]
        c_l = rec["c_l"]

        # Depth 3: Ray-Plane intersection
        Rn = R_x @ n_l
        den_p = float(np.dot(q_i, Rn))
        if abs(den_p) < 0.05:
            continue
        d_plane = float((np.dot(Rn, t_x) + np.dot(n_l, c_l)) / den_p)
        if not (1.5 <= d_plane <= 60.0):
            continue

        # Depth 2: BALM2 LiDAR-relative-motion triangulation
        num_m = 0.0
        den_m = 0.0
        max_par = 0.0
        max_base = 0.0
        rots = []
        n_used = 0
        for q_j, A_ji, base_m, rot_deg in rec["obs_j"]:
            B_ji = X @ A_ji @ X_inv
            R_ji = B_ji[:3, :3]
            t_ji = B_ji[:3, 3]
            Rq_i = R_ji @ q_i
            par = float(np.rad2deg(np.arccos(np.clip(np.dot(q_j, Rq_i), -1.0, 1.0))))
            if par < min_parallax_deg:
                continue
            a = np.cross(q_j, Rq_i)
            b = np.cross(q_j, t_ji)
            num_m += float(np.dot(a, b))
            den_m += float(np.dot(a, a))
            max_par = max(max_par, par)
            max_base = max(max_base, base_m)
            rots.append(rot_deg)
            n_used += 1

        if n_used == 0 or den_m < 1e-8:
            continue
        d_motion = float(-num_m / den_m)
        if not (1.5 <= d_motion <= 60.0):
            continue

        rows.append(
            dict(
                win_idx=rec["win_idx"],
                seg=rec["seg"],
                grp=rec["grp"],
                th=rec["th"],
                d_sfm=rec["d_sfm"],
                d_motion=d_motion,
                d_plane=d_plane,
                d_sm_cm=(rec["d_sfm"] - d_motion) * 100.0,
                d_mp_cm=(d_motion - d_plane) * 100.0,
                d_sp_cm=(rec["d_sfm"] - d_plane) * 100.0,
                max_par_deg=max_par,
                max_base_m=max_base,
                mean_rot_deg=float(np.mean(rots)),
                track_len=n_used,
            )
        )
    return rows


def summarize_rows(rows: list[dict], label: str) -> dict:
    grp_names = {0: "ground", 1: "wall_X", 2: "wall_Y"}
    out = {}
    for g in (-1, 0, 1, 2):
        sub = rows if g == -1 else [r for r in rows if r["grp"] == g]
        sub_hi = [r for r in sub if r["max_par_deg"] >= 3.0]
        gname = "ALL" if g == -1 else grp_names[g]
        if len(sub) < 5:
            continue
        def _stats(lst):
            if not lst:
                return None
            sm = np.array([r["d_sm_cm"] for r in lst])
            mp = np.array([r["d_mp_cm"] for r in lst])
            sp = np.array([r["d_sp_cm"] for r in lst])
            return {
                "n": len(lst),
                "med_SM_cm": round(float(np.median(sm)), 2),
                "mad_SM_cm": round(float(np.median(np.abs(sm))), 2),
                "med_MP_cm": round(float(np.median(mp)), 2),
                "mad_MP_cm": round(float(np.median(np.abs(mp))), 2),
                "med_SP_cm": round(float(np.median(sp)), 2),
                "mad_SP_cm": round(float(np.median(np.abs(sp))), 2),
                "med_par_deg": round(float(np.median([r["max_par_deg"] for r in lst])), 2),
                "med_rot_deg": round(float(np.median([r["mean_rot_deg"] for r in lst])), 2),
            }
        out[gname] = {"all_par": _stats(sub), "par_ge_3deg": _stats(sub_hi)}
    print(f"  [{label}] total={len(rows)}")
    for gname in ("ALL", "ground", "wall_X", "wall_Y"):
        if gname not in out or out[gname]["par_ge_3deg"] is None:
            continue
        st = out[gname]["par_ge_3deg"]
        print(
            f"    {gname:6s} (par>=3d, n={st['n']:4d}, par={st['med_par_deg']:4.1f}d, rot={st['med_rot_deg']:4.1f}d) | "
            f"SM={st['med_SM_cm']:+6.2f} (|.|={st['mad_SM_cm']:5.2f}) | "
            f"MP={st['med_MP_cm']:+6.2f} (|.|={st['mad_MP_cm']:5.2f}) | "
            f"SP={st['med_SP_cm']:+6.2f} (|.|={st['mad_SP_cm']:5.2f}) cm",
            flush=True,
        )
    return out


def run_exp_b(records: list[dict], X_ref: np.ndarray) -> dict:
    """EXP-B: Perturb t by dt in {0.5, 1.0, 2.0, 5.0} m (R fixed) and measure |d^M(t+dt) - d^M(t)|
    stratified by low rotation (<2 deg) vs high rotation (>=5 deg), for par >= 3 deg."""
    R_x = X_ref[:3, :3]
    t_ref = X_ref[:3, 3]
    X_ref_inv = np.linalg.inv(X_ref)

    # Pre-filter to records with par >= 3 deg at X_ref
    base_d = []
    for rec in records:
        q_i = rec["q_i"]
        num = den = 0.0
        max_par = 0.0
        rots = []
        valid_obs = []
        for q_j, A_ji, base_m, rot_deg in rec["obs_j"]:
            B_ji = X_ref @ A_ji @ X_ref_inv
            Rq_i = B_ji[:3, :3] @ q_i
            par = float(np.rad2deg(np.arccos(np.clip(np.dot(q_j, Rq_i), -1.0, 1.0))))
            if par < 2.0:
                continue
            a = np.cross(q_j, Rq_i)
            b = np.cross(q_j, B_ji[:3, 3])
            num += float(np.dot(a, b))
            den += float(np.dot(a, a))
            max_par = max(max_par, par)
            rots.append(rot_deg)
            valid_obs.append((q_j, A_ji, a))
        if not valid_obs or max_par < 3.0 or den < 1e-8:
            continue
        dm0 = float(-num / den)
        if 1.5 <= dm0 <= 60.0:
            base_d.append((rec, dm0, float(np.mean(rots)), valid_obs))

    out = {"n_tracks": len(base_d), "low_rot_lt2": {}, "high_rot_ge5": {}}
    if len(base_d) < 10:
        return out

    # Note: with R fixed, B_ji(t) has R_ji = R_x R_A R_x^T (constant!),
    # and t_ji(t) = R_x t_A + (I - R_ji) t!
    for mag in (0.5, 1.0, 2.0, 5.0):
        diffs_low = []
        diffs_hi = []
        for axis in range(3):
            for sign in (-1.0, +1.0):
                dt = np.zeros(3)
                dt[axis] = sign * mag
                X_p = X_ref.copy()
                X_p[:3, 3] = t_ref + dt
                X_p_inv = np.linalg.inv(X_p)
                for rec, dm0, mrot, valid_obs in base_d:
                    num = den = 0.0
                    for q_j, A_ji, a in valid_obs:
                        t_ji_p = (X_p @ A_ji @ X_p_inv)[:3, 3]
                        b = np.cross(q_j, t_ji_p)
                        num += float(np.dot(a, b))
                        den += float(np.dot(a, a))
                    dm_p = float(-num / den)
                    err_cm = abs(dm_p - dm0) * 100.0
                    if mrot < 2.0:
                        diffs_low.append(err_cm)
                    elif mrot >= 5.0:
                        diffs_hi.append(err_cm)
        out["low_rot_lt2"][f"{mag}m"] = round(float(np.median(diffs_low)), 2) if diffs_low else None
        out["high_rot_ge5"][f"{mag}m"] = round(float(np.median(diffs_hi)), 2) if diffs_hi else None
    print(
        f"  [EXP-B t_X Perturb Sensitivity |d^M| med cm] "
        f"low_rot(<2d)={out['low_rot_lt2']} | high_rot(>=5d)={out['high_rot_ge5']}",
        flush=True,
    )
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
    part, _ = exact_within_dp_partition(p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True)
    ev = estimate_pair_scales(p64, X0_t0, d.ss)
    mask = ev.valid & (part.groups(p64) >= 0)
    fit_he, _, _, _, _ = w.model(p64, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    X_he, scales = fit_he.T_camera_lidar, fit_he.scales

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    T_glim = load_glim_se3(Path(g64_pattern.format(seq=seq)).expanduser().resolve())
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    K = load_kitti_K2(seq)
    K_inv = np.linalg.inv(K)

    multi_items = []
    for k, (a, b) in enumerate(part.intervals):
        s_k = float(scales[k])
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

    print(f"\n=== KITTI {seq} (win={len(multi_items)}, prep={time.time()-t0:.1f}s) ===", flush=True)
    # Use GT for clean oracle association in EXP-A diagnostic
    recs_gt = build_tridepth_tracks(d.xgt, multi_items, images_2d, K_inv)
    rows_gt = eval_tridepth_at_X(recs_gt, d.xgt)
    exp_a_gt = summarize_rows(rows_gt, "EXP-A @ X_GT")

    # Also evaluate d_motion with R_he + t_he (targetless!) on the same tracks
    rows_he = eval_tridepth_at_X(recs_gt, X_he)
    exp_a_he = summarize_rows(rows_he, "EXP-A @ X_HE")

    # EXP-B: translation perturbation sensitivity
    exp_b = run_exp_b(recs_gt, d.xgt)
    return {"n_records": len(recs_gt), "exp_a_gt": exp_a_gt, "exp_a_he": exp_a_he, "exp_b": exp_b}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["03", "04", "05", "06", "07", "01"])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "diag_tridepth_20261218")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"seqs": args.seqs, "results": {}}
    for seq in args.seqs:
        g64_pat = "~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt" if seq == "00" else G64_PATTERN
        summary["results"][seq] = run_seq(seq, g64_pat)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
