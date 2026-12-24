#!/usr/bin/env python3
"""SPADE-EXP-105B Phase 4: End-to-End Extrinsic Calibration Evaluation (KITTI 00-10).

Conditions evaluated (NO tuning, NO production solver edits, ZERO GT in solvers):
  - M0_GLIM_FIXED          : S0 GLIM Scale/HE + GLIM64 fixed-pose local planes (W2 windows)
  - M1_BALM_LOCAL_LEGACY   : S0 GLIM Scale/HE + EXP-104 W2 internal BALM2 planes (from cache)
  - M1_BALM_LOCAL_MATCHED  : S0 GLIM Scale/HE + W2 BALM2 poses via matched fixed-pose extractor
  - M2_BALM_PGO            : S0 GLIM Scale/HE + W3 PGO poses via matched fixed-pose extractor
  - M3_HBA                 : S2 HBA Scale/HE + S2-boundary W2 windows + HBA fixed-pose local planes (D1/B0)
  - M2_BALM_PGO_B2         : Same as M2_BALM_PGO with B2 Cluster-Aware LOO guard active (Q11)
  - M3_HBA_B2              : Same as M3_HBA with B2 Cluster-Aware LOO guard active (Q11)
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import concurrent.futures as cf
import csv
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import solve_p2plane_twostage_degguard
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_normal_c2f_calib import attach_sfm_normals
from eval_p1_ablation_all11 import pack_eval, solve_dt_refine_v2
from exp101_cluster_guard import build_window_plane_groups, solve_p2plane_cluster_degguard
from exp104_map_and_calib import (
    build_sfm_points_for_windows,
    extract_planes_streaming,
    filter_and_classify_planes,
    load_gt_lidar_poses,
)
from exp104_window_and_pgo import generate_windows_w2, solve_segment_pgo
from exp105b_common import (
    CACHE_DIR,
    EXP104_CACHE,
    EXP104_RESULTS,
    EXP105A_RESULTS,
    KITTI,
    OUT_DIR,
    load_glim_se3_with_ts,
    load_hba_se3_with_meta,
)
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE, json_default, write_csv
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.selection.metric_normalization import normalize_colmap_images_and_tracks

PRIMARY_METHODS: tuple[str, ...] = (
    "M0_GLIM_FIXED",
    "M1_BALM_LOCAL_LEGACY",
    "M1_BALM_LOCAL_MATCHED",
    "M2_BALM_PGO",
    "M3_HBA",
    "M2_BALM_PGO_B2",
    "M3_HBA_B2",
)
SUBSETS: dict[str, tuple[str, ...]] = {
    "All_11": ALL_SEQS,
    "Non_Hwy_10": tuple(s for s in ALL_SEQS if s != "01"),
    "Normal_9": tuple(s for s in ALL_SEQS if s not in ("01", "04")),
    "Seq_01": ("01",),
    "Seq_02": ("02",),
    "Seq_04": ("04",),
    "Remaining_7": tuple(s for s in ALL_SEQS if s not in ("01", "02", "04", "06")),
}
HBA_SEQ_RUNTIME_S: dict[str, float] = {}


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _load_hba_runtimes() -> dict[str, float]:
    p = EXP105A_RESULTS / "hba_execution_summary.csv"
    with p.open("r", encoding="utf-8", newline="") as f:
        return {r["seq"]: float(r["wall_time_s"]) for r in csv.DictReader(f)}


def _load_exp104_balm2_runtimes() -> dict[str, float]:
    p = EXP104_RESULTS / "runtime.csv"
    out: dict[str, float] = {}
    with p.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["cond"] == "W3_OVERLAP_PGO_LOCAL":
                out[r["seq"]] = float(r["balm2_s"]) + float(r["pgo_s"])
    return out


def _load_cached_w2_balm(spec, seq: str) -> dict[str, Any]:
    wdir = EXP104_CACHE / "balm2_windows" / f"seq_{seq}" / "W2"
    prefix = f"s{spec.seg_id:02d}_w{spec.win_id:02d}_{spec.frame_ids[0]:05d}_{spec.frame_ids[-1]:05d}_"
    matches = sorted(wdir.glob(f"{prefix}*.npz"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 cached W2 npz matching {prefix}* in {wdir}, found {len(matches)}")
    z = np.load(matches[0])
    from balm2_wrapper import BALM2Planes
    planes_w = BALM2Planes(
        voxel_id=z["p_vid"], centroids=z["p_c"], normals=z["p_n"], offsets=z["p_d"],
        eigenvalues=z["p_eig"], thickness_m=z["p_th"], planarity=z["p_plan"],
        n_points=z["p_npts"], n_scans=z["p_nsc"],
    )
    return {
        "spec": spec,
        "poses_world_lidar": np.asarray(z["poses_balm"], dtype=np.float64),
        "planes_world": planes_w,
    }


def _load_dt_frames_from_base(z_base) -> list[dict[str, Any]]:
    n_dt = int(np.asarray(z_base["n_dt_frames"]).item())
    dt_frames = []
    for i in range(n_dt):
        fid, W, H = [int(x) for x in z_base[f"dt_meta_{i}"]]
        dt_frames.append({
            "frame_id": fid,
            "W": W,
            "H": H,
            "pts": np.asarray(z_base[f"dt_pts_{i}"], dtype=np.float64),
            "dt": np.asarray(z_base[f"dt_map_{i}"], dtype=np.float32),
        })
    return dt_frames


def _build_item(sp, plane_dict: dict[str, np.ndarray], sfm_d: dict[str, np.ndarray]) -> dict[str, Any]:
    pc = plane_dict["plane_c"]
    return {
        "seg": sp.seg_id,
        "win_idx": sp.win_id,
        "anchor_frame": sp.anchor_frame,
        "frame_ids": list(sp.frame_ids),
        **plane_dict,
        "tree": cKDTree(pc) if len(pc) > 0 else None,
        **sfm_d,
    }


def _extract_items_fixed_pose(
    specs, pose_lookup: dict[int, np.ndarray], lidar_dir: Path, sfm_list: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], float]:
    t_ext = 0.0
    items = []
    for i, sp in enumerate(specs):
        poses_w = np.array([pose_lookup[int(f)] for f in sp.frame_ids], dtype=np.float64)
        pw, pm = extract_planes_streaming(sp.frame_ids, poses_w, lidar_dir, heldout_mod=5, heldout_rem=2)
        t_ext += float(pm.get("elapsed_s", 0.0))
        anc_idx = list(sp.frame_ids).index(sp.anchor_frame)
        items.append(_build_item(sp, filter_and_classify_planes(pw, poses_w[anc_idx]), sfm_list[i]))
    return items, t_ext


def _run_calib_method(
    seq: str,
    method: str,
    pose_source_label: str,
    boundaries: np.ndarray,
    alpha_k: np.ndarray,
    X_he: np.ndarray,
    X_gt: np.ndarray,
    K_dt: np.ndarray,
    dt_frames: list[dict[str, Any]],
    items: list[dict[str, Any]],
    T_pose_arr: np.ndarray,
    dedup_stats: dict[str, Any],
    input_fp: str,
    *,
    c3_mode: str = "B0",
    extract_s: float = 0.0,
) -> dict[str, Any]:
    active = [it for it in items if it["tree"] is not None and len(it["sfm_c"]) > 0]
    t_pre0 = time.perf_counter()
    X_pre, _ = estimate_ground_offset_prealign(X_he, active)
    pre_s = time.perf_counter() - t_pre0

    # Cluster group plan (always built for B2 diagnostics & optional B2 active solve)
    grp_plan = build_window_plane_groups(active, T_glim=T_pose_arr)

    t_c30 = time.perf_counter()
    X_c3, c3_dg, iter_rows, dir_rows = solve_p2plane_cluster_degguard(
        X_pre, active, group_plan=grp_plan, mode=c3_mode, X_gt=X_gt,
        eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True,
        legacy_c3_fine_match=True, coarse_wall_gate_m=2.20,
        compute_schur_loo_diag=True,
    )
    c3_s = time.perf_counter() - t_c30

    # Exact Always 6-DoF DT refinement (EXP-098 A2)
    t_dt0 = time.perf_counter()
    X_dt, dt_dg = solve_dt_refine_v2(X_c3, dt_frames, K_dt, rot_prior_deg=None, oob_penalty=True)
    dt_s = time.perf_counter() - t_dt0

    ev_he = pack_eval(X_he, X_gt)
    ev_pre = pack_eval(X_pre, X_gt)
    ev_c3 = pack_eval(X_c3, X_gt)
    ev_dt = pack_eval(X_dt, X_gt)

    # Extract coarse/fine stage errors from iter_rows
    def _stage_err(it_idx: int) -> tuple[float, float]:
        ms = [r for r in iter_rows if int(r.get("iter", -1)) == it_idx]
        if not ms:
            return (float("nan"), float("nan"))
        return (float(ms[0].get("t_l2_cm", float("nan"))), float(ms[0].get("r_deg", float("nan"))))

    c0_t, c0_r = _stage_err(0)
    c2_t, c2_r = _stage_err(2)
    # Fallback to last coarse iter if <3
    if not math.isfinite(c2_t):
        cs = [r for r in iter_rows if int(r.get("iter", -1)) < 3]
        if cs:
            c2_t, c2_r = float(cs[-1].get("t_l2_cm", float("nan"))), float(cs[-1].get("r_deg", float("nan")))

    # Weakest H_tt direction B2 cluster diagnostics at Coarse_it0
    c0_dirs = [r for r in dir_rows if int(r.get("iter", -1)) == 0 and r.get("matrix") == "H_tt"]
    weak_c0 = min(c0_dirs, key=lambda r: float(r.get("lambda_j", float("inf")))) if c0_dirs else {}

    cal_row = {
        "seq": seq, "method": method, "pose_source": pose_source_label, "c3_mode": c3_mode,
        "n_segs": len(boundaries) - 1, "n_win_active": len(active),
        "he_t_cm": ev_he["t_cm"], "he_r_deg": ev_he["r_deg"],
        "pre_t_cm": ev_pre["t_cm"], "pre_r_deg": ev_pre["r_deg"],
        "coarse_it0_t_cm": c0_t, "coarse_it0_r_deg": c0_r,
        "coarse_t_cm": c2_t, "coarse_r_deg": c2_r,
        "c3_t_cm": ev_c3["t_cm"], "c3_r_deg": ev_c3["r_deg"],
        "c3_tx_cm": ev_c3["xyz_cm"][0], "c3_ty_cm": ev_c3["xyz_cm"][1], "c3_tz_cm": ev_c3["xyz_cm"][2],
        "c3_status": str(c3_dg.get("status", "")), "c3_deg": bool(c3_dg.get("degenerate", False)),
        "c3_obs_dim": int(c3_dg.get("obs_dim", 0)),
        "dt_t_cm": ev_dt["t_cm"], "dt_r_deg": ev_dt["r_deg"],
        "dt_tx_cm": ev_dt["xyz_cm"][0], "dt_ty_cm": ev_dt["xyz_cm"][1], "dt_tz_cm": ev_dt["xyz_cm"][2],
        "joint_ok_5cm_02deg": bool(ev_dt["t_cm"] < 5.0 and ev_dt["r_deg"] < 0.2),
        "c0_n_total": int(weak_c0.get("n_total", c3_dg.get("n_total", 0))) if weak_c0 else int(c3_dg.get("n_total", 0)),
        "c0_weak_dominance": weak_c0.get("dominance_htt", float("nan")),
        "c0_weak_neff": weak_c0.get("N_eff_htt", float("nan")),
        "c0_weak_loo": weak_c0.get("I_loo_j", float("nan")),
        "c0_weak_lambda": weak_c0.get("lambda_j", float("nan")),
        "sfm_raw_pairs": int(dedup_stats["raw_win_pt_pairs"]),
        "sfm_kept_pairs": int(dedup_stats["kept_win_pt_pairs"]),
        "dt_n_dt": int(dt_dg.get("n_dt", 0)),
        "dt_med_dt_px": float(dt_dg.get("med_dt_px", float("nan"))) if dt_dg.get("med_dt_px") is not None else float("nan"),
        "dt_oob_ratio": float(dt_dg.get("oob_ratio", float("nan"))),
        "dt_opt_ok": bool(dt_dg.get("opt_success", False)),
        "dt_opt_status": dt_dg.get("opt_status", ""),
        "plane_extract_s": round(extract_s, 3),
        "gndpre_s": round(pre_s, 3),
        "c3_s": round(c3_s, 3),
        "dt_s": round(dt_s, 3),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
    }

    trace_rows = [{"seq": seq, "method": method, **r} for r in iter_rows]
    cg_rows = [{"seq": seq, "method": method, **r} for r in dir_rows]
    dt_row = {
        "seq": seq, "method": method,
        "dt_frame_ids": ";".join(str(df["frame_id"]) for df in dt_frames),
        "n_frames": len(dt_frames),
        "n_dt": cal_row["dt_n_dt"],
        "med_dt_px": cal_row["dt_med_dt_px"],
        "oob_ratio": cal_row["dt_oob_ratio"],
        "opt_ok": cal_row["dt_opt_ok"],
        "opt_status": cal_row["dt_opt_status"],
        "dt_t_change_cm": round(float(np.linalg.norm(X_dt[:3, 3] - X_c3[:3, 3]) * 100.0), 4),
        "dt_r_change_deg": round(float(np.degrees(np.linalg.norm(Rotation.from_matrix(X_dt[:3, :3] @ X_c3[:3, :3].T).as_rotvec()))), 5),
        "c3_t_cm": ev_c3["t_cm"], "dt_t_cm": ev_dt["t_cm"],
        "c3_r_deg": ev_c3["r_deg"], "dt_r_deg": ev_dt["r_deg"],
        "dt_s": round(dt_s, 3),
    }

    q_final = Rotation.from_matrix(X_dt[:3, :3]).as_quat()  # xyzw
    ext_json = {
        "seq": seq, "method": method, "pose_source": pose_source_label, "c3_mode": c3_mode,
        "coordinate_convention": "X = T_camera2_lidar (m, rad); quat xyzw",
        "input_fingerprint_sha256": input_fp,
        "scale_segment_boundaries": [int(x) for x in boundaries],
        "estimated_segment_scales": [float(x) for x in alpha_k],
        "X_HE": X_he.tolist(),
        "X_GndPre": X_pre.tolist(),
        "X_C3": X_c3.tolist(),
        "X_DT6": X_dt.tolist(),
        "final_translation_m": X_dt[:3, 3].tolist(),
        "final_rotation_matrix": X_dt[:3, :3].tolist(),
        "final_quaternion_xyzw": q_final.tolist(),
        "solver_status": {"c3_status": cal_row["c3_status"], "c3_deg": cal_row["c3_deg"], "dt_opt_ok": cal_row["dt_opt_ok"], "dt_opt_status": cal_row["dt_opt_status"]},
        "eval_vs_gt_posthoc_only": {"he": ev_he, "gndpre": ev_pre, "c3": ev_c3, "dt6": ev_dt},
    }
    return {"cal_row": cal_row, "trace_rows": trace_rows, "cg_rows": cg_rows, "dt_row": dt_row, "ext_json": ext_json}


def run_seq(seq: str, *, skip_existing: bool = False) -> dict[str, Any]:
    ckpt = CACHE_DIR / f"seq_{seq}_exp105b_calib.json"
    if skip_existing and ckpt.is_file():
        print(f"[skip] Seq {seq} already cached at {ckpt}", flush=True)
        return json.loads(ckpt.read_text())

    t_seq0 = time.perf_counter()
    z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    s2_obj = json.loads((CACHE_DIR / f"seq_{seq}_s2_he.json").read_text())
    gl = load_glim_se3_with_ts(seq)
    hb = load_hba_se3_with_meta(seq)
    T_glim = gl["T_world_lidar"]
    T_hba = hb["T_world_lidar"]
    X_gt = np.asarray(z_base["X_gt"], dtype=np.float64)
    K_dt = load_kitti_K2(seq)
    dt_frames = _load_dt_frames_from_base(z_base)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"

    # Load PyCOLMAP sparse scene once per sequence, normalized by S0 or S2 s_ref respectively
    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))

    s_ref_s0 = float(s2_obj["s_ref_glim"])
    bounds_s0 = np.asarray(s2_obj["boundaries_s0"], dtype=np.int64)
    alpha_s0 = np.asarray(s2_obj["alpha_k_s0"], dtype=np.float64)
    X_he_s0 = np.asarray(s2_obj["X_he_s0"], dtype=np.float64)

    s_ref_s2 = float(s2_obj["s_ref_hba"])
    bounds_s2 = np.asarray(s2_obj["boundaries_s2"], dtype=np.int64)
    alpha_s2 = np.asarray(s2_obj["alpha_k_s2"], dtype=np.float64)
    X_he_s2 = np.asarray(s2_obj["X_he_s2"], dtype=np.float64)

    norm_s0 = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, s_ref_s0)
    norm_s2 = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, s_ref_s2)

    def _map_images(norm_scene):
        out_im = {}
        for _, rec in norm_scene.images_2d.items():
            fid = frame_id_from_name(rec["name"]) if isinstance(rec, dict) else frame_id_from_name(rec.name)
            if isinstance(rec, dict):
                out_im[fid] = rec
            else:
                q = np.asarray(rec.qvec_wxyz, dtype=np.float64)
                out_im[fid] = {"image_id": int(rec.image_id), "R_cw": Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(), "t_cw": np.asarray(rec.tvec, dtype=np.float64)}
        return out_im

    imgs_s0 = _map_images(norm_s0)
    imgs_s2 = _map_images(norm_s2)

    # Generate S0 W2 windows (395 across All 11) and S2 W2 windows (new boundaries)
    w2_s0_specs = [sp for sk in range(len(bounds_s0) - 1) for sp in generate_windows_w2(sk, int(bounds_s0[sk]), int(bounds_s0[sk + 1]), win_size=81, nom_step=60, scan_stride=2)]
    w2_s2_specs = [sp for sk in range(len(bounds_s2) - 1) for sp in generate_windows_w2(sk, int(bounds_s2[sk]), int(bounds_s2[sk + 1]), win_size=81, nom_step=60, scan_stride=2)]

    sfm_s0, st_s0 = build_sfm_points_for_windows(w2_s0_specs, imgs_s0, norm_s0.tracks, alpha_s0, dedup_by_closest_anchor=True)
    sfm_s2, st_s2 = build_sfm_points_for_windows(w2_s2_specs, imgs_s2, norm_s2.tracks, alpha_s2, dedup_by_closest_anchor=True)

    # Load cached BALM2 W2 windows & solve PGO for M1/M2
    w2_balm_all = [_load_cached_w2_balm(sp, seq) for sp in w2_s0_specs]
    pgo_lookup: dict[int, np.ndarray] = {}
    for sk in range(len(bounds_s0) - 1):
        sw = [wr for wr in w2_balm_all if wr["spec"].seg_id == sk]
        pgo = solve_segment_pgo(sw, T_glim, steps=(1, 5, 15), max_iters=20)
        for f, T in zip(pgo["frame_ids"], pgo["T_opt"]):
            pgo_lookup[int(f)] = T

    glim_lookup = {i: T_glim[i] for i in range(len(T_glim))}
    hba_lookup = {i: T_hba[i] for i in range(len(T_hba))}

    def _finalize(items):
        attach_anchor_raw_trees(seq, items)
        attach_sfm_normals(items)
        return items

    # Build item lists for each condition
    items_m0, ext_m0 = _extract_items_fixed_pose(w2_s0_specs, glim_lookup, lidar_dir, sfm_s0)
    _finalize(items_m0)

    items_m1_leg = [
        _build_item(
            wr["spec"],
            filter_and_classify_planes(wr["planes_world"], wr["poses_world_lidar"][list(wr["spec"].frame_ids).index(wr["spec"].anchor_frame)]),
            sfm_s0[i],
        )
        for i, wr in enumerate(w2_balm_all)
    ]
    _finalize(items_m1_leg)

    t_ext_m1m = 0.0
    items_m1_mat = []
    for i, wr in enumerate(w2_balm_all):
        sp = wr["spec"]
        pw, pm = extract_planes_streaming(sp.frame_ids, wr["poses_world_lidar"], lidar_dir, heldout_mod=5, heldout_rem=2)
        t_ext_m1m += float(pm.get("elapsed_s", 0.0))
        anc_idx = list(sp.frame_ids).index(sp.anchor_frame)
        items_m1_mat.append(_build_item(sp, filter_and_classify_planes(pw, wr["poses_world_lidar"][anc_idx]), sfm_s0[i]))
    _finalize(items_m1_mat)

    items_m2, ext_m2 = _extract_items_fixed_pose(w2_s0_specs, pgo_lookup, lidar_dir, sfm_s0)
    _finalize(items_m2)

    items_m3, ext_m3 = _extract_items_fixed_pose(w2_s2_specs, hba_lookup, lidar_dir, sfm_s2)
    _finalize(items_m3)

    # Window inventory record (S0 vs S2)
    def _inv_rec(scheme, bounds, specs, dedup_st):
        uniq_scans = set()
        slots = 0
        for sp in specs:
            uniq_scans.update(sp.frame_ids)
            slots += len(sp.frame_ids)
        return {
            "seq": seq, "scheme": scheme,
            "n_segs": len(bounds) - 1, "n_windows": len(specs),
            "n_unique_scans": len(uniq_scans), "n_total_scan_slots": slots,
            "n_overlap_slots": slots - len(uniq_scans),
            "sfm_raw_pairs": int(dedup_st["raw_win_pt_pairs"]),
            "sfm_kept_pairs": int(dedup_st["kept_win_pt_pairs"]),
            "bounds_equal_s0": bool(np.array_equal(bounds, bounds_s0)),
            "win_ranges_sample": ";".join(f"[{sp.w_start},{sp.w_stop})" for sp in specs[:5]),
        }

    inv_rows = [
        _inv_rec("S0_GLIM_W2", bounds_s0, w2_s0_specs, st_s0),
        _inv_rec("S2_HBA_W2", bounds_s2, w2_s2_specs, st_s2),
    ]

    cal_rows, tr_rows, cg_rows, dt_rows, exts = [], [], [], [], {}
    plan_runs = [
        ("M0_GLIM_FIXED", "GLIM64", bounds_s0, alpha_s0, X_he_s0, items_m0, T_glim, st_s0, gl["sha256"], "B0", ext_m0),
        ("M1_BALM_LOCAL_LEGACY", "BALM2_W2_internal", bounds_s0, alpha_s0, X_he_s0, items_m1_leg, T_glim, st_s0, gl["sha256"], "B0", 0.0),
        ("M1_BALM_LOCAL_MATCHED", "BALM2_W2_fixed_pose", bounds_s0, alpha_s0, X_he_s0, items_m1_mat, T_glim, st_s0, gl["sha256"], "B0", t_ext_m1m),
        ("M2_BALM_PGO", "BALM2_PGO_W3_fixed_pose", bounds_s0, alpha_s0, X_he_s0, items_m2, T_glim, st_s0, gl["sha256"], "B0", ext_m2),
        ("M3_HBA", "HBA_EXP105A_fixed_pose", bounds_s2, alpha_s2, X_he_s2, items_m3, T_hba, st_s2, hb["sha256"], "B0", ext_m3),
        ("M2_BALM_PGO_B2", "BALM2_PGO_W3_fixed_pose", bounds_s0, alpha_s0, X_he_s0, items_m2, T_glim, st_s0, gl["sha256"], "B2", ext_m2),
        ("M3_HBA_B2", "HBA_EXP105A_fixed_pose", bounds_s2, alpha_s2, X_he_s2, items_m3, T_hba, st_s2, hb["sha256"], "B2", ext_m3),
    ]
    for mname, psrc, bnd, ak, xhe, itm, tarr, dst, fp, mode, ex_s in plan_runs:
        res = _run_calib_method(seq, mname, psrc, bnd, ak, xhe, X_gt, K_dt, dt_frames, itm, tarr, dst, fp, c3_mode=mode, extract_s=ex_s)
        cal_rows.append(res["cal_row"])
        tr_rows.extend(res["trace_rows"])
        cg_rows.extend(res["cg_rows"])
        dt_rows.append(res["dt_row"])
        exts[mname] = res["ext_json"]
        cr = res["cal_row"]
        print(
            f"  [Seq {seq} {mname:22s}] HE={cr['he_t_cm']:5.2f}/{cr['he_r_deg']:.3f}° -> "
            f"C3={cr['c3_t_cm']:5.2f}/{cr['c3_r_deg']:.3f}° (deg={str(cr['c3_deg']):5s}) -> "
            f"DT6={cr['dt_t_cm']:5.2f}/{cr['dt_r_deg']:.3f}° | px={cr['dt_med_dt_px']:.2f} ok={cr['dt_opt_ok']}",
            flush=True,
        )

    out_obj = {
        "seq": seq,
        "elapsed_s": round(time.perf_counter() - t_seq0, 2),
        "inv_rows": inv_rows,
        "cal_rows": cal_rows,
        "trace_rows": tr_rows,
        "cg_rows": cg_rows,
        "dt_rows": dt_rows,
        "exts": exts,
    }
    ckpt.write_text(json.dumps(out_obj, indent=2, default=json_default))
    print(f"=== [EXP-105B] Seq {seq} DONE in {out_obj['elapsed_s']:.1f}s ===", flush=True)
    return out_obj


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    if len(vals) <= 1:
        v = float(vals[0]) if len(vals) else float("nan")
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    lo, hi = np.percentile(np.mean(vals[idx], axis=1), [2.5, 97.5])
    return (float(lo), float(hi))


def _wilcoxon_p(vals: np.ndarray) -> float:
    if len(vals) == 0 or not np.any(np.abs(vals) > 1e-12):
        return 1.0
    try:
        return float(wilcoxon(vals).pvalue)
    except Exception:
        return 1.0


def aggregate_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ext_dir = OUT_DIR / "extrinsics"
    ext_dir.mkdir(parents=True, exist_ok=True)

    inv_all, cal_all, tr_all, cg_all, dt_all = [], [], [], [], []
    seqs_found = []
    for s in ALL_SEQS:
        p = CACHE_DIR / f"seq_{s}_exp105b_calib.json"
        if not p.is_file():
            continue
        seqs_found.append(s)
        o = json.loads(p.read_text())
        inv_all.extend(o["inv_rows"])
        cal_all.extend(o["cal_rows"])
        tr_all.extend(o["trace_rows"])
        cg_all.extend(o["cg_rows"])
        dt_all.extend(o["dt_rows"])
        for mname, ej in o["exts"].items():
            (ext_dir / f"{s}_{mname}.json").write_text(json.dumps(ej, indent=2))

    write_csv(OUT_DIR / "window_inventory.csv", inv_all)
    write_csv(OUT_DIR / "calibration_per_seq.csv", cal_all)
    write_csv(OUT_DIR / "surface_iteration_trace.csv", tr_all)
    write_csv(OUT_DIR / "cluster_guard_diagnostics.csv", cg_all)
    write_csv(OUT_DIR / "dt_solver_diagnostics.csv", dt_all)

    # Baseline regression vs EXP-104 W2_FULL_OVERLAP & W3_OVERLAP_PGO_LOCAL
    reg_checks = []
    exp104_cal = list(csv.DictReader((EXP104_RESULTS / "calibration_per_seq.csv").open()))
    by_104 = {(r["seq"], r["cond"]): r for r in exp104_cal}
    by_105 = {(r["seq"], r["method"]): r for r in cal_all}
    for s in seqs_found:
        for m105, m104 in [("M1_BALM_LOCAL_LEGACY", "W2_FULL_OVERLAP"), ("M2_BALM_PGO", "W3_OVERLAP_PGO_LOCAL")]:
            if (s, m105) in by_105 and (s, m104) in by_104:
                r5, r4 = by_105[(s, m105)], by_104[(s, m104)]
                dc3 = abs(float(r5["c3_t_cm"]) - float(r4["c3_t_cm"]))
                ddt = abs(float(r5["dt_t_cm"]) - float(r4["dt_t_cm"]))
                ddr = abs(float(r5["dt_r_deg"]) - float(r4["dt_r_deg"]))
                reg_checks.append({
                    "seq": s, "m105b": m105, "m104": m104,
                    "d_c3_t_cm": round(dc3, 4), "d_dt_t_cm": round(ddt, 4), "d_dt_r_deg": round(ddr, 5),
                    "pass_005cm": bool(dc3 < 0.05 and ddt < 0.05 and ddr < 0.005),
                })
    (OUT_DIR / "baseline_regression.json").write_text(json.dumps({
        "n_checks": len(reg_checks),
        "n_pass": sum(1 for x in reg_checks if x["pass_005cm"]),
        "max_d_c3_cm": max((x["d_c3_t_cm"] for x in reg_checks), default=0.0),
        "max_d_dt_cm": max((x["d_dt_t_cm"] for x in reg_checks), default=0.0),
        "max_d_dt_r_deg": max((x["d_dt_r_deg"] for x in reg_checks), default=0.0),
        "checks": reg_checks,
    }, indent=2))

    # Calibration summary across subsets
    sum_rows = []
    for sname, sseqs in SUBSETS.items():
        for m in PRIMARY_METHODS:
            if not all((s, m) in by_105 for s in sseqs):
                continue
            dt_t = np.array([float(by_105[(s, m)]["dt_t_cm"]) for s in sseqs])
            dt_r = np.array([float(by_105[(s, m)]["dt_r_deg"]) for s in sseqs])
            c3_t = np.array([float(by_105[(s, m)]["c3_t_cm"]) for s in sseqs])
            c3_r = np.array([float(by_105[(s, m)]["c3_r_deg"]) for s in sseqs])
            sum_rows.append({
                "subset": sname, "method": m, "n": len(sseqs),
                "c3_mean_t_cm": round(float(np.mean(c3_t)), 3),
                "c3_mean_r_deg": round(float(np.mean(c3_r)), 4),
                "dt_mean_t_cm": round(float(np.mean(dt_t)), 3),
                "dt_med_t_cm": round(float(np.median(dt_t)), 3),
                "dt_rmse_t_cm": round(float(np.sqrt(np.mean(dt_t ** 2))), 3),
                "dt_mean_r_deg": round(float(np.mean(dt_r)), 4),
                "dt_med_r_deg": round(float(np.median(dt_r)), 4),
                "dt_rmse_r_deg": round(float(np.sqrt(np.mean(dt_r ** 2))), 4),
                "t_lt5": int(np.sum(dt_t < 5.0)),
                "t_lt10": int(np.sum(dt_t < 10.0)),
                "r_lt02": int(np.sum(dt_r < 0.2)),
                "joint_ok": int(np.sum((dt_t < 5.0) & (dt_r < 0.2))),
                "max_t_cm": round(float(np.max(dt_t)), 3),
                "max_r_deg": round(float(np.max(dt_r)), 4),
            })
    write_csv(OUT_DIR / "calibration_summary.csv", sum_rows)

    # Paired statistics (n=11 / Non-Hwy 10 / Normal 9, seed=0, 10,000 bootstrap reps)
    pair_rows = []
    contrasts = [
        ("M3_HBA", "M2_BALM_PGO", "M3-M2"),
        ("M3_HBA", "M0_GLIM_FIXED", "M3-M0"),
        ("M3_HBA", "M1_BALM_LOCAL_MATCHED", "M3-M1_MAT"),
        ("M3_HBA", "M1_BALM_LOCAL_LEGACY", "M3-M1_LEG"),
        ("M3_HBA_B2", "M3_HBA", "M3_B2-M3"),
        ("M3_HBA_B2", "M2_BALM_PGO_B2", "M3_B2-M2_B2"),
    ]
    for sname in ("All_11", "Non_Hwy_10", "Normal_9"):
        sseqs = SUBSETS[sname]
        for ca, cb, lbl in contrasts:
            if not all((s, ca) in by_105 and (s, cb) in by_105 for s in sseqs):
                continue
            for mk, tol, unit in [("he_t_cm", 0.05, "cm"), ("c3_t_cm", 0.05, "cm"), ("dt_t_cm", 0.05, "cm"), ("dt_r_deg", 0.005, "deg")]:
                va = np.array([float(by_105[(s, ca)][mk]) for s in sseqs])
                vb = np.array([float(by_105[(s, cb)][mk]) for s in sseqs])
                d = va - vb
                lo, hi = _bootstrap_ci(d, n_boot=10000, seed=0)
                pair_rows.append({
                    "subset": sname, "contrast": lbl, "metric": mk, "unit": unit, "n": len(sseqs),
                    "mean_diff": round(float(np.mean(d)), 4),
                    "med_diff": round(float(np.median(d)), 4),
                    "rel_pct": round(100.0 * float(np.mean(d)) / max(float(np.mean(vb)), 1e-12), 2),
                    "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4),
                    "wilcoxon_p": round(_wilcoxon_p(d), 5),
                    "n_imp": int(np.sum(d < -tol)), "n_deg": int(np.sum(d > tol)), "n_tie": int(np.sum(np.abs(d) <= tol)),
                    "bootstrap_seed": 0, "bootstrap_reps": 10000,
                })
    write_csv(OUT_DIR / "paired_statistics.csv", pair_rows)

    # Improvement propagation table (HBA vs GLIM across every stage!)
    prop_rows = []
    if len(seqs_found) == 11:
        rpe10 = {(r["seq"], r["method"]): r for r in csv.DictReader((EXP105A_RESULTS / "trajectory_rpe_per_lag.csv").open()) if int(r["lag_frames"]) == 10}
        wlist = list(csv.DictReader((EXP105A_RESULTS / "window_trajectory_quality.csv").open()))
        sa_all = list(csv.DictReader((OUT_DIR / "scale_accuracy_per_segment.csv").open()))
        pq_seq = {(r["seq"], r["cond"]): r for r in csv.DictReader((OUT_DIR / "plane_quality_per_seq.csv").open())}
        ho_seq = {(r["seq"], r["cond"]): r for r in csv.DictReader((OUT_DIR / "heldout_scan_residual.csv").open())}
        for s in ALL_SEQS:
            d_rpe10_t = float(rpe10[(s, "L3_HBA")]["rpe_t_med_cm"]) - float(rpe10[(s, "L0_GLIM")]["rpe_t_med_cm"])
            w_l3 = [r for r in wlist if r["seq"] == s and r["method"] == "L3_HBA"]
            w_l0 = [r for r in wlist if r["seq"] == s and r["method"] == "L0_GLIM"]
            d_anc_t = float(np.mean([float(x["anc_t_rmse_cm"]) for x in w_l3]) - np.mean([float(x["anc_t_rmse_cm"]) for x in w_l0]))
            d_anc_r = float(np.mean([float(x["anc_r_rmse_deg"]) for x in w_l3]) - np.mean([float(x["anc_r_rmse_deg"]) for x in w_l0]))

            e_s0 = np.median([float(x["E_k_pct"]) for x in sa_all if x["seq"] == s and x["condition"] == "S0_GLIM_ADAPTIVE" and x["E_k_pct"] not in ("", "nan")])
            e_s2 = np.median([float(x["E_k_pct"]) for x in sa_all if x["seq"] == s and x["condition"] == "S2_HBA_ADAPTIVE" and x["E_k_pct"] not in ("", "nan")])
            r3, r0 = by_105[(s, "M3_HBA")], by_105[(s, "M0_GLIM_FIXED")]
            r2 = by_105[(s, "M2_BALM_PGO")]
            prop_rows.append({
                "seq": s,
                "d_rpe10_t_cm": round(d_rpe10_t, 4),
                "d_anc_t_cm": round(d_anc_t, 4),
                "d_anc_r_deg": round(d_anc_r, 5),
                "d_scale_err_pct": round(float(e_s2 - e_s0), 4),
                "d_he_t_cm": round(float(r3["he_t_cm"]) - float(r0["he_t_cm"]), 3),
                "d_he_r_deg": round(float(r3["he_r_deg"]) - float(r0["he_r_deg"]), 4),
                "d_plane_th_cm": round(float(pq_seq[(s, "P3_HBA")]["th_all_med_cm"]) - float(pq_seq[(s, "P0_GLIM")]["th_all_med_cm"]), 4),
                "d_ho_med_cm": round(float(ho_seq[(s, "P3_HBA")]["pooled_med_cm"]) - float(ho_seq[(s, "P0_GLIM")]["pooled_med_cm"]), 4),
                "d_c3_t_vs_m0_cm": round(float(r3["c3_t_cm"]) - float(r0["c3_t_cm"]), 3),
                "d_dt_t_vs_m0_cm": round(float(r3["dt_t_cm"]) - float(r0["dt_t_cm"]), 3),
                "d_dt_r_vs_m0_deg": round(float(r3["dt_r_deg"]) - float(r0["dt_r_deg"]), 4),
                "d_dt_t_vs_m2_cm": round(float(r3["dt_t_cm"]) - float(r2["dt_t_cm"]), 3),
                "d_dt_r_vs_m2_deg": round(float(r3["dt_r_deg"]) - float(r2["dt_r_deg"]), 4),
            })
    write_csv(OUT_DIR / "improvement_propagation.csv", prop_rows)

    # Runtime summary (separating cached incremental vs full upstream incl. LiDAR opt!)
    hba_rt = _load_hba_runtimes()
    balm_pgo_rt = _load_exp104_balm2_runtimes()
    rt_rows = []
    for m in ("M0_GLIM_FIXED", "M1_BALM_LOCAL_LEGACY", "M1_BALM_LOCAL_MATCHED", "M2_BALM_PGO", "M3_HBA"):
        rs = [by_105[(s, m)] for s in seqs_found if (s, m) in by_105]
        lid_opt = sum(hba_rt[s] for s in seqs_found) if m == "M3_HBA" else (sum(balm_pgo_rt[s] for s in seqs_found) if "BALM" in m else 0.0)
        p_ext = sum(float(r["plane_extract_s"]) for r in rs)
        gp_s = sum(float(r["gndpre_s"]) for r in rs)
        c3_s = sum(float(r["c3_s"]) for r in rs)
        dt_s = sum(float(r["dt_s"]) for r in rs)
        inc_s = p_ext + gp_s + c3_s + dt_s
        rt_rows.append({
            "method": m, "n_seqs": len(rs),
            "lidar_opt_s": round(lid_opt, 1),
            "plane_extract_s": round(p_ext, 1),
            "gndpre_s": round(gp_s, 1),
            "surface_c3_s": round(c3_s, 1),
            "dt_s": round(dt_s, 1),
            "cached_incremental_s": round(inc_s, 1),
            "total_incl_lidar_opt_s": round(lid_opt + inc_s, 1),
            "max_rss_mb": round(max(float(r["peak_rss_mb"]) for r in rs), 1) if rs else 0.0,
        })
    write_csv(OUT_DIR / "runtime_summary.csv", rt_rows)

    summary_obj = {
        "seqs": seqs_found,
        "summary_rows": sum_rows,
        "runtime_rows": rt_rows,
        "baseline_regression_pass": f"{sum(1 for x in reg_checks if x['pass_005cm'])}/{len(reg_checks)}",
    }
    (OUT_DIR / "exp105b_summary.json").write_text(json.dumps(summary_obj, indent=2, default=json_default))
    print(f"\n[EXP-105B] Aggregated {len(seqs_found)}/11 seqs | baseline reg={summary_obj['baseline_regression_pass']} -> {OUT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    skip = args.skip_existing or args.resume

    t0 = time.perf_counter()
    if args.workers <= 1 or len(args.seqs) <= 1:
        for s in args.seqs:
            run_seq(s, skip_existing=skip)
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_seq, s, skip_existing=skip) for s in args.seqs]
            for fut in cf.as_completed(futs):
                fut.result()
    aggregate_all()
    print(f"[EXP-105B] Total wall time: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
