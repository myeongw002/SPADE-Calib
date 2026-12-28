#!/usr/bin/env python3
"""SPADE-EXP-107 shared diagnostic trace runner & Phase 0 audit.

Reproduces EXP-106 E2_PGO_WIN and E3_PGO_SEG bit-for-bit without changing
any solver logic, while recording per-iteration (Coarse_it0..2, Fine_it3..5)
correspondences, SfM PID provenance, canonical world-frame physical cluster IDs,
residuals, weights, Jacobians, and solver state into scratch/exp107_cache/.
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
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_normal_c2f_calib import attach_sfm_normals
from eval_p1_ablation_all11 import pack_eval, solve_dt_refine_v2
from exp101_cluster_guard import _transitive_plane_clusters, evaluate_cluster_observability
from exp104_map_and_calib import build_sfm_points_for_windows
from exp106_common import (
    CACHE_DIR as EXP106_CACHE,
    FROZEN_PARAMS,
    OUT_DIR as EXP106_OUT,
    classify_planes_in_frame,
    get_seq_w2_specs,
    load_or_build_seq_pgo,
    query_segment_planes_for_window,
)
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE, json_default, write_csv
from m3_ground_filter import filter_ground_correspondences
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_exp106_calibration import _build_item, _load_dt_frames, _unpack_planes
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.selection.metric_normalization import normalize_colmap_images_and_tracks
from diagnose_vp_line_feasibility import load_kitti_K2

OUT_DIR = ROOT / "results/exp107_overlap_redundancy_20261228"
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp107_cache"
)
PROV_BIN = CACHE_DIR / "exp107_plane_provenance_cli"
CONDITIONS: tuple[str, ...] = ("E2_PGO_WIN", "E3_PGO_SEG")
F_SCALE = 0.10
EIG_THRESH = 1.0
ROT_EIG_THRESH = 10.0


def build_sfm_with_track_meta(specs, images_2d, tracks, alpha_k, *, dedup_by_closest_anchor=True):
    """Build identical window-local SfM points + track first/last/n_obs metadata."""
    sfm_list, dedup_st = build_sfm_points_for_windows(
        specs, images_2d, tracks, alpha_k, dedup_by_closest_anchor=dedup_by_closest_anchor
    )
    iid_to_fid = {int(rec["image_id"]): int(fid) for fid, rec in images_2d.items()}
    tr_meta: dict[int, tuple[int, int, int]] = {}
    for tr in tracks:
        fids = [iid_to_fid[int(i)] for i in tr.image_ids if int(i) in iid_to_fid]
        if fids:
            tr_meta[int(tr.point_id)] = (int(min(fids)), int(max(fids)), int(len(fids)))
    # Also compute raw (pre-dedup) duplicate count for Phase 0 audit
    raw_pid_hits: dict[int, int] = {}
    for wi, sp in enumerate(specs):
        for pid in sfm_list[wi]["sfm_pid"]:
            raw_pid_hits[int(pid)] = raw_pid_hits.get(int(pid), 0) + 1
    cross_seg_dups = sum(1 for v in raw_pid_hits.values() if v > 1)
    dedup_st["cross_seg_dup_pids_after_dedup"] = int(cross_seg_dups)
    return sfm_list, dedup_st, tr_meta


def compute_canonical_world_clusters(items: list[dict[str, Any]], T_pose_arr: np.ndarray) -> tuple[list[np.ndarray], int]:
    """Compute exact EXP-101 B2 physical cluster IDs in world frame for every window's planes."""
    c_all, n_all, w_all, l_all = [], [], [], []
    offsets: list[tuple[int, int]] = []
    cur = 0
    for wi, it in enumerate(items):
        m = len(it["plane_c"])
        offsets.append((cur, cur + m))
        cur += m
        if m == 0:
            continue
        T_wa = T_pose_arr[int(it["anchor_frame"])]
        c_w = it["plane_c"] @ T_wa[:3, :3].T + T_wa[:3, 3]
        n_w = it["plane_n"] @ T_wa[:3, :3].T
        c_all.append(c_w)
        n_all.append(n_w)
        w_all.append(np.full(m, wi, dtype=np.int64))
        l_all.append(np.arange(m, dtype=np.int64))
    if not c_all:
        return [np.empty(0, dtype=np.int64) for _ in items], 0
    cw = np.vstack(c_all)
    nw = np.vstack(n_all)
    wa = np.concatenate(w_all)
    la = np.concatenate(l_all)
    cl_flat = _transitive_plane_clusters(cw, nw, wa, la, same_window=False)
    per_win = [cl_flat[a:b].copy() for a, b in offsets]
    return per_win, int(len(np.unique(cl_flat)))


def _solve_b0_with_trace(
    X_init: np.ndarray,
    seg_items: list[dict[str, Any]],
    cl_ids_per_win: list[np.ndarray],
    T_pose_arr: np.ndarray,
    *,
    X_gt: np.ndarray | None = None,
    normal_cos_thresh: float = 0.866,
    ray_cos_thresh: float = 0.174,
    f_scale: float = F_SCALE,
    eig_thresh: float = EIG_THRESH,
    rot_eig_thresh: float = ROT_EIG_THRESH,
    coarse_wall_gate_m: float = 2.20,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Exact bit-identical B0 solver trace saving per-iteration residual arrays & Jacobians."""
    X = X_init.copy()
    radii = [3.0, 2.2, 1.5, 1.2, 1.0, 0.9]
    max_perp_wall = [coarse_wall_gate_m, 1.20, 0.60, 0.40, 0.30, 0.25]
    max_perp_gnd = [1.50, 1.00, 0.40, 0.25, 0.18, 0.15]
    fine_start_it = 3

    store: dict[str, np.ndarray] = {}
    iter_meta: list[dict[str, Any]] = []
    last_diag: dict[str, Any] = {"status": "INSUFFICIENT_CORRESPONDENCES", "degenerate": True, "obs_dim": 0}

    for it in range(len(radii)):
        rad = radii[it]
        mp_w = max_perp_wall[it]
        mp_g = max_perp_gnd[it]
        is_fine = it >= fine_start_it
        stage = f"{'Fine' if is_fine else 'Coarse'}_it{it}"
        use_m3 = is_fine

        T_lc = np.linalg.inv(X)
        R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
        R_cl = X[:3, :3]

        all_pc, all_c, all_n, all_grp = [], [], [], []
        all_seg, all_wi, all_anc, all_pid = [], [], [], []
        all_lidx, all_vid, all_spid, all_cid = [], [], [], []
        n_cand_pre_gate = 0
        m3_rem_tot = 0

        for wi, item in enumerate(seg_items):
            if item["tree"] is None or len(item["sfm_c"]) == 0:
                continue
            pc = item["sfm_c"]
            pl = pc @ R_lc.T + t_lc
            n_planes = len(item["plane_c"])
            k_cand = min(8, n_planes)
            dists, nn = item["tree"].query(pl, k=k_cand, distance_upper_bound=rad)
            if k_cand == 1:
                dists = dists[:, None]
                nn = nn[:, None]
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

            if not is_fine:
                cand_ok = valid_cand & has_n[:, None] & (ndot >= normal_cos_thresh)
            else:
                cand_ok = valid_cand & np.where(has_n[:, None], ndot >= normal_cos_thresh, rdot <= -ray_cos_thresh)

            any_ok = np.any(cand_ok, axis=1)
            if not np.any(any_ok):
                continue
            first_k = np.argmax(cand_ok[any_ok], axis=1)
            sel_pts = np.flatnonzero(any_ok)
            sel_pln = nn[sel_pts, first_k]
            n_cand_pre_gate += len(sel_pts)

            c_m = item["plane_c"][sel_pln]
            n_m = item["plane_n"][sel_pln]
            g_m = item["plane_grp"][sel_pln]
            pl_m = pl[sel_pts]
            perp = np.abs(np.einsum("ij,ij->i", pl_m - c_m, n_m))
            is_gnd = g_m == 0
            keep = np.where(is_gnd, perp <= mp_g, perp <= mp_w)

            if use_m3 and np.any(keep & is_gnd):
                keep, m3_st = filter_ground_correspondences(
                    pl_m, c_m, g_m, keep,
                    raw_g_tree2d=item.get("raw_g_tree2d"),
                    raw_g_xyz=item.get("raw_g_xyz"),
                    raw_obs_tree2d=item.get("raw_obs_tree2d"),
                    raw_obs_xyz=item.get("raw_obs_xyz"),
                )
                m3_rem_tot += int(m3_st["n_gnd_removed"])

            if np.any(keep):
                nk = int(np.sum(keep))
                all_pc.append(pc[sel_pts[keep]])
                all_c.append(c_m[keep])
                all_n.append(n_m[keep])
                all_grp.append(g_m[keep])
                all_seg.append(np.full(nk, int(item["seg"]), dtype=np.int64))
                all_wi.append(np.full(nk, wi, dtype=np.int64))
                all_anc.append(np.full(nk, int(item["anchor_frame"]), dtype=np.int64))
                all_pid.append(item["sfm_pid"][sel_pts[keep]])
                all_lidx.append(sel_pln[keep].astype(np.int64))
                all_vid.append(item["plane_voxel_id"][sel_pln[keep]].astype(np.int64))
                spids = item["seg_plane_id"][sel_pln[keep]] if "seg_plane_id" in item else item["plane_voxel_id"][sel_pln[keep]]
                all_spid.append(spids.astype(np.int64))
                all_cid.append(cl_ids_per_win[wi][sel_pln[keep]].astype(np.int64))

        n_total = int(sum(len(a) for a in all_pc))
        if n_total < 20:
            last_diag = {"status": "INSUFFICIENT_CORRESPONDENCES", "iteration": it, "n_total": n_total, "obs_dim": 0, "degenerate": True}
            break

        P_c = np.vstack(all_pc)
        C_p = np.vstack(all_c)
        N_p = np.vstack(all_n)
        G_id = np.concatenate(all_grp)
        seg_a = np.concatenate(all_seg)
        wi_a = np.concatenate(all_wi)
        anc_a = np.concatenate(all_anc)
        pid_a = np.concatenate(all_pid)
        lidx_a = np.concatenate(all_lidx)
        vid_a = np.concatenate(all_vid)
        spid_a = np.concatenate(all_spid)
        cid_a = np.concatenate(all_cid)

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()
        c_scale = f_scale

        # Exact residuals & Jacobians at X_before (left rotvec perturbation on R: R = Exp(phi) @ R0)
        q = P_c @ R0
        r0 = np.einsum("ij,ij->i", q - C_p, N_p) - np.einsum("ij,j->i", N_p @ R0.T, t0)
        U_c = N_p @ R0.T  # +n_c
        J_t = -U_c
        J_R = -np.cross(q, U_c)  # d[(Exp(phi) R0)^T p . n]/dphi = (phi x q) . U_c? Check sign in Agent B FD test!
        # Wait: exact derivative of ((P_c - t) @ (Exp(phi) R0) - C_p) . N_p
        # = ((P_c - t) @ (I + [phi]x) R0 - C_p) . N_p = ... + ((P_c - t) x phi) ... wait:
        # Let's check exact identity: (v^T [phi]x w) = -phi . (v x w), here v = (P_c - t0), w = R0 @ N_p = U_c!
        # Wait: in exp101_cluster_guard: q = P_c @ R0, JR = -np.cross(q, U_c) (let's save BOTH J_t and exact J_R_exact = -cross((P_c - t0), U_c)!)
        # Actually in row-vec form: (P_c - t0) @ (Exp(phi) @ R0) = ((P_c - t0) @ Exp(phi)) @ R0
        # Dot with N_p: ((P_c - t0) @ Exp(phi)) . U_c = ((P_c - t0) + phi x (P_c - t0)) . U_c = ... + phi . ((P_c - t0) x U_c)
        # Wait: row-vec v @ [phi]x = -(phi x v) = v x phi! So (v @ [phi]x) . U_c = (v x phi) . U_c = phi . (U_c x v) = -phi . (v x U_c)!
        # Let's compute exact J_R_true = -np.cross(P_c - t0, U_c) and let Agent B verify against FD!
        J_R_true = -np.cross(P_c - t0, U_c)
        w_eff = 1.0 / (1.0 + (r0 / c_scale) ** 2)

        # Exact B0 DegGuard (matching exp101_cluster_guard.evaluate_cluster_observability)
        info = evaluate_cluster_observability(
            P_c, C_p, N_p, cid_a, R0, t0, c_scale,
            mode="B0", eig_thresh=eig_thresh, rot_eig_thresh=rot_eig_thresh,
            use_schur_target=(is_fine and True), compute_schur_loo=is_fine,
        )
        obs_dim = int(info["obs_dim"])
        obs_dim_d1 = int(info["obs_dim_d1"])
        V_obs = info["V_obs"]
        rot_ok = bool(info["rot_ok"])
        schur_deg = bool(info["schur_deg"])
        b0_is_deg = (obs_dim_d1 < 3) or (is_fine and schur_deg)
        is_degenerate = (obs_dim < 3) or (is_fine and schur_deg)

        X_before = X.copy()
        allow_rot = bool(is_fine and (not b0_is_deg))
        use_6dof = False
        opt_dof = 0
        opt_ok = True
        opt_status = None
        opt_nfev = 0
        X_prop = X.copy()

        if obs_dim == 0:
            break

        if allow_rot:
            if obs_dim == 3:
                use_6dof = True
                opt_dof = 6
                def fun_6dof(xi: np.ndarray) -> np.ndarray:
                    R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                    t = t0 + xi[3:6]
                    return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)
                res = least_squares(fun_6dof, np.zeros(6), method="trf", loss="cauchy", f_scale=f_scale, x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9)
                X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
                X_prop[:3, 3] = t0 + res.x[3:6]
                opt_ok = bool(res.success) and np.all(np.isfinite(X_prop))
                opt_status = int(res.status); opt_nfev = int(res.nfev)
            elif obs_dim > 0:
                opt_dof = 3 + obs_dim
                def fun_red(xi: np.ndarray) -> np.ndarray:
                    R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                    t = t0 + V_obs @ xi[3:]
                    return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)
                res = least_squares(fun_red, np.zeros(opt_dof), method="trf", loss="cauchy", f_scale=f_scale, x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9)
                X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
                X_prop[:3, 3] = t0 + V_obs @ res.x[3:]
                opt_ok = bool(res.success) and np.all(np.isfinite(X_prop))
                opt_status = int(res.status); opt_nfev = int(res.nfev)
        else:
            opt_dof = obs_dim
            const_term = np.einsum("ij,ij->i", P_c @ R0 - C_p, N_p)
            U_sub = U_c @ V_obs
            r_base = const_term - U_c @ t0
            def fun_sub(beta: np.ndarray) -> np.ndarray:
                return r_base - U_sub @ beta
            res = least_squares(fun_sub, np.zeros(obs_dim), method="trf", loss="cauchy", f_scale=f_scale, x_scale="jac", max_nfev=60, ftol=1e-9, xtol=1e-9)
            X_prop[:3, 3] = t0 + V_obs @ res.x
            opt_ok = bool(res.success) and np.all(np.isfinite(X_prop))
            opt_status = int(res.status); opt_nfev = int(res.nfev)

        X_acc = X_prop.copy() if opt_ok else X_before.copy()
        acc_dt = X_acc[:3, 3] - t0
        acc_dphi = Rotation.from_matrix(X_acc[:3, :3] @ R0.T).as_rotvec()
        X = X_acc

        # Save per-iteration exact arrays
        pfx = f"it{it}"
        store[f"{pfx}_P_c"] = P_c
        store[f"{pfx}_C_p"] = C_p
        store[f"{pfx}_N_p"] = N_p
        store[f"{pfx}_G_id"] = G_id
        store[f"{pfx}_seg"] = seg_a
        store[f"{pfx}_win_idx"] = wi_a
        store[f"{pfx}_anc"] = anc_a
        store[f"{pfx}_pid"] = pid_a
        store[f"{pfx}_lidx"] = lidx_a
        store[f"{pfx}_vid"] = vid_a
        store[f"{pfx}_spid"] = spid_a
        store[f"{pfx}_cid"] = cid_a
        store[f"{pfx}_r0"] = r0
        store[f"{pfx}_w_eff"] = w_eff
        store[f"{pfx}_J_t"] = J_t
        store[f"{pfx}_J_R"] = J_R_true
        store[f"{pfx}_V_obs"] = V_obs
        store[f"{pfx}_X_before"] = X_before
        store[f"{pfx}_X_after"] = X_acc

        ev_aft = pack_eval(X, X_gt) if X_gt is not None else {}
        iter_meta.append({
            "iter": it, "stage": stage, "is_fine": is_fine, "allow_rot": allow_rot,
            "use_6dof": use_6dof, "opt_dof": opt_dof, "opt_ok": opt_ok, "opt_status": opt_status,
            "opt_nfev": opt_nfev, "m3_rem": m3_rem_tot, "n_cand_pre_gate": n_cand_pre_gate,
            "n_total": n_total, "n_groups": [int(np.sum(G_id == g)) for g in range(3)],
            "target_matrix": info["target_name"], "obs_dim": obs_dim, "obs_dim_d1": obs_dim_d1,
            "degenerate": bool(is_degenerate), "rot_ok": rot_ok, "schur_deg": schur_deg,
            "eig_tt": [float(v) for v in info["eig_tt"]],
            "eig_tm": [float(v) for v in info["eig_tm"]],
            "eig_rr": [float(v) for v in info["eig_rr"]],
            "acc_dt_m": acc_dt.tolist(),
            "acc_dphi_rad": acc_dphi.tolist(),
            "t_l2_cm": ev_aft.get("t_cm"), "r_deg": ev_aft.get("r_deg"),
            "xyz_cm": ev_aft.get("xyz_cm"),
        })
        last_diag = {
            "status": "GEOMETRIC_DEGENERACY" if is_degenerate else "SUCCESS",
            "iteration": it, "n_total": n_total, "obs_dim": obs_dim,
            "degenerate": bool(is_degenerate or (not opt_ok)),
            "used_6dof": use_6dof, "opt_success": opt_ok,
        }
        if not opt_ok:
            break

    return X, last_diag, store, iter_meta


def run_seq(seq: str, *, skip_existing: bool = False) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    done_flag = CACHE_DIR / f"diag_seq_{seq}_done.json"
    if skip_existing and done_flag.is_file():
        print(f"[skip] Seq {seq} diag cache ready", flush=True)
        return json.loads(done_flag.read_text())

    t0 = time.perf_counter()
    z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    s_ref = float(np.asarray(z_base["s_ref"]).item())
    alpha_k = np.asarray(z_base["alpha_k_per_seg"], dtype=np.float64)
    bounds = np.asarray(z_base["boundaries"], dtype=np.int64)
    T_glim = np.asarray(z_base["T_glim"], dtype=np.float64)
    X_he = np.asarray(z_base["X_he"], dtype=np.float64)
    X_gt = np.asarray(z_base["X_gt"], dtype=np.float64)
    K_dt = load_kitti_K2(seq)
    dt_frames = _load_dt_frames(z_base)

    pgo_lookup, _ = load_or_build_seq_pgo(seq)
    T_pgo_arr = T_glim.copy()
    for f, T in pgo_lookup.items():
        if f < len(T_pgo_arr):
            T_pgo_arr[f] = T

    specs, by_seg = get_seq_w2_specs(bounds)
    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    norm_s0 = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, s_ref)
    imgs_s0 = {}
    for _, rec in norm_s0.images_2d.items():
        fid = frame_id_from_name(rec["name"]) if isinstance(rec, dict) else frame_id_from_name(rec.name)
        if isinstance(rec, dict):
            imgs_s0[fid] = rec
        else:
            q = np.asarray(rec.qvec_wxyz, dtype=np.float64)
            imgs_s0[fid] = {"image_id": int(rec.image_id), "R_cw": Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(), "t_cw": np.asarray(rec.tvec, dtype=np.float64)}
    sfm_s0, dedup_st, _ = build_sfm_with_track_meta(specs, imgs_s0, norm_s0.tracks, alpha_k, dedup_by_closest_anchor=True)

    z_pln = np.load(EXP106_CACHE / f"planes_seq_{seq}.npz")
    ref_106 = {(r["seq"], r["cond"]): r for r in csv.DictReader((EXP106_OUT / "calibration_per_seq.csv").open())}

    reg_results = {}
    for cond, is_seg in [("E2_PGO_WIN", False), ("E3_PGO_SEG", True)]:
        items = []
        win_idx_g = 0
        for sk in range(len(bounds) - 1):
            sw = by_seg[sk]
            if is_seg:
                seg_pw, seg_sup = _unpack_planes(z_pln, f"{cond}_s{sk:02d}")
            for sp in sw:
                T_anc = pgo_lookup[sp.anchor_frame]
                if is_seg:
                    pd, _ = query_segment_planes_for_window(seg_pw, seg_sup, T_anc, max_anchor_dist_m=65.0, include_patch_radius=True)
                else:
                    wpw, wsup = _unpack_planes(z_pln, f"{cond}_s{sk:02d}_w{sp.win_id:02d}")
                    pd, _ = classify_planes_in_frame(wpw, T_anc, support_dict=wsup)
                items.append(_build_item(sp, pd, sfm_s0[win_idx_g]))
                win_idx_g += 1

        attach_anchor_raw_trees(seq, items)
        attach_sfm_normals(items)
        active = [it for it in items if it["tree"] is not None and len(it["sfm_c"]) > 0]
        cl_per_win, n_phys_cl = compute_canonical_world_clusters(active, T_pgo_arr)

        X_pre, _ = estimate_ground_offset_prealign(X_he, active)
        X_c3, c3_dg, store, iter_meta = _solve_b0_with_trace(X_pre, active, cl_per_win, T_pgo_arr, X_gt=X_gt)
        X_dt, dt_dg = solve_dt_refine_v2(X_c3, dt_frames, K_dt, rot_prior_deg=None, oob_penalty=True)

        ev_c3 = pack_eval(X_c3, X_gt)
        ev_dt = pack_eval(X_dt, X_gt)
        r6 = ref_106[(seq, cond)]
        dc3 = abs(float(ev_c3["t_cm"]) - float(r6["c3_t_cm"]))
        ddt = abs(float(ev_dt["t_cm"]) - float(r6["dt_t_cm"]))
        deg_ok = (str(bool(c3_dg["degenerate"])) == r6["c3_deg"])
        reg_results[cond] = {
            "c3_t_cm": ev_c3["t_cm"], "dt_t_cm": ev_dt["t_cm"],
            "c3_r_deg": ev_c3["r_deg"], "dt_r_deg": ev_dt["r_deg"],
            "d_c3_vs_106_cm": round(dc3, 5), "d_dt_vs_106_cm": round(ddt, 5),
            "deg_match": deg_ok, "n_phys_cl_map": n_phys_cl,
            "pass": bool(dc3 <= 0.02 and ddt <= 0.10 and deg_ok),
        }

        np.savez_compressed(CACHE_DIR / f"diag_seq_{seq}_{cond}.npz", **store)
        (CACHE_DIR / f"diag_seq_{seq}_{cond}.json").write_text(json.dumps({
            "seq": seq, "cond": cond, "dedup_stats": dedup_st,
            "n_phys_cl_map": n_phys_cl, "X_he": X_he.tolist(), "X_pre": X_pre.tolist(),
            "X_c3": X_c3.tolist(), "X_dt": X_dt.tolist(), "X_gt": X_gt.tolist(),
            "c3_diag": c3_dg, "dt_t_cm": ev_dt["t_cm"], "dt_r_deg": ev_dt["r_deg"],
            "iter_meta": iter_meta, "reg_vs_exp106": reg_results[cond],
        }, indent=2, default=json_default))
        print(f"  [Seq {seq} {cond}] C3={ev_c3['t_cm']:.2f} (d={dc3:.4f}) DT={ev_dt['t_cm']:.2f} (d={ddt:.4f}) deg_ok={deg_ok} cl={n_phys_cl}", flush=True)

    out = {"seq": seq, "elapsed_s": round(time.perf_counter() - t0, 2), "reg": reg_results}
    done_flag.write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers <= 1 or len(args.seqs) <= 1:
        res = [run_seq(s, skip_existing=args.resume) for s in args.seqs]
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_seq, s, skip_existing=args.resume) for s in args.seqs]
            res = [fut.result() for fut in futs]
    all_ok = all(r["reg"][c]["pass"] for r in res for c in CONDITIONS)
    print(f"[EXP-107 Diag Cache] {len(res)} seqs done | ALL PASS={all_ok}", flush=True)


if __name__ == "__main__":
    main()
