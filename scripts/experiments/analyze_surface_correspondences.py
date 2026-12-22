#!/usr/bin/env python3
"""Correspondence Quality, Stability, and GT Diagnostics for SPADE-Calib Stage 1 Surface C3.

Reads ONLY from the shared precomputed trace cache (no BALM2 re-run, no raw KITTI reads):
  /home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/surface_diag_cache/

Outputs (written to results/surface_failure_diagnosis_20261222/):
  1. correspondence_quality.csv   (EXP-B-2)
  2. correspondence_stability.csv (EXP-B-3)
  3. gt_correspondence_diag.csv   (EXP-B-4)

Note on plane patch support:
  BALM2 does not export exact patch hull/bounds. `proxy_patch_frac_tang_le_2sqrt_l2`
  and `proxy_patch_frac_tang_le_1m` (half of voxel_size=2.0 m) are explicitly proxy
  indicators of tangential support, NOT exact patch containment checks.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/surface_diag_cache"
)
OUT_DIR = Path("/home/myungw00/PROJECT/SPADE-Calib/results/surface_failure_diagnosis_20261222")
SEQS = ["01", "04", "06", "07"]
GROUP_NAMES = {0: "Ground", 1: "Wall_X", 2: "Wall_Y"}
VOXEL_SIZE_M = 2.0


def pose_err(X: np.ndarray, X_gt: np.ndarray) -> tuple[float, float]:
    t_cm = float(np.linalg.norm(X[:3, 3] - X_gt[:3, 3]) * 100.0)
    r_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(X[:3, :3] @ X_gt[:3, :3].T).as_rotvec())))
    return t_cm, r_deg


def fmt(val: float | int | None, ndigits: int = 6) -> str:
    if val is None:
        return ""
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    v = float(val)
    if not np.isfinite(v):
        return ""
    return f"{v:.{ndigits}f}"


def qstats(arr: np.ndarray) -> dict[str, float]:
    if len(arr) == 0:
        return {"mean": np.nan, "med": np.nan, "p10": np.nan, "p90": np.nan, "std": np.nan}
    return {
        "mean": float(np.mean(arr)),
        "med": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
        "std": float(np.std(arr)),
    }


def concentration_stats(win_idx: np.ndarray, pln_local_idx: np.ndarray, pln_voxel_id: np.ndarray) -> dict[str, float | int]:
    n = len(win_idx)
    if n == 0:
        return {
            "n_uniq_planes": 0,
            "n_uniq_voxels": 0,
            "top1_plane_share": np.nan,
            "top5_plane_share": np.nan,
            "max_matches_per_plane": 0,
        }
    pln_keys = np.column_stack([win_idx.astype(np.int64), pln_local_idx.astype(np.int64)])
    _, counts = np.unique(pln_keys, axis=0, return_counts=True)
    counts_sorted = np.sort(counts)[::-1]
    vox_keys = np.column_stack([win_idx.astype(np.int64), pln_voxel_id.astype(np.int64)])
    n_uniq_vox = int(len(np.unique(vox_keys, axis=0)))
    return {
        "n_uniq_planes": int(len(counts_sorted)),
        "n_uniq_voxels": n_uniq_vox,
        "top1_plane_share": float(counts_sorted[0] / n),
        "top5_plane_share": float(np.sum(counts_sorted[:5]) / n),
        "max_matches_per_plane": int(counts_sorted[0]),
    }


def compute_key_iters(meta: dict) -> dict[int, list[str]]:
    X_gt = np.asarray(meta["X_gt"], dtype=np.float64)
    dts = []
    for it_d in meta["iters"]:
        tb, _ = pose_err(np.asarray(it_d["X_before"], dtype=np.float64), X_gt)
        ta, _ = pose_err(np.asarray(it_d["X_accepted"], dtype=np.float64), X_gt)
        dts.append((int(it_d["iter"]), ta - tb))
    tags: dict[int, list[str]] = {it: [] for it, _ in dts}
    if not dts:
        return tags
    max_it, max_dt = max(dts, key=lambda x: x[1])
    min_it, min_dt = min(dts, key=lambda x: x[1])
    if max_dt > 0.5:
        tags[max_it].append("post_div")
        if max_it > 0:
            tags[max_it - 1].append("pre_div")
        else:
            tags[0].append("pre_div_at_start")
    if min_dt < -0.5:
        tags[min_it].append("largest_imp")
    tags[dts[-1][0]].append("final_c3")
    return tags


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    quality_rows: list[dict] = []
    stability_rows: list[dict] = []
    gt_rows: list[dict] = []

    for seq in SEQS:
        meta = json.loads((CACHE_DIR / f"seq_{seq}_meta.json").read_text(encoding="utf-8"))
        npz = np.load(CACHE_DIR / f"seq_{seq}_trace.npz", allow_pickle=False)
        X_gt = np.asarray(meta["X_gt"], dtype=np.float64)
        key_tags = compute_key_iters(meta)

        iters_meta = {int(d["iter"]): d for d in meta["iters"]}
        it_list = sorted(iters_meta.keys())

        # Quick sanity check on GT rematch residuals
        for it in it_list:
            g_P = npz[f"it{it}_gt_rematch_P_c"]
            g_C = npz[f"it{it}_gt_rematch_C_p"]
            g_N = npz[f"it{it}_gt_rematch_N_p"]
            g_r = npz[f"it{it}_gt_rematch_r_gt"]
            if len(g_P) > 0:
                T_lc_gt = np.linalg.inv(X_gt)
                pl_gt = g_P @ T_lc_gt[:3, :3].T + T_lc_gt[:3, 3]
                r_chk = np.einsum("ij,ij->i", pl_gt - g_C, g_N)
                max_diff = float(np.max(np.abs(r_chk - g_r)))
                if max_diff > 1e-6:
                    print(f"[WARN] seq {seq} it {it}: gt_rematch_r_gt max diff = {max_diff:.3e}")

        # ------------------------------------------------------------------
        # EXP-B-2: Correspondence Quality
        # ------------------------------------------------------------------
        for it in it_list:
            im = iters_meta[it]
            Xb = np.asarray(im["X_before"], dtype=np.float64)
            Xa = np.asarray(im["X_accepted"], dtype=np.float64)
            R_cl = Xb[:3, :3]
            tb_cm, rb_deg = pose_err(Xb, X_gt)
            ta_cm, ra_deg = pose_err(Xa, X_gt)

            P_c = npz[f"it{it}_P_c"]
            N_p = npz[f"it{it}_N_p"]
            G_id = npz[f"it{it}_G_id"]
            r_bef = npz[f"it{it}_r_before"]
            r_aft = npz[f"it{it}_r_after"]
            eucl = npz[f"it{it}_eucl_dist"]
            tang = npz[f"it{it}_tang_dist"]
            has_n = npz[f"it{it}_sfm_has_n"].astype(bool)
            sfm_n = npz[f"it{it}_sfm_n"]
            sfm_plan = npz[f"it{it}_sfm_planarity"]
            sfm_l1 = npz[f"it{it}_sfm_l1"]
            sfm_trk = npz[f"it{it}_sfm_track_len"]
            sfm_rep = npz[f"it{it}_sfm_reproj_err"]
            sfm_tri = npz[f"it{it}_sfm_triang_deg"]
            pln_th = npz[f"it{it}_pln_th"]
            pln_eig = npz[f"it{it}_pln_eigvals"]
            pln_npts = npz[f"it{it}_pln_n_pts"]
            pln_nscn = npz[f"it{it}_pln_n_scans"]
            win_idx = npz[f"it{it}_win_idx"]
            pln_loc = npz[f"it{it}_pln_local_idx"]
            pln_vox = npz[f"it{it}_pln_voxel_id"]
            sfm_pid = npz[f"it{it}_sfm_pid"]
            m3_rows = npz[f"it{it}_m3_removed_rows"]  # [win_idx, sfm_local_idx, pln_local_idx, r_before, eucl_dist]

            n_iter = len(P_c)
            n_sfm_l = sfm_n @ R_cl
            ndot = np.clip(np.abs(np.einsum("ij,ij->i", n_sfm_l, N_p)), 0.0, 1.0)
            norm_ang_deg = np.degrees(np.arccos(ndot))
            cam_range = np.linalg.norm(P_c, axis=1)
            cam_z = P_c[:, 2]
            l2 = np.maximum(pln_eig[:, 2], 0.0)
            sqrt_l2 = np.sqrt(l2)

            # M3 removed residual sign breakdown
            m3_n_rows = int(len(m3_rows))
            if m3_n_rows > 0:
                m3_r = m3_rows[:, 3]
                m3_e = m3_rows[:, 4]
                m3_neg = int(np.sum(m3_r < 0.0))
                m3_pos = int(np.sum(m3_r > 0.0))
                m3_zero = int(np.sum(m3_r == 0.0))
                m3_neg_frac = float(m3_neg / m3_n_rows)
                m3_r_med = float(np.median(m3_r))
                m3_r_mean = float(np.mean(m3_r))
                m3_e_med = float(np.median(m3_e))
            else:
                m3_neg = m3_pos = m3_zero = 0
                m3_neg_frac = m3_r_med = m3_r_mean = m3_e_med = np.nan

            for g_name, g_mask in [
                ("ALL", np.ones(n_iter, dtype=bool)),
                ("Ground", G_id == 0),
                ("Wall_X", G_id == 1),
                ("Wall_Y", G_id == 2),
            ]:
                for hn_name, hn_mask in [
                    ("ALL", np.ones(n_iter, dtype=bool)),
                    ("True", has_n),
                    ("False", ~has_n),
                ]:
                    sel = g_mask & hn_mask
                    nm = int(np.sum(sel))
                    if nm == 0:
                        continue

                    rb_s = qstats(r_bef[sel])
                    ra_s = qstats(r_aft[sel])
                    arb_s = qstats(np.abs(r_bef[sel]))
                    ara_s = qstats(np.abs(r_aft[sel]))
                    e_s = qstats(eucl[sel])
                    t_s = qstats(tang[sel])
                    na_s = qstats(norm_ang_deg[sel])
                    pl_s = qstats(sfm_plan[sel])
                    l1_s = qstats(sfm_l1[sel])
                    trk_s = qstats(sfm_trk[sel])
                    rep_s = qstats(sfm_rep[sel])
                    tri_s = qstats(sfm_tri[sel])
                    rng_s = qstats(cam_range[sel])
                    cz_s = qstats(cam_z[sel])
                    pth_s = qstats(pln_th[sel])
                    pnpt_s = qstats(pln_npts[sel])
                    pnsc_s = qstats(pln_nscn[sel])
                    c_st = concentration_stats(win_idx[sel], pln_loc[sel], pln_vox[sel])

                    n_u_wp = int(len(np.unique(np.column_stack([win_idx[sel], sfm_pid[sel]]), axis=0)))
                    n_u_pg = int(len(np.unique(sfm_pid[sel])))
                    show_m3 = g_name in ("ALL", "Ground") and hn_name == "ALL"

                    quality_rows.append({
                        "seq": seq,
                        "it": it,
                        "stage": im["stage"],
                        "is_fine": int(bool(im["is_fine"])),
                        "rad_m": fmt(im["rad"], 2),
                        "mp_w_m": fmt(im["mp_w"], 2),
                        "mp_g_m": fmt(im["mp_g"], 2),
                        "f_scale_solver": fmt(im["f_scale_solver"], 3),
                        "use_m3": int(bool(im["use_m3"])),
                        "used_6dof": int(bool(im["used_6dof"])),
                        "status": im["status"],
                        "key_iter": "|".join(key_tags[it]),
                        "t_before_cm": fmt(tb_cm, 4),
                        "t_after_cm": fmt(ta_cm, 4),
                        "dt_cm": fmt(ta_cm - tb_cm, 4),
                        "r_before_deg": fmt(rb_deg, 4),
                        "r_after_deg": fmt(ra_deg, 4),
                        "plane_group": g_name,
                        "has_n_slice": hn_name,
                        "n_matches": nm,
                        "share_of_iter": fmt(nm / max(n_iter, 1), 6),
                        "n_has_n_true": int(np.sum(has_n[sel])),
                        "frac_has_n_true": fmt(float(np.mean(has_n[sel])), 6),
                        "r_bef_mean": fmt(rb_s["mean"], 6),
                        "r_bef_med": fmt(rb_s["med"], 6),
                        "r_bef_p10": fmt(rb_s["p10"], 6),
                        "r_bef_p90": fmt(rb_s["p90"], 6),
                        "r_bef_std": fmt(rb_s["std"], 6),
                        "r_aft_mean": fmt(ra_s["mean"], 6),
                        "r_aft_med": fmt(ra_s["med"], 6),
                        "r_aft_p10": fmt(ra_s["p10"], 6),
                        "r_aft_p90": fmt(ra_s["p90"], 6),
                        "r_aft_std": fmt(ra_s["std"], 6),
                        "abs_r_bef_mean": fmt(arb_s["mean"], 6),
                        "abs_r_bef_med": fmt(arb_s["med"], 6),
                        "abs_r_bef_p90": fmt(arb_s["p90"], 6),
                        "abs_r_aft_mean": fmt(ara_s["mean"], 6),
                        "abs_r_aft_med": fmt(ara_s["med"], 6),
                        "abs_r_aft_p90": fmt(ara_s["p90"], 6),
                        "eucl_mean": fmt(e_s["mean"], 6),
                        "eucl_med": fmt(e_s["med"], 6),
                        "eucl_p90": fmt(e_s["p90"], 6),
                        "tang_mean": fmt(t_s["mean"], 6),
                        "tang_med": fmt(t_s["med"], 6),
                        "tang_p90": fmt(t_s["p90"], 6),
                        "proxy_patch_frac_tang_le_2sqrt_l2": fmt(float(np.mean(tang[sel] <= 2.0 * sqrt_l2[sel])), 6),
                        "proxy_patch_frac_tang_le_1m": fmt(float(np.mean(tang[sel] <= 0.5 * VOXEL_SIZE_M)), 6),
                        "norm_ang_deg_med": fmt(na_s["med"], 4),
                        "norm_ang_deg_p90": fmt(na_s["p90"], 4),
                        "norm_ang_frac_gt30": fmt(float(np.mean(norm_ang_deg[sel] > 30.0)), 6),
                        "sfm_planarity_med": fmt(pl_s["med"], 6),
                        "sfm_planarity_p90": fmt(pl_s["p90"], 6),
                        "sfm_l1_med": fmt(l1_s["med"], 6),
                        "sfm_l1_p10": fmt(l1_s["p10"], 6),
                        "sfm_track_len_med": fmt(trk_s["med"], 3),
                        "sfm_track_len_p10": fmt(trk_s["p10"], 3),
                        "sfm_reproj_err_med": fmt(rep_s["med"], 4),
                        "sfm_reproj_err_p90": fmt(rep_s["p90"], 4),
                        "sfm_triang_deg_med": fmt(tri_s["med"], 4),
                        "sfm_triang_deg_p10": fmt(tri_s["p10"], 4),
                        "cam_range_med": fmt(rng_s["med"], 4),
                        "cam_range_p90": fmt(rng_s["p90"], 4),
                        "cam_z_med": fmt(cz_s["med"], 4),
                        "cam_z_p90": fmt(cz_s["p90"], 4),
                        "pln_th_med": fmt(pth_s["med"], 6),
                        "pln_th_p90": fmt(pth_s["p90"], 6),
                        "pln_n_pts_med": fmt(pnpt_s["med"], 2),
                        "pln_n_pts_p10": fmt(pnpt_s["p10"], 2),
                        "pln_n_scans_med": fmt(pnsc_s["med"], 2),
                        "pln_n_scans_p10": fmt(pnsc_s["p10"], 2),
                        "n_uniq_planes": c_st["n_uniq_planes"],
                        "n_uniq_voxels": c_st["n_uniq_voxels"],
                        "top1_plane_share": fmt(c_st["top1_plane_share"], 6),
                        "top5_plane_share": fmt(c_st["top5_plane_share"], 6),
                        "max_matches_per_plane": c_st["max_matches_per_plane"],
                        "n_uniq_win_pid": n_u_wp,
                        "n_uniq_pid_global": n_u_pg,
                        "frac_cross_win_dup_pid": fmt(1.0 - (n_u_pg / max(n_u_wp, 1)), 6),
                        "m3_bef": im["m3_bef"] if show_m3 else "",
                        "m3_aft": im["m3_aft"] if show_m3 else "",
                        "m3_rem": im["m3_rem"] if show_m3 else "",
                        "m3_rem_ratio": fmt(im["m3_rem"] / im["m3_bef"], 6) if (show_m3 and im["m3_bef"] > 0) else "",
                        "m3_rem_n_rows": m3_n_rows if show_m3 else "",
                        "m3_rem_r_neg_cnt": m3_neg if show_m3 else "",
                        "m3_rem_r_pos_cnt": m3_pos if show_m3 else "",
                        "m3_rem_r_zero_cnt": m3_zero if show_m3 else "",
                        "m3_rem_r_neg_frac": fmt(m3_neg_frac, 6) if show_m3 else "",
                        "m3_rem_r_med": fmt(m3_r_med, 6) if show_m3 else "",
                        "m3_rem_r_mean": fmt(m3_r_mean, 6) if show_m3 else "",
                        "m3_rem_eucl_med": fmt(m3_e_med, 6) if show_m3 else "",
                    })

        # ------------------------------------------------------------------
        # EXP-B-3: Correspondence Stability (it -> it+1)
        # ------------------------------------------------------------------
        for it_prev, it_next in zip(it_list[:-1], it_list[1:]):
            w0 = npz[f"it{it_prev}_win_idx"].astype(np.int64)
            pid0 = npz[f"it{it_prev}_sfm_pid"].astype(np.int64)
            pln0 = npz[f"it{it_prev}_pln_local_idx"].astype(np.int64)
            vox0 = npz[f"it{it_prev}_pln_voxel_id"].astype(np.int64)
            g0 = npz[f"it{it_prev}_G_id"].astype(np.int64)
            c0 = npz[f"it{it_prev}_C_p"]
            n0 = npz[f"it{it_prev}_N_p"]
            hn0 = npz[f"it{it_prev}_sfm_has_n"].astype(bool)

            w1 = npz[f"it{it_next}_win_idx"].astype(np.int64)
            pid1 = npz[f"it{it_next}_sfm_pid"].astype(np.int64)
            pln1 = npz[f"it{it_next}_pln_local_idx"].astype(np.int64)
            vox1 = npz[f"it{it_next}_pln_voxel_id"].astype(np.int64)
            g1 = npz[f"it{it_next}_G_id"].astype(np.int64)
            c1 = npz[f"it{it_next}_C_p"]
            n1 = npz[f"it{it_next}_N_p"]
            hn1 = npz[f"it{it_next}_sfm_has_n"].astype(bool)

            map0 = {(int(a), int(b)): idx for idx, (a, b) in enumerate(zip(w0, pid0))}
            map1 = {(int(a), int(b)): idx for idx, (a, b) in enumerate(zip(w1, pid1))}
            assert len(map0) == len(w0), f"Duplicate (win_idx, sfm_pid) in seq {seq} it {it_prev}"
            assert len(map1) == len(w1), f"Duplicate (win_idx, sfm_pid) in seq {seq} it {it_next}"

            for g_name, g_val in [("ALL", None), ("Ground", 0), ("Wall_X", 1), ("Wall_Y", 2)]:
                if g_val is None:
                    prev_idx = np.arange(len(w0))
                    next_idx = np.arange(len(w1))
                else:
                    prev_idx = np.flatnonzero(g0 == g_val)
                    next_idx = np.flatnonzero(g1 == g_val)

                prev_keys = {(int(w0[i]), int(pid0[i])): i for i in prev_idx}
                next_keys_set = {(int(w1[j]), int(pid1[j])) for j in next_idx}

                ret_i, ret_j, drop_i = [], [], []
                for k, i in prev_keys.items():
                    j = map1.get(k)
                    if j is not None:
                        ret_i.append(i)
                        ret_j.append(j)
                    else:
                        drop_i.append(i)
                # New relative to prev_keys (if g_val is None, all in next not in prev; if group slice, new points entering this group)
                new_j = [j for j in next_idx if (int(w1[j]), int(pid1[j])) not in prev_keys]

                n_prev = len(prev_idx)
                n_next = len(next_idx)
                n_ret = len(ret_i)
                n_drop = len(drop_i)
                n_new = len(new_j)

                if n_prev == 0 and n_next == 0:
                    continue

                if n_ret > 0:
                    ri = np.asarray(ret_i, dtype=np.int64)
                    rj = np.asarray(ret_j, dtype=np.int64)
                    switched = (w0[ri] != w1[rj]) | (pln0[ri] != pln1[rj])
                    n_sw = int(np.sum(switched))
                    ang_chg = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", n0[ri], n1[rj])), 0.0, 1.0)))
                    plane_off = np.abs(np.einsum("ij,ij->i", n0[ri], c1[rj] - c0[ri]))
                    same_geom = (ang_chg <= 10.0) & (plane_off <= 0.25)
                    n_same_vox_sw = int(np.sum(switched & same_geom))
                    n_true_geom_sw = int(np.sum(switched & ~same_geom))
                    gw_sw = ((g0[ri] == 0) != (g1[rj] == 0))
                    n_gw_sw = int(np.sum(gw_sw))
                    ang_med = float(np.median(ang_chg))
                    ang_p90 = float(np.percentile(ang_chg, 90))
                    if n_sw > 0:
                        ang_sw_med = float(np.median(ang_chg[switched]))
                        ang_sw_p90 = float(np.percentile(ang_chg[switched], 90))
                    else:
                        ang_sw_med = ang_sw_p90 = np.nan
                else:
                    n_sw = n_same_vox_sw = n_true_geom_sw = n_gw_sw = 0
                    ang_med = ang_p90 = ang_sw_med = ang_sw_p90 = np.nan

                c_prev = concentration_stats(w0[prev_idx], pln0[prev_idx], vox0[prev_idx]) if n_prev > 0 else {
                    "top1_plane_share": np.nan, "top5_plane_share": np.nan
                }
                c_next = concentration_stats(w1[next_idx], pln1[next_idx], vox1[next_idx]) if n_next > 0 else {
                    "top1_plane_share": np.nan, "top5_plane_share": np.nan
                }
                t1_d = (
                    c_next["top1_plane_share"] - c_prev["top1_plane_share"]
                    if np.isfinite(c_next["top1_plane_share"]) and np.isfinite(c_prev["top1_plane_share"])
                    else np.nan
                )
                t5_d = (
                    c_next["top5_plane_share"] - c_prev["top5_plane_share"]
                    if np.isfinite(c_next["top5_plane_share"]) and np.isfinite(c_prev["top5_plane_share"])
                    else np.nan
                )
                drop_hn_false = float(np.mean(~hn0[np.asarray(drop_i, dtype=np.int64)])) if n_drop > 0 else np.nan
                new_hn_false = float(np.mean(~hn1[np.asarray(new_j, dtype=np.int64)])) if n_new > 0 else np.nan

                stability_rows.append({
                    "seq": seq,
                    "it_prev": it_prev,
                    "it_next": it_next,
                    "transition": f"{it_prev}->{it_next}",
                    "plane_group_prev": g_name,
                    "n_prev": n_prev,
                    "n_next": n_next,
                    "n_retained": n_ret,
                    "n_dropped": n_drop,
                    "n_new": n_new,
                    "retention_ratio": fmt(n_ret / n_prev, 6) if n_prev > 0 else "",
                    "drop_ratio": fmt(n_drop / n_prev, 6) if n_prev > 0 else "",
                    "new_ratio": fmt(n_new / n_next, 6) if n_next > 0 else "",
                    "n_plane_switch_raw": n_sw,
                    "plane_switch_ratio_raw": fmt(n_sw / n_ret, 6) if n_ret > 0 else "",
                    "n_same_plane_voxel_switch": n_same_vox_sw,
                    "same_plane_voxel_switch_ratio": fmt(n_same_vox_sw / n_ret, 6) if n_ret > 0 else "",
                    "n_true_geom_plane_switch": n_true_geom_sw,
                    "true_geom_plane_switch_ratio": fmt(n_true_geom_sw / n_ret, 6) if n_ret > 0 else "",
                    "n_ground_wall_switch": n_gw_sw,
                    "ground_wall_switch_ratio": fmt(n_gw_sw / n_ret, 6) if n_ret > 0 else "",
                    "normal_change_deg_med": fmt(ang_med, 4),
                    "normal_change_deg_p90": fmt(ang_p90, 4),
                    "normal_change_switched_deg_med": fmt(ang_sw_med, 4),
                    "normal_change_switched_deg_p90": fmt(ang_sw_p90, 4),
                    "top1_plane_share_prev": fmt(c_prev["top1_plane_share"], 6),
                    "top1_plane_share_next": fmt(c_next["top1_plane_share"], 6),
                    "top1_plane_share_delta": fmt(t1_d, 6),
                    "top5_plane_share_prev": fmt(c_prev["top5_plane_share"], 6),
                    "top5_plane_share_next": fmt(c_next["top5_plane_share"], 6),
                    "top5_plane_share_delta": fmt(t5_d, 6),
                    "dropped_has_n_false_frac": fmt(drop_hn_false, 6),
                    "new_has_n_false_frac": fmt(new_hn_false, 6),
                })

        # ------------------------------------------------------------------
        # EXP-B-4: GT Correspondence Diagnostics
        # ------------------------------------------------------------------
        for it in it_list:
            im = iters_meta[it]
            s_rgt = npz[f"it{it}_r_gt"]
            s_g = npz[f"it{it}_G_id"]
            s_hn = npz[f"it{it}_sfm_has_n"].astype(bool)
            m_rgt = npz[f"it{it}_gt_rematch_r_gt"]
            m_g = npz[f"it{it}_gt_rematch_G_id"]

            s_grp_str = "/".join(str(x) for x in im["n_groups"])
            m_grp_str = "/".join(str(x) for x in im["gt_rematch_n_groups"])

            for g_name, g_val in [("ALL", None), ("Ground", 0), ("Wall_X", 1), ("Wall_Y", 2)]:
                s_mask = np.ones(len(s_rgt), dtype=bool) if g_val is None else (s_g == g_val)
                m_mask = np.ones(len(m_rgt), dtype=bool) if g_val is None else (m_g == g_val)

                sr = s_rgt[s_mask]
                mr = m_rgt[m_mask]
                shn = s_hn[s_mask]
                ns = len(sr)
                nm = len(mr)
                if ns == 0 and nm == 0:
                    continue

                sr_s = qstats(sr)
                asr_s = qstats(np.abs(sr))
                mr_s = qstats(mr)
                amr_s = qstats(np.abs(mr))

                s_gt025 = float(np.mean(np.abs(sr) > 0.25)) if ns > 0 else np.nan
                s_gt050 = float(np.mean(np.abs(sr) > 0.50)) if ns > 0 else np.nan
                m_gt025 = float(np.mean(np.abs(mr) > 0.25)) if nm > 0 else np.nan
                m_gt050 = float(np.mean(np.abs(mr) > 0.50)) if nm > 0 else np.nan
                s_hnt_med = float(np.median(np.abs(sr[shn]))) if np.any(shn) else np.nan
                s_hnf_med = float(np.median(np.abs(sr[~shn]))) if np.any(~shn) else np.nan

                d_abs_med = (asr_s["med"] - amr_s["med"]) if (ns > 0 and nm > 0) else np.nan
                d_sig_med = (sr_s["med"] - mr_s["med"]) if (ns > 0 and nm > 0) else np.nan
                ratio_abs_med = (asr_s["med"] / amr_s["med"]) if (ns > 0 and nm > 0 and amr_s["med"] > 1e-12) else np.nan

                gt_rows.append({
                    "seq": seq,
                    "it": it,
                    "stage": im["stage"],
                    "is_fine": int(bool(im["is_fine"])),
                    "key_iter": "|".join(key_tags[it]),
                    "plane_group": g_name,
                    "solver_n": ns,
                    "solver_n_groups_G_WX_WY": s_grp_str,
                    "solver_has_n_false_frac": fmt(float(np.mean(~shn)), 6) if ns > 0 else "",
                    "solver_r_gt_mean": fmt(sr_s["mean"], 6),
                    "solver_r_gt_med": fmt(sr_s["med"], 6),
                    "solver_r_gt_p10": fmt(sr_s["p10"], 6),
                    "solver_r_gt_p90": fmt(sr_s["p90"], 6),
                    "solver_abs_r_gt_med": fmt(asr_s["med"], 6),
                    "solver_abs_r_gt_p90": fmt(asr_s["p90"], 6),
                    "solver_frac_abs_gt_025": fmt(s_gt025, 6),
                    "solver_frac_abs_gt_050": fmt(s_gt050, 6),
                    "solver_has_n_true_abs_r_gt_med": fmt(s_hnt_med, 6),
                    "solver_has_n_false_abs_r_gt_med": fmt(s_hnf_med, 6),
                    "rematch_n": nm,
                    "rematch_n_groups_G_WX_WY": m_grp_str,
                    "rematch_r_gt_mean": fmt(mr_s["mean"], 6),
                    "rematch_r_gt_med": fmt(mr_s["med"], 6),
                    "rematch_r_gt_p10": fmt(mr_s["p10"], 6),
                    "rematch_r_gt_p90": fmt(mr_s["p90"], 6),
                    "rematch_abs_r_gt_med": fmt(amr_s["med"], 6),
                    "rematch_abs_r_gt_p90": fmt(amr_s["p90"], 6),
                    "rematch_frac_abs_gt_025": fmt(m_gt025, 6),
                    "rematch_frac_abs_gt_050": fmt(m_gt050, 6),
                    "delta_n_rematch_minus_solver": nm - ns,
                    "delta_abs_med_solver_minus_rematch": fmt(d_abs_med, 6),
                    "delta_signed_med_solver_minus_rematch": fmt(d_sig_med, 6),
                    "ratio_abs_med_solver_over_rematch": fmt(ratio_abs_med, 4),
                })

    q_path = OUT_DIR / "correspondence_quality.csv"
    s_path = OUT_DIR / "correspondence_stability.csv"
    g_path = OUT_DIR / "gt_correspondence_diag.csv"
    write_csv(q_path, quality_rows, list(quality_rows[0].keys()))
    write_csv(s_path, stability_rows, list(stability_rows[0].keys()))
    write_csv(g_path, gt_rows, list(gt_rows[0].keys()))
    print(f"Wrote {q_path} ({len(quality_rows)} rows)")
    print(f"Wrote {s_path} ({len(stability_rows)} rows)")
    print(f"Wrote {g_path} ({len(gt_rows)} rows)")


if __name__ == "__main__":
    main()
