#!/usr/bin/env python3
"""Tasks 3 & 4 Combined Diagnostic (All 11 KITTI Sequences, 00-10):
  - Task 3: J5 Latent Tri-Depth Schur BA Deep Diagnostic (zero changes to solver hyperparameters!):
      * Execution / fallback reason, valid tracks & obs
      * Initial/final total, plane (E_P), and motion (E_M) costs
      * LM iterations, final |dx|, extrinsic delta (cm / deg)
      * Latent depth shift distribution |d_final - d_init| (med, p90, max cm)
      * Information matrix BEFORE vs AFTER depth Schur marginalization:
          H_XX (fixed-depth) vs H_bar = H_XX - H_Xd H_dd^{-1} H_dX (latent-depth)
          Marginalized translation eigenvalues H_{t|R} before & after depth elimination,
          information retention ratio, and weakest observable direction (camera xyz).
      * Solution difference between D (C3->DT) and F2 (C3->J5->DT) from saved summary.json.
  - Task 4: Controlled EXP-B Rotation-Sensitivity Parity Check:
      * Compares |d^M(t+dt) - d^M(t)| and |d^M - d^P| between low-rot (<2 deg) and high-rot (>=5 deg)
        within the EXACT SAME matched parallax (4-10 deg) and depth (8-20 m) bin,
        plus bearing angle (off-axis vs near-epipole <10 deg from optical axis).
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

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
from diagnose_tridepth_motion import build_tridepth_tracks
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import get_git_commit
from eval_exp_c_tridepth_joint import pack_tracks_for_optimization, skew
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_improvements_64ch import exact_within_dp_partition
from eval_normal_c2f_calib import attach_sfm_normals
from eval_pbacalib_rayplane import extract_window_with_poses
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.scale_segmentation import estimate_pair_scales

SRC_ABL = ROOT / "outputs" / "eval_core_ablation_af_all11_20261221" / "summary.json"
OUT_DIR = ROOT / "results" / "paper_audit_20261221"


def t_marg_eigs_and_weakest(H6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """From 6x6 information matrix [rot(0:3), trans(3:6)], compute rotation-marginalized
    translation information H_{t|R} = H_tt - H_tR H_RR^+ H_Rt, eigenvalues, and weakest unit vector."""
    H_rr = H6[:3, :3]
    H_rt = H6[:3, 3:6]
    H_tt = H6[3:6, 3:6]
    H_tm = H_tt - H_rt.T @ np.linalg.pinv(H_rr, rcond=1e-9) @ H_rt
    H_tm = 0.5 * (H_tm + H_tm.T)
    eigs, vecs = np.linalg.eigh(H_tm)
    return eigs, vecs[:, 0]


def run_j5_instrumented(
    X_init: np.ndarray,
    multi_items: list[dict],
    images_2d: dict,
    K: np.ndarray,
    *,
    outer_iters: int = 2,
    lm_iters: int = 15,
    sigma_u_px: float = 1.5,
    sigma_p_min_m: float = 0.03,
    min_tracks: int = 50,
    min_obs: int = 500,
    min_t_marg_eig: float = 1.0,
) -> dict:
    """Identical math/hyperparameters to solve_latent_depth_schur_ba(use_tridepth_weights=True),
    with full internal instrumentation for Task 3."""
    X = X_init.copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    outer_logs = []

    for oit in range(outer_iters):
        pk = pack_tracks_for_optimization(X, multi_items, images_2d, K, min_parallax_deg=1.5)
        if pk is None or pk["n_tracks"] < min_tracks or pk["n_obs"] < min_obs:
            return {
                "executed": False,
                "fallback_reason": "insufficient_obs",
                "n_tracks": 0 if pk is None else int(pk["n_tracks"]),
                "n_obs": 0 if pk is None else int(pk["n_obs"]),
                "outer_logs": outer_logs,
            }

        N, M = pk["n_tracks"], pk["n_obs"]
        q_i, c_l, n_l, th = pk["q_i"], pk["c_l"], pk["n_l"], pk["th"]
        tid, u_j, RA, tA = pk["o_tid"], pk["o_uj"], pk["o_RA"], pk["o_tA"]

        inv_sig_p = 1.0 / np.sqrt(sigma_p_min_m ** 2 + th ** 2)
        inv_sig_u = 1.0 / sigma_u_px
        w_p_base = pk["w_surf"].copy() * max(1.0, 0.5 * (float(M) / float(N)))
        par_w = (pk["o_par"] ** 2) / (pk["o_par"] ** 2 + 2.5 ** 2)
        rot_w = 1.0 / (1.0 + (pk["o_rot"] / 4.0) ** 2)
        w_m_base = par_w * rot_w

        d_init = np.clip(0.5 * (pk["d_plane"] + pk["d_motion"]), 1.5, 60.0)
        d = d_init.copy()

        def eval_sys(X_e, d_e, need_hess=True):
            R, t = X_e[:3, :3], X_e[:3, 3]
            q_p = d_e[:, None] * q_i - t[None, :]
            u_n = n_l @ R.T
            r_p = np.einsum("ij,ij->i", q_p @ R - c_l, n_l) * inv_sig_p
            z_p = r_p * r_p
            cost_p = float(np.sum(w_p_base * np.log1p(z_p)))

            q_o = q_i[tid]
            qp_o = q_p[tid]
            R_RA = np.einsum("ij,njk->nik", R, RA)
            R_ji = np.einsum("nij,kj->nik", R_RA, R)
            RtA = tA @ R.T
            p_cj = np.einsum("nij,nj->ni", R_ji, qp_o) + RtA + t[None, :]
            zc = np.maximum(p_cj[:, 2], 0.5)
            du = (fx * p_cj[:, 0] / zc + cx - u_j[:, 0]) * inv_sig_u
            dv = (fy * p_cj[:, 1] / zc + cy - u_j[:, 1]) * inv_sig_u
            z_m = du * du + dv * dv
            cost_m = float(np.sum(w_m_base * np.log1p(z_m)))
            if not need_hess:
                return cost_p, cost_m, None

            wp = w_p_base / (1.0 + z_p)
            wm = w_m_base / (1.0 + z_m)
            JP_X = np.hstack([-np.cross(q_p, u_n) * inv_sig_p[:, None], -u_n * inv_sig_p[:, None]])
            JP_d = np.einsum("ij,ij->i", u_n, q_i) * inv_sig_p

            H_XX = (JP_X * wp[:, None]).T @ JP_X
            g_X = JP_X.T @ (wp * r_p)
            H_Xd = JP_X * (wp * JP_d)[:, None]
            H_dd = wp * (JP_d * JP_d)
            g_d = wp * JP_d * r_p

            v_o = p_cj - t[None, :]
            dp_dphi = -skew(v_o) + np.einsum("nij,njk->nik", R_ji, skew(qp_o))
            dp_dt = np.eye(3, dtype=np.float64)[None, :, :] - R_ji
            dp_dX = np.concatenate([dp_dphi, dp_dt], axis=2)
            dp_dd = np.einsum("nij,nj->ni", R_ji, q_o)

            inv_z = 1.0 / zc
            inv_z2 = inv_z * inv_z
            fx_s, fy_s = fx * inv_sig_u, fy * inv_sig_u
            J_u = np.column_stack([fx_s * inv_z, np.zeros(M), -fx_s * p_cj[:, 0] * inv_z2])
            J_v = np.column_stack([np.zeros(M), fy_s * inv_z, -fy_s * p_cj[:, 1] * inv_z2])
            JM_uX = np.einsum("ni,nij->nj", J_u, dp_dX)
            JM_vX = np.einsum("ni,nij->nj", J_v, dp_dX)
            JM_ud = np.einsum("ni,ni->n", J_u, dp_dd)
            JM_vd = np.einsum("ni,ni->n", J_v, dp_dd)

            H_XX += (JM_uX * wm[:, None]).T @ JM_uX + (JM_vX * wm[:, None]).T @ JM_vX
            g_X += JM_uX.T @ (wm * du) + JM_vX.T @ (wm * dv)
            np.add.at(H_dd, tid, wm * (JM_ud * JM_ud + JM_vd * JM_vd))
            np.add.at(g_d, tid, wm * (JM_ud * du + JM_vd * dv))
            np.add.at(H_Xd, tid, JM_uX * (wm * JM_ud)[:, None] + JM_vX * (wm * JM_vd)[:, None])
            return cost_p, cost_m, (H_XX, g_X, H_Xd, H_dd, g_d)

        cp0, cm0, sys_cur = eval_sys(X, d, True)
        H0_XX, _, H0_Xd, H0_dd, _ = sys_cur
        H0_bar = H0_XX - (H0_Xd / (H0_dd[:, None] + 1e-6)).T @ H0_Xd
        eig_fixed0, _ = t_marg_eigs_and_weakest(H0_XX)
        eig_schur0, weak0 = t_marg_eigs_and_weakest(H0_bar)
        if float(eig_schur0[0]) < min_t_marg_eig:
            return {
                "executed": False,
                "fallback_reason": "schur_hessian_degenerate",
                "n_tracks": N,
                "n_obs": M,
                "eig_schur_init": [round(float(v), 3) for v in eig_schur0],
                "outer_logs": outer_logs,
            }

        lam = 1e-2
        cost_cur = cp0 + cm0
        n_acc = 0
        last_dx_norm = 0.0
        for _lm in range(lm_iters):
            H_XX, g_X, H_Xd, H_dd, g_d = sys_cur
            H_dd_d = H_dd + lam * np.maximum(H_dd, 1.0) + 1e-6
            inv_Hdd = 1.0 / H_dd_d
            H_bar = H_XX - (H_Xd * inv_Hdd[:, None]).T @ H_Xd
            g_bar = g_X - H_Xd.T @ (inv_Hdd * g_d)
            H_bar_d = H_bar + lam * np.diag(np.maximum(np.diag(H_bar), 1e-3))
            try:
                dx = -np.linalg.solve(H_bar_d, g_bar)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            dd = -inv_Hdd * (g_d + H_Xd @ dx)
            if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(dd))):
                lam *= 10.0
                continue
            X_try = np.eye(4, dtype=np.float64)
            X_try[:3, :3] = Rotation.from_rotvec(dx[:3]).as_matrix() @ X[:3, :3]
            X_try[:3, 3] = X[:3, 3] + dx[3:6]
            d_try = np.clip(d + dd, 1.0, 80.0)
            cp_t, cm_t, _ = eval_sys(X_try, d_try, False)
            if cp_t + cm_t < cost_cur:
                X, d = X_try, d_try
                cost_cur = cp_t + cm_t
                cp_f, cm_f, sys_cur = eval_sys(X, d, True)
                n_acc += 1
                last_dx_norm = float(np.linalg.norm(dx))
                lam = max(lam * 0.3, 1e-5)
                if last_dx_norm < 1e-6:
                    break
            else:
                lam = min(lam * 5.0, 1e6)

        cp_f, cm_f, sys_f = eval_sys(X, d, True)
        Hf_XX, _, Hf_Xd, Hf_dd, _ = sys_f
        Hf_bar = Hf_XX - (Hf_Xd / (Hf_dd[:, None] + 1e-6)).T @ Hf_Xd
        eig_fixed_f, _ = t_marg_eigs_and_weakest(Hf_XX)
        eig_schur_f, weak_f = t_marg_eigs_and_weakest(Hf_bar)
        dd_cm = (d - d_init) * 100.0
        outer_logs.append({
            "outer_iter": oit,
            "n_tracks": N,
            "n_obs": M,
            "cost_P_init": round(cp0, 2),
            "cost_P_final": round(cp_f, 2),
            "cost_M_init": round(cm0, 2),
            "cost_M_final": round(cm_f, 2),
            "lm_accepted_iters": n_acc,
            "last_dx_norm": round(last_dx_norm, 6),
            "depth_shift_cm": {
                "signed_med": round(float(np.median(dd_cm)), 2),
                "abs_med": round(float(np.median(np.abs(dd_cm))), 2),
                "abs_p90": round(float(np.percentile(np.abs(dd_cm), 90)), 2),
                "abs_max": round(float(np.max(np.abs(dd_cm))), 2),
            },
            "H_fixed_t_marg_eigs": [round(float(v), 1) for v in eig_fixed_f],
            "H_schur_t_marg_eigs": [round(float(v), 1) for v in eig_schur_f],
            "info_retention_ratio": [round(float(eig_schur_f[i] / max(eig_fixed_f[i], 1e-9)), 4) for i in range(3)],
            "weakest_dir_cam_xyz": [round(float(v), 3) for v in weak_f],
        })

    dt_move_cm = float(np.linalg.norm(X[:3, 3] - X_init[:3, 3]) * 100.0)
    dr_move_deg = float(np.rad2deg(Rotation.from_matrix(X[:3, :3] @ X_init[:3, :3].T).magnitude()))
    return {
        "executed": True,
        "fallback_reason": None,
        "dt_move_cm": round(dt_move_cm, 2),
        "dr_move_deg": round(dr_move_deg, 3),
        "outer_logs": outer_logs,
    }


def run_controlled_expb(recs: list[dict], X_gt: np.ndarray) -> dict:
    """Task 4: Controlled EXP-B separating rotation sensitivity from actual metric depth accuracy
    within matched parallax [4, 10] deg and depth [8, 20] m, plus bearing angle stratification."""
    X_gt_inv = np.linalg.inv(X_gt)
    R_x = X_gt[:3, :3]
    t_x = X_gt[:3, 3]

    # Collect per-track records in matched bin (par in [4,10] deg, d_plane in [8,20] m)
    low_rot_acc, hi_rot_acc = [], []
    low_rot_sens1m, hi_rot_sens1m = [], []
    near_foe_acc, off_axis_acc = [], []

    for rec in recs:
        q_i, n_l, c_l = rec["q_i"], rec["n_l"], rec["c_l"]
        Rn = R_x @ n_l
        den_p = float(np.dot(q_i, Rn))
        if abs(den_p) < 0.05:
            continue
        d_p = float((np.dot(Rn, t_x) + np.dot(n_l, c_l)) / den_p)
        if not (2.0 <= d_p <= 40.0):
            continue

        num = den = 0.0
        max_par = 0.0
        rots = []
        obs_cache = []
        for q_j, A_ji, base_m, rot_deg in rec["obs_j"]:
            B_ji = X_gt @ A_ji @ X_gt_inv
            Rq_i = B_ji[:3, :3] @ q_i
            par = float(np.rad2deg(np.arccos(np.clip(np.dot(q_j, Rq_i), -1.0, 1.0))))
            if par < 1.0:
                continue
            a = np.cross(q_j, Rq_i)
            b = np.cross(q_j, B_ji[:3, 3])
            num += float(np.dot(a, b))
            den += float(np.dot(a, a))
            max_par = max(max_par, par)
            rots.append(rot_deg)
            obs_cache.append((q_j, A_ji, a))
        if not obs_cache or den < 1e-8:
            continue
        dm0 = float(-num / den)
        if not (2.0 <= dm0 <= 40.0):
            continue

        mrot = float(np.mean(rots))
        bearing_deg = float(np.rad2deg(np.arccos(np.clip(q_i[2], -1.0, 1.0))))  # angle from camera Z (epipole)
        acc_cm = abs(dm0 - d_p) * 100.0

        # Epipole proximity stratification (all valid tracks with par >= 1 deg)
        if bearing_deg < 12.0:
            near_foe_acc.append(acc_cm)
        elif bearing_deg >= 20.0:
            off_axis_acc.append(acc_cm)

        # Matched parallax [4, 10] deg & depth [8, 20] m bin
        if 4.0 <= max_par <= 10.0 and 8.0 <= d_p <= 20.0:
            # 1m perturbation sensitivity averaged across +/- x,y,z
            s_vals = []
            for axis in range(3):
                for sgn in (-1.0, 1.0):
                    Xp = X_gt.copy(); Xp[axis, 3] += sgn * 1.0
                    Xp_inv = np.linalg.inv(Xp)
                    n2 = d2 = 0.0
                    for q_j, A_ji, a in obs_cache:
                        t_ji_p = (Xp @ A_ji @ Xp_inv)[:3, 3]
                        n2 += float(np.dot(a, np.cross(q_j, t_ji_p)))
                        d2 += float(np.dot(a, a))
                    s_vals.append(abs(-n2 / d2 - dm0) * 100.0)
            sens_med = float(np.median(s_vals))
            if mrot < 2.0:
                low_rot_acc.append(acc_cm)
                low_rot_sens1m.append(sens_med)
            elif mrot >= 4.0:
                hi_rot_acc.append(acc_cm)
                hi_rot_sens1m.append(sens_med)

    def _med(x):
        return round(float(np.median(x)), 2) if x else None

    return {
        "matched_bin_par4_10_d8_20": {
            "low_rot_lt2": {"n": len(low_rot_acc), "sens_1m_cm": _med(low_rot_sens1m), "acc_vs_plane_cm": _med(low_rot_acc)},
            "high_rot_ge4": {"n": len(hi_rot_acc), "sens_1m_cm": _med(hi_rot_sens1m), "acc_vs_plane_cm": _med(hi_rot_acc)},
        },
        "bearing_stratification": {
            "near_epipole_lt12deg": {"n": len(near_foe_acc), "acc_vs_plane_cm": _med(near_foe_acc)},
            "off_axis_ge20deg": {"n": len(off_axis_acc), "acc_vs_plane_cm": _med(off_axis_acc)},
        },
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    abl = json.loads(SRC_ABL.read_text())["results"]

    summary = {"git_commit": get_git_commit(), "results": {}}
    # Pool matched-bin EXP-B across all 11 seqs
    for seq in ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]:
        ts = time.time()
        g64_pat = "~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt" if seq == "00" else G64_PATTERN
        cmp_args = NS(
            archive="outputs/scale_glim64_all",
            kitti=KITTI, sfm=None, g16=None, g64=g64_pat,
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
        scales = fit_he.scales

        sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
        images_2d = read_colmap_images_with_2d(sfm_dir / "images.bin")
        tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
        T_glim = load_glim_se3(Path(g64_pat.format(seq=seq)).expanduser().resolve())
        lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
        K = load_kitti_K2(seq)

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

        # Use exact saved C3_Multi, D, F2 from core ablation!
        X_c3 = np.array(abl[seq]["C3_Multi"]["T_camera_lidar"])
        X_D = np.array(abl[seq]["D_MultiHE_Surf_DT"]["T_camera_lidar"])
        X_F2 = np.array(abl[seq]["F2_Full_J5_DT"]["T_camera_lidar"])
        deg_m = bool(abl[seq]["meta"]["deg_multi"])

        d_sol_DF2_cm = round(float(np.linalg.norm(X_D[:3, 3] - X_F2[:3, 3]) * 100.0), 2)
        d_rot_DF2_deg = round(float(np.rad2deg(Rotation.from_matrix(X_D[:3, :3] @ X_F2[:3, :3].T).magnitude())), 3)

        if deg_m:
            j5_diag = {"executed": False, "fallback_reason": "c3_degenerate"}
        else:
            j5_diag = run_j5_instrumented(X_c3, multi_items, images_2d, K)

        recs_gt = build_tridepth_tracks(d.xgt, multi_items, images_2d, np.linalg.inv(K))
        expb_ctrl = run_controlled_expb(recs_gt, d.xgt)

        summary["results"][seq] = {
            "d_sol_D_vs_F2_cm": d_sol_DF2_cm,
            "d_rot_D_vs_F2_deg": d_rot_DF2_deg,
            "j5_diagnostic": j5_diag,
            "expb_controlled": expb_ctrl,
        }
        (OUT_DIR / "task3_4_j5_and_expb_diag.json").write_text(json.dumps(summary, indent=2))

        if j5_diag["executed"]:
            ol = j5_diag["outer_logs"][-1]
            print(
                f"[{seq}] J5 EXEC ({time.time()-ts:.1f}s) | N={ol['n_tracks']} M={ol['n_obs']} "
                f"| move={j5_diag['dt_move_cm']}cm/{j5_diag['dr_move_deg']}d | d_sol(D,F2)={d_sol_DF2_cm}cm/{d_rot_DF2_deg}d "
                f"| ret={ol['info_retention_ratio']} | d_shift_med={ol['depth_shift_cm']['abs_med']}cm "
                f"| weak={ol['weakest_dir_cam_xyz']}",
                flush=True,
            )
        else:
            print(f"[{seq}] J5 SKIP ({j5_diag['fallback_reason']}, {time.time()-ts:.1f}s) | d_sol(D,F2)={d_sol_DF2_cm}cm", flush=True)

    print(f"\nSaved -> {OUT_DIR / 'task3_4_j5_and_expb_diag.json'} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
