#!/usr/bin/env python3
"""Joint 6-DoF Extrinsic + Per-Segment Scale Prior Optimization (S0-S5)
on KITTI 07, 09, 10 (batch64_times 64ch, 2_t0_effDP_BASE + BALM2 native planes).

Data rows use exact outer-weighted Cauchy loss; scale-prior rows use exact quadratic L2 loss.
Computes Schur-complement marginalized Extrinsic observability H_X^marg to monitor X-scale coupling.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from run_balm2_p2plane_calib import build_segment_data
from spade_calib.evaluation.kitti import evaluate_camera_lidar


def mixed_cauchy_l2_loss(w_data: np.ndarray, w_prior: np.ndarray):
    """Exact outer-weighted Cauchy on data rows + exact quadratic L2 on prior rows."""
    n_d = len(w_data)
    wd = w_data.ravel()
    wp = w_prior.ravel()

    def loss(z):
        zd = z[:n_d]
        inv = 1.0 / (1.0 + zd)
        f0_d = wd * np.log1p(zd)
        f1_d = wd * inv
        f2_d = -wd * inv * inv
        if len(wp) == 0:
            return np.array([f0_d, f1_d, f2_d])
        zp = z[n_d:]
        f0_p = wp * zp
        f1_p = wp
        f2_p = np.zeros_like(wp)
        return np.array([
            np.concatenate([f0_d, f0_p]),
            np.concatenate([f1_d, f1_p]),
            np.concatenate([f2_d, f2_p]),
        ])
    return loss


def solve_joint_p2plane_scale(
    X_init: np.ndarray,
    seg_items: list[dict],
    *,
    mode: str = "L2_saturated",
    free_scales: bool = True,
    sigma_s: float | None = 0.01,
    lambda_s: float = 0.05,
    outer_iters: int = 4,
    n0_sat: float = 500.0,
    group_alphas: tuple[float, float, float] = (0.25, 0.375, 0.375),
    f_scale: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Optimize 6-DoF X and optionally K per-segment log-scales delta_k."""
    K = len(seg_items)
    X = X_init.copy()
    deltas = np.zeros(K, dtype=np.float64)

    radii = [1.5, 1.2, 1.0, 0.9][:outer_iters]
    max_perp = [0.60, 0.40, 0.30, 0.25][:outer_iters]

    last_diag = {}
    for it in range(outer_iters):
        rad = radii[it]
        mperp = max_perp[it]
        T_lc = np.linalg.inv(X)
        R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]

        all_pc, all_c, all_n, all_grp, all_q, all_seg = [], [], [], [], [], []
        for k_idx, item in enumerate(seg_items):
            pc = item["sfm_c"]
            if len(pc) == 0:
                continue
            pc_scaled = pc * np.exp(deltas[k_idx])
            pl = pc_scaled @ R_lc.T + t_lc
            dists, nn = item["tree"].query(pl, k=1, workers=-1)
            c_m = item["plane_c"][nn]
            n_m = item["plane_n"][nn]
            perp = np.abs(np.einsum("ij,ij->i", pl - c_m, n_m))
            ok = (dists <= rad) & (perp <= mperp)
            if not np.any(ok):
                continue

            nn_ok = nn[ok]
            vox_counts = np.bincount(nn_ok, minlength=len(item["plane_c"]))
            w_vox = 1.0 / np.sqrt(np.maximum(vox_counts[nn_ok], 1.0))
            th_ok = item["plane_th"][nn_ok]
            w_th = 0.054 / np.sqrt(0.05**2 + th_ok**2)
            all_pc.append(pc[ok])
            all_c.append(c_m[ok])
            all_n.append(n_m[ok])
            all_grp.append(item["plane_grp"][nn_ok])
            all_q.append(item["sfm_w"][ok] * w_vox * w_th)
            all_seg.append(np.full(int(ok.sum()), k_idx, dtype=np.int64))

        P_c = np.vstack(all_pc)
        C_l = np.vstack(all_c)
        N_l = np.vstack(all_n)
        G_id = np.concatenate(all_grp)
        Q_w = np.concatenate(all_q)
        S_id = np.concatenate(all_seg)

        N_tot = len(P_c)
        n_g = np.array([int(np.sum(G_id == g)) for g in range(3)], dtype=float)
        if mode == "L0_unweighted":
            w_outer = np.ones(N_tot, dtype=float) / max(N_tot, 1)
        elif mode == "L1_equal_1_over_N":
            w_outer = np.zeros(N_tot, dtype=float)
            for g in range(3):
                if n_g[g] > 0:
                    w_outer[G_id == g] = (1.0 / 3.0) / n_g[g]
        else:
            w_outer = np.zeros(N_tot, dtype=float)
            for g in range(3):
                mg = G_id == g
                if not np.any(mg):
                    continue
                q2_sum = float(np.sum(Q_w[mg] ** 2))
                q_norm2 = (Q_w[mg] ** 2) / max(q2_sum / n_g[g], 1e-12)
                w_outer[mg] = (group_alphas[g] / (n_g[g] + n0_sat)) * q_norm2

        R0, t0 = X[:3, :3], X[:3, 3]
        use_prior = free_scales and (sigma_s is not None) and (lambda_s > 0.0)
        w_prior = np.full(K, lambda_s / K, dtype=float) if use_prior else np.empty(0, dtype=float)

        if free_scales:
            x0 = np.concatenate([np.zeros(6), deltas])
            lower = np.concatenate([np.full(6, -np.inf), np.full(K, -0.08)])
            upper = np.concatenate([np.full(6, np.inf), np.full(K, 0.08)])
        else:
            x0 = np.zeros(6)
            lower = np.full(6, -np.inf)
            upper = np.full(6, np.inf)

        def res_fun(x):
            R = Rotation.from_rotvec(x[:3]).as_matrix() @ R0
            t = t0 + x[3:6]
            if free_scales:
                d_cur = x[6:]
                s_mul = np.exp(d_cur[S_id])[:, None]
                p_c_s = P_c * s_mul
            else:
                p_c_s = P_c
            p_l = (p_c_s - t[None, :]) @ R
            r_d = np.einsum("ij,ij->i", p_l - C_l, N_l) / f_scale
            if use_prior:
                r_p = x[6:] / sigma_s
                return np.concatenate([r_d, r_p])
            return r_d

        sol = least_squares(
            res_fun, x0, bounds=(lower, upper),
            method="trf", loss=mixed_cauchy_l2_loss(w_outer, w_prior),
            x_scale="jac", max_nfev=100, ftol=1e-9, xtol=1e-9, gtol=1e-9,
        )
        X_new = np.eye(4)
        X_new[:3, :3] = Rotation.from_rotvec(sol.x[:3]).as_matrix() @ R0
        X_new[:3, 3] = t0 + sol.x[3:6]
        X = X_new
        if free_scales:
            deltas = sol.x[6:].copy()

        # On final iter, compute Schur-complement marginalized Extrinsic Hessian
        if it == outer_iters - 1:
            R_f, t_f = X[:3, :3], X[:3, 3]
            s_mul = np.exp(deltas[S_id])[:, None]
            P_c_s = P_c * s_mul
            p_l = (P_c_s - t_f[None, :]) @ R_f
            r = np.einsum("ij,ij->i", p_l - C_l, N_l)
            Rn = N_l @ R_f.T
            diff_c = P_c_s - t_f[None, :]
            J_X = np.hstack([np.cross(Rn, diff_c), -Rn])  # (N, 6)
            w_bar = w_outer / (1.0 + (r / f_scale) ** 2) / (f_scale ** 2)

            H_XX = (J_X.T * w_bar) @ J_X
            if free_scales:
                # dr_i / d(delta_k) = (R_f n_i) . (s_mul * P_c) for i in segment k
                j_s_val = np.einsum("ij,ij->i", Rn, P_c_s)
                H_Xs = np.zeros((6, K), dtype=float)
                H_ss = np.zeros((K, K), dtype=float)
                for k_idx in range(K):
                    mk = S_id == k_idx
                    if np.any(mk):
                        H_Xs[:, k_idx] = J_X[mk].T @ (w_bar[mk] * j_s_val[mk])
                        H_ss[k_idx, k_idx] = float(np.sum(w_bar[mk] * (j_s_val[mk] ** 2)))
                    if use_prior:
                        H_ss[k_idx, k_idx] += (lambda_s / K) / (sigma_s ** 2)
                H_marg = H_XX - H_Xs @ np.linalg.pinv(H_ss) @ H_Xs.T
            else:
                H_marg = H_XX

            # Extract 3-DoF marginalized translation info (after marginalizing rotation & scales)
            H_rr = H_marg[:3, :3]
            H_rt = H_marg[:3, 3:]
            H_tt = H_marg[3:, 3:]
            H_t_marg = H_tt - H_rt.T @ np.linalg.pinv(H_rr) @ H_rt
            H_t_inv = np.linalg.pinv(H_t_marg)
            tz_info = float(1.0 / max(H_t_inv[2, 2], 1e-30))
            tx_info = float(1.0 / max(H_t_inv[0, 0], 1e-30))
            ty_info = float(1.0 / max(H_t_inv[1, 1], 1e-30))
            lmin_t = float(np.min(np.linalg.eigvalsh(H_t_marg)))

            last_diag = dict(
                n_total=N_tot,
                cost=float(sol.cost),
                success=bool(sol.success),
                deltas_pct=[round((np.exp(v) - 1.0) * 100.0, 3) for v in deltas],
                delta_mean_pct=float(np.mean((np.exp(deltas) - 1.0) * 100.0)),
                delta_max_abs_pct=float(np.max(np.abs((np.exp(deltas) - 1.0) * 100.0))),
                tx_info_marg=tx_info,
                ty_info_marg=ty_info,
                tz_info_marg=tz_info,
                lmin_t_marg=lmin_t,
            )

    return X, deltas, last_diag


def main():
    out_dir = ROOT / "outputs/joint_scale_prior_20261217"
    out_dir.mkdir(parents=True, exist_ok=False)

    arms = [
        ("S0_fixed", False, None),
        ("S1_sig0.5%", True, 0.005),
        ("S2_sig1.0%", True, 0.010),
        ("S3_sig2.0%", True, 0.020),
        ("S4_sig5.0%", True, 0.050),
        ("S5_free", True, None),
    ]

    report = {}
    for seq in ("07", "09", "10"):
        print(f"\n==================== SEQUENCE {seq} ====================", flush=True)
        d, part, mask, X_he, scales, seg_items = build_segment_data(seq, scan_stride=2, max_cam_dist=35.0)
        seq_res = {}
        for mode in ("L0_unweighted", "L1_equal_1_over_N", "L2_saturated"):
            seq_res[mode] = {}
            print(f"\n  --- Mode: {mode} ---")
            print(f"  {'Arm':11s} | {'HE t_cm':>7s} | {'HE xyz (cm)':>21s} | {'HE r_d':>6s} | {'GT t_cm':>7s} | {'d_t(H-G)':>8s} | {'mean_d%':>7s} | {'tz_inf%':>7s}")
            print("  " + "-" * 96)
            tz_ref = None
            for aname, free_s, sig_s in arms:
                X_h, _, diag_h = solve_joint_p2plane_scale(
                    X_he, seg_items, mode=mode, free_scales=free_s, sigma_s=sig_s, lambda_s=0.05
                )
                X_g, _, diag_g = solve_joint_p2plane_scale(
                    d.xgt, seg_items, mode=mode, free_scales=free_s, sigma_s=sig_s, lambda_s=0.05
                )
                eh = evaluate_camera_lidar(X_h, d.xgt)
                eg = evaluate_camera_lidar(X_g, d.xgt)
                if tz_ref is None:
                    tz_ref = max(diag_h["tz_info_marg"], 1e-12)
                tz_pct = 100.0 * diag_h["tz_info_marg"] / tz_ref
                sol_dt = float(np.linalg.norm(X_h[:3, 3] - X_g[:3, 3]) * 100.0)
                xyz_cm = [v * 100.0 for v in eh["translation_error_vector_camera_m"]]
                rec = dict(
                    he_t_cm=eh["translation_error_total_m"] * 100.0,
                    he_xyz_cm=xyz_cm,
                    he_r_deg=eh["rotation_error_total_deg"],
                    gt_t_cm=eg["translation_error_total_m"] * 100.0,
                    gt_r_deg=eg["rotation_error_total_deg"],
                    sol_diff_t_cm=sol_dt,
                    tz_info_pct=tz_pct,
                    diag_he=diag_h,
                )
                seq_res[mode][aname] = rec
                xyz_s = f"[{xyz_cm[0]:+5.1f},{xyz_cm[1]:+5.1f},{xyz_cm[2]:+5.1f}]"
                print(
                    f"  {aname:11s} | {rec['he_t_cm']:6.2f}c | {xyz_s:>21s} | {rec['he_r_deg']:6.3f} | "
                    f"{rec['gt_t_cm']:6.2f}c | {sol_dt:7.3f}c | {diag_h['delta_mean_pct']:+6.2f}% | {tz_pct:6.1f}%"
                )
        report[seq] = seq_res

    print("\n==================== 3-SEQ MEAN SUMMARY (HE_start, GT-free) ====================")
    for mode in ("L0_unweighted", "L1_equal_1_over_N", "L2_saturated"):
        print(f"  [{mode}]")
        for aname, _, _ in arms:
            ts = [report[s][mode][aname]["he_t_cm"] for s in ("07", "09", "10")]
            rs = [report[s][mode][aname]["he_r_deg"] for s in ("07", "09", "10")]
            tzp = [report[s][mode][aname]["tz_info_pct"] for s in ("07", "09", "10")]
            sdt = [report[s][mode][aname]["sol_diff_t_cm"] for s in ("07", "09", "10")]
            print(
                f"    {aname:11s} | mean_t={np.mean(ts):5.2f}c ({ts[0]:.2f}/{ts[1]:.2f}/{ts[2]:.2f}) "
                f"| mean_r={np.mean(rs):.3f}d | min_tz_inf={min(tzp):5.1f}% | max_dt(H-G)={max(sdt):.3f}c"
            )

    (out_dir / "summary.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
