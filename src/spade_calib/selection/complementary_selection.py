"""Observability, Geometry-Aware & Complementary Scene Selection for SPADE-Calib.

All functions in this module are 100% GT-free: they never accept or read ground-truth
extrinsics, ``calib.txt``, or GT poses.

Coordinate & Perturbation Conventions (matching ``eval_c3_degguard_all11.py`` and
``eval_p1_ablation_all11.py`` EXACTLY):
  - Extrinsic ``X = T_camera_lidar``:
      ``p_c = R_X @ p_l + t_X``
      ``p_l = R_X.T @ (p_c - t_X)``
  - Decoupled SE(3) tangent perturbation ``xi = [xi_R(3), xi_t(3)]`` around ``(R0, t0)``:
      ``R(xi_R) = exp([xi_R]_x) @ R0``
      ``t(xi_t) = t0 + xi_t``
  - Information matrix layout (6x6, symmetric PSD):
      ``H = [[H_RR, H_Rt], [H_tR, H_tt]]`` with ``J = [J_R, J_t]``.
  - Surface C3 point-to-plane Jacobian (``r = (R^T (p_c - t) - c_p) . n_p``):
      ``q = p_c - t0``, ``u_c = R0 @ n_p``
      ``J_t = -u_c^T``, ``J_R = -(q x u_c)^T``
  - DT Jacobian in the SAME tangent space:
      ``p_r = R0 @ p_l``, ``p_c = p_r + t0``
      ``dp_c / d(xi_R) = -[p_r]_x`` (NOT ``-[p_c]_x``), ``dp_c / d(xi_t) = I_3``
      ``J_pi = [[fx/z, 0, -fx*x/z^2], [0, fy/z, -fy*y/z^2]]``
      Variant A (actual DT gradient): ``J_DT = grad(D)(u, v)^T @ J_pi @ [-[p_r]_x, I_3]``
      Variant B (edge-normal point-to-line): ``J_edge = n_e^T @ J_pi @ [-[p_r]_x, I_3]``

Normalization note:
  ``H(S) = H_S + alpha * sum_{i in S} H_i`` is a **normalized information surrogate**
  where surface residuals are whitened by ``sigma_s = 0.10 m`` (``H_S / sigma_s^2``)
  and DT residuals are whitened by ``sigma_dt = 3.0 px`` (``H_i / sigma_dt^2``).
  Always sum full 6x6 matrices FIRST, then compute the Schur complement
  ``H_t(S) = H_tt - H_tR @ pinv(H_RR, rcond=1e-9) @ H_Rt``.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------------------
# Feature names & constants
# ---------------------------------------------------------------------------

GEOMETRY_FEATURE_NAMES: tuple[str, ...] = (
    "n_depth_disc",
    "n_proj_valid",
    "img_edge_density",
    "img_edge_orient_entropy",
    "depth_std",
    "depth_iqr",
    "near_far_ratio",
    "spatial_coverage_grid",
    "angular_entropy",
    "edge_normal_diversity",
    "n_active_dt",
)

DIVERSITY_FEATURE_NAMES: tuple[str, ...] = (
    "img_edge_density",
    "img_edge_orient_entropy",
    "depth_std",
    "depth_iqr",
    "near_far_ratio",
    "spatial_coverage_grid",
    "angular_entropy",
    "edge_normal_diversity",
    "n_active_dt",
)


def _import_m3_filter() -> Callable[..., tuple[np.ndarray, dict]]:
    """Load the shared M3 ground clutter filter without modifying solver code."""
    try:
        from m3_ground_filter import filter_ground_correspondences  # type: ignore

        return filter_ground_correspondences
    except ImportError:
        import sys

        repo_root = Path(__file__).resolve().parents[3]
        exp_dir = str(repo_root / "scripts" / "experiments")
        if exp_dir not in sys.path:
            sys.path.insert(0, exp_dir)
        from m3_ground_filter import filter_ground_correspondences  # type: ignore

        return filter_ground_correspondences


# ---------------------------------------------------------------------------
# SE(3) & Jacobian primitives
# ---------------------------------------------------------------------------

def skew(v: np.ndarray) -> np.ndarray:
    """Return the 3x3 skew-symmetric matrix ``[v]_x`` for a 3-vector ``v``."""
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def skew_batch(V: np.ndarray) -> np.ndarray:
    """Vectorized 3x3 skew-symmetric matrices for ``V`` of shape ``(N, 3)``."""
    V = np.asarray(V, dtype=np.float64)
    out = np.zeros((V.shape[0], 3, 3), dtype=np.float64)
    out[:, 0, 1] = -V[:, 2]
    out[:, 0, 2] = V[:, 1]
    out[:, 1, 0] = V[:, 2]
    out[:, 1, 2] = -V[:, 0]
    out[:, 2, 0] = -V[:, 1]
    out[:, 2, 1] = V[:, 0]
    return out


def apply_decoupled_se3(X: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Apply decoupled perturbation ``xi = [xi_R(3), xi_t(3)]`` to ``X = T_camera_lidar``.

    ``R_new = exp([xi_R]_x) @ R0``, ``t_new = t0 + xi_t``.
    """
    X = np.asarray(X, dtype=np.float64)
    xi = np.asarray(xi, dtype=np.float64).reshape(6)
    X_new = np.eye(4, dtype=np.float64)
    X_new[:3, :3] = Rotation.from_rotvec(xi[:3]).as_matrix() @ X[:3, :3]
    X_new[:3, 3] = X[:3, 3] + xi[3:6]
    return X_new


def projection_jacobian(p_c: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Compute pinhole projection Jacobian ``J_pi`` of shape ``(N, 2, 3)``."""
    fx, fy = float(K[0, 0]), float(K[1, 1])
    x = p_c[:, 0]
    y = p_c[:, 1]
    z = p_c[:, 2]
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    J = np.zeros((len(p_c), 2, 3), dtype=np.float64)
    J[:, 0, 0] = fx * inv_z
    J[:, 0, 2] = -fx * x * inv_z2
    J[:, 1, 1] = fy * inv_z
    J[:, 1, 2] = -fy * y * inv_z2
    return J


def dt_point_jacobian(
    p_l: np.ndarray,
    X: np.ndarray,
    K: np.ndarray,
    grad_uv: np.ndarray,
) -> np.ndarray:
    """Compute per-point 1x6 DT/edge-normal Jacobian in decoupled tangent space.

    Parameters
    ----------
    p_l : (N, 3) LiDAR points.
    X   : (4, 4) ``T_camera_lidar``.
    K   : (3, 3) camera intrinsics.
    grad_uv : (N, 2) image-space gradient ``[dD/du, dD/dv]`` or unit edge normal ``n_e``.

    Returns
    -------
    J : (N, 6) with ordering ``[J_R(3), J_t(3)]``.
    """
    R0 = X[:3, :3]
    t0 = X[:3, 3]
    p_r = p_l @ R0.T
    p_c = p_r + t0
    J_pi = projection_jacobian(p_c, K)  # (N, 2, 3)
    # g^T @ J_pi -> (N, 3)
    gJ = np.einsum("ni,nij->nj", grad_uv, J_pi)
    # J_t = gJ @ I_3 = gJ
    # J_R = gJ @ (-[p_r]_x) = p_r x gJ  (check: (gJ)^T (-p_r x xi_R) = xi_R^T (p_r x gJ))
    J_R = np.cross(p_r, gJ)
    return np.hstack([J_R, gJ])


def bilinear_sample_and_grad(
    dt_map: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear sample and exact cell-interior partial derivatives of ``dt_map``.

    Matches ``eval_joint_3way_dt.bilinear_sample_dt`` exactly.
    """
    dt_f = np.asarray(dt_map, dtype=np.float64)
    H, W = dt_f.shape
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)

    u_c = np.clip(u_arr, 0.0, W - 1.001)
    v_c = np.clip(v_arr, 0.0, H - 1.001)
    x0 = u_c.astype(np.int32)
    y0 = v_c.astype(np.int32)
    dx = u_c - x0
    dy = v_c - y0

    v00 = dt_f[y0, x0]
    v10 = dt_f[y0, x0 + 1]
    v01 = dt_f[y0 + 1, x0]
    v11 = dt_f[y0 + 1, x0 + 1]

    val = (
        (1.0 - dx) * (1.0 - dy) * v00
        + dx * (1.0 - dy) * v10
        + (1.0 - dx) * dy * v01
        + dx * dy * v11
    )
    du = (1.0 - dy) * (v10 - v00) + dy * (v11 - v01)
    dv = (1.0 - dx) * (v01 - v00) + dx * (v11 - v10)
    return val, du, dv


# ---------------------------------------------------------------------------
# Schur complement & batched evaluators
# ---------------------------------------------------------------------------

def _symmetrize(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + np.swapaxes(M, -1, -2))


def schur_translation_info(
    H_6x6: np.ndarray,
    rcond: float = 1e-9,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int, float]:
    """Compute Schur complement ``H_t|R = H_tt - H_tR @ pinv(H_RR, rcond) @ H_Rt``.

    Returns ``(H_t_marg, eigvals_asc, eigvecs, cond, eff_rank, logdet_eps)``.
    """
    H = _symmetrize(np.asarray(H_6x6, dtype=np.float64))
    H_RR = H[:3, :3]
    H_Rt = H[:3, 3:]
    H_tR = H[3:, :3]
    H_tt = H[3:, 3:]

    H_RR_pinv = np.linalg.pinv(H_RR, rcond=rcond)
    H_t_marg = _symmetrize(H_tt - H_tR @ H_RR_pinv @ H_Rt)
    eigvals, eigvecs = np.linalg.eigh(H_t_marg)
    eig_pos = np.maximum(eigvals, 0.0)
    max_eig = float(eig_pos[-1])
    rank_tol = max(1e-9, 1e-9 * max_eig)
    eff_rank = int(np.sum(eig_pos > rank_tol))
    cond = float(max_eig / eig_pos[0]) if eig_pos[0] > 1e-12 else float("inf")
    logdet_eps = float(np.sum(np.log(eig_pos + eps)))
    return H_t_marg, eigvals, eigvecs, cond, eff_rank, logdet_eps


def batch_schur_translation_eigvals(
    H_batch: np.ndarray,
    rcond: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched Schur complement ``H_t_marg`` and ascending eigenvalues for ``(N, 6, 6)``."""
    H = _symmetrize(H_batch)
    H_RR = H[:, :3, :3]
    H_Rt = H[:, :3, 3:]
    H_tR = H[:, 3:, :3]
    H_tt = H[:, 3:, 3:]

    ew_r, ev_r = np.linalg.eigh(H_RR)
    max_r = np.maximum(ew_r[:, -1:], 0.0)
    thresh_r = rcond * max_r
    inv_ew_r = np.where(ew_r > thresh_r, 1.0 / np.maximum(ew_r, 1e-30), 0.0)
    # H_RR_pinv = ev_r @ diag(inv_ew_r) @ ev_r^T
    # tmp = ev_r^T @ H_Rt -> (N, 3, 3)
    tmp = np.einsum("nji,njk->nik", ev_r, H_Rt)
    schur_sub = np.einsum("nji,nj,njk->nik", tmp, inv_ew_r, tmp)
    H_t_marg = _symmetrize(H_tt - schur_sub)
    eigvals = np.linalg.eigvalsh(H_t_marg)
    return H_t_marg, eigvals


# ---------------------------------------------------------------------------
# Surface information (matching eval_c3_degguard_all11.py)
# ---------------------------------------------------------------------------

def compute_surface_info_from_correspondences(
    X: np.ndarray,
    P_c: np.ndarray,
    C_p: np.ndarray,
    N_p: np.ndarray,
    *,
    G_id: np.ndarray | None = None,
    seg_ids: np.ndarray | None = None,
    plane_th: np.ndarray | None = None,
    f_scale: float = 0.10,
    use_plane_thickness: bool = False,
    include_scale_uncertainty: bool = False,
    eig_thresh: float = 1.0,
    rot_eig_thresh: float = 10.0,
    rcond: float = 1e-9,
) -> dict[str, Any]:
    """Compute whitened 6x6 Surface information matrix from point-to-plane correspondences."""
    n_corresp = int(len(P_c))
    if n_corresp == 0:
        H0 = np.zeros((6, 6), dtype=np.float64)
        return {
            "H_S": H0,
            "H_S_raw": H0.copy(),
            "H_S_ground_only": H0.copy(),
            "H_S_scale_marg": None,
            "H_t_marg": np.zeros((3, 3), dtype=np.float64),
            "weak_eigvecs": np.eye(3, dtype=np.float64),
            "eig_tt": np.zeros(3, dtype=np.float64),
            "eig_tm": np.zeros(3, dtype=np.float64),
            "eig_rr": np.zeros(3, dtype=np.float64),
            "cond_tm": float("inf"),
            "eff_rank": 0,
            "n_corresp": 0,
            "n_groups": [0, 0, 0],
            "fallback_mode": "empty",
            "degenerate": True,
        }

    R0 = np.asarray(X[:3, :3], dtype=np.float64)
    t0 = np.asarray(X[:3, 3], dtype=np.float64)
    P_c = np.asarray(P_c, dtype=np.float64)
    C_p = np.asarray(C_p, dtype=np.float64)
    N_p = np.asarray(N_p, dtype=np.float64)

    q = P_c - t0
    pl0 = q @ R0
    r0 = np.einsum("ij,ij->i", pl0 - C_p, N_p)
    w_irls = 1.0 / (1.0 + (r0 / f_scale) ** 2)

    if use_plane_thickness and plane_th is not None:
        sigma2 = f_scale ** 2 + np.asarray(plane_th, dtype=np.float64) ** 2
    else:
        sigma2 = np.full(n_corresp, f_scale ** 2, dtype=np.float64)
    w_eff = w_irls / np.maximum(sigma2, 1e-12)

    U_c = N_p @ R0.T
    J_R = -np.cross(q, U_c)
    J_t = -U_c
    J = np.hstack([J_R, J_t])  # (N, 6)

    H_S_raw = _symmetrize((J * w_irls[:, None]).T @ J)
    H_S = _symmetrize((J * w_eff[:, None]).T @ J)

    if G_id is not None:
        G_arr = np.asarray(G_id, dtype=np.int64)
        n_groups = [int(np.sum(G_arr == g)) for g in range(3)]
        g_mask = G_arr == 0
        if np.any(g_mask):
            Jg = J[g_mask]
            wg = w_eff[g_mask]
            H_S_ground_only = _symmetrize((Jg * wg[:, None]).T @ Jg)
        else:
            H_S_ground_only = np.zeros((6, 6), dtype=np.float64)
    else:
        n_groups = [n_corresp, 0, 0]
        H_S_ground_only = np.zeros((6, 6), dtype=np.float64)

    H_t_marg, eig_tm, vec_tm, cond_tm, eff_rank, _ = schur_translation_info(H_S, rcond=rcond)
    eig_tt = np.linalg.eigvalsh(H_S[3:, 3:])
    eig_rr = np.linalg.eigvalsh(H_S[:3, :3])

    # Weak eigenspace in whitened units (convert eig_thresh from unwhitened if needed)
    eig_tm_raw = schur_translation_info(H_S_raw, rcond=rcond)[1]
    eig_tt_raw = np.linalg.eigvalsh(H_S_raw[3:, 3:])
    eig_rr_raw = np.linalg.eigvalsh(H_S_raw[:3, :3])
    is_deg = bool(
        (float(eig_tt_raw[0]) < eig_thresh)
        or (float(eig_tm_raw[0]) < eig_thresh)
        or (float(eig_rr_raw[0]) < rot_eig_thresh)
    )

    # Identify weak eigenvectors of whitened H_t_marg
    weak_thresh_w = eig_thresh / (f_scale ** 2)
    weak_mask = eig_tm < weak_thresh_w
    if np.any(weak_mask):
        weak_eigvecs = vec_tm[:, weak_mask]
    else:
        weak_eigvecs = vec_tm[:, :1]

    if n_groups[1] == 0 and n_groups[2] == 0 and n_groups[0] > 0:
        fallback_mode = "ground_only"
    elif is_deg:
        fallback_mode = "degenerate"
    else:
        fallback_mode = "normal"

    # Optional diagnostic: marginalize per-segment scale uncertainty s_k
    H_S_scale_marg = None
    if include_scale_uncertainty and seg_ids is not None:
        seg_arr = np.asarray(seg_ids, dtype=np.int64)
        uniq_segs = np.unique(seg_arr)
        K_seg = len(uniq_segs)
        if K_seg > 0:
            # p_c(delta_s_k) = (1 + delta_s_k) * p_c -> dr / d(delta_s_k) = p_c . u_c
            js_val = np.einsum("ij,ij->i", P_c, U_c)
            J_s = np.zeros((n_corresp, K_seg), dtype=np.float64)
            for idx_k, sk in enumerate(uniq_segs):
                mk = seg_arr == sk
                J_s[mk, idx_k] = js_val[mk]
            J_aug = np.hstack([J, J_s])
            H_aug = _symmetrize((J_aug * w_eff[:, None]).T @ J_aug)
            H_xx = H_aug[:6, :6]
            H_xs = H_aug[:6, 6:]
            H_ss = H_aug[6:, 6:]
            H_S_scale_marg = _symmetrize(H_xx - H_xs @ np.linalg.pinv(H_ss, rcond=rcond) @ H_xs.T)

    return {
        "H_S": H_S,
        "H_S_raw": H_S_raw,
        "H_S_ground_only": H_S_ground_only,
        "H_S_scale_marg": H_S_scale_marg,
        "H_t_marg": H_t_marg,
        "weak_eigvecs": weak_eigvecs,
        "eig_tt": eig_tt,
        "eig_tm": eig_tm,
        "eig_rr": eig_rr,
        "eig_tt_raw": eig_tt_raw,
        "eig_tm_raw": eig_tm_raw,
        "eig_rr_raw": eig_rr_raw,
        "cond_tm": cond_tm,
        "eff_rank": eff_rank,
        "n_corresp": n_corresp,
        "n_groups": n_groups,
        "fallback_mode": fallback_mode,
        "degenerate": is_deg,
    }


def collect_surface_correspondences(
    X: np.ndarray,
    seg_items: Sequence[dict],
    *,
    radius: float = 0.9,
    max_perp_wall: float = 0.25,
    max_perp_gnd: float = 0.15,
    normal_cos_thresh: float = 0.866,
    ray_cos_thresh: float = 0.174,
    legacy_c3_fine_match: bool = True,
    use_m3: bool = True,
) -> dict[str, np.ndarray]:
    """Re-linearize exact C3 fine-stage point-to-plane correspondences at ``X`` with M3 filter."""
    filter_ground = _import_m3_filter() if use_m3 else None
    T_lc = np.linalg.inv(X)
    R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
    R_cl = X[:3, :3]

    all_pc, all_c, all_n, all_grp, all_seg, all_th = [], [], [], [], [], []
    m3_bef = m3_aft = m3_rem = 0

    for item in seg_items:
        if item.get("tree") is None or len(item.get("sfm_c", ())) == 0:
            continue
        pc = item["sfm_c"]
        pl = pc @ R_lc.T + t_lc
        n_planes = len(item["plane_c"])
        k_cand = min(8, n_planes)
        dists, nn = item["tree"].query(pl, k=k_cand, distance_upper_bound=radius)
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

        if legacy_c3_fine_match:
            cand_ok = valid_cand & np.where(
                has_n[:, None],
                ndot >= normal_cos_thresh,
                rdot <= -ray_cos_thresh,
            )
        else:
            norm_pass = (~has_n[:, None]) | (ndot >= normal_cos_thresh)
            cand_ok = valid_cand & norm_pass & (rdot <= -ray_cos_thresh)

        any_ok = np.any(cand_ok, axis=1)
        if not np.any(any_ok):
            continue
        first_k = np.argmax(cand_ok[any_ok], axis=1)
        sel_pts = np.flatnonzero(any_ok)
        sel_pln = nn[sel_pts, first_k]

        c_m = item["plane_c"][sel_pln]
        n_m = item["plane_n"][sel_pln]
        g_m = item["plane_grp"][sel_pln]
        th_m = item["plane_th"][sel_pln] if "plane_th" in item else np.zeros(len(sel_pln))
        pl_m = pl[sel_pts]
        perp = np.abs(np.einsum("ij,ij->i", pl_m - c_m, n_m))
        is_gnd = g_m == 0
        keep = np.where(is_gnd, perp <= max_perp_gnd, perp <= max_perp_wall)

        if use_m3 and filter_ground is not None and np.any(keep & is_gnd):
            keep, st = filter_ground(
                pl_m,
                c_m,
                g_m,
                keep,
                raw_g_tree2d=item.get("raw_g_tree2d"),
                raw_g_xyz=item.get("raw_g_xyz"),
                raw_obs_tree2d=item.get("raw_obs_tree2d"),
                raw_obs_xyz=item.get("raw_obs_xyz"),
            )
            m3_bef += st["n_gnd_before"]
            m3_aft += st["n_gnd_after"]
            m3_rem += st["n_gnd_removed"]

        if np.any(keep):
            n_k = int(np.sum(keep))
            all_pc.append(pc[sel_pts[keep]])
            all_c.append(c_m[keep])
            all_n.append(n_m[keep])
            all_grp.append(g_m[keep])
            all_th.append(th_m[keep])
            all_seg.append(np.full(n_k, int(item.get("seg", 0)), dtype=np.int64))

    if not all_pc:
        return {
            "P_c": np.zeros((0, 3), dtype=np.float64),
            "C_p": np.zeros((0, 3), dtype=np.float64),
            "N_p": np.zeros((0, 3), dtype=np.float64),
            "G_id": np.zeros(0, dtype=np.int64),
            "seg_ids": np.zeros(0, dtype=np.int64),
            "plane_th": np.zeros(0, dtype=np.float64),
            "m3_gnd_before": np.array([m3_bef], dtype=np.int64),
            "m3_gnd_after": np.array([m3_aft], dtype=np.int64),
            "m3_gnd_removed": np.array([m3_rem], dtype=np.int64),
        }

    return {
        "P_c": np.vstack(all_pc),
        "C_p": np.vstack(all_c),
        "N_p": np.vstack(all_n),
        "G_id": np.concatenate(all_grp),
        "seg_ids": np.concatenate(all_seg),
        "plane_th": np.concatenate(all_th),
        "m3_gnd_before": np.array([m3_bef], dtype=np.int64),
        "m3_gnd_after": np.array([m3_aft], dtype=np.int64),
        "m3_gnd_removed": np.array([m3_rem], dtype=np.int64),
    }


def compute_surface_information(
    X: np.ndarray,
    seg_items: Sequence[dict],
    *,
    f_scale: float = 0.10,
    use_plane_thickness: bool = False,
    include_scale_uncertainty: bool = False,
    eig_thresh: float = 1.0,
    rot_eig_thresh: float = 10.0,
    legacy_c3_fine_match: bool = True,
    radius: float = 0.9,
    max_perp_wall: float = 0.25,
    max_perp_gnd: float = 0.15,
    use_m3: bool = True,
) -> dict[str, Any]:
    """Re-linearize C3 correspondences at ``X`` and return whitened Surface information."""
    corr = collect_surface_correspondences(
        X,
        seg_items,
        radius=radius,
        max_perp_wall=max_perp_wall,
        max_perp_gnd=max_perp_gnd,
        legacy_c3_fine_match=legacy_c3_fine_match,
        use_m3=use_m3,
    )
    info = compute_surface_info_from_correspondences(
        X,
        corr["P_c"],
        corr["C_p"],
        corr["N_p"],
        G_id=corr["G_id"],
        seg_ids=corr["seg_ids"],
        plane_th=corr["plane_th"],
        f_scale=f_scale,
        use_plane_thickness=use_plane_thickness,
        include_scale_uncertainty=include_scale_uncertainty,
        eig_thresh=eig_thresh,
        rot_eig_thresh=rot_eig_thresh,
    )
    info["m3_gnd_before"] = int(corr["m3_gnd_before"][0])
    info["m3_gnd_after"] = int(corr["m3_gnd_after"][0])
    info["m3_gnd_removed"] = int(corr["m3_gnd_removed"][0])
    return info


# ---------------------------------------------------------------------------
# Per-frame LiDAR depth-disc + DT extraction & information matrix
# ---------------------------------------------------------------------------

def extract_lidar_depth_disc_points(
    bin_path: Path | str,
    *,
    max_pts: int = 600,
    max_adj_deg: float = 1.5,
    jump_thresh_m: float = 0.6,
) -> tuple[np.ndarray, dict[str, int]]:
    """Extract foreground LiDAR depth-discontinuity points with angular adjacency check.

    Matches ``eval_p1_ablation_all11.extract_dt_frames_angular`` EXACTLY.
    """
    raw = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    if len(raw) < 2:
        return np.zeros((0, 3), dtype=np.float64), {"n_raw_jumps": 0, "n_ang_kept": 0, "n_depth_disc": 0}

    cos_thresh = float(np.cos(np.deg2rad(max_adj_deg)))
    rng = np.linalg.norm(raw, axis=1)
    valid_r = rng > 1e-3
    unit = np.zeros_like(raw)
    unit[valid_r] = raw[valid_r] / rng[valid_r, None]

    dr = np.abs(np.diff(rng))
    cos_ang = np.einsum("ij,ij->i", unit[:-1], unit[1:])
    raw_jump = (dr > jump_thresh_m) & valid_r[:-1] & valid_r[1:]
    ang_jump = raw_jump & (cos_ang >= cos_thresh)

    n_raw_jumps = int(np.sum(raw_jump))
    n_ang_kept = int(np.sum(ang_jump))

    jump_idx = np.flatnonzero(ang_jump)
    if len(jump_idx) == 0:
        return np.zeros((0, 3), dtype=np.float64), {
            "n_raw_jumps": n_raw_jumps,
            "n_ang_kept": n_ang_kept,
            "n_depth_disc": 0,
        }

    fg_idx = np.where(rng[jump_idx] < rng[jump_idx + 1], jump_idx, jump_idx + 1)
    fg_idx = np.unique(fg_idx)
    pts = raw[fg_idx]
    m = (pts[:, 0] >= 3.0) & (pts[:, 0] <= 28.0) & (np.abs(pts[:, 1]) <= 18.0) & (pts[:, 2] >= -1.2)
    pts = pts[m]
    n_roi = int(len(pts))
    if n_roi > max_pts:
        sub = np.linspace(0, n_roi - 1, max_pts).round().astype(int)
        pts = pts[sub]
    return pts, {"n_raw_jumps": n_raw_jumps, "n_ang_kept": n_ang_kept, "n_depth_disc": n_roi}


def compute_edge_and_dt_map(
    gray: np.ndarray,
    *,
    need_labels: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute Canny edge map, smoothed float32 DT map, and optional nearest-edge labels."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0.8)
    edges = cv2.Canny(blur, 60, 150)
    inv_edges = 255 - edges
    if need_labels:
        dt_raw, labels = cv2.distanceTransformWithLabels(
            inv_edges, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        dt_map = cv2.GaussianBlur(dt_raw.astype(np.float32), (3, 3), 0.7)
        return edges, dt_map, labels
    dt_raw = cv2.distanceTransform(inv_edges, cv2.DIST_L2, 5).astype(np.float32)
    dt_map = cv2.GaussianBlur(dt_raw, (3, 3), 0.7)
    return edges, dt_map, None


def _compute_nearest_edge_normals(
    edges: np.ndarray,
    labels: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    grad_dt_uv: np.ndarray,
) -> np.ndarray:
    """Compute unit edge normals for Variant B (point-to-line edge-normal approximation)."""
    H, W = edges.shape
    # distanceTransformWithLabels assigns 1-based labels to zero pixels (edge pixels)
    edge_ys, edge_xs = np.nonzero(edges > 0)
    if len(edge_ys) == 0:
        norms = np.linalg.norm(grad_dt_uv, axis=1, keepdims=True)
        return np.where(norms > 1e-6, grad_dt_uv / np.maximum(norms, 1e-6), 0.0)

    # Map label id (1..n_edges) -> (x, y) of nearest edge pixel.
    # OpenCV assigns labels row-major over connected zero pixels (unique for DIST_LABEL_PIXEL).
    ui = np.clip(np.rint(u).astype(np.int32), 0, W - 1)
    vi = np.clip(np.rint(v).astype(np.int32), 0, H - 1)
    lbl_uv = labels[vi, ui] - 1
    valid_lbl = (lbl_uv >= 0) & (lbl_uv < len(edge_ys))

    vec = np.zeros((len(u), 2), dtype=np.float64)
    if np.any(valid_lbl):
        ex = edge_xs[lbl_uv[valid_lbl]].astype(np.float64)
        ey = edge_ys[lbl_uv[valid_lbl]].astype(np.float64)
        vec[valid_lbl, 0] = u[valid_lbl] - ex
        vec[valid_lbl, 1] = v[valid_lbl] - ey

    d_norm = np.linalg.norm(vec, axis=1, keepdims=True)
    g_norm = np.linalg.norm(grad_dt_uv, axis=1, keepdims=True)
    g_unit = np.where(g_norm > 1e-6, grad_dt_uv / np.maximum(g_norm, 1e-6), 0.0)
    n_e = np.where(d_norm > 1e-3, vec / np.maximum(d_norm, 1e-3), g_unit)
    return n_e


def _entropy_from_hist(counts: np.ndarray, normalize: bool = True) -> float:
    total = float(np.sum(counts))
    if total <= 0.0:
        return 0.0
    p = counts[counts > 0] / total
    ent = float(-np.sum(p * np.log2(p)))
    if normalize and len(counts) > 1:
        return ent / math.log2(len(counts))
    return ent


def _orientation_entropy(gray: np.ndarray, edges: np.ndarray, n_bins: int = 12) -> float:
    ey, ex = np.nonzero(edges > 0)
    if len(ey) < 10:
        return 0.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    ang = np.mod(np.arctan2(gy[ey, ex], gx[ey, ex]), np.pi)
    hist, _ = np.histogram(ang, bins=n_bins, range=(0.0, np.pi))
    return _entropy_from_hist(hist.astype(np.float64), normalize=True)


def _edge_normal_diversity(grad_uv: np.ndarray) -> float:
    """Axial circular dispersion in ``[0, 1]`` (0 = all parallel, 1 = isotropic)."""
    norms = np.linalg.norm(grad_uv, axis=1)
    ok = norms > 1e-6
    if int(np.sum(ok)) < 3:
        return 0.0
    ang = np.arctan2(grad_uv[ok, 1], grad_uv[ok, 0])
    c2 = float(np.mean(np.cos(2.0 * ang)))
    s2 = float(np.mean(np.sin(2.0 * ang)))
    R = math.hypot(c2, s2)
    return float(np.clip(1.0 - R, 0.0, 1.0))


def _empty_frame_info(
    frame_id: int,
    *,
    img_edge_density: float = 0.0,
    img_edge_orient_entropy: float = 0.0,
    n_depth_disc: int = 0,
    n_raw_jumps: int = 0,
    n_ang_kept: int = 0,
    n_excluded_near_z: int = 0,
    n_excluded_oob: int = 0,
) -> dict[str, Any]:
    H0 = np.zeros((6, 6), dtype=np.float64)
    feats = {name: 0.0 for name in GEOMETRY_FEATURE_NAMES}
    feats["n_depth_disc"] = float(n_depth_disc)
    feats["img_edge_density"] = float(img_edge_density)
    feats["img_edge_orient_entropy"] = float(img_edge_orient_entropy)
    desc = np.array([feats[k] for k in DIVERSITY_FEATURE_NAMES], dtype=np.float64)
    return {
        "frame_id": int(frame_id),
        "valid": False,
        "features": feats,
        "descriptor": desc,
        "H_i": H0,
        "H_i_mode_B": H0.copy(),
        "H_i_geom_only": H0.copy(),
        "H_i_conf": H0.copy(),
        "n_raw_jumps": int(n_raw_jumps),
        "n_ang_kept": int(n_ang_kept),
        "n_excluded_near_z": int(n_excluded_near_z),
        "n_excluded_oob": int(n_excluded_oob),
        "n_excluded_zero_grad": 0,
        "med_dt_px": None,
        "mean_dt_px": None,
        "grad_norm_mean": 0.0,
    }


def extract_frame_dt_info(
    frame_id: int,
    bin_path: Path | str,
    img_path: Path | str,
    X: np.ndarray,
    K: np.ndarray,
    *,
    max_pts: int = 600,
    max_adj_deg: float = 1.5,
    dt_gate_px: float = 15.0,
    sigma_dt_px: float = 3.0,
    use_confidence: bool = False,
    jacobian_mode: str = "A",
    compute_both_jacobians: bool = True,
    min_pts: int = 20,
    preloaded_pts: np.ndarray | None = None,
    preloaded_dt: tuple[np.ndarray, np.ndarray, np.ndarray | None] | None = None,
    preloaded_gray: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract 11 geometry features and whitened 6x6 DT information matrices for one frame.

    Does NOT retain the float32 DT map in the returned dictionary (tiny ~1 KB payload).
    """
    if preloaded_gray is not None:
        gray = preloaded_gray
    else:
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return _empty_frame_info(frame_id)
    H_im, W_im = gray.shape

    need_labels = compute_both_jacobians or (jacobian_mode.upper() == "B")
    if preloaded_dt is not None:
        edges, dt_map, labels = preloaded_dt
    else:
        edges, dt_map, labels = compute_edge_and_dt_map(gray, need_labels=need_labels)

    img_edge_density = float(np.mean(edges > 0))
    img_edge_orient_entropy = _orientation_entropy(gray, edges, n_bins=12)

    if preloaded_pts is not None:
        pts = np.asarray(preloaded_pts, dtype=np.float64)
        lstats = {"n_raw_jumps": len(pts), "n_ang_kept": len(pts), "n_depth_disc": len(pts)}
    else:
        pts, lstats = extract_lidar_depth_disc_points(
            bin_path, max_pts=max_pts, max_adj_deg=max_adj_deg
        )

    if len(pts) < min_pts:
        return _empty_frame_info(
            frame_id,
            img_edge_density=img_edge_density,
            img_edge_orient_entropy=img_edge_orient_entropy,
            n_depth_disc=lstats["n_depth_disc"],
            n_raw_jumps=lstats["n_raw_jumps"],
            n_ang_kept=lstats["n_ang_kept"],
        )

    R0 = np.asarray(X[:3, :3], dtype=np.float64)
    t0 = np.asarray(X[:3, 3], dtype=np.float64)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    p_c = pts @ R0.T + t0
    ok_z = p_c[:, 2] >= 2.0
    n_excl_z = int(np.sum(~ok_z))
    if not np.any(ok_z):
        return _empty_frame_info(
            frame_id,
            img_edge_density=img_edge_density,
            img_edge_orient_entropy=img_edge_orient_entropy,
            n_depth_disc=lstats["n_depth_disc"],
            n_raw_jumps=lstats["n_raw_jumps"],
            n_ang_kept=lstats["n_ang_kept"],
            n_excluded_near_z=n_excl_z,
        )

    pts_z = pts[ok_z]
    pc_z = p_c[ok_z]
    u = fx * pc_z[:, 0] / pc_z[:, 2] + cx
    v = fy * pc_z[:, 1] / pc_z[:, 2] + cy
    in_b = (u >= 2.0) & (u < W_im - 2.0) & (v >= 2.0) & (v < H_im - 2.0)
    n_excl_oob = int(np.sum(~in_b))
    n_proj_valid = int(np.sum(in_b))
    if n_proj_valid == 0:
        return _empty_frame_info(
            frame_id,
            img_edge_density=img_edge_density,
            img_edge_orient_entropy=img_edge_orient_entropy,
            n_depth_disc=lstats["n_depth_disc"],
            n_raw_jumps=lstats["n_raw_jumps"],
            n_ang_kept=lstats["n_ang_kept"],
            n_excluded_near_z=n_excl_z,
            n_excluded_oob=n_excl_oob,
        )

    pts_v = pts_z[in_b]
    pc_v = pc_z[in_b]
    u_v = u[in_b]
    v_v = v[in_b]
    z_v = pc_v[:, 2]

    # Depth distribution features
    depth_std = float(np.std(z_v))
    p25, p75 = np.percentile(z_v, [25.0, 75.0])
    depth_iqr = float(p75 - p25)
    near_far_ratio = float(np.mean(z_v < 12.0))

    # Spatial 8x4 grid coverage
    gx = np.clip((u_v / W_im * 8.0).astype(np.int32), 0, 7)
    gy = np.clip((v_v / H_im * 4.0).astype(np.int32), 0, 3)
    grid_idx = gy * 8 + gx
    grid_counts = np.bincount(grid_idx, minlength=32).astype(np.float64)
    spatial_coverage_grid = float(np.mean(grid_counts > 0))
    angular_entropy = _entropy_from_hist(grid_counts, normalize=True)

    # Pure geometry-only projection sensitivity (R1_GEOMETRY_ONLY):
    # no DT image correspondence, just isotropic pixel Jacobian normalized by sigma_dt_px.
    J_pi_v = projection_jacobian(pc_v, K)  # (M, 2, 3)
    p_r_v = pts_v @ R0.T
    # d(pi)/d(xi_R) = J_pi @ (-[p_r]_x), d(pi)/d(xi_t) = J_pi
    J_geom_t = J_pi_v  # (M, 2, 3)
    J_geom_R = -np.einsum("mij,mjk->mik", J_pi_v, skew_batch(p_r_v))
    J_geom = np.concatenate([J_geom_R, J_geom_t], axis=2).reshape(-1, 6)
    H_i_geom_only = _symmetrize((J_geom.T @ J_geom) / (sigma_dt_px ** 2))

    # Sample DT & exact bilinear gradient
    d_val, g_u, g_v = bilinear_sample_and_grad(dt_map, u_v, v_v)
    grad_uv = np.column_stack([g_u, g_v])
    grad_norm = np.hypot(g_u, g_v)
    in_gate = d_val <= dt_gate_px
    has_grad = grad_norm > 1e-6
    n_excl_zero_grad = int(np.sum(in_gate & (~has_grad)))
    active = in_gate & has_grad
    n_active = int(np.sum(active))

    if n_active == 0:
        H0 = np.zeros((6, 6), dtype=np.float64)
        feats = {
            "n_depth_disc": float(lstats["n_depth_disc"]),
            "n_proj_valid": float(n_proj_valid),
            "img_edge_density": img_edge_density,
            "img_edge_orient_entropy": img_edge_orient_entropy,
            "depth_std": depth_std,
            "depth_iqr": depth_iqr,
            "near_far_ratio": near_far_ratio,
            "spatial_coverage_grid": spatial_coverage_grid,
            "angular_entropy": angular_entropy,
            "edge_normal_diversity": 0.0,
            "n_active_dt": 0.0,
        }
        return {
            "frame_id": int(frame_id),
            "valid": False,
            "features": feats,
            "descriptor": np.array([feats[k] for k in DIVERSITY_FEATURE_NAMES], dtype=np.float64),
            "H_i": H0,
            "H_i_mode_B": H0.copy(),
            "H_i_geom_only": H_i_geom_only,
            "H_i_conf": H0.copy(),
            "n_raw_jumps": int(lstats["n_raw_jumps"]),
            "n_ang_kept": int(lstats["n_ang_kept"]),
            "n_excluded_near_z": n_excl_z,
            "n_excluded_oob": n_excl_oob,
            "n_excluded_zero_grad": n_excl_zero_grad,
            "med_dt_px": float(np.median(d_val)),
            "mean_dt_px": float(np.mean(d_val)),
            "grad_norm_mean": 0.0,
        }

    pts_a = pts_v[active]
    z_a = z_v[active]
    u_a = u_v[active]
    v_a = v_v[active]
    d_a = d_val[active]
    grad_a = grad_uv[active]
    gn_a = grad_norm[active]

    edge_normal_div = _edge_normal_diversity(grad_a)

    # Whitened Cauchy weights: w_eff = (1 / (1 + (r/sigma_dt)^2)) / sigma_dt^2
    w_irls = 1.0 / (1.0 + (d_a / sigma_dt_px) ** 2)
    w_eff = w_irls / (sigma_dt_px ** 2)

    # Variant A: actual DT gradient Jacobian
    J_A = dt_point_jacobian(pts_a, X, K, grad_a)
    H_A = _symmetrize((J_A * w_eff[:, None]).T @ J_A)

    # Variant B: edge-normal point-to-line Jacobian
    if labels is not None:
        n_e = _compute_nearest_edge_normals(edges, labels, u_a, v_a, grad_a)
        J_B = dt_point_jacobian(pts_a, X, K, n_e)
        H_B = _symmetrize((J_B * w_eff[:, None]).T @ J_B)
    else:
        H_B = H_A.copy()

    # Confidence-attenuated information matrix (R3_CONFIDENCE)
    # Downweights large DT residual, weak DT gradient, overly dense cluttered edges, and far range.
    edge_clutter_factor = float(1.0 / (1.0 + max(0.0, img_edge_density - 0.10) * 10.0))
    c_res = np.exp(-0.5 * (d_a / sigma_dt_px) ** 2)
    c_grad = np.clip(gn_a, 0.0, 1.0)
    c_range = 1.0 / (1.0 + z_a / 25.0)
    w_conf = w_eff * c_res * c_grad * c_range * edge_clutter_factor
    H_conf = _symmetrize((J_A * w_conf[:, None]).T @ J_A)

    H_out = H_B if (jacobian_mode.upper() == "B") else H_A
    if use_confidence:
        H_out = H_conf

    feats = {
        "n_depth_disc": float(lstats["n_depth_disc"]),
        "n_proj_valid": float(n_proj_valid),
        "img_edge_density": img_edge_density,
        "img_edge_orient_entropy": img_edge_orient_entropy,
        "depth_std": depth_std,
        "depth_iqr": depth_iqr,
        "near_far_ratio": near_far_ratio,
        "spatial_coverage_grid": spatial_coverage_grid,
        "angular_entropy": angular_entropy,
        "edge_normal_diversity": edge_normal_div,
        "n_active_dt": float(n_active),
    }
    desc = np.array([feats[k] for k in DIVERSITY_FEATURE_NAMES], dtype=np.float64)

    return {
        "frame_id": int(frame_id),
        "valid": True,
        "features": feats,
        "descriptor": desc,
        "H_i": H_out,
        "H_i_mode_A": H_A,
        "H_i_mode_B": H_B,
        "H_i_geom_only": H_i_geom_only,
        "H_i_conf": H_conf,
        "n_raw_jumps": int(lstats["n_raw_jumps"]),
        "n_ang_kept": int(lstats["n_ang_kept"]),
        "n_excluded_near_z": n_excl_z,
        "n_excluded_oob": n_excl_oob,
        "n_excluded_zero_grad": n_excl_zero_grad,
        "med_dt_px": float(np.median(d_a)),
        "mean_dt_px": float(np.mean(d_a)),
        "grad_norm_mean": float(np.mean(gn_a)),
    }


# ---------------------------------------------------------------------------
# Cache key helper
# ---------------------------------------------------------------------------

def make_cache_key(
    *,
    git_commit: str,
    seq: str,
    data_paths: Sequence[str],
    initial_X: np.ndarray,
    settings: dict[str, Any],
) -> str:
    """Deterministic SHA-256 cache key bound to code, data, init pose, and settings."""
    h = hashlib.sha256()
    h.update(str(git_commit).encode())
    h.update(str(seq).encode())
    for p in sorted(str(x) for x in data_paths):
        h.update(p.encode())
    h.update(np.round(np.asarray(initial_X, dtype=np.float64), 8).tobytes())
    for k in sorted(settings.keys()):
        h.update(f"{k}={settings[k]};".encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Selection result container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SelectionResult:
    method: str
    selected_frame_ids: list[int]
    selected_indices: list[int]
    step_scores: list[dict[str, Any]]
    n_candidates: int
    n_requested: int
    shortfall: int
    objective: str
    fallback_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "selected_frame_ids": self.selected_frame_ids,
            "n_candidates": self.n_candidates,
            "n_requested": self.n_requested,
            "n_selected": len(self.selected_frame_ids),
            "shortfall": self.shortfall,
            "objective": self.objective,
            "fallback_note": self.fallback_note,
            "step_scores": self.step_scores,
        }


def _dedup_sort_candidates(candidates: Sequence[dict]) -> list[dict]:
    """Ensure deterministic ordering by ``frame_id`` and remove any duplicate IDs."""
    seen: set[int] = set()
    out: list[dict] = []
    for c in sorted(candidates, key=lambda d: int(d["frame_id"])):
        fid = int(c["frame_id"])
        if fid not in seen:
            seen.add(fid)
            out.append(c)
    return out


# ---------------------------------------------------------------------------
# Geometry-aware selectors (G0, G1)
# ---------------------------------------------------------------------------

def select_g0_edge_count(
    candidates: Sequence[dict],
    budget: int = 24,
    *,
    min_frame_gap: int = 0,
) -> SelectionResult:
    """``G0_EDGE_COUNT``: deterministic top-B by ``n_active_dt`` (tie-break ``n_depth_disc``, ``frame_id``)."""
    pool = _dedup_sort_candidates(candidates)
    n_cand = len(pool)
    k = min(max(int(budget), 0), n_cand)
    if k == 0:
        return SelectionResult("G0_EDGE_COUNT", [], [], [], n_cand, budget, budget, "top n_active_dt", "empty_pool")

    order = sorted(
        range(n_cand),
        key=lambda i: (
            -float(pool[i]["features"].get("n_active_dt", 0.0)),
            -float(pool[i]["features"].get("n_depth_disc", 0.0)),
            int(pool[i]["frame_id"]),
        ),
    )
    sel_idx: list[int] = []
    sel_fids: list[int] = []
    for i in order:
        fid = int(pool[i]["frame_id"])
        if min_frame_gap > 0 and any(abs(fid - pf) < int(min_frame_gap) for pf in sel_fids):
            continue
        sel_idx.append(i)
        sel_fids.append(fid)
        if len(sel_idx) >= k:
            break
    steps = [
        {
            "step": s,
            "frame_id": int(pool[i]["frame_id"]),
            "score": float(pool[i]["features"].get("n_active_dt", 0.0)),
        }
        for s, i in enumerate(sel_idx)
    ]
    return SelectionResult(
        method="G0_EDGE_COUNT",
        selected_frame_ids=sel_fids,
        selected_indices=sel_idx,
        step_scores=steps,
        n_candidates=n_cand,
        n_requested=budget,
        shortfall=max(0, budget - len(sel_fids)),
        objective=f"top n_active_dt (min_gap={min_frame_gap})" if min_frame_gap > 0 else "top n_active_dt",
        fallback_note="insufficient_pool" if len(sel_fids) < budget else "",
    )


def select_g1_geometry_diversity(
    candidates: Sequence[dict],
    budget: int = 24,
    *,
    temporal_tau_frames: float = 25.0,
    diversity_weight: float = 0.6,
) -> SelectionResult:
    """``G1_GEOMETRY_DIVERSITY``: greedy quality + feature diversity with temporal discount."""
    pool = _dedup_sort_candidates(candidates)
    n_cand = len(pool)
    k = min(max(int(budget), 0), n_cand)
    if k == 0:
        return SelectionResult(
            "G1_GEOMETRY_DIVERSITY", [], [], [], n_cand, budget, budget,
            "quality * (div_w * feat_div + (1-div_w)) * temp_disc", "empty_pool",
        )

    D = np.vstack([
        np.array([float(c["features"].get(fn, 0.0)) for fn in DIVERSITY_FEATURE_NAMES], dtype=np.float64)
        for c in pool
    ])
    fids = np.array([int(c["frame_id"]) for c in pool], dtype=np.float64)
    active = np.array([float(c["features"].get("n_active_dt", 0.0)) for c in pool], dtype=np.float64)

    # Robust z-score / min-max normalization over pool (GT-free)
    d_min = np.min(D, axis=0)
    d_span = np.maximum(np.max(D, axis=0) - d_min, 1e-9)
    Dn = (D - d_min) / d_span

    # Base quality: average normalized richness across key geometry features
    quality = np.mean(Dn, axis=1)
    # Zero out frames with zero active DT points if any valid frames exist
    if np.any(active > 0):
        quality = np.where(active > 0, quality, -1.0)

    selected_mask = np.zeros(n_cand, dtype=bool)
    sel_idx: list[int] = []
    sel_fids: list[int] = []
    steps: list[dict[str, Any]] = []
    min_feat_dist = np.full(n_cand, np.inf, dtype=np.float64)
    min_temp_dist = np.full(n_cand, np.inf, dtype=np.float64)
    sqrt_d = math.sqrt(D.shape[1])

    for s in range(k):
        if s == 0:
            scores = quality.copy()
        else:
            feat_div = np.clip(min_feat_dist / sqrt_d, 0.0, 1.0)
            temp_disc = 1.0 - np.exp(-min_temp_dist / max(temporal_tau_frames, 1e-6))
            scores = (quality * (diversity_weight * feat_div + (1.0 - diversity_weight)) * temp_disc)
            if np.any(active > 0):
                scores = np.where(active > 0, scores, -1.0)
        scores[selected_mask] = -np.inf

        max_s = float(np.max(scores))
        # Deterministic tie-break: smallest frame_id
        best_cands = np.flatnonzero(scores >= max_s - 1e-12)
        best = int(best_cands[0])

        selected_mask[best] = True
        sel_idx.append(best)
        sel_fids.append(int(pool[best]["frame_id"]))
        steps.append({"step": s, "frame_id": int(pool[best]["frame_id"]), "score": float(scores[best])})

        f_dist = np.linalg.norm(Dn - Dn[best], axis=1)
        t_dist = np.abs(fids - fids[best])
        min_feat_dist = np.minimum(min_feat_dist, f_dist)
        min_temp_dist = np.minimum(min_temp_dist, t_dist)

    return SelectionResult(
        method="G1_GEOMETRY_DIVERSITY",
        selected_frame_ids=sel_fids,
        selected_indices=sel_idx,
        step_scores=steps,
        n_candidates=n_cand,
        n_requested=budget,
        shortfall=max(0, budget - k),
        objective="quality * (0.6 * feat_div + 0.4) * (1 - exp(-|dt|/25))",
        fallback_note="insufficient_pool" if k < budget else "",
    )


# ---------------------------------------------------------------------------
# Generic vectorized greedy observability selector
# ---------------------------------------------------------------------------

def _greedy_info_select(
    method: str,
    candidates: Sequence[dict],
    budget: int,
    *,
    H_prior: np.ndarray,
    alpha: float,
    h_key: str,
    criterion: str,
    weak_eigvecs: np.ndarray | None = None,
    eps: float = 1e-6,
    rcond: float = 1e-9,
    min_frame_gap: int = 0,
    objective_desc: str = "",
) -> SelectionResult:
    """Vectorized greedy selection over full 6x6 matrices with exact Schur complement.

    NEVER sums per-frame Schur complements: always forms
    ``H(S) = H_prior + alpha * sum_{i in S} H_i`` in 6x6, then Schur-marginalizes rotation.
    """
    pool = _dedup_sort_candidates(candidates)
    n_cand = len(pool)
    k = min(max(int(budget), 0), n_cand)
    if k == 0:
        return SelectionResult(method, [], [], [], n_cand, budget, budget, objective_desc, "empty_pool")

    H_all = np.stack([np.asarray(c[h_key], dtype=np.float64) for c in pool], axis=0)  # (N, 6, 6)
    H_all = _symmetrize(H_all)
    H_cur = _symmetrize(np.asarray(H_prior, dtype=np.float64))

    selected_mask = np.zeros(n_cand, dtype=bool)
    fids_arr = np.array([int(c["frame_id"]) for c in pool], dtype=np.int64)
    sel_idx: list[int] = []
    sel_fids: list[int] = []
    steps: list[dict[str, Any]] = []

    V_w = None
    if weak_eigvecs is not None:
        V_w = np.asarray(weak_eigvecs, dtype=np.float64)
        if V_w.ndim == 1:
            V_w = V_w[:, None]

    for s in range(k):
        avail = np.flatnonzero(~selected_mask)
        if len(avail) == 0:
            break
        H_try = H_cur[None, :, :] + alpha * H_all[avail]
        H_tm, eigs = batch_schur_translation_eigvals(H_try, rcond=rcond)
        eig_pos = np.maximum(eigs, 0.0)
        lam_min = eig_pos[:, 0]
        logdet = np.sum(np.log(eig_pos + eps), axis=1)
        trace = np.sum(eig_pos, axis=1)

        if criterion == "dopt":
            primary = logdet
            secondary = lam_min
            tertiary = trace
        elif criterion == "eopt":
            # When rank-deficient (all lam_min ~ 0), deterministically warm up with D-opt (logdet).
            if float(np.max(lam_min)) <= 1e-6:
                primary = logdet
                secondary = trace
                tertiary = lam_min
            else:
                primary = lam_min
                secondary = logdet
                tertiary = trace
        elif criterion == "weak_dir":
            assert V_w is not None
            proj = np.einsum("ai,nab,bj->nij", V_w, H_tm, V_w)
            proj = _symmetrize(proj)
            p_eigs = np.maximum(np.linalg.eigvalsh(proj), 0.0)
            primary = p_eigs[:, 0]
            secondary = np.sum(p_eigs, axis=1)
            tertiary = logdet
        else:
            raise ValueError(f"Unknown criterion: {criterion}")

        # Lexicographic deterministic argmax (tie-break by smallest frame_id, already sorted)
        p_max = float(np.max(primary))
        p_ties = np.flatnonzero(primary >= p_max - 1e-12 * max(1.0, abs(p_max)))
        if len(p_ties) > 1:
            s_max = float(np.max(secondary[p_ties]))
            s_ties = p_ties[secondary[p_ties] >= s_max - 1e-12 * max(1.0, abs(s_max))]
        else:
            s_ties = p_ties
        if len(s_ties) > 1:
            t_max = float(np.max(tertiary[s_ties]))
            t_ties = s_ties[tertiary[s_ties] >= t_max - 1e-12 * max(1.0, abs(t_max))]
        else:
            t_ties = s_ties

        local_best = int(t_ties[0])
        best = int(avail[local_best])
        selected_mask[best] = True
        if min_frame_gap > 0:
            selected_mask |= np.abs(fids_arr - fids_arr[best]) < int(min_frame_gap)
        H_cur = _symmetrize(H_cur + alpha * H_all[best])
        sel_idx.append(best)
        sel_fids.append(int(pool[best]["frame_id"]))

        steps.append(
            {
                "step": s,
                "frame_id": int(pool[best]["frame_id"]),
                "primary": float(primary[local_best]),
                "lam_min": float(lam_min[local_best]),
                "logdet": float(logdet[local_best]),
                "trace": float(trace[local_best]),
                "warmup_dopt": bool(criterion == "eopt" and float(np.max(lam_min)) <= 1e-6),
            }
        )

    return SelectionResult(
        method=method,
        selected_frame_ids=sel_fids,
        selected_indices=sel_idx,
        step_scores=steps,
        n_candidates=n_cand,
        n_requested=budget,
        shortfall=max(0, budget - len(sel_fids)),
        objective=objective_desc,
        fallback_note="insufficient_pool" if len(sel_fids) < budget else "",
    )


# ---------------------------------------------------------------------------
# DT-only & Complementary selectors (G2, G3, SEL_C0..SEL_C5)
# ---------------------------------------------------------------------------

def select_g2_dt_dopt(
    candidates: Sequence[dict],
    budget: int = 24,
    *,
    h_key: str = "H_i",
    eps: float = 1e-6,
    min_frame_gap: int = 0,
) -> SelectionResult:
    """``G2_DT_DOPT``: DT-only 6x6 sum, Schur ``logdet(H_t + eps*I)``."""
    return _greedy_info_select(
        "G2_DT_DOPT", candidates, budget,
        H_prior=np.zeros((6, 6)), alpha=1.0, h_key=h_key,
        criterion="dopt", eps=eps, min_frame_gap=min_frame_gap,
        objective_desc=f"DT-only Schur logdet(H_t + {eps:g}*I) [min_gap={min_frame_gap}]",
    )


def select_g3_dt_eopt(
    candidates: Sequence[dict],
    budget: int = 24,
    *,
    h_key: str = "H_i",
    eps: float = 1e-6,
    min_frame_gap: int = 0,
) -> SelectionResult:
    """``G3_DT_EOPT``: DT-only 6x6 sum, Schur ``lambda_min(H_t)`` (D-opt warmup if singular)."""
    return _greedy_info_select(
        "G3_DT_EOPT", candidates, budget,
        H_prior=np.zeros((6, 6)), alpha=1.0, h_key=h_key,
        criterion="eopt", eps=eps, min_frame_gap=min_frame_gap,
        objective_desc=f"DT-only Schur lambda_min(H_t) [D-opt warmup; min_gap={min_frame_gap}]",
    )


def select_sel_c0_comp_eopt(
    candidates: Sequence[dict],
    H_S: np.ndarray,
    budget: int = 24,
    *,
    alpha: float = 1.0,
    h_key: str = "H_i",
    eps: float = 1e-6,
    min_frame_gap: int = 0,
) -> SelectionResult:
    """``SEL_C0_COMP_EOPT``: ``H_S + alpha*sum H_i``, maximize ``lambda_min(H_t(S))``."""
    return _greedy_info_select(
        "SEL_C0_COMP_EOPT", candidates, budget,
        H_prior=H_S, alpha=alpha, h_key=h_key,
        criterion="eopt", eps=eps, min_frame_gap=min_frame_gap,
        objective_desc=f"H_S + {alpha}*sum(H_i): Schur lambda_min(H_t) [min_gap={min_frame_gap}]",
    )


def select_sel_c1_comp_dopt(
    candidates: Sequence[dict],
    H_S: np.ndarray,
    budget: int = 24,
    *,
    alpha: float = 1.0,
    h_key: str = "H_i",
    eps: float = 1e-6,
    min_frame_gap: int = 0,
) -> SelectionResult:
    """``SEL_C1_COMP_DOPT``: ``H_S + alpha*sum H_i``, maximize ``logdet(H_t(S) + eps*I)``."""
    return _greedy_info_select(
        "SEL_C1_COMP_DOPT", candidates, budget,
        H_prior=H_S, alpha=alpha, h_key=h_key,
        criterion="dopt", eps=eps, min_frame_gap=min_frame_gap,
        objective_desc=f"H_S + {alpha}*sum(H_i): Schur logdet(H_t + {eps:g}*I) [min_gap={min_frame_gap}]",
    )


def select_sel_c2_weak_direction(
    candidates: Sequence[dict],
    H_S: np.ndarray,
    weak_eigvecs: np.ndarray | None = None,
    budget: int = 24,
    *,
    alpha: float = 1.0,
    h_key: str = "H_i",
    eps: float = 1e-6,
    min_frame_gap: int = 0,
) -> SelectionResult:
    """``SEL_C2_WEAK_DIRECTION``: maximize gain projected onto Surface's weak eigenspace ``V_w``."""
    if weak_eigvecs is None:
        _, _, vecs, _, _, _ = schur_translation_info(H_S)
        weak_eigvecs = vecs[:, :1]
    return _greedy_info_select(
        "SEL_C2_WEAK_DIRECTION", candidates, budget,
        H_prior=H_S, alpha=alpha, h_key=h_key,
        criterion="weak_dir", weak_eigvecs=weak_eigvecs, eps=eps, min_frame_gap=min_frame_gap,
        objective_desc=f"H_S + {alpha}*sum(H_i): lambda_min(V_w^T H_t V_w) [min_gap={min_frame_gap}]",
    )


def select_sel_c3_comp_unused(
    candidates: Sequence[dict],
    H_S: np.ndarray,
    f_surface_ids: set[int],
    budget: int = 24,
    *,
    alpha: float = 1.0,
    h_key: str = "H_i",
    eps: float = 1e-6,
    min_frame_gap: int = 0,
) -> SelectionResult:
    """``SEL_C3_COMP_UNUSED``: strictly restricts candidate pool to ``F_unused``, E-opt objective.

    NO silent backfill from ``F_surface``.
    """
    unused_pool = [c for c in candidates if int(c["frame_id"]) not in f_surface_ids]
    return _greedy_info_select(
        "SEL_C3_COMP_UNUSED", unused_pool, budget,
        H_prior=H_S, alpha=alpha, h_key=h_key,
        criterion="eopt", eps=eps, min_frame_gap=min_frame_gap,
        objective_desc=f"F_unused only; H_S + {alpha}*sum(H_i): Schur lambda_min(H_t) [min_gap={min_frame_gap}]",
    )


def select_sel_c4_comp_all(
    candidates: Sequence[dict],
    H_S: np.ndarray,
    budget: int = 24,
    *,
    alpha: float = 1.0,
    h_key: str = "H_i",
    eps: float = 1e-6,
) -> SelectionResult:
    """``SEL_C4_COMP_ALL``: candidate pool = all ``F_raw``, objective = Schur ``lambda_min(H_t(S))``."""
    return _greedy_info_select(
        "SEL_C4_COMP_ALL", candidates, budget,
        H_prior=H_S, alpha=alpha, h_key=h_key,
        criterion="eopt", eps=eps,
        objective_desc=f"All F_raw; H_S + {alpha}*sum(H_i): Schur lambda_min(H_t) [E-opt]",
    )


def select_sel_c5_comp_mixed(
    candidates: Sequence[dict],
    H_S: np.ndarray,
    f_surface_ids: set[int],
    budget: int = 24,
    *,
    alpha: float = 1.0,
    h_key: str = "H_i",
    eps: float = 1e-6,
) -> SelectionResult:
    """``SEL_C5_COMP_MIXED``: balanced ``budget//2`` from ``F_surface`` + rest from ``F_unused``.

    NO silent cross-set backfill: any shortfall in either half is explicitly reported.
    """
    b_used = budget // 2
    b_unused = budget - b_used
    used_pool = _dedup_sort_candidates([c for c in candidates if int(c["frame_id"]) in f_surface_ids])
    unused_pool = _dedup_sort_candidates([c for c in candidates if int(c["frame_id"]) not in f_surface_ids])

    r_used = _greedy_info_select(
        "SEL_C5_USED_HALF", used_pool, b_used,
        H_prior=H_S, alpha=alpha, h_key=h_key, criterion="eopt", eps=eps,
    )
    H_after_used = _symmetrize(np.asarray(H_S, dtype=np.float64))
    for idx in r_used.selected_indices:
        H_after_used = _symmetrize(H_after_used + alpha * np.asarray(used_pool[idx][h_key], dtype=np.float64))

    r_unused = _greedy_info_select(
        "SEL_C5_UNUSED_HALF", unused_pool, b_unused,
        H_prior=H_after_used, alpha=alpha, h_key=h_key, criterion="eopt", eps=eps,
    )

    fids = r_used.selected_frame_ids + r_unused.selected_frame_ids
    steps = (
        [{"half": "used", **st} for st in r_used.step_scores]
        + [{"half": "unused", **st} for st in r_unused.step_scores]
    )
    shortfall = max(0, budget - len(fids))
    note_parts = []
    if r_used.shortfall > 0:
        note_parts.append(f"used_shortfall={r_used.shortfall}")
    if r_unused.shortfall > 0:
        note_parts.append(f"unused_shortfall={r_unused.shortfall}")
    return SelectionResult(
        method="SEL_C5_COMP_MIXED",
        selected_frame_ids=fids,
        selected_indices=[],
        step_scores=steps,
        n_candidates=len(used_pool) + len(unused_pool),
        n_requested=budget,
        shortfall=shortfall,
        objective=f"Balanced {b_used} F_surface + {b_unused} F_unused; H_S + {alpha}*sum(H_i) E-opt",
        fallback_note=";".join(note_parts),
    )


# ---------------------------------------------------------------------------
# Robustness multi-hypothesis selector (EXP-7: R2_MULTIHYPOTHESIS)
# ---------------------------------------------------------------------------

def build_gt_free_perturbation_hypotheses(
    X_init: np.ndarray,
    *,
    t_step_m: float = 0.20,
    r_step_deg: float = 0.50,
) -> list[tuple[str, np.ndarray]]:
    """Build deterministic GT-free ±axis perturbation hypotheses around ``X_init``."""
    r_rad = math.radians(r_step_deg)
    specs = [("nom", np.zeros(6))]
    for ax, name in enumerate(("rx", "ry", "rz")):
        xi_p = np.zeros(6); xi_p[ax] = +r_rad
        xi_m = np.zeros(6); xi_m[ax] = -r_rad
        specs.append((f"+{name}", xi_p))
        specs.append((f"-{name}", xi_m))
    for ax, name in enumerate(("tx", "ty", "tz")):
        xi_p = np.zeros(6); xi_p[3 + ax] = +t_step_m
        xi_m = np.zeros(6); xi_m[3 + ax] = -t_step_m
        specs.append((f"+{name}", xi_p))
        specs.append((f"-{name}", xi_m))
    return [(label, apply_decoupled_se3(X_init, xi)) for label, xi in specs]


def select_comp_multihypothesis(
    frame_ids: Sequence[int],
    H_S_list: Sequence[np.ndarray],
    H_all_list: Sequence[np.ndarray],
    budget: int = 24,
    *,
    alpha: float = 1.0,
    quantile: float = 0.25,
    eps: float = 1e-6,
    rcond: float = 1e-9,
) -> SelectionResult:
    """``R2_MULTIHYPOTHESIS``: maximize lower-quantile ``lambda_min(H_t^{(m)}(S))`` over hypotheses."""
    fids = [int(f) for f in frame_ids]
    order = np.argsort(fids)
    fids_sorted = [fids[i] for i in order]
    n_cand = len(fids_sorted)
    n_hyp = len(H_S_list)
    k = min(max(int(budget), 0), n_cand)
    if k == 0 or n_hyp == 0:
        return SelectionResult(
            "R2_MULTIHYPOTHESIS", [], [], [], n_cand, budget, budget,
            f"p{int(quantile*100)} lambda_min(H_t^(m))", "empty_pool",
        )

    H_s = [_symmetrize(np.asarray(h, dtype=np.float64)) for h in H_S_list]
    H_m = [_symmetrize(np.asarray(H_all_list[m], dtype=np.float64)[order]) for m in range(n_hyp)]
    H_cur = [h.copy() for h in H_s]

    selected_mask = np.zeros(n_cand, dtype=bool)
    sel_idx: list[int] = []
    sel_fids: list[int] = []
    steps: list[dict[str, Any]] = []

    for s in range(k):
        avail = np.flatnonzero(~selected_mask)
        lam_mat = np.empty((n_hyp, len(avail)), dtype=np.float64)
        ld_mat = np.empty((n_hyp, len(avail)), dtype=np.float64)
        for m in range(n_hyp):
            H_try = H_cur[m][None, :, :] + alpha * H_m[m][avail]
            _, eigs = batch_schur_translation_eigvals(H_try, rcond=rcond)
            ep = np.maximum(eigs, 0.0)
            lam_mat[m] = ep[:, 0]
            ld_mat[m] = np.sum(np.log(ep + eps), axis=1)

        q_lam = np.quantile(lam_mat, quantile, axis=0)
        mean_ld = np.mean(ld_mat, axis=0)
        primary = mean_ld if float(np.max(q_lam)) <= 1e-6 else q_lam
        secondary = mean_ld

        p_max = float(np.max(primary))
        ties = np.flatnonzero(primary >= p_max - 1e-12 * max(1.0, abs(p_max)))
        if len(ties) > 1:
            s_max = float(np.max(secondary[ties]))
            ties = ties[secondary[ties] >= s_max - 1e-12 * max(1.0, abs(s_max))]

        local_best = int(ties[0])
        best = int(avail[local_best])
        selected_mask[best] = True
        for m in range(n_hyp):
            H_cur[m] = _symmetrize(H_cur[m] + alpha * H_m[m][best])
        sel_idx.append(best)
        sel_fids.append(fids_sorted[best])
        steps.append({
            "step": s,
            "frame_id": fids_sorted[best],
            "q_lam_min": float(q_lam[local_best]),
            "mean_logdet": float(mean_ld[local_best]),
            "min_lam_min": float(np.min(lam_mat[:, local_best])),
        })

    return SelectionResult(
        method="R2_MULTIHYPOTHESIS",
        selected_frame_ids=sel_fids,
        selected_indices=sel_idx,
        step_scores=steps,
        n_candidates=n_cand,
        n_requested=budget,
        shortfall=max(0, budget - k),
        objective=f"p{int(quantile*100)} across {n_hyp} GT-free hypotheses; H_S + {alpha}*sum(H_i) E-opt",
        fallback_note="insufficient_pool" if k < budget else "",
    )
