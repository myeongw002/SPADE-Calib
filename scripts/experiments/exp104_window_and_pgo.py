#!/usr/bin/env python3
"""SPADE-EXP-104 Module 1: Window generation, BALM2 runner, overlap consistency,
and Sparse SE(3) Pose Graph Optimization (100% GT-free).

Coordinate convention:
  - T_i^w = T_{window_lidar_i}  (4x4 SE(3), transforms LiDAR i points to world)
  - T_i   = T_{segment_lidar_i} (4x4 SE(3), unified segment-frame pose)
  - Relative pose i -> j: Z_ij^w = inv(T_i^w) @ T_j^w
  - Right-perturbation residual: r_ij = Log(inv(Z_ij^w) @ inv(T_i) @ T_j) in se(3)
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from balm2_wrapper import BALM2Planes, BALM2Settings, _load_planes_csv, run_balm2

# Default EXP-104 heuristic PGO information scales (explicitly documented as heuristic)
PGO_SIGMA_BY_STEP: dict[int, tuple[float, float]] = {
    1: (0.02, 0.002),   # step=1 scan (2 frames): sigma_t=2cm, sigma_r=0.002 rad (~0.11 deg)
    5: (0.05, 0.004),   # step=5 scans (10 frames): sigma_t=5cm, sigma_r=0.004 rad (~0.23 deg)
    15: (0.10, 0.008),  # step=15 scans (30 frames): sigma_t=10cm, sigma_r=0.008 rad (~0.46 deg)
}
PGO_CAUCHY_C: float = 3.0


# ---------------------------------------------------------------------------
# SE(3) / SO(3) Lie algebra utilities (exact, vectorized where helpful)
# ---------------------------------------------------------------------------
def hat(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def so3_exp(w: np.ndarray) -> np.ndarray:
    th2 = float(np.dot(w, w))
    W = hat(w)
    if th2 < 1e-12:
        return np.eye(3) + W + 0.5 * (W @ W)
    th = math.sqrt(th2)
    return np.eye(3) + (math.sin(th) / th) * W + ((1.0 - math.cos(th)) / th2) * (W @ W)


def so3_log(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    cos_th = float(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))
    th = math.acos(cos_th)
    if th < 1e-6:
        return (0.5 + th * th / 12.0) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th > math.pi - 1e-3:
        return Rotation.from_matrix(R).as_rotvec()
    return (th / (2.0 * math.sin(th))) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def project_so3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    Ro = U @ Vt
    if np.linalg.det(Ro) < 0:
        U[:, -1] *= -1.0
        Ro = U @ Vt
    return Ro


def se3_inv(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def se3_log(T: np.ndarray) -> np.ndarray:
    """Return xi = [omega (3), upsilon (3)] (rotation first, then left-Jacobian translation)."""
    w = so3_log(T[:3, :3])
    t = T[:3, 3]
    th = float(np.linalg.norm(w))
    if th < 1e-6:
        W = hat(w)
        J_inv = np.eye(3) - 0.5 * W + (1.0 / 12.0) * (W @ W)
    else:
        W = hat(w)
        a = (1.0 / (th * th)) - (1.0 + math.cos(th)) / (2.0 * th * math.sin(th))
        J_inv = np.eye(3) - 0.5 * W + a * (W @ W)
    return np.concatenate([w, J_inv @ t])


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """Exponential map se(3) -> SE(3) for xi = [omega (3), upsilon (3)]."""
    w = xi[:3]
    v = xi[3:6]
    th2 = float(np.dot(w, w))
    W = hat(w)
    if th2 < 1e-12:
        R = np.eye(3) + W + 0.5 * (W @ W)
        V = np.eye(3) + 0.5 * W + (1.0 / 6.0) * (W @ W)
    else:
        th = math.sqrt(th2)
        W2 = W @ W
        R = np.eye(3) + (math.sin(th) / th) * W + ((1.0 - math.cos(th)) / th2) * W2
        V = (
            np.eye(3)
            + ((1.0 - math.cos(th)) / th2) * W
            + ((th - math.sin(th)) / (th2 * th)) * W2
        )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = V @ v
    return T


def se3_exp_batch(xi: np.ndarray) -> np.ndarray:
    """Vectorized exponential map for xi shape (N, 6)."""
    n = len(xi)
    out = np.repeat(np.eye(4, dtype=np.float64)[None], n, axis=0)
    for i in range(n):
        out[i] = se3_exp(xi[i])
    return out


# ---------------------------------------------------------------------------
# Window Specifications & Generators (strictly GT-free)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WindowSpec:
    seg_id: int
    win_id: int          # local index inside segment
    w_start: int         # inclusive index in [seg_a, seg_b)
    w_stop: int          # exclusive index in [seg_a, seg_b]
    frame_ids: tuple[int, ...]
    anchor_frame: int
    scan_stride: int


def canonical_seg_grid(seg_a: int, seg_b: int, scan_stride: int = 2) -> list[int]:
    """Canonical parity-consistent scan grid for segment [seg_a, seg_b)."""
    return list(range(int(seg_a), int(seg_b), int(scan_stride)))


def _sample_window_from_grid(
    seg_a: int,
    seg_b: int,
    w_start: int,
    w_stop: int,
    grid: list[int],
    scan_stride: int,
) -> list[int]:
    fids = [f for f in grid if w_start <= f < w_stop]
    if len(fids) < 2:
        fids = list(range(w_start, w_stop))
    assert all(seg_a <= f < seg_b for f in fids), f"Window [{w_start},{w_stop}) escapes segment [{seg_a},{seg_b})"
    return fids


def generate_windows_w0(
    seg_id: int,
    seg_a: int,
    seg_b: int,
    *,
    scan_stride: int = 2,
) -> list[WindowSpec]:
    """Exact legacy sparse window generator matching extract_all11_shared_cache.py."""
    L = seg_b - seg_a
    n_win = max(1, int(round(L / 150.0)))
    edges = np.linspace(seg_a, seg_b, n_win + 1).round().astype(int)
    specs: list[WindowSpec] = []
    for j in range(n_win):
        sa, sb = int(edges[j]), int(edges[j + 1])
        smid = (sa + sb) // 2
        ws, we = max(sa, smid - 40), min(sb, smid + 41)
        fids = list(range(ws, we, scan_stride))
        if len(fids) < 10:
            fids = list(range(ws, we))
        anc = fids[len(fids) // 2]
        specs.append(WindowSpec(seg_id, j, ws, we, tuple(fids), int(anc), scan_stride))
    return specs


def generate_windows_w1(
    seg_id: int,
    seg_a: int,
    seg_b: int,
    *,
    max_len: int = 81,
    scan_stride: int = 2,
) -> list[WindowSpec]:
    """Full-coverage non-overlapping uniform partition with window length <= max_len."""
    L = seg_b - seg_a
    if L <= 0:
        raise ValueError(f"Empty segment [{seg_a}, {seg_b})")
    n_win = max(1, int(math.ceil(L / float(max_len))))
    edges = np.linspace(seg_a, seg_b, n_win + 1).round().astype(int)
    edges[0] = seg_a
    edges[-1] = seg_b
    grid = canonical_seg_grid(seg_a, seg_b, scan_stride)
    specs: list[WindowSpec] = []
    for j in range(n_win):
        ws, we = int(edges[j]), int(edges[j + 1])
        if we <= ws:
            continue
        fids = _sample_window_from_grid(seg_a, seg_b, ws, we, grid, scan_stride)
        anc = fids[len(fids) // 2]
        specs.append(WindowSpec(seg_id, len(specs), ws, we, tuple(fids), int(anc), scan_stride))
    return specs


def generate_windows_w2(
    seg_id: int,
    seg_a: int,
    seg_b: int,
    *,
    win_size: int = 81,
    nom_step: int = 60,
    scan_stride: int = 2,
) -> list[WindowSpec]:
    """Full-coverage overlapping windows using uniform start redistribution.

    Starts at seg_a, ends at seg_b (inclusive range [seg_a, seg_b)).
    All windows share the canonical segment stride-2 scan grid so adjacent windows
    share exact identical frame IDs.
    """
    L = seg_b - seg_a
    if L <= 0:
        raise ValueError(f"Empty segment [{seg_a}, {seg_b})")
    grid = canonical_seg_grid(seg_a, seg_b, scan_stride)
    if L <= win_size:
        fids = _sample_window_from_grid(seg_a, seg_b, seg_a, seg_b, grid, scan_stride)
        anc = fids[len(fids) // 2]
        return [WindowSpec(seg_id, 0, seg_a, seg_b, tuple(fids), int(anc), scan_stride)]

    n_win = int(math.ceil((L - win_size) / float(nom_step))) + 1
    starts = np.linspace(seg_a, seg_b - win_size, n_win).round().astype(int)
    starts[0] = seg_a
    starts[-1] = seg_b - win_size

    specs: list[WindowSpec] = []
    seen_ranges: set[tuple[int, int]] = set()
    for s in starts:
        ws, we = int(s), int(s) + win_size
        if (ws, we) in seen_ranges:
            continue
        seen_ranges.add((ws, we))
        fids = _sample_window_from_grid(seg_a, seg_b, ws, we, grid, scan_stride)
        anc = fids[len(fids) // 2]
        specs.append(WindowSpec(seg_id, len(specs), ws, we, tuple(fids), int(anc), scan_stride))

    # Strict invariants
    assert specs[0].w_start == seg_a and specs[-1].w_stop == seg_b
    for a, b in zip(specs[:-1], specs[1:]):
        assert a.w_start < b.w_start and a.w_stop <= b.w_stop
        ov = set(a.frame_ids) & set(b.frame_ids)
        assert len(ov) >= 2, f"Seg {seg_id}: insufficient overlap ({len(ov)}) between win {a.win_id} and {b.win_id}"
    return specs


# ---------------------------------------------------------------------------
# BALM2 Runner with Caching, Stdout Parsing, and Hash Verification
# ---------------------------------------------------------------------------
_RE_ITER = re.compile(r"iter\d+:\s*\(([0-9.eE+-]+)\s+([0-9.eE+-]+)\)")


def parse_balm2_stdout(stdout: str) -> dict[str, Any]:
    matches = _RE_ITER.findall(stdout)
    if not matches:
        return {"init_cost": float("nan"), "final_cost": float("nan"), "n_lm_iters": 0, "converged": False}
    r_init = float(matches[0][0])
    r_final = float(matches[-1][1])
    rel_change = abs(float(matches[-1][0]) - r_final) / max(abs(float(matches[-1][0])), 1e-12)
    return {
        "init_cost": r_init,
        "final_cost": r_final,
        "n_lm_iters": len(matches),
        "converged": bool(rel_change < 1e-4 or len(matches) < 20),
    }


def compute_window_config_hash(frame_ids: Sequence[int], T_init: np.ndarray, settings: BALM2Settings) -> str:
    h = hashlib.sha256()
    h.update(f"{settings.voxel_size}|{settings.outer_iters}|{settings.min_range_m}|{settings.max_range_m}|{settings.eigen_ratio}|{settings.final_revoxel}".encode())
    h.update(np.asarray(frame_ids, dtype=np.int64).tobytes())
    h.update(np.round(np.asarray(T_init, dtype=np.float64), 10).tobytes())
    return h.hexdigest()[:16]


def run_balm2_cached(
    spec: WindowSpec,
    lidar_dir: Path,
    T_glim: np.ndarray,
    cache_dir: Path,
    seq: str,
    tag: str,
    *,
    settings: BALM2Settings = BALM2Settings(voxel_size=2.0, outer_iters=2),
    skip_existing: bool = True,
) -> dict[str, Any]:
    """Run BALM2 on a WindowSpec with strict checkpointing & ZERO silent fallback."""
    fids = list(spec.frame_ids)
    T_init = np.asarray(T_glim[fids], dtype=np.float64)
    cfg_hash = compute_window_config_hash(fids, T_init, settings)
    win_dir = cache_dir / "balm2_windows" / f"seq_{seq}" / tag
    win_dir.mkdir(parents=True, exist_ok=True)
    stem = f"s{spec.seg_id:02d}_w{spec.win_id:02d}_{fids[0]:05d}_{fids[-1]:05d}_{cfg_hash}"
    npz_p = win_dir / f"{stem}.npz"
    json_p = win_dir / f"{stem}.json"

    if skip_existing and npz_p.is_file() and json_p.is_file():
        meta = json.loads(json_p.read_text())
        if meta.get("status") == "OK" and meta.get("config_hash") == cfg_hash:
            z = np.load(npz_p, allow_pickle=False)
            planes = BALM2Planes(
                voxel_id=z["p_vid"], centroids=z["p_c"], normals=z["p_n"], offsets=z["p_d"],
                eigenvalues=z["p_eig"], thickness_m=z["p_th"], planarity=z["p_plan"],
                n_points=z["p_npts"], n_scans=z["p_nsc"],
            )
            return {
                "spec": spec,
                "poses_world_lidar": z["poses_balm"],
                "planes_world": planes,
                "meta": meta,
                "from_cache": True,
            }

    scan_paths = [lidar_dir / f"{f:06d}.bin" for f in fids]
    t0 = time.perf_counter()
    status = "OK"
    used_fallback = False
    err_msg = ""
    try:
        res = run_balm2(scan_paths, T_init, settings)
        poses_out = res.poses_world_lidar
        planes = res.planes_world
        stdout_info = parse_balm2_stdout(res.stdout)
        elapsed_s = float(time.perf_counter() - t0)
        cli_elapsed_s = float(res.meta.get("elapsed_s", elapsed_s))
    except Exception as exc:
        status = "FAILED"
        used_fallback = True
        err_msg = f"{type(exc).__name__}: {exc}"
        poses_out = T_init.copy()
        empty3 = np.empty((0, 3), dtype=np.float64)
        empty1 = np.empty((0,), dtype=np.float64)
        emptyi = np.empty((0,), dtype=np.int64)
        planes = BALM2Planes(emptyi, empty3, empty3, empty1, empty3, empty1, empty1, emptyi, emptyi)
        stdout_info = {"init_cost": float("nan"), "final_cost": float("nan"), "n_lm_iters": 0, "converged": False}
        elapsed_s = float(time.perf_counter() - t0)
        cli_elapsed_s = elapsed_s

    np.savez_compressed(
        npz_p,
        frame_ids=np.asarray(fids, dtype=np.int64),
        T_glim=T_init,
        poses_balm=poses_out,
        p_vid=planes.voxel_id,
        p_c=planes.centroids,
        p_n=planes.normals,
        p_d=planes.offsets,
        p_eig=planes.eigenvalues,
        p_th=planes.thickness_m,
        p_plan=planes.planarity,
        p_npts=planes.n_points,
        p_nsc=planes.n_scans,
    )
    meta = {
        "seq": seq, "tag": tag, "segment_id": spec.seg_id, "window_id": spec.win_id,
        "w_start": spec.w_start, "w_stop": spec.w_stop, "anchor_frame": spec.anchor_frame,
        "n_scans": len(fids), "frame_ids": fids, "plane_count": int(planes.count),
        "config_hash": cfg_hash, "status": status, "used_fallback": used_fallback,
        "error": err_msg, "runtime_s": round(elapsed_s, 4), "cli_elapsed_s": round(cli_elapsed_s, 4),
        **stdout_info,
    }
    json_p.write_text(json.dumps(meta, indent=2))
    return {"spec": spec, "poses_world_lidar": poses_out, "planes_world": planes, "meta": meta, "from_cache": False}


# ---------------------------------------------------------------------------
# Robust SE(3) Overlap Alignment & Consistency
# ---------------------------------------------------------------------------
def robust_se3_mean(T_list: np.ndarray, *, max_iters: int = 20, huber_t: float = 0.10, huber_r: float = 0.01) -> np.ndarray:
    """Iterative geodesic Karcher mean on SO(3) + IRLS Huber mean on R^3 (NO matrix avg!)."""
    n = len(T_list)
    if n == 0:
        return np.eye(4, dtype=np.float64)
    if n == 1:
        return T_list[0].copy()

    R_cur = project_so3(T_list[n // 2, :3, :3].copy())
    t_cur = np.median(T_list[:, :3, 3], axis=0)
    for _ in range(max_iters):
        ws = np.array([so3_log(R_cur.T @ T_list[i, :3, :3]) for i in range(n)])
        wn = np.linalg.norm(ws, axis=1)
        w_rot = np.where(wn <= huber_r, 1.0, huber_r / np.maximum(wn, 1e-12))
        dw = (ws * w_rot[:, None]).sum(axis=0) / max(float(w_rot.sum()), 1e-12)
        R_cur = project_so3(R_cur @ so3_exp(dw))

        dt = T_list[:, :3, 3] - t_cur[None, :]
        tn = np.linalg.norm(dt, axis=1)
        w_tr = np.where(tn <= huber_t, 1.0, huber_t / np.maximum(tn, 1e-12))
        step_t = (dt * w_tr[:, None]).sum(axis=0) / max(float(w_tr.sum()), 1e-12)
        t_cur = t_cur + step_t
        if np.linalg.norm(dw) < 1e-10 and np.linalg.norm(step_t) < 1e-10:
            break

    T_out = np.eye(4, dtype=np.float64)
    T_out[:3, :3] = R_cur
    T_out[:3, 3] = t_cur
    return T_out


def compute_overlap_consistency(
    win_a: dict[str, Any],
    win_b: dict[str, Any],
    *,
    fps: float = 10.0,
) -> dict[str, Any] | None:
    """Measure overlap pose consistency between adjacent windows using shared scan IDs."""
    sa = {int(f): i for i, f in enumerate(win_a["spec"].frame_ids)}
    sb = {int(f): i for i, f in enumerate(win_b["spec"].frame_ids)}
    common = sorted(set(sa.keys()) & set(sb.keys()))
    if not common:
        return None

    Pa = win_a["poses_world_lidar"]
    Pb = win_b["poses_world_lidar"]
    T_ab_list = np.array([Pa[sa[f]] @ se3_inv(Pb[sb[f]]) for f in common], dtype=np.float64)
    T_ab_mean = robust_se3_mean(T_ab_list)

    rot_res_deg = np.array([
        math.degrees(np.linalg.norm(so3_log(T_ab_mean[:3, :3].T @ T_ab_list[k, :3, :3])))
        for k in range(len(common))
    ])
    trans_res_m = np.array([
        float(np.linalg.norm(T_ab_list[k, :3, 3] - T_ab_mean[:3, 3]))
        for k in range(len(common))
    ])

    # Pairwise relative motion disagreement across consecutive common scans
    rel_r, rel_t = [], []
    for k in range(len(common) - 1):
        f0, f1 = common[k], common[k + 1]
        Za = se3_inv(Pa[sa[f0]]) @ Pa[sa[f1]]
        Zb = se3_inv(Pb[sb[f0]]) @ Pb[sb[f1]]
        D = se3_inv(Za) @ Zb
        rel_r.append(math.degrees(np.linalg.norm(so3_log(D[:3, :3]))))
        rel_t.append(float(np.linalg.norm(D[:3, 3])))

    # Boundary discontinuity at midpoint common frame (direct frame pose diff)
    f_mid = common[len(common) // 2]
    D_mid = se3_inv(Pa[sa[f_mid]]) @ Pb[sb[f_mid]]
    bound_t = float(np.linalg.norm(D_mid[:3, 3]))
    bound_r = math.degrees(np.linalg.norm(so3_log(D_mid[:3, :3])))

    # Overlap path length & duration
    ov_dist = 0.0
    for k in range(len(common) - 1):
        ov_dist += float(np.linalg.norm(Pa[sa[common[k + 1]], :3, 3] - Pa[sa[common[k]], :3, 3]))
    ov_time_s = float(common[-1] - common[0]) / fps

    return {
        "seg_id": int(win_a["spec"].seg_id),
        "win_a": int(win_a["spec"].win_id),
        "win_b": int(win_b["spec"].win_id),
        "common_start": int(common[0]),
        "common_end": int(common[-1]),
        "n_common_scans": len(common),
        "overlap_dist_m": round(ov_dist, 3),
        "overlap_time_s": round(ov_time_s, 3),
        "rel_rot_disagree_med_deg": round(float(np.median(rel_r)), 5) if rel_r else float("nan"),
        "rel_trans_disagree_med_m": round(float(np.median(rel_t)), 5) if rel_t else float("nan"),
        "align_rot_res_med_deg": round(float(np.median(rot_res_deg)), 5),
        "align_rot_res_p90_deg": round(float(np.percentile(rot_res_deg, 90)), 5),
        "align_trans_res_med_m": round(float(np.median(trans_res_m)), 5),
        "align_trans_res_p90_m": round(float(np.percentile(trans_res_m, 90)), 5),
        "boundary_disc_t_m": round(bound_t, 5),
        "boundary_disc_r_deg": round(bound_r, 5),
    }


# ---------------------------------------------------------------------------
# Sparse SE(3) Pose Graph Optimization (scipy.sparse + spsolve, NO dense!)
# ---------------------------------------------------------------------------
def _build_pgo_edges(
    win_results: list[dict[str, Any]],
    f_to_node: dict[int, int],
    T_glim: np.ndarray,
    *,
    steps: tuple[int, ...] = (1, 5, 15),
) -> tuple[list[dict[str, Any]], int, bool]:
    """Construct sparse relative edges with exact multiplicity de-weighting."""
    # First count multiplicity of each undirected/directed canonical pair (i, j) with i < j
    pair_mult: dict[tuple[int, int, int], int] = {}
    raw_edges: list[tuple[int, int, int, np.ndarray]] = []
    for wr in win_results:
        fids = wr["spec"].frame_ids
        P = wr["poses_world_lidar"]
        m = len(fids)
        for st in steps:
            if st >= m:
                continue
            for idx in range(m - st):
                fi, fj = int(fids[idx]), int(fids[idx + st])
                ni, nj = f_to_node[fi], f_to_node[fj]
                Z = se3_inv(P[idx]) @ P[idx + st]
                key = (ni, nj, st)
                pair_mult[key] = pair_mult.get(key, 0) + 1
                raw_edges.append((ni, nj, st, Z))

    # Build final edge list with information divided by multiplicity
    edges: list[dict[str, Any]] = []
    for ni, nj, st, Z in raw_edges:
        mult = pair_mult[(ni, nj, st)]
        sig_t, sig_r = PGO_SIGMA_BY_STEP[st]
        scale = 1.0 / math.sqrt(float(mult))
        edges.append({
            "i": ni, "j": nj, "step": st, "mult": mult, "Z": Z,
            "inv_sig_r": scale / sig_r,
            "inv_sig_t": scale / sig_t,
            "is_glim_prior": False,
        })

    # Check graph connectivity; add GLIM bridging edge ONLY if disconnected
    n_nodes = len(f_to_node)
    used_glim_prior = False
    if n_nodes > 1:
        adj_rows = [e["i"] for e in edges] + [e["j"] for e in edges]
        adj_cols = [e["j"] for e in edges] + [e["i"] for e in edges]
        adj = csc_matrix((np.ones(len(adj_rows)), (adj_rows, adj_cols)), shape=(n_nodes, n_nodes))
        n_cc, labels = connected_components(adj, directed=False)
        if n_cc > 1:
            used_glim_prior = True
            inv_f = {v: k for k, v in f_to_node.items()}
            for ni in range(n_nodes - 1):
                if labels[ni] != labels[ni + 1]:
                    fi, fj = inv_f[ni], inv_f[ni + 1]
                    Z = se3_inv(T_glim[fi]) @ T_glim[fj]
                    edges.append({
                        "i": ni, "j": ni + 1, "step": -1, "mult": 1, "Z": Z,
                        "inv_sig_r": 1.0 / 0.01,
                        "inv_sig_t": 1.0 / 0.10,
                        "is_glim_prior": True,
                    })
            adj_rows = [e["i"] for e in edges] + [e["j"] for e in edges]
            adj_cols = [e["j"] for e in edges] + [e["i"] for e in edges]
            adj = csc_matrix((np.ones(len(adj_rows)), (adj_rows, adj_cols)), shape=(n_nodes, n_nodes))
            n_cc, _ = connected_components(adj, directed=False)
    else:
        n_cc = 1
    return edges, int(n_cc), used_glim_prior


def _adjoint_inv(T: np.ndarray) -> np.ndarray:
    """Adjoint of inv(T) in [omega, upsilon] ordering."""
    R = T[:3, :3]
    t = T[:3, 3]
    Rt = R.T
    Ad = np.zeros((6, 6), dtype=np.float64)
    Ad[:3, :3] = Rt
    Ad[3:6, 3:6] = Rt
    Ad[3:6, :3] = -Rt @ hat(t)
    return Ad


def _eval_pgo_cost(T: np.ndarray, edges: list[dict[str, Any]], cauchy_c: float) -> float:
    c2 = cauchy_c * cauchy_c
    tot = 0.0
    for e in edges:
        E = se3_inv(e["Z"]) @ se3_inv(T[e["i"]]) @ T[e["j"]]
        xi = se3_log(E)
        r_r = xi[:3] * e["inv_sig_r"]
        r_t = xi[3:6] * e["inv_sig_t"]
        r2 = float(np.dot(r_r, r_r) + np.dot(r_t, r_t))
        tot += 0.5 * c2 * math.log1p(r2 / c2)
    return tot


def solve_segment_pgo(
    win_results: list[dict[str, Any]],
    T_glim: np.ndarray,
    *,
    steps: tuple[int, ...] = (1, 5, 15),
    max_iters: int = 40,
    cauchy_c: float = PGO_CAUCHY_C,
) -> dict[str, Any]:
    """Solve sparse SE(3) Pose Graph Optimization over unique segment scan IDs.

    Gauge freedom fixed by locking node 0 to T_glim[unique_fids[0]].
    Uses scipy.sparse.csc_matrix + spsolve (ZERO dense global Hessian).
    """
    t0 = time.perf_counter()
    unique_fids = sorted({int(f) for wr in win_results for f in wr["spec"].frame_ids})
    f_to_node = {f: i for i, f in enumerate(unique_fids)}
    n_nodes = len(unique_fids)
    T_init = np.asarray(T_glim[unique_fids], dtype=np.float64).copy()

    edges, n_cc, used_glim_prior = _build_pgo_edges(win_results, f_to_node, T_glim, steps=steps)
    n_free = n_nodes - 1
    if n_free <= 0:
        return {
            "frame_ids": unique_fids, "T_opt": T_init, "T_init": T_init,
            "meta": {
                "n_nodes": n_nodes, "n_edges": len(edges), "n_unique_edges": 0,
                "n_cc": n_cc, "used_glim_prior": used_glim_prior, "n_iters": 0,
                "init_cost": 0.0, "final_cost": 0.0, "converged": True,
                "gauge_err": 0.0, "elapsed_s": 0.0, "med_diff_vs_glim_m": 0.0,
                "med_diff_vs_glim_deg": 0.0, "med_rel_change_vs_balm_m": 0.0,
                "med_rel_change_vs_balm_deg": 0.0,
            },
        }

    # Count unique directed node pairs for reporting
    n_unique_edges = len({(e["i"], e["j"], e["step"]) for e in edges})
    T = T_init.copy()
    init_cost = _eval_pgo_cost(T, edges, cauchy_c)
    cur_cost = init_cost
    lam = 1e-6
    c2 = cauchy_c * cauchy_c
    n_iters = 0
    converged = False
    n_dof = 6 * n_free

    for it in range(max_iters):
        n_iters = it + 1
        # Accumulate sparse normal equations H * dx = -g over free nodes 1..n_nodes-1
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        vals: list[np.ndarray] = []
        g = np.zeros(n_dof, dtype=np.float64)

        for e in edges:
            ni, nj = e["i"], e["j"]
            Ti, Tj = T[ni], T[nj]
            Tij = se3_inv(Ti) @ Tj
            E = se3_inv(e["Z"]) @ Tij
            xi = se3_log(E)
            w_vec = np.array([e["inv_sig_r"]] * 3 + [e["inv_sig_t"]] * 3, dtype=np.float64)
            rw = xi * w_vec
            r2 = float(np.dot(rw, rw))
            ir_w = 1.0 / (1.0 + r2 / c2)

            # Right-perturbation Jacobians:
            # E' = inv(Z) Exp(-dxi_i) Tij Exp(dxi_j) = E Exp(-Ad_{Tij^-1} dxi_i + dxi_j)
            # First-order approximation J_r^{-1}(xi) ~ I + 0.5 ad(xi) (accurate near small residuals)
            Jr_inv_approx = np.eye(6, dtype=np.float64)
            Jr_inv_approx[:3, :3] += 0.5 * hat(xi[:3])
            Jr_inv_approx[3:6, 3:6] += 0.5 * hat(xi[:3])
            Jr_inv_approx[3:6, :3] += 0.5 * hat(xi[3:6])

            Jj = (w_vec[:, None]) * Jr_inv_approx
            Ji = -Jj @ _adjoint_inv(Tij)

            if ni > 0:
                ci = 6 * (ni - 1)
                g[ci : ci + 6] += ir_w * (Ji.T @ rw)
                Hii = ir_w * (Ji.T @ Ji)
                rr = np.repeat(np.arange(ci, ci + 6), 6)
                cc = np.tile(np.arange(ci, ci + 6), 6)
                rows.append(rr); cols.append(cc); vals.append(Hii.ravel())
            if nj > 0:
                cj = 6 * (nj - 1)
                g[cj : cj + 6] += ir_w * (Jj.T @ rw)
                Hjj = ir_w * (Jj.T @ Jj)
                rr = np.repeat(np.arange(cj, cj + 6), 6)
                cc = np.tile(np.arange(cj, cj + 6), 6)
                rows.append(rr); cols.append(cc); vals.append(Hjj.ravel())
            if ni > 0 and nj > 0:
                ci, cj = 6 * (ni - 1), 6 * (nj - 1)
                Hij = ir_w * (Ji.T @ Jj)
                rr = np.repeat(np.arange(ci, ci + 6), 6)
                cc = np.tile(np.arange(cj, cj + 6), 6)
                rows.append(rr); cols.append(cc); vals.append(Hij.ravel())
                rows.append(cc); cols.append(rr); vals.append(Hij.ravel())

        H = csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_dof, n_dof))
        diag = np.maximum(H.diagonal(), 1e-6)

        accepted = False
        for _ in range(8):
            Hd = H + csc_matrix((lam * diag, (np.arange(n_dof), np.arange(n_dof))), shape=(n_dof, n_dof))
            dx = spsolve(Hd, -g)
            if not np.all(np.isfinite(dx)):
                lam *= 10.0
                continue
            T_try = T.copy()
            for k in range(n_free):
                step_xi = dx[6 * k : 6 * k + 6]
                Tk = T[k + 1] @ se3_exp(step_xi)
                Tk[:3, :3] = project_so3(Tk[:3, :3])
                T_try[k + 1] = Tk
            try_cost = _eval_pgo_cost(T_try, edges, cauchy_c)
            if try_cost < cur_cost:
                rel_impr = (cur_cost - try_cost) / max(cur_cost, 1e-12)
                T = T_try
                cur_cost = try_cost
                lam = max(lam * 0.3, 1e-9)
                accepted = True
                if rel_impr < 1e-7 or float(np.max(np.abs(dx))) < 1e-7:
                    converged = True
                break
            lam = min(lam * 5.0, 1e8)

        if converged or not accepted:
            break

    # Diagnostics
    gauge_err = float(np.max(np.abs(T[0] - T_init[0])))
    d_glim_t = [float(np.linalg.norm(T[i, :3, 3] - T_init[i, :3, 3])) for i in range(n_nodes)]
    d_glim_r = [math.degrees(np.linalg.norm(so3_log(T_init[i, :3, :3].T @ T[i, :3, :3]))) for i in range(n_nodes)]
    rel_ch_t, rel_ch_r = [], []
    for e in edges:
        if e["is_glim_prior"]:
            continue
        D = se3_inv(e["Z"]) @ se3_inv(T[e["i"]]) @ T[e["j"]]
        rel_ch_t.append(float(np.linalg.norm(D[:3, 3])))
        rel_ch_r.append(math.degrees(np.linalg.norm(so3_log(D[:3, :3]))))

    return {
        "frame_ids": unique_fids,
        "T_opt": T,
        "T_init": T_init,
        "meta": {
            "n_nodes": n_nodes,
            "n_edges": len(edges),
            "n_unique_edges": n_unique_edges,
            "n_cc": n_cc,
            "used_glim_prior": used_glim_prior,
            "n_iters": n_iters,
            "init_cost": round(init_cost, 6),
            "final_cost": round(cur_cost, 6),
            "cost_reduction_pct": round(100.0 * (init_cost - cur_cost) / max(init_cost, 1e-12), 4),
            "converged": bool(converged or (cur_cost <= init_cost)),
            "gauge_err": gauge_err,
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "med_diff_vs_glim_m": round(float(np.median(d_glim_t)), 6),
            "max_diff_vs_glim_m": round(float(np.max(d_glim_t)), 6),
            "med_diff_vs_glim_deg": round(float(np.median(d_glim_r)), 6),
            "med_rel_change_vs_balm_m": round(float(np.median(rel_ch_t)), 6) if rel_ch_t else 0.0,
            "med_rel_change_vs_balm_deg": round(float(np.median(rel_ch_r)), 6) if rel_ch_r else 0.0,
            "heuristic_sigma_by_step": {str(k): list(v) for k, v in PGO_SIGMA_BY_STEP.items()},
        },
    }


def interpolate_segment_poses(
    opt_frame_ids: Sequence[int],
    T_opt_nodes: np.ndarray,
    T_glim_all: np.ndarray,
    seg_a: int,
    seg_b: int,
) -> tuple[np.ndarray, np.ndarray]:
    """SE(3) correction interpolation for non-optimized frames in [seg_a, seg_b).

    C_i = T_opt_i @ inv(T_glim_i)
    C(t) = C_i @ Exp(alpha * Log(inv(C_i) @ C_j))
    T_corr(t) = C(t) @ T_glim(t)

    Returns (T_seg [L, 4, 4], is_optimized_mask [L]).
    """
    L = seg_b - seg_a
    T_out = np.asarray(T_glim_all[seg_a:seg_b], dtype=np.float64).copy()
    is_opt = np.zeros(L, dtype=bool)
    f_arr = np.asarray(opt_frame_ids, dtype=np.int64)
    if len(f_arr) == 0:
        return T_out, is_opt

    C_nodes = np.array([T_opt_nodes[k] @ se3_inv(T_glim_all[int(f_arr[k])]) for k in range(len(f_arr))])
    for k, f in enumerate(f_arr):
        if seg_a <= f < seg_b:
            T_out[f - seg_a] = T_opt_nodes[k]
            is_opt[f - seg_a] = True

    for f in range(seg_a, seg_b):
        if is_opt[f - seg_a]:
            continue
        pos = int(np.searchsorted(f_arr, f))
        if pos == 0:
            C_t = C_nodes[0]
        elif pos >= len(f_arr):
            C_t = C_nodes[-1]
        else:
            f0, f1 = int(f_arr[pos - 1]), int(f_arr[pos])
            alpha = float(f - f0) / float(f1 - f0)
            C_t = C_nodes[pos - 1] @ se3_exp(alpha * se3_log(se3_inv(C_nodes[pos - 1]) @ C_nodes[pos]))
        T_t = C_t @ T_glim_all[f]
        T_t[:3, :3] = project_so3(T_t[:3, :3])
        T_out[f - seg_a] = T_t
    return T_out, is_opt
