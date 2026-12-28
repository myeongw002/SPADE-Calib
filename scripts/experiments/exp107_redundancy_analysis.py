#!/usr/bin/env python3
"""SPADE-EXP-107 Agent A: Redundancy & Raw-Point Provenance Analysis (KITTI 00-10).

Produces:
  1. results/exp107_overlap_redundancy_20261228/observation_redundancy.csv
  2. results/exp107_overlap_redundancy_20261228/plane_support_overlap.csv
  3. results/exp107_overlap_redundancy_20261228/physical_cluster_inventory.csv
  4. scratch/exp107_cache/fig1_seq04_wall_pts.npz
  5. scratch/exp107_cache/agent_a_summary.json

Strictly read-only on src/, prior committed results/*, exp107_common.py, and
exp107_plane_provenance_cli.cpp. Does NOT re-run GLIM/PyCOLMAP/BALM2/PGO.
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
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp101_cluster_guard import _transitive_plane_clusters
from exp105b_common import KITTI
from exp106_common import get_seq_w2_specs, load_or_build_seq_pgo
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE, json_default, write_csv

OUT_DIR = ROOT / "results/exp107_overlap_redundancy_20261228"
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp107_cache"
)
SEG_CACHE_DIR = CACHE_DIR / "seg_overlap"
PROV_BIN = CACHE_DIR / "exp107_plane_provenance_cli"
CONDITIONS: tuple[str, ...] = ("E2_PGO_WIN", "E3_PGO_SEG")
GROUP_NAMES = {0: "Ground", 1: "Wall_X", 2: "Wall_Y", 3: "Other"}


def _safe_float(v: Any, default: float = 0.0) -> float:
    x = float(v)
    return x if math.isfinite(x) else default


def _stats_arr(vals: list[float] | np.ndarray) -> dict[str, float]:
    if len(vals) == 0:
        return {"count": 0, "med": 0.0, "p90": 0.0, "mean": 0.0}
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"count": 0, "med": 0.0, "p90": 0.0, "mean": 0.0}
    return {
        "count": int(len(a)),
        "med": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "mean": float(np.mean(a)),
    }


def _classify_planes_anchor_frame(
    c_w: np.ndarray,
    n_w: np.ndarray,
    T_world_anchor: np.ndarray,
    ground_nz_min: float = 0.90,
    ground_z_range: tuple[float, float] = (-2.6, -1.0),
    wall_nz_max: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact match to balm2_wrapper.transform_and_classify_planes + exp106_common.classify_planes_in_frame.

    Returns (grp_id [0=Ground,1=Wall_X,2=Wall_Y,3=Other], anchor_dist_m).
    """
    T_aw = np.linalg.inv(T_world_anchor)
    R = T_aw[:3, :3]
    t = T_aw[:3, 3]
    c_a = c_w @ R.T + t
    n_a = n_w @ R.T
    n_a = n_a / np.maximum(np.linalg.norm(n_a, axis=1, keepdims=True), 1e-12)
    abs_nz = np.abs(n_a[:, 2])
    is_gnd = (abs_nz >= ground_nz_min) & (c_a[:, 2] >= ground_z_range[0]) & (c_a[:, 2] <= ground_z_range[1])
    is_wall = (~is_gnd) & (abs_nz <= wall_nz_max)
    is_wx = is_wall & (np.abs(n_a[:, 0]) >= np.abs(n_a[:, 1]))
    is_wy = is_wall & (~is_wx)
    grp = np.full(len(c_w), 3, dtype=np.int64)
    grp[is_gnd] = 0
    grp[is_wx] = 1
    grp[is_wy] = 2
    dist_m = np.linalg.norm(c_a, axis=1)
    return grp, dist_m


def _write_seg_manifest(manifest_path: Path, sw_specs: list[Any], pgo_lookup: dict[int, np.ndarray], lidar_dir: Path) -> None:
    lines = []
    for sp in sw_specs:
        for f in sp.frame_ids:
            bp = (lidar_dir / f"{int(f):06d}.bin").resolve()
            T = pgo_lookup[int(f)]
            vals = " ".join(f"{v:.12g}" for v in T[:3, :].ravel())
            lines.append(f"{int(sp.win_id)} {int(f)} {bp} {vals}")
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_one_segment(args: tuple[str, int, list[tuple[int, list[int]]]]) -> dict[str, Any]:
    """Worker: run exp107_plane_provenance_cli --mode segment-overlap on one (seq, seg)."""
    seq, seg_id, win_frames = args
    SEG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pfx = SEG_CACHE_DIR / f"seq_{seq}_s{seg_id:02d}"
    out_sum = Path(f"{pfx}_summary.json")
    out_pairs = Path(f"{pfx}_pairs.csv")
    out_planes = Path(f"{pfx}_planes.csv")

    if out_sum.is_file() and out_pairs.is_file() and out_planes.is_file():
        sm = json.loads(out_sum.read_text())
        sm["seq"] = seq
        sm["seg_id"] = seg_id
        sm["cached"] = True
        return sm

    pgo_lookup, _ = load_or_build_seq_pgo(seq)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    with tempfile.TemporaryDirectory(prefix=f"exp107_s{seq}_{seg_id:02d}_") as td:
        mf = Path(td) / "seg.txt"
        lines = []
        for wid, fids in win_frames:
            for f in fids:
                bp = (lidar_dir / f"{int(f):06d}.bin").resolve()
                T = pgo_lookup[int(f)]
                vals = " ".join(f"{v:.12g}" for v in T[:3, :].ravel())
                lines.append(f"{wid} {int(f)} {bp} {vals}")
        mf.write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [
                str(PROV_BIN), "--mode", "segment-overlap",
                "--seg-manifest", str(mf),
                "--out-summary", str(out_sum),
                "--out-pairs", str(out_pairs),
                "--out-planes", str(out_planes),
            ],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"CLI failed Seq {seq} seg {seg_id}: {proc.stderr}")

    sm = json.loads(out_sum.read_text())
    sm["seq"] = seq
    sm["seg_id"] = seg_id
    sm["cached"] = False
    return sm


def _pair_geom_metrics(
    c_a: np.ndarray, n_a: np.ndarray, th_a: np.ndarray,
    c_b: np.ndarray, n_b: np.ndarray, th_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized A4 geometric consistency metrics in world frame.

    Returns:
      ang_deg: sign-aligned normal angle diff (deg)
      off_diff_cm: |d_a(m) - d_b(m)| * 100 evaluated at common midpoint m = (c_a + c_b)/2
      c2p_cm: symmetric centroid-to-plane distance (cm)
      th_diff_cm: |th_a - th_b| * 100 (cm)
    """
    na = n_a / np.maximum(np.linalg.norm(n_a, axis=1, keepdims=True), 1e-12)
    nb = n_b / np.maximum(np.linalg.norm(n_b, axis=1, keepdims=True), 1e-12)
    dot_raw = np.einsum("ij,ij->i", na, nb)
    flip = np.where(dot_raw < 0.0, -1.0, 1.0)[:, None]
    nb_al = nb * flip
    dot_al = np.clip(np.einsum("ij,ij->i", na, nb_al), -1.0, 1.0)
    ang_deg = np.degrees(np.arccos(dot_al))

    m = 0.5 * (c_a + c_b)
    da_m = np.einsum("ij,ij->i", na, m - c_a)
    db_m = np.einsum("ij,ij->i", nb_al, m - c_b)
    off_diff_cm = np.abs(da_m - db_m) * 100.0

    c2p_a = np.abs(np.einsum("ij,ij->i", na, c_b - c_a))
    c2p_b = np.abs(np.einsum("ij,ij->i", nb_al, c_a - c_b))
    c2p_cm = 0.5 * (c2p_a + c2p_b) * 100.0

    th_diff_cm = np.abs(th_a - th_b) * 100.0
    return ang_deg, off_diff_cm, c2p_cm, th_diff_cm


def _load_seg_overlap_tables(seq: str, seg_id: int) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    pfx = SEG_CACHE_DIR / f"seq_{seq}_s{seg_id:02d}"
    sm = json.loads(Path(f"{pfx}_summary.json").read_text())
    with Path(f"{pfx}_planes.csv").open("r", encoding="utf-8", newline="") as f:
        planes = list(csv.DictReader(f))
    with Path(f"{pfx}_pairs.csv").open("r", encoding="utf-8", newline="") as f:
        pairs = list(csv.DictReader(f))
    return planes, pairs, sm


def analyze_plane_overlap_all11(
    workers: int = 4,
) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[tuple[int, int, int, int, int], tuple[int, int, float]]],
    dict[str, dict[tuple[int, int, int], dict[str, Any]]],
    dict[str, Any],
]:
    """Run C++ provenance CLI across all 117 segments and compute Deliverable 2 + lookup dicts.

    Returns:
      overlap_rows: rows for plane_support_overlap.csv
      pair_lookup_by_seq[seq][(seg, win_a, vid_a, win_b, vid_b)] = (n_shared_pts, n_shared_scans, overlap_coeff)  [canonical ordered (win_a,vid_a)<(win_b,vid_b)]
      plane_meta_by_seq[seq][(seg, win_id, vid)] = {c_w, n_w, th_m, n_pts, n_scans, grp, anc_dist_m, layer}
      global_overlap_summary: dict for agent_a_summary.json
    """
    t0 = time.perf_counter()
    seg_tasks: list[tuple[str, int, list[tuple[int, list[int]]]]] = []
    seq_specs: dict[str, tuple[np.ndarray, dict[int, list[Any]]]] = {}
    for seq in ALL_SEQS:
        zb = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
        bounds = np.asarray(zb["boundaries"], dtype=np.int64)
        _, by_seg = get_seq_w2_specs(bounds)
        seq_specs[seq] = (bounds, by_seg)
        for sk in range(len(bounds) - 1):
            wf = [(int(sp.win_id), [int(f) for f in sp.frame_ids]) for sp in by_seg[sk]]
            seg_tasks.append((seq, sk, wf))

    print(f"[A2] Running segment-overlap CLI on {len(seg_tasks)} segments (workers={workers})...", flush=True)
    if workers <= 1:
        seg_summaries = [_run_one_segment(t) for t in seg_tasks]
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            seg_summaries = list(ex.map(_run_one_segment, seg_tasks))
    n_cached = sum(1 for s in seg_summaries if s.get("cached"))
    print(f"[A2] CLI complete in {time.perf_counter() - t0:.1f}s ({n_cached}/{len(seg_summaries)} cached).", flush=True)

    seg_sum_by_seq: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sm in seg_summaries:
        seg_sum_by_seq[sm["seq"]].append(sm)

    pair_lookup_by_seq: dict[str, dict[tuple[int, int, int, int, int], tuple[int, int, float]]] = {}
    plane_meta_by_seq: dict[str, dict[tuple[int, int, int], dict[str, Any]]] = {}

    overlap_rows: list[dict[str, Any]] = []
    # Global accumulators across all 11 seqs
    def _empty_bucket() -> dict[str, list[float]]:
        return {
            "j_pt": [], "ov_pt": [], "j_fr": [], "ov_fr": [],
            "ang": [], "off": [], "c2p": [], "th": [],
        }

    global_counts = Counter()
    global_buckets: dict[str, dict[str, list[float]]] = {
        k: _empty_bucket()
        for k in (
            "ALL", "GAP_1", "GAP_GE2",
            "GROUP_Ground", "GROUP_Wall_X", "GROUP_Wall_Y", "GROUP_Other_or_Mixed",
            "A4_ALL", "A4_SHARED", "A4_NONSHARED",
            "A4_Ground_SHARED", "A4_Ground_NONSHARED",
            "A4_Wall_X_SHARED", "A4_Wall_X_NONSHARED",
            "A4_Wall_Y_SHARED", "A4_Wall_Y_NONSHARED",
        )
    }
    rng = np.random.default_rng(42)
    a4_subsampled_clusters = 0

    for seq in ALL_SEQS:
        bounds, by_seg = seq_specs[seq]
        pgo_lookup, _ = load_or_build_seq_pgo(seq)
        pair_lkp: dict[tuple[int, int, int, int, int], tuple[int, int, float]] = {}
        pln_lkp: dict[tuple[int, int, int], dict[str, Any]] = {}

        sc = Counter()
        for sm in seg_sum_by_seq[seq]:
            sc["n_segs"] += 1
            sc["n_windows"] += int(sm["n_windows"])
            sc["n_filtered_planes"] += int(sm["n_filtered_planes"])
            sc["total_fit_scan_slots"] += int(sm["total_fit_scan_slots"])
            sc["total_fit_candidate_pts"] += int(sm["total_fit_candidate_pts"])
            sc["total_plane_inlier_pts"] += int(sm["total_plane_inlier_pts"])
            sc["unique_inlier_raw_pts"] += int(sm["unique_inlier_raw_pts"])
            sc["reuse_1_pts"] += int(sm["reuse_1_pts"])
            sc["reuse_2_pts"] += int(sm["reuse_2_pts"])
            sc["reuse_3plus_pts"] += int(sm["reuse_3plus_pts"])
            sc["n_shared_plane_pairs"] += int(sm["n_shared_plane_pairs"])

        seq_buckets: dict[str, dict[str, list[float]]] = {k: _empty_bucket() for k in global_buckets}

        for sk in range(len(bounds) - 1):
            wid_to_anc = {int(sp.win_id): int(sp.anchor_frame) for sp in by_seg[sk]}
            planes_rows, pairs_rows, _ = _load_seg_overlap_tables(seq, sk)
            if not planes_rows:
                continue

            # Parse planes for this segment
            n_p = len(planes_rows)
            wids = np.array([int(r["win_id"]) for r in planes_rows], dtype=np.int64)
            vids = np.array([int(r["voxel_id"]) for r in planes_rows], dtype=np.int64)
            layers = np.array([int(r["layer"]) for r in planes_rows], dtype=np.int64)
            c_w = np.array([[float(r["cx"]), float(r["cy"]), float(r["cz"])] for r in planes_rows], dtype=np.float64)
            n_w = np.array([[float(r["nx"]), float(r["ny"]), float(r["nz"])] for r in planes_rows], dtype=np.float64)
            th_m = np.array([float(r["thickness_m"]) for r in planes_rows], dtype=np.float64)
            n_pts = np.array([int(r["n_points"]) for r in planes_rows], dtype=np.int64)
            n_scn = np.array([int(r["n_scans"]) for r in planes_rows], dtype=np.int64)
            grps = np.full(n_p, 3, dtype=np.int64)
            anc_dist = np.zeros(n_p, dtype=np.float64)

            for wid, anc_fid in wid_to_anc.items():
                mask = wids == wid
                if not np.any(mask):
                    continue
                g_sub, d_sub = _classify_planes_anchor_frame(c_w[mask], n_w[mask], pgo_lookup[anc_fid])
                grps[mask] = g_sub
                anc_dist[mask] = d_sub

            sc["n_filtered_gw_planes"] += int(np.sum(grps < 3))

            wv_to_idx: dict[tuple[int, int], int] = {}
            for i in range(n_p):
                key3 = (sk, int(wids[i]), int(vids[i]))
                wv_to_idx[(int(wids[i]), int(vids[i]))] = i
                pln_lkp[key3] = {
                    "c_w": c_w[i], "n_w": n_w[i], "th_m": float(th_m[i]),
                    "n_pts": int(n_pts[i]), "n_scans": int(n_scn[i]),
                    "grp": int(grps[i]), "anc_dist_m": float(anc_dist[i]),
                    "layer": int(layers[i]),
                }

            # Process exact raw-point overlapping pairs (pairs.csv emits cross-window n_shared_pts > 0)
            seg_shared_pair_set: dict[tuple[int, int], int] = {}
            if pairs_rows:
                idx_a = np.empty(len(pairs_rows), dtype=np.int64)
                idx_b = np.empty(len(pairs_rows), dtype=np.int64)
                pa_pts = np.empty(len(pairs_rows), dtype=np.float64)
                pb_pts = np.empty(len(pairs_rows), dtype=np.float64)
                sh_pts = np.empty(len(pairs_rows), dtype=np.float64)
                pa_scn = np.empty(len(pairs_rows), dtype=np.float64)
                pb_scn = np.empty(len(pairs_rows), dtype=np.float64)
                sh_scn = np.empty(len(pairs_rows), dtype=np.float64)
                gap_arr = np.empty(len(pairs_rows), dtype=np.int64)

                for k, r in enumerate(pairs_rows):
                    wa, va = int(r["win_a"]), int(r["vid_a"])
                    wb, vb = int(r["win_b"]), int(r["vid_b"])
                    npa, npb, nsp = int(r["n_pts_a"]), int(r["n_pts_b"]), int(r["n_shared_pts"])
                    nsa, nsb, nss = int(r["n_scans_a"]), int(r["n_scans_b"]), int(r["n_shared_scans"])
                    ov_c = nsp / max(min(npa, npb), 1)
                    if (wa, va) < (wb, vb):
                        pair_lkp[(sk, wa, va, wb, vb)] = (nsp, nss, ov_c)
                    else:
                        pair_lkp[(sk, wb, vb, wa, va)] = (nsp, nss, ov_c)
                    ia = wv_to_idx[(wa, va)]
                    ib = wv_to_idx[(wb, vb)]
                    if ia > ib:
                        ia, ib = ib, ia
                    seg_shared_pair_set[(ia, ib)] = nsp
                    idx_a[k] = ia
                    idx_b[k] = ib
                    pa_pts[k] = npa; pb_pts[k] = npb; sh_pts[k] = nsp
                    pa_scn[k] = nsa; pb_scn[k] = nsb; sh_scn[k] = nss
                    gap_arr[k] = abs(wa - wb)

                j_pt = sh_pts / np.maximum(pa_pts + pb_pts - sh_pts, 1.0)
                ov_pt = sh_pts / np.maximum(np.minimum(pa_pts, pb_pts), 1.0)
                j_fr = sh_scn / np.maximum(pa_scn + pb_scn - sh_scn, 1.0)
                ov_fr = sh_scn / np.maximum(np.minimum(pa_scn, pb_scn), 1.0)

                def _push_overlap(bname: str, mask: np.ndarray) -> None:
                    if not np.any(mask):
                        return
                    sb = seq_buckets[bname]
                    sb["j_pt"].extend(j_pt[mask].tolist())
                    sb["ov_pt"].extend(ov_pt[mask].tolist())
                    sb["j_fr"].extend(j_fr[mask].tolist())
                    sb["ov_fr"].extend(ov_fr[mask].tolist())

                _push_overlap("ALL", np.ones(len(pairs_rows), dtype=bool))
                _push_overlap("GAP_1", gap_arr == 1)
                _push_overlap("GAP_GE2", gap_arr >= 2)
                ga = grps[idx_a]; gb = grps[idx_b]
                _push_overlap("GROUP_Ground", (ga == 0) & (gb == 0))
                _push_overlap("GROUP_Wall_X", (ga == 1) & (gb == 1))
                _push_overlap("GROUP_Wall_Y", (ga == 2) & (gb == 2))
                _push_overlap("GROUP_Other_or_Mixed", ~(((ga == 0) & (gb == 0)) | ((ga == 1) & (gb == 1)) | ((ga == 2) & (gb == 2))))

                sc["n_shared_pairs_gap1"] += int(np.sum(gap_arr == 1))
                sc["n_shared_pairs_gap_ge2"] += int(np.sum(gap_arr >= 2))
                sc["n_shared_pairs_gw_same"] += int(np.sum(((ga == 0) & (gb == 0)) | ((ga == 1) & (gb == 1)) | ((ga == 2) & (gb == 2))))
                sc["n_shared_pairs_ground"] += int(np.sum((ga == 0) & (gb == 0)))
                sc["n_shared_pairs_wx"] += int(np.sum((ga == 1) & (gb == 1)))
                sc["n_shared_pairs_wy"] += int(np.sum((ga == 2) & (gb == 2)))

            # A4 Geometric Consistency on same-physical-cluster cross-window pairs (filtered Ground/Wall planes in this segment)
            gw_idx = np.flatnonzero(grps < 3)
            if len(gw_idx) >= 2:
                cl_sub = _transitive_plane_clusters(
                    c_w[gw_idx], n_w[gw_idx], wids[gw_idx], vids[gw_idx], same_window=False
                )
                by_cid: dict[int, list[int]] = defaultdict(list)
                for loc_i, gi in enumerate(gw_idx.tolist()):
                    by_cid[int(cl_sub[loc_i])].append(gi)

                sh_ia, sh_ib = [], []
                ns_ia, ns_ib = [], []
                for _, members in by_cid.items():
                    if len(members) < 2:
                        continue
                    # Group members by win_id so we only emit cross-window pairs
                    mem_w = [int(wids[m]) for m in members]
                    if len(set(mem_w)) < 2:
                        continue
                    m_arr = np.asarray(members, dtype=np.int64)
                    # Total cross-window pairs in cluster
                    wc = Counter(mem_w)
                    tot_cw_pairs = (len(members) * (len(members) - 1) // 2) - sum(v * (v - 1) // 2 for v in wc.values())
                    sc["n_a4_total_cw_pairs"] += tot_cw_pairs

                    # If cluster is huge, cap non-shared sampling at 15000 pairs per cluster
                    if tot_cw_pairs <= 40000:
                        for i in range(len(m_arr)):
                            mi = int(m_arr[i]); wi = int(wids[mi])
                            for j in range(i + 1, len(m_arr)):
                                mj = int(m_arr[j])
                                if int(wids[mj]) == wi:
                                    continue
                                a, b = (mi, mj) if mi < mj else (mj, mi)
                                if (a, b) in seg_shared_pair_set:
                                    sh_ia.append(a); sh_ib.append(b)
                                else:
                                    ns_ia.append(a); ns_ib.append(b)
                    else:
                        a4_subsampled_clusters += 1
                        # Keep ALL shared pairs in this cluster
                        m_set = set(members)
                        for (a, b) in seg_shared_pair_set:
                            if a in m_set and b in m_set:
                                sh_ia.append(a); sh_ib.append(b)
                        # Sample up to 15000 non-shared cross-window pairs
                        n_pick = 15000
                        pick_a = rng.integers(0, len(m_arr), size=n_pick * 2)
                        pick_b = rng.integers(0, len(m_arr), size=n_pick * 2)
                        added = 0
                        for pa_i, pb_i in zip(pick_a.tolist(), pick_b.tolist()):
                            if pa_i == pb_i:
                                continue
                            mi = int(m_arr[pa_i]); mj = int(m_arr[pb_i])
                            if int(wids[mi]) == int(wids[mj]):
                                continue
                            a, b = (mi, mj) if mi < mj else (mj, mi)
                            if (a, b) in seg_shared_pair_set:
                                continue
                            ns_ia.append(a); ns_ib.append(b)
                            added += 1
                            if added >= n_pick:
                                break

                def _push_a4(ia_list: list[int], ib_list: list[int], is_shared: bool) -> None:
                    if not ia_list:
                        return
                    ia = np.asarray(ia_list, dtype=np.int64)
                    ib = np.asarray(ib_list, dtype=np.int64)
                    ang, off, c2p, thd = _pair_geom_metrics(c_w[ia], n_w[ia], th_m[ia], c_w[ib], n_w[ib], th_m[ib])
                    tag = "SHARED" if is_shared else "NONSHARED"
                    for bname, mask in (
                        ("A4_ALL", np.ones(len(ia), dtype=bool)),
                        (f"A4_{tag}", np.ones(len(ia), dtype=bool)),
                        (f"A4_Ground_{tag}", (grps[ia] == 0) & (grps[ib] == 0)),
                        (f"A4_Wall_X_{tag}", (grps[ia] == 1) & (grps[ib] == 1)),
                        (f"A4_Wall_Y_{tag}", (grps[ia] == 2) & (grps[ib] == 2)),
                    ):
                        if not np.any(mask):
                            continue
                        sb = seq_buckets[bname]
                        sb["ang"].extend(ang[mask].tolist())
                        sb["off"].extend(off[mask].tolist())
                        sb["c2p"].extend(c2p[mask].tolist())
                        sb["th"].extend(thd[mask].tolist())

                _push_a4(sh_ia, sh_ib, True)
                _push_a4(ns_ia, ns_ib, False)
                sc["n_a4_shared_pairs"] += len(sh_ia)
                sc["n_a4_nonshared_pairs_exact_or_sampled"] += len(ns_ia)

        pair_lookup_by_seq[seq] = pair_lkp
        plane_meta_by_seq[seq] = pln_lkp
        global_counts.update(sc)

        for bname, sb in seq_buckets.items():
            for k in ("j_pt", "ov_pt", "j_fr", "ov_fr", "ang", "off", "c2p", "th"):
                global_buckets[bname][k].extend(sb[k])

        def _make_overlap_row(scope_seq: str, subset: str, counts: Counter, bkt: dict[str, list[float]], is_a4: bool = False) -> dict[str, Any]:
            uniq_p = max(int(counts["unique_inlier_raw_pts"]), 1)
            r2p = int(counts["reuse_2_pts"]) + int(counts["reuse_3plus_pts"])
            jp = _stats_arr(bkt["j_pt"])
            op = _stats_arr(bkt["ov_pt"])
            jf = _stats_arr(bkt["j_fr"])
            of = _stats_arr(bkt["ov_fr"])
            an = _stats_arr(bkt["ang"])
            od = _stats_arr(bkt["off"])
            c2 = _stats_arr(bkt["c2p"])
            th = _stats_arr(bkt["th"])
            n_pairs_row = an["count"] if is_a4 else jp["count"]
            return {
                "seq": scope_seq,
                "subset": subset,
                "n_segs": int(counts["n_segs"]),
                "n_windows": int(counts["n_windows"]),
                "n_filtered_planes": int(counts["n_filtered_planes"]),
                "n_filtered_gw_planes": int(counts["n_filtered_gw_planes"]),
                "total_plane_inlier_pts": int(counts["total_plane_inlier_pts"]),
                "unique_inlier_raw_pts": int(counts["unique_inlier_raw_pts"]),
                "reuse_1_pts": int(counts["reuse_1_pts"]),
                "reuse_2_pts": int(counts["reuse_2_pts"]),
                "reuse_3plus_pts": int(counts["reuse_3plus_pts"]),
                "shared_raw_pt_ratio": round(r2p / uniq_p, 6),
                "raw_pt_mult_ratio": round(int(counts["total_plane_inlier_pts"]) / uniq_p, 6),
                "n_pairs": int(n_pairs_row),
                "j_point_med": round(jp["med"], 6),
                "j_point_p90": round(jp["p90"], 6),
                "j_point_mean": round(jp["mean"], 6),
                "ov_coeff_med": round(op["med"], 6),
                "ov_coeff_p90": round(op["p90"], 6),
                "ov_coeff_mean": round(op["mean"], 6),
                "j_frame_med": round(jf["med"], 6),
                "j_frame_p90": round(jf["p90"], 6),
                "j_frame_mean": round(jf["mean"], 6),
                "ov_frame_med": round(of["med"], 6),
                "ov_frame_p90": round(of["p90"], 6),
                "ov_frame_mean": round(of["mean"], 6),
                "a4_ang_deg_med": round(an["med"], 5),
                "a4_ang_deg_p90": round(an["p90"], 5),
                "a4_off_cm_med": round(od["med"], 5),
                "a4_off_cm_p90": round(od["p90"], 5),
                "a4_c2p_cm_med": round(c2["med"], 5),
                "a4_c2p_cm_p90": round(c2["p90"], 5),
                "a4_th_diff_cm_med": round(th["med"], 5),
                "a4_th_diff_cm_p90": round(th["p90"], 5),
            }

        for subset in ("ALL", "GAP_1", "GAP_GE2", "GROUP_Ground", "GROUP_Wall_X", "GROUP_Wall_Y", "GROUP_Other_or_Mixed"):
            overlap_rows.append(_make_overlap_row(seq, subset, sc, seq_buckets[subset], is_a4=False))
        for subset in ("A4_ALL", "A4_SHARED", "A4_NONSHARED", "A4_Ground_SHARED", "A4_Ground_NONSHARED", "A4_Wall_X_SHARED", "A4_Wall_X_NONSHARED", "A4_Wall_Y_SHARED", "A4_Wall_Y_NONSHARED"):
            overlap_rows.append(_make_overlap_row(seq, subset, sc, seq_buckets[subset], is_a4=True))

        print(
            f"  [Seq {seq}] wins={sc['n_windows']:2d} planes={sc['n_filtered_planes']:5d} "
            f"shared_raw={((sc['reuse_2_pts']+sc['reuse_3plus_pts'])/max(sc['unique_inlier_raw_pts'],1)):.3f} "
            f"mult={sc['total_plane_inlier_pts']/max(sc['unique_inlier_raw_pts'],1):.3f}x "
            f"pairs={sc['n_shared_plane_pairs']} a4_sh={sc['n_a4_shared_pairs']} a4_ns={sc['n_a4_nonshared_pairs_exact_or_sampled']}",
            flush=True,
        )

    # Append ALL11 summary rows
    for subset in ("ALL", "GAP_1", "GAP_GE2", "GROUP_Ground", "GROUP_Wall_X", "GROUP_Wall_Y", "GROUP_Other_or_Mixed"):
        is_a4 = False
        uniq_p = max(int(global_counts["unique_inlier_raw_pts"]), 1)
        bkt = global_buckets[subset]
        jp, op, jf, of = _stats_arr(bkt["j_pt"]), _stats_arr(bkt["ov_pt"]), _stats_arr(bkt["j_fr"]), _stats_arr(bkt["ov_fr"])
        an, od, c2, th = _stats_arr(bkt["ang"]), _stats_arr(bkt["off"]), _stats_arr(bkt["c2p"]), _stats_arr(bkt["th"])
        overlap_rows.append({
            "seq": "ALL11", "subset": subset,
            "n_segs": int(global_counts["n_segs"]), "n_windows": int(global_counts["n_windows"]),
            "n_filtered_planes": int(global_counts["n_filtered_planes"]), "n_filtered_gw_planes": int(global_counts["n_filtered_gw_planes"]),
            "total_plane_inlier_pts": int(global_counts["total_plane_inlier_pts"]),
            "unique_inlier_raw_pts": int(global_counts["unique_inlier_raw_pts"]),
            "reuse_1_pts": int(global_counts["reuse_1_pts"]), "reuse_2_pts": int(global_counts["reuse_2_pts"]),
            "reuse_3plus_pts": int(global_counts["reuse_3plus_pts"]),
            "shared_raw_pt_ratio": round((int(global_counts["reuse_2_pts"]) + int(global_counts["reuse_3plus_pts"])) / uniq_p, 6),
            "raw_pt_mult_ratio": round(int(global_counts["total_plane_inlier_pts"]) / uniq_p, 6),
            "n_pairs": jp["count"],
            "j_point_med": round(jp["med"], 6), "j_point_p90": round(jp["p90"], 6), "j_point_mean": round(jp["mean"], 6),
            "ov_coeff_med": round(op["med"], 6), "ov_coeff_p90": round(op["p90"], 6), "ov_coeff_mean": round(op["mean"], 6),
            "j_frame_med": round(jf["med"], 6), "j_frame_p90": round(jf["p90"], 6), "j_frame_mean": round(jf["mean"], 6),
            "ov_frame_med": round(of["med"], 6), "ov_frame_p90": round(of["p90"], 6), "ov_frame_mean": round(of["mean"], 6),
            "a4_ang_deg_med": 0.0, "a4_ang_deg_p90": 0.0, "a4_off_cm_med": 0.0, "a4_off_cm_p90": 0.0,
            "a4_c2p_cm_med": 0.0, "a4_c2p_cm_p90": 0.0, "a4_th_diff_cm_med": 0.0, "a4_th_diff_cm_p90": 0.0,
        })
    for subset in ("A4_ALL", "A4_SHARED", "A4_NONSHARED", "A4_Ground_SHARED", "A4_Ground_NONSHARED", "A4_Wall_X_SHARED", "A4_Wall_X_NONSHARED", "A4_Wall_Y_SHARED", "A4_Wall_Y_NONSHARED"):
        uniq_p = max(int(global_counts["unique_inlier_raw_pts"]), 1)
        bkt = global_buckets[subset]
        an, od, c2, th = _stats_arr(bkt["ang"]), _stats_arr(bkt["off"]), _stats_arr(bkt["c2p"]), _stats_arr(bkt["th"])
        overlap_rows.append({
            "seq": "ALL11", "subset": subset,
            "n_segs": int(global_counts["n_segs"]), "n_windows": int(global_counts["n_windows"]),
            "n_filtered_planes": int(global_counts["n_filtered_planes"]), "n_filtered_gw_planes": int(global_counts["n_filtered_gw_planes"]),
            "total_plane_inlier_pts": int(global_counts["total_plane_inlier_pts"]),
            "unique_inlier_raw_pts": int(global_counts["unique_inlier_raw_pts"]),
            "reuse_1_pts": int(global_counts["reuse_1_pts"]), "reuse_2_pts": int(global_counts["reuse_2_pts"]),
            "reuse_3plus_pts": int(global_counts["reuse_3plus_pts"]),
            "shared_raw_pt_ratio": round((int(global_counts["reuse_2_pts"]) + int(global_counts["reuse_3plus_pts"])) / uniq_p, 6),
            "raw_pt_mult_ratio": round(int(global_counts["total_plane_inlier_pts"]) / uniq_p, 6),
            "n_pairs": an["count"],
            "j_point_med": 0.0, "j_point_p90": 0.0, "j_point_mean": 0.0,
            "ov_coeff_med": 0.0, "ov_coeff_p90": 0.0, "ov_coeff_mean": 0.0,
            "j_frame_med": 0.0, "j_frame_p90": 0.0, "j_frame_mean": 0.0,
            "ov_frame_med": 0.0, "ov_frame_p90": 0.0, "ov_frame_mean": 0.0,
            "a4_ang_deg_med": round(an["med"], 5), "a4_ang_deg_p90": round(an["p90"], 5),
            "a4_off_cm_med": round(od["med"], 5), "a4_off_cm_p90": round(od["p90"], 5),
            "a4_c2p_cm_med": round(c2["med"], 5), "a4_c2p_cm_p90": round(c2["p90"], 5),
            "a4_th_diff_cm_med": round(th["med"], 5), "a4_th_diff_cm_p90": round(th["p90"], 5),
        })

    # Build summary dict
    uniq_tot = max(int(global_counts["unique_inlier_raw_pts"]), 1)
    global_summary = {
        "totals": dict(global_counts),
        "shared_raw_pt_ratio": (int(global_counts["reuse_2_pts"]) + int(global_counts["reuse_3plus_pts"])) / uniq_tot,
        "raw_pt_mult_ratio": int(global_counts["total_plane_inlier_pts"]) / uniq_tot,
        "a4_subsampled_clusters": int(a4_subsampled_clusters),
        "classification_frame": "Window anchor LiDAR frame T_world_anchor (balm2_wrapper.transform_and_classify_planes: Ground |nz|>=0.90 & z in [-2.6,-1.0], Wall |nz|<=0.35, Wall_X |nx|>=|ny|, Wall_Y otherwise)",
        "subsets": {
            k: {
                "j_point": _stats_arr(v["j_pt"]),
                "ov_coeff": _stats_arr(v["ov_pt"]),
                "j_frame": _stats_arr(v["j_fr"]),
                "ov_frame": _stats_arr(v["ov_fr"]),
                "a4_ang_deg": _stats_arr(v["ang"]),
                "a4_off_cm": _stats_arr(v["off"]),
                "a4_c2p_cm": _stats_arr(v["c2p"]),
                "a4_th_diff_cm": _stats_arr(v["th"]),
            }
            for k, v in global_buckets.items()
        },
    }
    return overlap_rows, pair_lookup_by_seq, plane_meta_by_seq, global_summary


def _compute_case_abcd_exact(
    pid_a: np.ndarray,
    cid_a: np.ndarray,
    seg_a: np.ndarray,
    wid_a: np.ndarray,
    vid_a: np.ndarray,
    spid_a: np.ndarray,
    is_seg: bool,
    pair_lkp: dict[tuple[int, int, int, int, int], tuple[int, int, float]],
) -> dict[str, int]:
    """Exact combinatorial Case A/B/C/D partition over unordered residual pairs (ZERO O(N^2) materialization)."""
    N = len(pid_a)
    tot_pairs = N * (N - 1) // 2

    # Same-PID totals
    pid_cnt = Counter(pid_a.tolist())
    same_pid_all = sum(c * (c - 1) // 2 for c in pid_cnt.values())
    dup_pids = {p for p, c in pid_cnt.items() if c >= 2}

    pid_cid_cnt = Counter(zip(pid_a.tolist(), cid_a.tolist()))
    case_A = sum(c * (c - 1) // 2 for c in pid_cid_cnt.values())
    same_pid_diff_cl = same_pid_all - case_A

    # Group residual indices by cid, then by plane key (seg, wid, vid)
    cid_cnt = Counter(cid_a.tolist())
    same_cl_all = sum(c * (c - 1) // 2 for c in cid_cnt.values())
    case_D = tot_pairs - same_cl_all - same_pid_diff_cl

    # Map each duplicate PID to its plane keys inside each cid
    dup_pid_by_cid_plane: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    if dup_pids:
        for i in range(N):
            p = int(pid_a[i])
            if p in dup_pids:
                dup_pid_by_cid_plane[(p, int(cid_a[i]))].append((int(seg_a[i]), int(wid_a[i]), int(vid_a[i])))

    # Same-PID pairs on same plane vs diff plane inside same cluster
    same_pid_same_pln = 0
    same_pid_diff_pln_on_pair: dict[tuple[tuple[int, int, int], tuple[int, int, int]], int] = defaultdict(int)
    for (_, _), pkeys in dup_pid_by_cid_plane.items():
        if len(pkeys) < 2:
            continue
        pc = Counter(pkeys)
        same_pid_same_pln += sum(v * (v - 1) // 2 for v in pc.values())
        uniq_k = sorted(pc.keys())
        for i in range(len(uniq_k)):
            for j in range(i + 1, len(uniq_k)):
                same_pid_diff_pln_on_pair[(uniq_k[i], uniq_k[j])] += pc[uniq_k[i]] * pc[uniq_k[j]]

    # Per-cluster plane counts
    cl_planes: dict[int, Counter] = defaultdict(Counter)
    # Track spid per plane key for E3_PGO_SEG
    pkey_to_spid: dict[tuple[int, int, int], tuple[int, int]] = {}
    for i in range(N):
        pk = (int(seg_a[i]), int(wid_a[i]), int(vid_a[i]))
        cl_planes[int(cid_a[i])][pk] += 1
        if is_seg:
            pkey_to_spid[pk] = (int(seg_a[i]), int(spid_a[i]))

    case_B_same_plane = 0
    case_B_cross_win_shared = 0
    case_C_same_win_diff_vox = 0
    case_C_cross_win_nonshared = 0
    e3_same_spid_cross_win = 0
    e3_diff_spid_pairs = 0

    for cid, pcounter in cl_planes.items():
        # Same-plane pairs
        for pk, c in pcounter.items():
            case_B_same_plane += c * (c - 1) // 2
        keys = sorted(pcounter.keys())
        for i in range(len(keys)):
            ka = keys[i]
            na = pcounter[ka]
            sa, wa, va = ka
            for j in range(i + 1, len(keys)):
                kb = keys[j]
                nb = pcounter[kb]
                sb, wb, vb = kb
                np_pair = na * nb - same_pid_diff_pln_on_pair.get((ka, kb), 0)
                if np_pair <= 0:
                    continue
                if is_seg:
                    # For E3_PGO_SEG, spid is the segment-level plane identity
                    if pkey_to_spid[ka] == pkey_to_spid[kb]:
                        e3_same_spid_cross_win += np_pair
                        case_B_cross_win_shared += np_pair
                    else:
                        e3_diff_spid_pairs += np_pair
                        if sa == sb and wa == wb:
                            case_C_same_win_diff_vox += np_pair
                        else:
                            case_C_cross_win_nonshared += np_pair
                else:
                    if sa == sb and wa == wb:
                        # Exact octree leaf partition: distinct voxels in same window share 0 raw points
                        case_C_same_win_diff_vox += np_pair
                    elif sa != sb:
                        # Segments are disjoint in frame IDs -> 0 shared raw points
                        case_C_cross_win_nonshared += np_pair
                    else:
                        lp_key = (sa, wa, va, wb, vb) if (wa, va) < (wb, vb) else (sa, wb, vb, wa, va)
                        if lp_key in pair_lkp and pair_lkp[lp_key][0] > 0:
                            case_B_cross_win_shared += np_pair
                        else:
                            case_C_cross_win_nonshared += np_pair

    case_B_same_plane -= same_pid_same_pln
    case_B_total = case_B_same_plane + case_B_cross_win_shared
    case_C_total = case_C_same_win_diff_vox + case_C_cross_win_nonshared

    # Strict exactness check
    lhs = case_A + case_B_total + case_C_total + case_D + same_pid_diff_cl
    assert lhs == tot_pairs, f"Pair partition mismatch: {lhs} != {tot_pairs}"

    return {
        "tot_pairs": int(tot_pairs),
        "case_A_pairs": int(case_A),
        "case_B_same_plane_pairs": int(case_B_same_plane),
        "case_B_cross_win_shared_pairs": int(case_B_cross_win_shared),
        "case_B_total_pairs": int(case_B_total),
        "case_C_same_win_diff_vox_pairs": int(case_C_same_win_diff_vox),
        "case_C_cross_win_nonshared_pairs": int(case_C_cross_win_nonshared),
        "case_C_total_pairs": int(case_C_total),
        "case_D_pairs": int(case_D),
        "same_pid_diff_cl_pairs": int(same_pid_diff_cl),
        "e3_same_spid_cross_win_pairs": int(e3_same_spid_cross_win),
        "e3_diff_spid_same_cl_pairs": int(e3_diff_spid_pairs),
    }


def analyze_obs_redundancy_and_clusters(
    pair_lookup_by_seq: dict[str, dict[tuple[int, int, int, int, int], tuple[int, int, float]]],
    plane_meta_by_seq: dict[str, dict[tuple[int, int, int], dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compute Deliverable 1 (observation_redundancy.csv) and Deliverable 3 (physical_cluster_inventory.csv)."""
    obs_rows: list[dict[str, Any]] = []
    cl_rows: list[dict[str, Any]] = []

    # Summary accumulators per (cond, iter)
    sum_by_ci: dict[tuple[str, int], Counter] = defaultdict(Counter)
    dpid_by_ci: dict[tuple[str, int], list[float]] = defaultdict(list)
    # Track observation-level exposure on it0 and it5
    obs_exposure: dict[tuple[str, int], Counter] = defaultdict(Counter)

    for seq in ALL_SEQS:
        zb = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
        bounds = np.asarray(zb["boundaries"], dtype=np.int64)
        _, by_seg = get_seq_w2_specs(bounds)
        pgo_lookup, _ = load_or_build_seq_pgo(seq)
        # Unambiguous (seg, anc_frame) -> seg-local win_id
        seg_anc_to_wid: dict[tuple[int, int], int] = {}
        for sk in range(len(bounds) - 1):
            for sp in by_seg[sk]:
                seg_anc_to_wid[(sk, int(sp.anchor_frame))] = int(sp.win_id)

        pair_lkp = pair_lookup_by_seq[seq]
        pln_lkp = plane_meta_by_seq[seq]

        for cond in CONDITIONS:
            is_seg = (cond == "E3_PGO_SEG")
            z = np.load(CACHE_DIR / f"diag_seq_{seq}_{cond}.npz")
            meta = json.loads((CACHE_DIR / f"diag_seq_{seq}_{cond}.json").read_text())

            # Collect cluster inventory over Coarse_it0 and Fine_it5
            cl_c0_res = Counter()
            cl_c5_res = Counter()
            cl_wins_c0: dict[int, set[tuple[int, int]]] = defaultdict(set)
            cl_wins_c5: dict[int, set[tuple[int, int]]] = defaultdict(set)
            cl_planes: dict[int, set[tuple[int, int, int]]] = defaultdict(set)
            cl_spids: dict[int, set[tuple[int, int]]] = defaultdict(set)
            cl_spid_wins: dict[int, dict[tuple[int, int], set[tuple[int, int]]]] = defaultdict(lambda: defaultdict(set))
            cl_grps: dict[int, Counter] = defaultdict(Counter)
            cl_plane_geom: dict[int, dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, float]]] = defaultdict(dict)

            for it in range(6):
                pfx = f"it{it}"
                if f"{pfx}_pid" not in z:
                    continue
                pid_a = np.asarray(z[f"{pfx}_pid"], dtype=np.int64)
                cid_a = np.asarray(z[f"{pfx}_cid"], dtype=np.int64)
                seg_a = np.asarray(z[f"{pfx}_seg"], dtype=np.int64)
                anc_a = np.asarray(z[f"{pfx}_anc"], dtype=np.int64)
                wi_a = np.asarray(z[f"{pfx}_win_idx"], dtype=np.int64)
                vid_a = np.asarray(z[f"{pfx}_vid"], dtype=np.int64)
                spid_a = np.asarray(z[f"{pfx}_spid"], dtype=np.int64)
                grp_a = np.asarray(z[f"{pfx}_G_id"], dtype=np.int64)
                C_p = np.asarray(z[f"{pfx}_C_p"], dtype=np.float64)
                N_p = np.asarray(z[f"{pfx}_N_p"], dtype=np.float64)

                wid_a = np.array([seg_anc_to_wid[(int(s), int(a))] for s, a in zip(seg_a.tolist(), anc_a.tolist())], dtype=np.int64)

                N_res = int(len(pid_a))
                pid_cnt = Counter(pid_a.tolist())
                N_pid = int(len(pid_cnt))
                D_pid = N_res / max(N_pid, 1)
                dup_ge2 = sum(1 for c in pid_cnt.values() if c >= 2)
                pid_dup_ge2_pct = 100.0 * dup_ge2 / max(N_pid, 1)
                pid_max_rep = max(pid_cnt.values()) if pid_cnt else 0

                # Multi-window & multi-cluster PIDs (only iterate duplicate PIDs!)
                dup_set = {p for p, c in pid_cnt.items() if c >= 2}
                pid_wins: dict[int, set[int]] = defaultdict(set)
                pid_cls: dict[int, set[int]] = defaultdict(set)
                if dup_set:
                    for p, wi, ci in zip(pid_a.tolist(), wi_a.tolist(), cid_a.tolist()):
                        if p in dup_set:
                            pid_wins[p].add(wi)
                            pid_cls[p].add(ci)
                pid_multi_win = sum(1 for s in pid_wins.values() if len(s) >= 2)
                pid_multi_cl = sum(1 for s in pid_cls.values() if len(s) >= 2)

                same_pid_all = sum(c * (c - 1) // 2 for c in pid_cnt.values())
                pid_cid_cnt = Counter(zip(pid_a.tolist(), cid_a.tolist()))
                same_pid_same_cl = sum(c * (c - 1) // 2 for c in pid_cid_cnt.values())
                same_pid_diff_cl = same_pid_all - same_pid_same_cl

                # Active plane & query reuse stats
                uniq_win_planes = {(int(s), int(w), int(v)) for s, w, v in zip(seg_a.tolist(), wid_a.tolist(), vid_a.tolist())}
                n_active_cl = int(len(np.unique(cid_a)))
                if is_seg:
                    uniq_seg_planes = {(int(s), int(sp)) for s, sp in zip(seg_a.tolist(), spid_a.tolist())}
                    spid_to_wins: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
                    for s, w, sp in zip(seg_a.tolist(), wid_a.tolist(), spid_a.tolist()):
                        spid_to_wins[(s, sp)].add((s, w))
                    n_multi_win_spid = sum(1 for ws in spid_to_wins.values() if len(ws) >= 2)
                    q_plane_reuse = len(uniq_win_planes) / max(len(uniq_seg_planes), 1)
                else:
                    # For E2_PGO_WIN, voxel_id (spid) is window-local, never shared across windows.
                    uniq_seg_planes = uniq_win_planes
                    n_multi_win_spid = 0
                    q_plane_reuse = 1.0

                # Exact Case A/B/C/D on Coarse_it0 and Fine_it5 (all iterations fast too, so compute on it0 & it5 explicitly)
                if it in (0, 5):
                    abcd = _compute_case_abcd_exact(pid_a, cid_a, seg_a, wid_a, vid_a, spid_a, is_seg, pair_lkp)
                    # Observation-level exposure stats on it0 & it5
                    cl_wins_it: dict[int, set[tuple[int, int]]] = defaultdict(set)
                    for ci, s, w in zip(cid_a.tolist(), seg_a.tolist(), wid_a.tolist()):
                        cl_wins_it[ci].add((s, w))
                    n_obs_mw_cl = sum(1 for ci in cid_a.tolist() if len(cl_wins_it[ci]) >= 2)
                    obs_exposure[(cond, it)]["n_res"] += N_res
                    obs_exposure[(cond, it)]["n_obs_multi_win_cl"] += n_obs_mw_cl
                    if not is_seg:
                        cl_has_sh: dict[int, bool] = {}
                        cl_plns_it: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
                        for pkey, ci in ((k, v) for k, v in set(zip(zip(seg_a.tolist(), wid_a.tolist(), vid_a.tolist()), cid_a.tolist()))):
                            cl_plns_it[ci].append(pkey)
                        for ci, plist in cl_plns_it.items():
                            hs = False
                            for i in range(len(plist)):
                                sa, wa, va = plist[i]
                                for j in range(i + 1, len(plist)):
                                    sb, wb, vb = plist[j]
                                    if sa != sb or wa == wb:
                                        continue
                                    lk = (sa, wa, va, wb, vb) if (wa, va) < (wb, vb) else (sa, wb, vb, wa, va)
                                    if lk in pair_lkp and pair_lkp[lk][0] > 0:
                                        hs = True
                                        break
                                if hs:
                                    break
                            cl_has_sh[ci] = hs
                        obs_exposure[(cond, it)]["n_obs_shared_raw_cl"] += sum(1 for ci in cid_a.tolist() if cl_has_sh.get(ci, False))
                else:
                    abcd = {
                        "tot_pairs": N_res * (N_res - 1) // 2,
                        "case_A_pairs": int(same_pid_same_cl),
                        "case_B_same_plane_pairs": -1,
                        "case_B_cross_win_shared_pairs": -1,
                        "case_B_total_pairs": -1,
                        "case_C_same_win_diff_vox_pairs": -1,
                        "case_C_cross_win_nonshared_pairs": -1,
                        "case_C_total_pairs": -1,
                        "case_D_pairs": -1,
                        "same_pid_diff_cl_pairs": int(same_pid_diff_cl),
                        "e3_same_spid_cross_win_pairs": -1,
                        "e3_diff_spid_same_cl_pairs": -1,
                    }

                stage = "Coarse_it0" if it == 0 else ("Fine_it5" if it == 5 else f"{'Fine' if it >= 3 else 'Coarse'}_it{it}")
                row = {
                    "scope": "seq",
                    "seq": seq,
                    "cond": cond,
                    "iter": it,
                    "stage": stage,
                    "N_res": N_res,
                    "N_pid": N_pid,
                    "D_pid": round(D_pid, 6),
                    "pid_dup_ge2_pct": round(pid_dup_ge2_pct, 4),
                    "pid_max_repeat": int(pid_max_rep),
                    "pid_multi_win_cnt": int(pid_multi_win),
                    "pid_multi_cl_cnt": int(pid_multi_cl),
                    "same_pid_same_cl_pairs": int(same_pid_same_cl),
                    "same_pid_diff_cl_pairs": int(same_pid_diff_cl),
                    "n_phys_cl_active": n_active_cl,
                    "n_planes_active_win": len(uniq_win_planes),
                    "query_unique_seg_planes": len(uniq_seg_planes),
                    "query_plane_reuse": round(q_plane_reuse, 6),
                    "n_multi_win_seg_planes": int(n_multi_win_spid),
                    "abcd_computed": int(it in (0, 5)),
                    "tot_pairs": abcd["tot_pairs"],
                    "case_A_pairs": abcd["case_A_pairs"],
                    "case_B_same_plane_pairs": abcd["case_B_same_plane_pairs"],
                    "case_B_cross_win_shared_pairs": abcd["case_B_cross_win_shared_pairs"],
                    "case_B_total_pairs": abcd["case_B_total_pairs"],
                    "case_C_same_win_diff_vox_pairs": abcd["case_C_same_win_diff_vox_pairs"],
                    "case_C_cross_win_nonshared_pairs": abcd["case_C_cross_win_nonshared_pairs"],
                    "case_C_total_pairs": abcd["case_C_total_pairs"],
                    "case_D_pairs": abcd["case_D_pairs"],
                    "e3_same_spid_cross_win_pairs": abcd["e3_same_spid_cross_win_pairs"],
                    "e3_diff_spid_same_cl_pairs": abcd["e3_diff_spid_same_cl_pairs"],
                }
                obs_rows.append(row)

                sc_ci = sum_by_ci[(cond, it)]
                sc_ci["N_res"] += N_res
                sc_ci["N_pid"] += N_pid
                sc_ci["pid_dup_ge2_cnt"] += dup_ge2
                sc_ci["pid_max_repeat"] = max(sc_ci["pid_max_repeat"], int(pid_max_rep))
                sc_ci["pid_multi_win_cnt"] += int(pid_multi_win)
                sc_ci["pid_multi_cl_cnt"] += int(pid_multi_cl)
                sc_ci["same_pid_same_cl_pairs"] += int(same_pid_same_cl)
                sc_ci["same_pid_diff_cl_pairs"] += int(same_pid_diff_cl)
                sc_ci["n_phys_cl_active"] += n_active_cl
                sc_ci["n_planes_active_win"] += len(uniq_win_planes)
                sc_ci["query_unique_seg_planes"] += len(uniq_seg_planes)
                sc_ci["n_multi_win_seg_planes"] += int(n_multi_win_spid)
                sc_ci["tot_pairs"] += abcd["tot_pairs"]
                if it in (0, 5):
                    for k in (
                        "case_A_pairs", "case_B_same_plane_pairs", "case_B_cross_win_shared_pairs",
                        "case_B_total_pairs", "case_C_same_win_diff_vox_pairs",
                        "case_C_cross_win_nonshared_pairs", "case_C_total_pairs",
                        "case_D_pairs", "e3_same_spid_cross_win_pairs", "e3_diff_spid_same_cl_pairs",
                    ):
                        sc_ci[k] += abcd[k]
                dpid_by_ci[(cond, it)].append(D_pid)

                # Update physical cluster inventory accumulators for it0 and it5
                if it in (0, 5):
                    for i in range(N_res):
                        ci = int(cid_a[i])
                        sk = int(seg_a[i]); wid = int(wid_a[i]); vid = int(vid_a[i]); spid = int(spid_a[i])
                        if it == 0:
                            cl_c0_res[ci] += 1
                            cl_wins_c0[ci].add((sk, wid))
                        else:
                            cl_c5_res[ci] += 1
                            cl_wins_c5[ci].add((sk, wid))
                        pk = (sk, wid, vid)
                        cl_planes[ci].add(pk)
                        cl_spids[ci].add((sk, spid))
                        cl_spid_wins[ci][(sk, spid)].add((sk, wid))
                        cl_grps[ci][int(grp_a[i])] += 1
                        if pk not in cl_plane_geom[ci]:
                            if (not is_seg) and (pk in pln_lkp):
                                pm = pln_lkp[pk]
                                cl_plane_geom[ci][pk] = (pm["c_w"], pm["n_w"], pm["anc_dist_m"])
                            else:
                                # Transform anchor-frame plane centroid & normal into world frame using PGO pose
                                T_wa = pgo_lookup[int(anc_a[i])]
                                cw = T_wa[:3, :3] @ C_p[i] + T_wa[:3, 3]
                                nw = T_wa[:3, :3] @ N_p[i]
                                nw = nw / max(float(np.linalg.norm(nw)), 1e-12)
                                cl_plane_geom[ci][pk] = (cw, nw, float(np.linalg.norm(C_p[i])))

            # Emit physical_cluster_inventory rows for this (seq, cond)
            active_cids = sorted(set(cl_c0_res.keys()) | set(cl_c5_res.keys()))
            for ci in active_cids:
                wins_union = cl_wins_c0[ci] | cl_wins_c5[ci]
                segs_union = {s for s, _ in wins_union}
                plist = sorted(cl_planes[ci])
                g_dom = cl_grps[ci].most_common(1)[0][0]
                g_name = GROUP_NAMES.get(g_dom, "Other")

                # Raw-point overlap (exact for E2) vs seg-plane reuse (E3)
                ov_vals: list[float] = []
                if not is_seg:
                    for i in range(len(plist)):
                        sa, wa, va = plist[i]
                        for j in range(i + 1, len(plist)):
                            sb, wb, vb = plist[j]
                            if sa != sb or wa == wb:
                                continue
                            lk = (sa, wa, va, wb, vb) if (wa, va) < (wb, vb) else (sa, wb, vb, wa, va)
                            if lk in pair_lkp:
                                ov_vals.append(pair_lkp[lk][2])
                    has_sh = int(len(ov_vals) > 0)
                    max_ov = max(ov_vals) if ov_vals else 0.0
                    mean_ov = float(np.mean(ov_vals)) if ov_vals else 0.0
                    ov_src = "exact_raw_pt"
                    n_pl_out = len(plist)
                else:
                    n_reused = sum(1 for ws in cl_spid_wins[ci].values() if len(ws) >= 2)
                    has_sh = int(n_reused > 0)
                    max_ov = 1.0 if has_sh else 0.0
                    mean_ov = n_reused / max(len(cl_spids[ci]), 1)
                    ov_src = "seg_plane_reuse"
                    n_pl_out = len(cl_spids[ci])

                # Normal & offset spread in world frame across unique plane instances
                c_arr = np.vstack([cl_plane_geom[ci][pk][0] for pk in plist])
                n_arr = np.vstack([cl_plane_geom[ci][pk][1] for pk in plist])
                d_arr = np.array([cl_plane_geom[ci][pk][2] for pk in plist], dtype=np.float64)
                n_ref = n_arr[0]
                dots = n_arr @ n_ref
                n_al = n_arr * np.where(dots < 0.0, -1.0, 1.0)[:, None]
                n_mean = np.mean(n_al, axis=0)
                n_mean = n_mean / max(float(np.linalg.norm(n_mean)), 1e-12)
                ang_to_mean = np.degrees(np.arccos(np.clip(n_al @ n_mean, -1.0, 1.0)))
                normal_spread_deg = float(np.max(ang_to_mean)) if len(ang_to_mean) > 1 else 0.0
                c_proj = c_arr @ n_mean
                offset_spread_cm = float(np.ptp(c_proj) * 100.0) if len(c_proj) > 1 else 0.0

                cl_rows.append({
                    "seq": seq,
                    "cond": cond,
                    "cluster_id": int(ci),
                    "group": g_name,
                    "win_multiplicity": len(wins_union),
                    "win_multiplicity_c0": len(cl_wins_c0[ci]),
                    "win_multiplicity_c5": len(cl_wins_c5[ci]),
                    "seg_multiplicity": len(segs_union),
                    "n_planes": int(n_pl_out),
                    "n_plane_instances": len(plist),
                    "has_shared_raw_pts": has_sh,
                    "overlap_source": ov_src,
                    "max_overlap_coeff": round(max_ov, 6),
                    "mean_overlap_coeff": round(mean_ov, 6),
                    "n_res_c0": int(cl_c0_res[ci]),
                    "n_res_c5": int(cl_c5_res[ci]),
                    "normal_spread_deg": round(normal_spread_deg, 5),
                    "offset_spread_cm": round(offset_spread_cm, 5),
                    "anchor_dist_m": round(float(np.mean(d_arr)), 4),
                    "anchor_dist_min_m": round(float(np.min(d_arr)), 4),
                })

    # Append ALL11 summary rows per (cond, iter)
    for cond in CONDITIONS:
        for it in range(6):
            sc = sum_by_ci[(cond, it)]
            n_res = int(sc["N_res"])
            n_pid = int(sc["N_pid"])
            stage = "Coarse_it0" if it == 0 else ("Fine_it5" if it == 5 else f"{'Fine' if it >= 3 else 'Coarse'}_it{it}")
            obs_rows.append({
                "scope": "summary_all11",
                "seq": "ALL11",
                "cond": cond,
                "iter": it,
                "stage": stage,
                "N_res": n_res,
                "N_pid": n_pid,
                "D_pid": round(n_res / max(n_pid, 1), 6),
                "pid_dup_ge2_pct": round(100.0 * int(sc["pid_dup_ge2_cnt"]) / max(n_pid, 1), 4),
                "pid_max_repeat": int(sc["pid_max_repeat"]),
                "pid_multi_win_cnt": int(sc["pid_multi_win_cnt"]),
                "pid_multi_cl_cnt": int(sc["pid_multi_cl_cnt"]),
                "same_pid_same_cl_pairs": int(sc["same_pid_same_cl_pairs"]),
                "same_pid_diff_cl_pairs": int(sc["same_pid_diff_cl_pairs"]),
                "n_phys_cl_active": int(sc["n_phys_cl_active"]),
                "n_planes_active_win": int(sc["n_planes_active_win"]),
                "query_unique_seg_planes": int(sc["query_unique_seg_planes"]),
                "query_plane_reuse": round(int(sc["n_planes_active_win"]) / max(int(sc["query_unique_seg_planes"]), 1), 6),
                "n_multi_win_seg_planes": int(sc["n_multi_win_seg_planes"]),
                "abcd_computed": int(it in (0, 5)),
                "tot_pairs": int(sc["tot_pairs"]),
                "case_A_pairs": int(sc["case_A_pairs"]),
                "case_B_same_plane_pairs": int(sc["case_B_same_plane_pairs"]) if it in (0, 5) else -1,
                "case_B_cross_win_shared_pairs": int(sc["case_B_cross_win_shared_pairs"]) if it in (0, 5) else -1,
                "case_B_total_pairs": int(sc["case_B_total_pairs"]) if it in (0, 5) else -1,
                "case_C_same_win_diff_vox_pairs": int(sc["case_C_same_win_diff_vox_pairs"]) if it in (0, 5) else -1,
                "case_C_cross_win_nonshared_pairs": int(sc["case_C_cross_win_nonshared_pairs"]) if it in (0, 5) else -1,
                "case_C_total_pairs": int(sc["case_C_total_pairs"]) if it in (0, 5) else -1,
                "case_D_pairs": int(sc["case_D_pairs"]) if it in (0, 5) else -1,
                "e3_same_spid_cross_win_pairs": int(sc["e3_same_spid_cross_win_pairs"]) if it in (0, 5) else -1,
                "e3_diff_spid_same_cl_pairs": int(sc["e3_diff_spid_same_cl_pairs"]) if it in (0, 5) else -1,
            })

    # Compact summary stats for agent_a_summary.json
    obs_summary: dict[str, Any] = {}
    for cond in CONDITIONS:
        obs_summary[cond] = {}
        for it in (0, 5):
            sc = sum_by_ci[(cond, it)]
            tp = max(int(sc["tot_pairs"]), 1)
            sc_tot = int(sc["case_A_pairs"]) + int(sc["case_B_total_pairs"]) + int(sc["case_C_total_pairs"])
            obs_summary[cond][f"it{it}"] = {
                "N_res": int(sc["N_res"]),
                "N_pid": int(sc["N_pid"]),
                "D_pid": round(int(sc["N_res"]) / max(int(sc["N_pid"]), 1), 6),
                "pid_dup_ge2_pct": round(100.0 * int(sc["pid_dup_ge2_cnt"]) / max(int(sc["N_pid"]), 1), 4),
                "query_unique_seg_planes": int(sc["query_unique_seg_planes"]),
                "n_planes_active_win": int(sc["n_planes_active_win"]),
                "query_plane_reuse": round(int(sc["n_planes_active_win"]) / max(int(sc["query_unique_seg_planes"]), 1), 6),
                "n_multi_win_seg_planes": int(sc["n_multi_win_seg_planes"]),
                "tot_pairs": int(sc["tot_pairs"]),
                "case_A_pairs": int(sc["case_A_pairs"]),
                "case_B_same_plane_pairs": int(sc["case_B_same_plane_pairs"]),
                "case_B_cross_win_shared_pairs": int(sc["case_B_cross_win_shared_pairs"]),
                "case_B_total_pairs": int(sc["case_B_total_pairs"]),
                "case_C_same_win_diff_vox_pairs": int(sc["case_C_same_win_diff_vox_pairs"]),
                "case_C_cross_win_nonshared_pairs": int(sc["case_C_cross_win_nonshared_pairs"]),
                "case_C_total_pairs": int(sc["case_C_total_pairs"]),
                "case_D_pairs": int(sc["case_D_pairs"]),
                "same_pid_diff_cl_pairs": int(sc["same_pid_diff_cl_pairs"]),
                "share_A_pct": round(100.0 * int(sc["case_A_pairs"]) / tp, 4),
                "share_B_pct": round(100.0 * int(sc["case_B_total_pairs"]) / tp, 4),
                "share_B_same_plane_pct": round(100.0 * int(sc["case_B_same_plane_pairs"]) / tp, 4),
                "share_B_cross_win_shared_pct": round(100.0 * int(sc["case_B_cross_win_shared_pairs"]) / tp, 4),
                "share_C_pct": round(100.0 * int(sc["case_C_total_pairs"]) / tp, 4),
                "share_C_same_win_pct": round(100.0 * int(sc["case_C_same_win_diff_vox_pairs"]) / tp, 4),
                "share_C_cross_win_pct": round(100.0 * int(sc["case_C_cross_win_nonshared_pairs"]) / tp, 4),
                "share_D_pct": round(100.0 * int(sc["case_D_pairs"]) / tp, 4),
                "within_same_cl_B_pct": round(100.0 * int(sc["case_B_total_pairs"]) / max(sc_tot, 1), 4),
                "within_same_cl_B_cross_win_pct": round(100.0 * int(sc["case_B_cross_win_shared_pairs"]) / max(sc_tot, 1), 4),
                "within_same_cl_C_pct": round(100.0 * int(sc["case_C_total_pairs"]) / max(sc_tot, 1), 4),
                "obs_exposure": dict(obs_exposure[(cond, it)]),
                "obs_multi_win_cl_pct": round(100.0 * obs_exposure[(cond, it)]["n_obs_multi_win_cl"] / max(obs_exposure[(cond, it)]["n_res"], 1), 4),
                "obs_shared_raw_cl_pct": round(100.0 * obs_exposure[(cond, it)]["n_obs_shared_raw_cl"] / max(obs_exposure[(cond, it)]["n_res"], 1), 4) if cond == "E2_PGO_WIN" else None,
            }

    # Cluster inventory summary
    cl_summary: dict[str, Any] = {}
    for cond in CONDITIONS:
        sub = [r for r in cl_rows if r["cond"] == cond]
        n_cl = len(sub)
        n_mw = sum(1 for r in sub if r["win_multiplicity"] >= 2)
        n_sh = sum(1 for r in sub if r["has_shared_raw_pts"] == 1)
        ov_pos = [r["max_overlap_coeff"] for r in sub if r["max_overlap_coeff"] > 0]
        cl_summary[cond] = {
            "n_active_clusters": n_cl,
            "n_multi_win_clusters": n_mw,
            "multi_win_cluster_pct": round(100.0 * n_mw / max(n_cl, 1), 2),
            "n_shared_clusters": n_sh,
            "shared_cluster_pct": round(100.0 * n_sh / max(n_cl, 1), 2),
            "max_overlap_coeff_stats": _stats_arr(ov_pos),
            "normal_spread_deg_stats": _stats_arr([r["normal_spread_deg"] for r in sub if r["win_multiplicity"] >= 2]),
            "offset_spread_cm_stats": _stats_arr([r["offset_spread_cm"] for r in sub if r["win_multiplicity"] >= 2]),
        }

    return obs_rows, cl_rows, {"obs_redundancy": obs_summary, "cluster_inventory": cl_summary}


def dump_fig1_seq04_wall_pair(
    pair_lkp: dict[tuple[int, int, int, int, int], tuple[int, int, float]],
    pln_lkp: dict[tuple[int, int, int], dict[str, Any]],
) -> dict[str, Any]:
    """Select dominant cross-window Wall_X (or Wall_Y fallback) pair in Seq 04 E2_PGO_WIN Coarse_it0 and dump raw points."""
    seq = "04"
    zb = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    bounds = np.asarray(zb["boundaries"], dtype=np.int64)
    _, by_seg = get_seq_w2_specs(bounds)
    pgo_lookup, _ = load_or_build_seq_pgo(seq)
    anc_to_wid = {int(sp.anchor_frame): int(sp.win_id) for sp in by_seg[0]}

    z = np.load(CACHE_DIR / f"diag_seq_{seq}_E2_PGO_WIN.npz")
    P_c = np.asarray(z["it0_P_c"], dtype=np.float64)
    anc_a = np.asarray(z["it0_anc"], dtype=np.int64)
    vid_a = np.asarray(z["it0_vid"], dtype=np.int64)
    cid_a = np.asarray(z["it0_cid"], dtype=np.int64)
    grp_a = np.asarray(z["it0_G_id"], dtype=np.int64)
    X_bef = np.asarray(z["it0_X_before"], dtype=np.float64)
    wid_a = np.array([anc_to_wid[int(a)] for a in anc_a.tolist()], dtype=np.int64)

    # Count residuals per (cid, grp, wid, vid)
    cl_planes: dict[tuple[int, int], Counter] = defaultdict(Counter)
    for ci, gi, wi, vi in zip(cid_a.tolist(), grp_a.tolist(), wid_a.tolist(), vid_a.tolist()):
        if gi in (1, 2):
            cl_planes[(ci, gi)][(wi, vi)] += 1

    # Gather cross-window wall pair candidates, preferring Wall_X (grp=1)
    cands_wx, cands_wy = [], []
    for (ci, gi), pcnt in cl_planes.items():
        keys = sorted(pcnt.keys())
        for i in range(len(keys)):
            wa, va = keys[i]
            for j in range(i + 1, len(keys)):
                wb, vb = keys[j]
                if wa == wb:
                    continue
                lk = (0, wa, va, wb, vb) if (wa, va) < (wb, vb) else (0, wb, vb, wa, va)
                nsp, nss, ovc = pair_lkp.get(lk, (0, 0, 0.0))
                rec = (nsp, pcnt[(wa, va)] + pcnt[(wb, vb)], ovc, ci, gi, wa, va, wb, vb, nss)
                if gi == 1:
                    cands_wx.append(rec)
                else:
                    cands_wy.append(rec)

    cands_wx.sort(reverse=True)
    cands_wy.sort(reverse=True)
    selected_from = "Wall_X"
    if cands_wx and cands_wx[0][0] > 0:
        best = cands_wx[0]
    elif cands_wy and cands_wy[0][0] > 0:
        best = cands_wy[0]
        selected_from = "Wall_Y (fallback: Wall_X had 0 cross-window shared pts)"
    elif cands_wx:
        best = cands_wx[0]
        selected_from = "Wall_X (0 shared pts)"
    elif cands_wy:
        best = cands_wy[0]
        selected_from = "Wall_Y (fallback: no Wall_X cross-window pair)"
    else:
        raise RuntimeError("No cross-window wall pair found in Seq 04 E2_PGO_WIN Coarse_it0!")

    nsp, n_res_pair, ovc, ci, gi, wa, va, wb, vb, nss = best
    pm_a = pln_lkp[(0, wa, va)]
    pm_b = pln_lkp[(0, wb, vb)]
    ca_w, na_w = pm_a["c_w"].copy(), pm_a["n_w"].copy()
    cb_w, nb_w = pm_b["c_w"].copy(), pm_b["n_w"].copy()
    if float(np.dot(na_w, nb_w)) < 0.0:
        nb_w = -nb_w

    ang, off, c2p, thd = _pair_geom_metrics(
        ca_w[None, :], na_w[None, :], np.array([pm_a["th_m"]]),
        cb_w[None, :], nb_w[None, :], np.array([pm_b["th_m"]]),
    )

    # Run dump-pair CLI
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    with tempfile.TemporaryDirectory(prefix="exp107_fig1_") as td:
        mf = Path(td) / "seg0.txt"
        out_pts = Path(td) / "pts.csv"
        _write_seg_manifest(mf, by_seg[0], pgo_lookup, lidar_dir)
        proc = subprocess.run(
            [
                str(PROV_BIN), "--mode", "dump-pair",
                "--seg-manifest", str(mf),
                "--win-a", str(wa), "--vid-a", str(va),
                "--win-b", str(wb), "--vid-b", str(vb),
                "--out-pts", str(out_pts),
            ],
            capture_output=True, text=True, check=True,
        )
        arr = np.loadtxt(out_pts, delimiter=",", skiprows=1)
        if arr.ndim == 1:
            arr = arr[None, :]
        pts_xyz = arr[:, :3].astype(np.float64)
        owner = arr[:, 5].astype(np.uint8)

    # Transform matched SfM points on either plane into world frame:
    # In exp107_common.py: pl = pc @ R_lc.T + t_lc where T_lc = inv(X_before),
    # so p_w = R_wa @ (R_lc @ p_c + t_lc) + t_wa.
    T_lc = np.linalg.inv(X_bef)
    sel_a = (wid_a == wa) & (vid_a == va)
    sel_b = (wid_a == wb) & (vid_a == vb)
    sfm_w_list = []
    sfm_ow_list = []
    for wid_cur, sel in ((wa, sel_a), (wb, sel_b)):
        if not np.any(sel):
            continue
        anc_f = next(int(sp.anchor_frame) for sp in by_seg[0] if int(sp.win_id) == wid_cur)
        T_wa = pgo_lookup[anc_f]
        p_l = P_c[sel] @ T_lc[:3, :3].T + T_lc[:3, 3]
        p_w = p_l @ T_wa[:3, :3].T + T_wa[:3, 3]
        sfm_w_list.append(p_w)
        sfm_ow_list.append(np.full(len(p_w), wid_cur, dtype=np.int64))
    sfm_pts_w = np.vstack(sfm_w_list) if sfm_w_list else np.empty((0, 3), dtype=np.float64)
    sfm_owner_win = np.concatenate(sfm_ow_list) if sfm_ow_list else np.empty(0, dtype=np.int64)

    # Sanity check: distance of SfM points to their plane in world frame
    sfm_p2p_cm = []
    if np.any(sel_a):
        pw_a = sfm_pts_w[sfm_owner_win == wa]
        sfm_p2p_cm.extend((np.abs((pw_a - ca_w) @ na_w) * 100.0).tolist())
    if np.any(sel_b):
        pw_b = sfm_pts_w[sfm_owner_win == wb]
        sfm_p2p_cm.extend((np.abs((pw_b - cb_w) @ nb_w) * 100.0).tolist())

    meta_fig1 = {
        "seq": seq,
        "cond": "E2_PGO_WIN",
        "stage": "Coarse_it0",
        "selected_from": selected_from,
        "group": GROUP_NAMES[gi],
        "cluster_id": int(ci),
        "win_a": int(wa), "vid_a": int(va),
        "anc_a": int(next(sp.anchor_frame for sp in by_seg[0] if int(sp.win_id) == wa)),
        "win_b": int(wb), "vid_b": int(vb),
        "anc_b": int(next(sp.anchor_frame for sp in by_seg[0] if int(sp.win_id) == wb)),
        "n_pts_a": int(pm_a["n_pts"]),
        "n_pts_b": int(pm_b["n_pts"]),
        "n_shared_pts": int(nsp),
        "n_scans_a": int(pm_a["n_scans"]),
        "n_scans_b": int(pm_b["n_scans"]),
        "n_shared_scans": int(nss),
        "overlap_coeff": round(float(ovc), 6),
        "j_point": round(float(nsp / max(pm_a["n_pts"] + pm_b["n_pts"] - nsp, 1)), 6),
        "owner_counts": {
            "1_win_a_only": int(np.sum(owner == 1)),
            "2_win_b_only": int(np.sum(owner == 2)),
            "3_shared": int(np.sum(owner == 3)),
            "total": int(len(owner)),
        },
        "n_sfm_a": int(np.sum(sel_a)),
        "n_sfm_b": int(np.sum(sel_b)),
        "sfm_p2p_med_cm": round(float(np.median(sfm_p2p_cm)), 3) if sfm_p2p_cm else 0.0,
        "a4_ang_deg": round(float(ang[0]), 5),
        "a4_off_cm": round(float(off[0]), 5),
        "a4_c2p_cm": round(float(c2p[0]), 5),
        "a4_th_diff_cm": round(float(thd[0]), 5),
        "n_candidates_wall_x": len(cands_wx),
        "n_candidates_wall_y": len(cands_wy),
        "top_wall_x_shared_pts": int(cands_wx[0][0]) if cands_wx else 0,
        "top_wall_y_shared_pts": int(cands_wy[0][0]) if cands_wy else 0,
    }

    out_npz = CACHE_DIR / "fig1_seq04_wall_pts.npz"
    np.savez_compressed(
        out_npz,
        pts_xyz=pts_xyz,
        owner=owner,
        plane_a_c=ca_w,
        plane_a_n=na_w,
        plane_b_c=cb_w,
        plane_b_n=nb_w,
        sfm_pts_w=sfm_pts_w,
        sfm_owner_win=sfm_owner_win,
        meta=np.array(json.dumps(meta_fig1)),
    )
    print(
        f"[Fig1] Saved {out_npz.name}: {selected_from} cid={ci} "
        f"(w{wa},v{va}) vs (w{wb},v{vb}) | shared={nsp}/{min(pm_a['n_pts'], pm_b['n_pts'])} "
        f"(ov={ovc:.3f}) | dumped={len(owner)} pts | sfm={len(sfm_pts_w)} (med p2p={meta_fig1['sfm_p2p_med_cm']} cm)",
        flush=True,
    )
    return meta_fig1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Run segment-overlap CLI across all 117 segments & compute Deliverable 2
    overlap_rows, pair_lookup_by_seq, plane_meta_by_seq, overlap_summary = analyze_plane_overlap_all11(
        workers=args.workers
    )
    write_csv(OUT_DIR / "plane_support_overlap.csv", overlap_rows)
    print(f"[Saved] {OUT_DIR / 'plane_support_overlap.csv'} ({len(overlap_rows)} rows)", flush=True)

    # 2. Compute Deliverable 1 (observation_redundancy.csv) & Deliverable 3 (physical_cluster_inventory.csv)
    obs_rows, cl_rows, obs_cl_summary = analyze_obs_redundancy_and_clusters(pair_lookup_by_seq, plane_meta_by_seq)
    write_csv(OUT_DIR / "observation_redundancy.csv", obs_rows)
    write_csv(OUT_DIR / "physical_cluster_inventory.csv", cl_rows)
    print(f"[Saved] {OUT_DIR / 'observation_redundancy.csv'} ({len(obs_rows)} rows)", flush=True)
    print(f"[Saved] {OUT_DIR / 'physical_cluster_inventory.csv'} ({len(cl_rows)} rows)", flush=True)

    # 3. Deliverable 4: Fig 1 Seq 04 wall pair raw-point dump
    fig1_meta = dump_fig1_seq04_wall_pair(pair_lookup_by_seq["04"], plane_meta_by_seq["04"])

    # 4. Deliverable 5: agent_a_summary.json
    full_summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "plane_support_overlap": overlap_summary,
        "observation_redundancy": obs_cl_summary["obs_redundancy"],
        "physical_cluster_inventory": obs_cl_summary["cluster_inventory"],
        "fig1_seq04_wall_pair": fig1_meta,
    }
    sum_path = CACHE_DIR / "agent_a_summary.json"
    sum_path.write_text(json.dumps(full_summary, indent=2, default=json_default), encoding="utf-8")
    print(f"[Saved] {sum_path} | Total elapsed {full_summary['elapsed_s']:.1f}s", flush=True)

    # Concise NaN audit across all 3 CSVs
    for fn in ("observation_redundancy.csv", "plane_support_overlap.csv", "physical_cluster_inventory.csv"):
        p = OUT_DIR / fn
        txt = p.read_text(encoding="utf-8")
        bad = sum(1 for tok in ("nan", "NaN", "inf", "Inf", "-inf") if tok in txt.split(","))
        print(f"  [Check {fn}] rows={len(txt.splitlines())-1} bad_nan_inf_tokens={bad}", flush=True)


if __name__ == "__main__":
    main()
