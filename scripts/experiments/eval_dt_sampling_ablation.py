#!/usr/bin/env python3
"""EXP-3: DT Sampling Ablation across KITTI 00-10 (12 conditions + point-matched).

Uses EXACT frozen `X_C3` and `deg_multi` from `experiment_config.json`.
Does NOT modify existing solver code or baseline outputs.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from diagnose_vp_line_feasibility import load_kitti_K2
from dt_ablation_common import (
    STUDY_DIR,
    compute_frame_sets,
    eval_pose_metrics,
    extract_dt_frames_by_ids,
    get_git_commit,
    get_peak_rss_mb,
    get_seq_dirs,
    legacy_dt_frame_ids,
    load_experiment_config,
    load_seq_he_inputs,
    project_so3,
    solve_dt_refine_v2_diag,
    solve_dt_rfixed_diag,
)

OUT_DIR = STUDY_DIR / "dt_sampling"
FRAME_CACHE_PATH = OUT_DIR / "frame_sets_cache.json"
PER_SEQ_RAW_DIR = OUT_DIR / "per_seq_raw"


def uniform_from_pool(pool: list[int], k: int) -> list[int]:
    """Deterministic uniform selection of up to `k` unique sorted frames from `pool`."""
    pool_s = sorted(set(int(x) for x in pool))
    if len(pool_s) <= k:
        return pool_s
    idx = np.linspace(0, len(pool_s) - 1, k).round().astype(int)
    # Deduplicate preserving order (should not collide when len(pool_s) >= k, but guard)
    seen = set()
    out = []
    for i in idx:
        f = pool_s[int(i)]
        if f not in seen:
            seen.add(f)
            out.append(f)
    return sorted(out)


def random_from_pool(pool: list[int], k: int, seed: int) -> list[int]:
    pool_s = sorted(set(int(x) for x in pool))
    if len(pool_s) <= k:
        return pool_s
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pool_s), size=k, replace=False)
    return sorted(pool_s[int(i)] for i in idx)


def select_d5_boundary(
    f_raw: list[int],
    f_surf: list[int],
    f_unused: list[int],
    part_boundaries: list[int],
    budget: int = 24,
) -> tuple[list[int], dict]:
    """Prioritize scale segment boundaries (±10 frames) and midpoints of gaps between Surface windows.

    Deterministic fill rule if < budget:
      1) Closest frame in F_raw within ±10 of each interior scale boundary `part_boundaries[1:-1]`
      2) Midpoint of each contiguous gap in F_unused strictly between min(F_surface) and max(F_surface)
      3) Remaining frames in F_raw inside ±10 boundary bands, sorted by (abs(f - nearest_b), f)
      4) Remaining frames in F_unused sorted by (-dist_to_nearest_F_surface, f)
    """
    raw_set = set(f_raw)
    interior_b = [int(b) for b in part_boundaries[1:-1]]
    chosen: list[int] = []
    chosen_set: set[int] = set()

    n_seg_bnd = 0
    n_gap_mid = 0
    n_bnd_band = 0
    n_far_unused = 0

    # 1) One closest frame per interior scale boundary within ±10
    for b in interior_b:
        if len(chosen) >= budget:
            break
        cands = [f for f in range(b - 10, b + 11) if f in raw_set and f not in chosen_set]
        if cands:
            cands.sort(key=lambda f: (abs(f - b), f))
            pick = cands[0]
            chosen.append(pick)
            chosen_set.add(pick)
            n_seg_bnd += 1

    # 2) Midpoints of contiguous gaps between Surface windows
    if f_surf:
        s_min, s_max = min(f_surf), max(f_surf)
        interior_unused = [f for f in f_unused if s_min < f < s_max]
        gaps: list[list[int]] = []
        for f in interior_unused:
            if not gaps or f != gaps[-1][-1] + 1:
                gaps.append([f])
            else:
                gaps[-1].append(f)
        # Prioritize wider gaps first for determinism & informativeness
        gaps.sort(key=lambda g: (-len(g), g[0]))
        for g in gaps:
            if len(chosen) >= budget:
                break
            mid = g[len(g) // 2]
            if mid not in chosen_set:
                chosen.append(mid)
                chosen_set.add(mid)
                n_gap_mid += 1

    # 3) Remaining frames inside ±10 boundary bands
    if len(chosen) < budget and interior_b:
        band = set()
        for b in interior_b:
            for f in range(b - 10, b + 11):
                if f in raw_set and f not in chosen_set:
                    band.add(f)
        band_sorted = sorted(band, key=lambda f: (min(abs(f - b) for b in interior_b), f))
        for f in band_sorted:
            if len(chosen) >= budget:
                break
            chosen.append(f)
            chosen_set.add(f)
            n_bnd_band += 1

    # 4) Deterministic fill from remaining F_unused sorted by max distance to F_surface
    if len(chosen) < budget:
        surf_arr = np.asarray(f_surf, dtype=np.int64) if f_surf else None
        rem_unused = [f for f in f_unused if f not in chosen_set]
        if surf_arr is not None and len(surf_arr) > 0:
            rem_unused.sort(key=lambda f: (-int(np.min(np.abs(surf_arr - f))), f))
        else:
            rem_unused.sort()
        for f in rem_unused:
            if len(chosen) >= budget:
                break
            chosen.append(f)
            chosen_set.add(f)
            n_far_unused += 1

    meta = {
        "n_interior_boundaries": len(interior_b),
        "n_from_seg_bnd": n_seg_bnd,
        "n_from_gap_mid": n_gap_mid,
        "n_from_bnd_band": n_bnd_band,
        "n_from_far_unused": n_far_unused,
    }
    return sorted(chosen), meta


def run_dt_solver(
    X_c3: np.ndarray,
    dt_frames: list[dict],
    K: np.ndarray,
    deg_m: bool,
    *,
    match_active_n: int | None = None,
    match_seed: int = 0,
) -> tuple[np.ndarray, dict, str]:
    if deg_m:
        X_out, diag = solve_dt_rfixed_diag(
            X_c3, dt_frames, K, oob_penalty=True,
            match_active_n=match_active_n, match_seed=match_seed,
        )
        solver = "solve_dt_rfixed"
    else:
        X_out, diag = solve_dt_refine_v2_diag(
            X_c3, dt_frames, K, rot_prior_deg=None, oob_penalty=True,
            match_active_n=match_active_n, match_seed=match_seed,
        )
        solver = "solve_dt_refine_v2"
    return X_out, diag, solver


def run_single_condition(
    seq: str,
    condition: str,
    seed_label: str,
    fids: list[int],
    frame_pool: dict[int, dict],
    X_c3: np.ndarray,
    X_gt: np.ndarray,
    K: np.ndarray,
    deg_m: bool,
    git_commit: str,
    preprocess_s: float,
    cold_or_warm: str,
    *,
    n_valid_override: int | None = None,
    match_active_n: int | None = None,
    match_seed: int = 0,
    note: str = "",
    use_u16: bool = False,
    dt_frames_override: list[dict] | None = None,
) -> dict:
    t_total0 = time.time()
    if dt_frames_override is not None:
        dt_frames = dt_frames_override
    else:
        dt_frames = [frame_pool[f] for f in fids if f in frame_pool and frame_pool[f] is not None]
    n_valid = n_valid_override if n_valid_override is not None else len(dt_frames)

    X_out, diag, solver = run_dt_solver(
        X_c3, dt_frames, K, deg_m, match_active_n=match_active_n, match_seed=match_seed
    )
    m = eval_pose_metrics(X_out, X_gt, X_c3)
    refine_s = float(diag["refine_s"])
    total_s = float(preprocess_s + (time.time() - t_total0))

    contrib_ids = diag["contributing_frame_ids"]
    return {
        "seq": seq,
        "condition": condition,
        "seed": seed_label,
        "deg_multi": deg_m,
        "solver": solver,
        "n_nominated": len(fids),
        "nominated_frame_ids": fids,
        "n_valid_frames": n_valid,
        "n_contributing": len(contrib_ids),
        "contributing_frame_ids": contrib_ids,
        "n_active_iter0": int(diag["n_dt_iter0"]),
        "n_active_residuals": int(diag["n_dt"]),
        "n_in_bounds_iter0": int(diag["n_in_bounds_iter0"]),
        "t_cm": round(m["t_cm"], 4),
        "r_deg": round(m["r_deg"], 5),
        "xyz_cm": [round(v, 4) for v in m["xyz_cm"]],
        "delta_t_from_c3_cm": round(m["delta_t_from_c3_cm"], 4),
        "delta_r_from_c3_deg": round(m["delta_r_from_c3_deg"], 5),
        "med_dt_px": diag["med_dt_px"],
        "oob_ratio": diag["oob_ratio"],
        "opt_success": bool(diag["opt_success"]),
        "opt_status": diag["opt_status"],
        "opt_message": diag["opt_message"],
        "nfev": int(diag["nfev"]),
        "opt_optimality": diag["opt_optimality"],
        "preprocess_s": round(preprocess_s, 3),
        "refine_s": round(refine_s, 3),
        "total_s": round(total_s, 3),
        "cold_or_warm": cold_or_warm,
        "use_u16": bool(use_u16),
        "peak_rss_mb": round(get_peak_rss_mb(), 1),
        "git_commit": git_commit,
        "T_camera_lidar": [[round(float(v), 6) for v in row] for row in X_out],
        "note": note,
    }


def run_seq(seq: str, cfg: dict, git_commit: str, skip_d9: bool = False, d9_workers: int = 6) -> dict:
    t_seq0 = time.time()
    print(f"\n==================== EXP-3 SEQ {seq} ====================", flush=True)
    d, _ = load_seq_he_inputs(seq)
    fb = cfg["frozen_baseline"][seq]
    X_c3 = project_so3(np.array(fb["C3_Multi"]["T_camera_lidar"], dtype=np.float64))
    X_D_ref = project_so3(np.array(fb["D_MultiHE_Surf_DT"]["T_camera_lidar"], dtype=np.float64))
    deg_m = bool(fb["deg_multi"])
    K = load_kitti_K2(seq)
    lidar_dir, img_dir = get_seq_dirs(seq)
    seeds = [int(s) for s in cfg["random_seeds"]]

    fsets = compute_frame_sets(seq, cache_path=FRAME_CACHE_PATH)
    f_raw = [int(x) for x in fsets["F_raw"]]
    f_surf = [int(x) for x in fsets["F_surface"]]
    f_unused = [int(x) for x in fsets["F_unused"]]
    part_b = [int(x) for x in fsets["part_boundaries"]]
    print(
        f"  Frame sets ({fsets['source']}): |F_raw|={len(f_raw)} |F_surf|={len(f_surf)} "
        f"|F_unused|={len(f_unused)} |len(d.ids)|={len(d.ids)} boundaries={part_b}",
        flush=True,
    )

    # Nominate all deterministic & random conditions (excluding D9_ALL)
    fids_d0 = legacy_dt_frame_ids(len(d.ids), n_keyframes=24)
    fids_d1 = uniform_from_pool(f_raw, 24)
    d1_eq_d0 = (fids_d1 == fids_d0)
    fids_d2 = uniform_from_pool(f_surf, 24)
    fids_d3 = uniform_from_pool(f_unused, 24)
    d4_surf = uniform_from_pool(f_surf, 12)
    d4_unused = uniform_from_pool(f_unused, 12)
    fids_d4 = sorted(set(d4_surf) | set(d4_unused))
    fids_d5, d5_meta = select_d5_boundary(f_raw, f_surf, f_unused, part_b, budget=24)
    fids_d7 = uniform_from_pool(f_raw, 48)
    fids_d8 = uniform_from_pool(f_raw, 96)

    fids_d6 = {s: random_from_pool(f_raw, 24, s) for s in seeds}
    fids_d10 = {s: random_from_pool(f_unused, 24, s) for s in seeds}
    fids_d11 = {s: random_from_pool(f_surf, 24, s) for s in seeds}

    # Cold-extract D0_LEGACY first to measure exact cold preprocess time
    t_d0 = time.time()
    d0_frames, d0_stats = extract_dt_frames_by_ids(fids_d0, lidar_dir, img_dir, max_pts_per_frame=600, max_adj_deg=1.5, use_u16=False)
    d0_prep_s = time.time() - t_d0

    # Pre-extract union of remaining non-D9 frame IDs once in exact float32
    frame_pool: dict[int, dict | None] = {int(df["frame"]): df for df in d0_frames}
    for f in fids_d0:
        frame_pool.setdefault(f, None)
    all_needed = set(fids_d1 + fids_d2 + fids_d3 + fids_d4 + fids_d5 + fids_d7 + fids_d8)
    for m_dict in (fids_d6, fids_d10, fids_d11):
        for lst in m_dict.values():
            all_needed.update(lst)
    missing = sorted(all_needed - set(frame_pool.keys()))
    t_pool = time.time()
    if missing:
        ext_frames, _ = extract_dt_frames_by_ids(
            missing, lidar_dir, img_dir, max_pts_per_frame=600, max_adj_deg=1.5, use_u16=False, n_workers=4
        )
        for df in ext_frames:
            frame_pool[int(df["frame"])] = df
        for f in missing:
            frame_pool.setdefault(f, None)
    pool_prep_s = time.time() - t_pool
    print(f"  Cached {len(frame_pool)} unique non-D9 float32 DT frames (D0 cold={d0_prep_s:.2f}s, rest={pool_prep_s:.2f}s)", flush=True)

    records_det: list[dict] = []
    records_rand: list[dict] = []
    records_matched: list[dict] = []

    # D0_LEGACY
    rec_d0 = run_single_condition(
        seq, "D0_LEGACY", "det", fids_d0, frame_pool, X_c3, d.xgt, K, deg_m, git_commit,
        d0_prep_s, "cold", note=f"len_d_ids={len(d.ids)},ang_kept={d0_stats['ang_kept_ratio']}"
    )
    X_d0_mat = np.array(rec_d0["T_camera_lidar"], dtype=np.float64)
    m_reg = eval_pose_metrics(X_d0_mat, X_D_ref)
    rec_d0["reg_diff_t_cm"] = round(m_reg["t_cm"], 5)
    rec_d0["reg_diff_r_deg"] = round(m_reg["r_deg"], 5)
    records_det.append(rec_d0)

    # D1..D5, D7, D8
    det_specs = [
        ("D1_UNIFORM_RAW", fids_d1, f"d1_equals_d0={d1_eq_d0},pool={len(f_raw)}"),
        ("D2_SURFACE_USED", fids_d2, f"pool={len(f_surf)}"),
        ("D3_SURFACE_UNUSED", fids_d3, f"pool={len(f_unused)}"),
        ("D4_MIXED", fids_d4, f"n_surf={len(d4_surf)},n_unused={len(d4_unused)},pool_surf={len(f_surf)},pool_unused={len(f_unused)}"),
        ("D5_BOUNDARY", fids_d5, json.dumps(d5_meta)),
        ("D7_UNIFORM_48", fids_d7, f"pool={len(f_raw)}"),
        ("D8_UNIFORM_96", fids_d8, f"pool={len(f_raw)}"),
    ]
    for cond, fids, note in det_specs:
        rec = run_single_condition(
            seq, cond, "det", fids, frame_pool, X_c3, d.xgt, K, deg_m, git_commit,
            0.0, "warm_cache", note=note
        )
        records_det.append(rec)

    # Random conditions (D6, D10, D11)
    for cond, fids_by_seed, pool_sz in [
        ("D6_RANDOM", fids_d6, len(f_raw)),
        ("D10_UNUSED_RANDOM", fids_d10, len(f_unused)),
        ("D11_USED_RANDOM", fids_d11, len(f_surf)),
    ]:
        for s in seeds:
            rec = run_single_condition(
                seq, cond, str(s), fids_by_seed[s], frame_pool, X_c3, d.xgt, K, deg_m, git_commit,
                0.0, "warm_cache", note=f"pool={pool_sz},seed={s}"
            )
            records_rand.append(rec)

    # Auxiliary point-budget-matched check (D1..D4 matched to min active count at iter0)
    by_cond = {r["condition"]: r for r in records_det}
    d14_names = ["D1_UNIFORM_RAW", "D2_SURFACE_USED", "D3_SURFACE_UNUSED", "D4_MIXED"]
    d14_fids = {"D1_UNIFORM_RAW": fids_d1, "D2_SURFACE_USED": fids_d2, "D3_SURFACE_UNUSED": fids_d3, "D4_MIXED": fids_d4}
    min_active = min(by_cond[c]["n_active_iter0"] for c in d14_names)
    for c in d14_names:
        m_name = c.split("_")[0] + "_MATCHED"
        rec_m = run_single_condition(
            seq, m_name, "0", d14_fids[c], frame_pool, X_c3, d.xgt, K, deg_m, git_commit,
            0.0, "warm_cache", match_active_n=min_active, match_seed=0,
            note=f"source={c},target_active={min_active},orig_iter0={by_cond[c]['n_active_iter0']}"
        )
        records_matched.append(rec_m)

    # Print summary for non-D9 conditions
    for r in records_det:
        print(f"  {r['condition']:18s}: t={r['t_cm']:6.2f}cm r={r['r_deg']:.3f}d | n_nom={r['n_nominated']:2d} n_con={r['n_contributing']:2d} n_act={r['n_active_residuals']:5d} | ok={str(r['opt_success']):5s} st={r['opt_status']} nfev={r['nfev']:3d}", flush=True)
    for cond in ("D6_RANDOM", "D10_UNUSED_RANDOM", "D11_USED_RANDOM"):
        ts = [r["t_cm"] for r in records_rand if r["condition"] == cond]
        rs = [r["r_deg"] for r in records_rand if r["condition"] == cond]
        print(f"  {cond:18s}: mean={np.mean(ts):6.2f}±{np.std(ts):5.2f}cm med={np.median(ts):6.2f} [{np.min(ts):.2f},{np.max(ts):.2f}] | r={np.mean(rs):.3f}d", flush=True)
    print(f"  MATCHED (target={min_active}): " + ", ".join(f"{r['condition']}={r['t_cm']:.2f}cm({r['n_active_residuals']})" for r in records_matched), flush=True)

    # Free non-D9 pool before D9_ALL so peak RSS reflects D9_ALL cleanly
    frame_pool.clear()
    d0_frames.clear()
    gc.collect()

    # D9_ALL (memory-safe uint16 for >1000 frames; exact float32 for <=1000 frames)
    if not skip_d9:
        use_u16 = len(f_raw) > 1000
        print(f"  Running D9_ALL ({len(f_raw)} frames, use_u16={use_u16}, workers={d9_workers})...", flush=True)
        t_d9 = time.time()
        d9_frames, d9_stats = extract_dt_frames_by_ids(
            f_raw, lidar_dir, img_dir, max_pts_per_frame=600, max_adj_deg=1.5,
            use_u16=use_u16, n_workers=d9_workers
        )
        d9_prep_s = time.time() - t_d9
        rss_after_ext = get_peak_rss_mb()
        print(f"    extracted {len(d9_frames)}/{len(f_raw)} valid frames in {d9_prep_s:.1f}s (peak RSS={rss_after_ext:.0f} MB)", flush=True)
        rec_d9 = run_single_condition(
            seq, "D9_ALL", "det", f_raw, {}, X_c3, d.xgt, K, deg_m, git_commit,
            d9_prep_s, "cold", n_valid_override=len(d9_frames), use_u16=use_u16,
            dt_frames_override=d9_frames,
            note=f"pool={len(f_raw)},use_u16={use_u16},ang_kept={d9_stats['ang_kept_ratio']}"
        )
        records_det.append(rec_d9)
        print(
            f"  {'D9_ALL':18s}: t={rec_d9['t_cm']:6.2f}cm r={rec_d9['r_deg']:.3f}d | "
            f"n_nom={rec_d9['n_nominated']:4d} n_con={rec_d9['n_contributing']:4d} n_act={rec_d9['n_active_residuals']:7d} | "
            f"ok={str(rec_d9['opt_success']):5s} st={rec_d9['opt_status']} nfev={rec_d9['nfev']:3d} | "
            f"prep={rec_d9['preprocess_s']:.1f}s ref={rec_d9['refine_s']:.1f}s rss={rec_d9['peak_rss_mb']:.0f}MB",
            flush=True,
        )
        d9_frames.clear()
        gc.collect()

    out = {
        "seq": seq,
        "git_commit": git_commit,
        "deg_multi": deg_m,
        "frame_set_counts": {
            "len_d_ids": len(d.ids),
            "n_F_raw": len(f_raw),
            "n_F_surface": len(f_surf),
            "n_F_unused": len(f_unused),
            "n_windows": fsets["n_windows"],
            "part_boundaries": part_b,
            "source": fsets["source"],
        },
        "d1_equals_d0": d1_eq_d0,
        "d5_meta": d5_meta,
        "min_active_d1_d4": int(min_active),
        "elapsed_s": round(time.time() - t_seq0, 2),
        "det_records": records_det,
        "rand_records": records_rand,
        "matched_records": records_matched,
    }
    PER_SEQ_RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(PER_SEQ_RAW_DIR / f"seq_{seq}.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


def aggregate_and_write(seqs: list[str], cfg: dict, git_commit: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_seq_data = {}
    for seq in seqs:
        p = PER_SEQ_RAW_DIR / f"seq_{seq}.json"
        if p.is_file():
            with open(p) as f:
                all_seq_data[seq] = json.load(f)

    def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
        with open(path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            for r in rows:
                row = {}
                for k in fields:
                    v = r.get(k, "")
                    if isinstance(v, (list, dict)):
                        row[k] = json.dumps(v)
                    else:
                        row[k] = v
                wr.writerow(row)

    base_fields = [
        "seq", "condition", "seed", "deg_multi", "solver",
        "n_nominated", "n_valid_frames", "n_contributing",
        "n_active_iter0", "n_active_residuals", "n_in_bounds_iter0",
        "t_cm", "r_deg", "xyz_cm", "delta_t_from_c3_cm", "delta_r_from_c3_deg",
        "med_dt_px", "oob_ratio", "opt_success", "opt_status", "nfev", "opt_optimality",
        "preprocess_s", "refine_s", "total_s", "cold_or_warm", "use_u16", "peak_rss_mb",
        "git_commit", "note",
    ]
    det_rows, rand_rows, matched_rows = [], [], []
    for seq in sorted(all_seq_data.keys()):
        sd = all_seq_data[seq]
        det_rows.extend(sd["det_records"])
        rand_rows.extend(sd["rand_records"])
        matched_rows.extend(sd["matched_records"])

    write_csv(OUT_DIR / "dt_sampling_per_seq.csv", det_rows, base_fields + ["reg_diff_t_cm", "reg_diff_r_deg"])
    write_csv(OUT_DIR / "dt_sampling_random_seeds.csv", rand_rows, base_fields)
    write_csv(OUT_DIR / "dt_sampling_point_matched.csv", matched_rows, base_fields)

    # Aggregate summary JSON
    avail_seqs = sorted(all_seq_data.keys())
    conds_det = ["D0_LEGACY", "D1_UNIFORM_RAW", "D2_SURFACE_USED", "D3_SURFACE_UNUSED", "D4_MIXED", "D5_BOUNDARY", "D7_UNIFORM_48", "D8_UNIFORM_96", "D9_ALL"]
    conds_rand = ["D6_RANDOM", "D10_UNUSED_RANDOM", "D11_USED_RANDOM"]
    conds_match = ["D1_MATCHED", "D2_MATCHED", "D3_MATCHED", "D4_MATCHED"]

    rand_stats_per_seq: dict[str, dict] = {}
    for seq in avail_seqs:
        rand_stats_per_seq[seq] = {}
        for c in conds_rand:
            recs = [r for r in all_seq_data[seq]["rand_records"] if r["condition"] == c]
            if not recs:
                continue
            ts = np.array([r["t_cm"] for r in recs], dtype=float)
            rs = np.array([r["r_deg"] for r in recs], dtype=float)
            rand_stats_per_seq[seq][c] = {
                "n_seeds": len(recs),
                "t_mean_cm": round(float(np.mean(ts)), 4),
                "t_std_cm": round(float(np.std(ts)), 4),
                "t_median_cm": round(float(np.median(ts)), 4),
                "t_min_cm": round(float(np.min(ts)), 4),
                "t_max_cm": round(float(np.max(ts)), 4),
                "r_mean_deg": round(float(np.mean(rs)), 5),
                "r_std_deg": round(float(np.std(rs)), 5),
                "opt_success_rate": round(float(np.mean([r["opt_success"] for r in recs])), 3),
            }

    subset_summary: dict[str, dict] = {}
    for sub_name, sub_seqs in cfg["subsets"].items():
        use = [s for s in sub_seqs if s in all_seq_data]
        if not use:
            continue
        subset_summary[sub_name] = {"seqs": use, "det": {}, "rand_per_seq_mean": {}, "matched": {}}
        for c in conds_det:
            vals = [next((r for r in all_seq_data[s]["det_records"] if r["condition"] == c), None) for s in use]
            if any(v is None for v in vals):
                continue
            ts = np.array([v["t_cm"] for v in vals], dtype=float)
            rs = np.array([v["r_deg"] for v in vals], dtype=float)
            subset_summary[sub_name]["det"][c] = {
                "t_mean_cm": round(float(np.mean(ts)), 3),
                "t_median_cm": round(float(np.median(ts)), 3),
                "r_mean_deg": round(float(np.mean(rs)), 4),
                "lt_5cm": f"{int(np.sum(ts < 5.0))}/{len(use)}",
                "lt_10cm": f"{int(np.sum(ts < 10.0))}/{len(use)}",
                "n_opt_success": int(sum(1 for v in vals if v["opt_success"])),
            }
        for c in conds_rand:
            ts = np.array([rand_stats_per_seq[s][c]["t_mean_cm"] for s in use if c in rand_stats_per_seq[s]], dtype=float)
            t_meds = np.array([rand_stats_per_seq[s][c]["t_median_cm"] for s in use if c in rand_stats_per_seq[s]], dtype=float)
            if len(ts) == len(use):
                subset_summary[sub_name]["rand_per_seq_mean"][c] = {
                    "t_mean_of_means_cm": round(float(np.mean(ts)), 3),
                    "t_median_of_means_cm": round(float(np.median(ts)), 3),
                    "t_mean_of_medians_cm": round(float(np.mean(t_meds)), 3),
                }
        for c in conds_match:
            vals = [next((r for r in all_seq_data[s]["matched_records"] if r["condition"] == c), None) for s in use]
            if any(v is None for v in vals):
                continue
            ts = np.array([v["t_cm"] for v in vals], dtype=float)
            rs = np.array([v["r_deg"] for v in vals], dtype=float)
            subset_summary[sub_name]["matched"][c] = {
                "t_mean_cm": round(float(np.mean(ts)), 3),
                "t_median_cm": round(float(np.median(ts)), 3),
                "r_mean_deg": round(float(np.mean(rs)), 4),
                "lt_5cm": f"{int(np.sum(ts < 5.0))}/{len(use)}",
            }

    # Include full frame lists per seq+cond in summary json
    summary = {
        "study": "EXP-3 DT Sampling Ablation",
        "git_commit": git_commit,
        "seqs_completed": avail_seqs,
        "config_path": str(STUDY_DIR / "configs" / "experiment_config.json"),
        "subset_summary": subset_summary,
        "random_stats_per_seq": rand_stats_per_seq,
        "frame_sets_meta": {s: all_seq_data[s]["frame_set_counts"] for s in avail_seqs},
        "d1_equals_d0": {s: all_seq_data[s]["d1_equals_d0"] for s in avail_seqs},
        "d5_meta": {s: all_seq_data[s]["d5_meta"] for s in avail_seqs},
        "min_active_d1_d4": {s: all_seq_data[s]["min_active_d1_d4"] for s in avail_seqs},
        "regression_d0_vs_frozen": {
            s: {
                "t_cm": r["t_cm"],
                "r_deg": r["r_deg"],
                "reg_diff_t_cm": r.get("reg_diff_t_cm"),
                "reg_diff_r_deg": r.get("reg_diff_r_deg"),
                "opt_success": r["opt_success"],
                "opt_status": r["opt_status"],
                "nfev": r["nfev"],
            }
            for s in avail_seqs
            for r in all_seq_data[s]["det_records"]
            if r["condition"] == "D0_LEGACY"
        },
        "d9_all_stats": {
            s: {
                "n_nominated": r["n_nominated"],
                "n_valid_frames": r["n_valid_frames"],
                "n_contributing": r["n_contributing"],
                "n_active_residuals": r["n_active_residuals"],
                "use_u16": r["use_u16"],
                "preprocess_s": r["preprocess_s"],
                "refine_s": r["refine_s"],
                "total_s": r["total_s"],
                "peak_rss_mb": r["peak_rss_mb"],
                "t_cm": r["t_cm"],
                "r_deg": r["r_deg"],
                "opt_success": r["opt_success"],
                "opt_status": r["opt_status"],
            }
            for s in avail_seqs
            for r in all_seq_data[s]["det_records"]
            if r["condition"] == "D9_ALL"
        },
    }
    with open(OUT_DIR / "dt_sampling_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved EXP-3 outputs -> {OUT_DIR}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=None)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--skip-d9", action="store_true")
    parser.add_argument("--d9-workers", type=int, default=6)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    cfg = load_experiment_config()
    git_commit = get_git_commit()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seqs = args.seqs or (cfg["pilot_seqs"] if args.pilot else cfg["all_seqs"])

    if not args.merge_only:
        for seq in seqs:
            run_seq(seq, cfg, git_commit, skip_d9=args.skip_d9, d9_workers=args.d9_workers)
    aggregate_and_write(cfg["all_seqs"], cfg, git_commit)


if __name__ == "__main__":
    main()
