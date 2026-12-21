#!/usr/bin/env python3
"""Run deterministic GT-free frame selection methods on cached DT & Surface info.

Reads caches produced by ``compute_dt_information.py`` (zero DT maps loaded).
Outputs per-sequence selection plans + overlap/redundancy/observability diagnostics
into:
  - results/complementary_scene_selection_20261221/geometry_selection/
  - results/complementary_scene_selection_20261221/complementary_selection/
  - results/complementary_scene_selection_20261221/robustness/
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

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from spade_calib.selection.complementary_selection import (
    GEOMETRY_FEATURE_NAMES,
    schur_translation_info,
    select_comp_multihypothesis,
    select_g0_edge_count,
    select_g1_geometry_diversity,
    select_g2_dt_dopt,
    select_g3_dt_eopt,
    select_sel_c0_comp_eopt,
    select_sel_c1_comp_dopt,
    select_sel_c2_weak_direction,
    select_sel_c3_comp_unused,
    select_sel_c4_comp_all,
    select_sel_c5_comp_mixed,
)

DEFAULT_CFG = ROOT / "results/complementary_scene_selection_20261221/configs/experiment_config.json"
DEFAULT_CACHE = ROOT / "outputs/complementary_scene_selection_cache"
DEFAULT_OUT = ROOT / "results/complementary_scene_selection_20261221"


def _legacy_d0_fids(n_total: int, budget: int = 24) -> list[int]:
    """Exact replica of ``eval_p1_ablation_all11.extract_dt_frames_angular`` frame IDs."""
    f_start = min(15, n_total // 10)
    f_end = max(f_start + 1, n_total - 15)
    return sorted(set(np.linspace(f_start, f_end, min(budget, f_end - f_start)).round().astype(int).tolist()))


def _temporal_stats(fids: list[int]) -> dict:
    if len(fids) < 2:
        return {"min_gap": None, "median_gap": None, "span": 0, "pct_gap_le_5": 0.0}
    s = np.sort(np.asarray(fids, dtype=np.int32))
    gaps = np.diff(s)
    return {
        "min_gap": int(np.min(gaps)),
        "median_gap": float(np.median(gaps)),
        "span": int(s[-1] - s[0]),
        "pct_gap_le_5": round(float(np.mean(gaps <= 5)), 4),
    }


def _jaccard(a: list[int], b: list[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return float(len(sa & sb) / max(len(sa | sb), 1))


def _summarize_selected(
    fids: list[int],
    fid_to_idx: dict[int, int],
    H_S: np.ndarray,
    H_arr: np.ndarray,
    f_surface_set: set[int],
    alpha: float = 1.0,
) -> dict:
    idxs = [fid_to_idx[f] for f in fids if f in fid_to_idx]
    H_dt_sum = np.sum(H_arr[idxs], axis=0) if idxs else np.zeros((6, 6))
    H_tot = H_S + alpha * H_dt_sum
    _, e_dt, _, c_dt, r_dt, ld_dt = schur_translation_info(H_dt_sum)
    _, e_tot, _, c_tot, r_tot, ld_tot = schur_translation_info(H_tot)
    n_used = sum(1 for f in fids if f in f_surface_set)
    return {
        "n_selected": len(fids),
        "n_in_f_surface": n_used,
        "n_in_f_unused": len(fids) - n_used,
        "frac_f_surface": round(float(n_used / max(len(fids), 1)), 4),
        "temporal": _temporal_stats(fids),
        "dt_only_eig_tm": [round(float(x), 4) for x in e_dt],
        "dt_only_cond_tm": round(float(c_dt), 2) if np.isfinite(c_dt) else None,
        "dt_only_eff_rank": r_dt,
        "dt_only_logdet": round(float(ld_dt), 4),
        "joint_eig_tm": [round(float(x), 4) for x in e_tot],
        "joint_cond_tm": round(float(c_tot), 2) if np.isfinite(c_tot) else None,
        "joint_eff_rank": r_tot,
        "joint_logdet": round(float(ld_tot), 4),
    }


def select_for_seq(seq: str, manifest_entry: dict, budget: int = 24) -> dict:
    t0 = time.time()
    data = np.load(manifest_entry["npz_path"])
    frame_ids = data["frame_ids"].astype(int).tolist()
    valid = data["valid"].astype(bool)
    features = data["features"].astype(np.float64)
    H_A = data["H_A"].astype(np.float64)
    H_B = data["H_B"].astype(np.float64)
    H_geom = data["H_geom"].astype(np.float64)
    H_conf = data["H_conf"].astype(np.float64)
    H_hyps = data["H_hyps"].astype(np.float64)
    H_S = data["H_S"].astype(np.float64)
    H_S_hyps = data["H_S_hyps"].astype(np.float64)
    weak_eigvecs = data["weak_eigvecs"].astype(np.float64)
    f_surface = set(int(x) for x in data["f_surface"].tolist())
    n_matched_sfm = int(manifest_entry["n_matched_sfm"])

    fid_to_idx = {fid: i for i, fid in enumerate(frame_ids)}

    # Build candidate dicts (use ALL valid frames with active DT for main selectors)
    cands = []
    for i, fid in enumerate(frame_ids):
        feats_d = {name: float(features[i, j]) for j, name in enumerate(GEOMETRY_FEATURE_NAMES)}
        cands.append({
            "frame_id": fid,
            "valid": bool(valid[i]),
            "features": feats_d,
            "H_i": H_A[i],
            "H_B": H_B[i],
            "H_geom": H_geom[i],
            "H_conf": H_conf[i],
        })

    # D0_LEGACY uses n_matched_sfm (exact match to eval_p1_ablation_all11.py)
    d0_fids = _legacy_d0_fids(n_matched_sfm, budget=budget)

    # Timed selectors
    plans: dict[str, dict] = {}
    timings: dict[str, float] = {}

    def _run(name: str, fn, h_mat: np.ndarray = H_A, alpha: float = 1.0):
        ts = time.time()
        res = fn()
        dt_s = time.time() - ts
        timings[name] = round(dt_s, 4)
        d = res.to_dict()
        d["select_time_s"] = round(dt_s, 4)
        d["summary"] = _summarize_selected(res.selected_frame_ids, fid_to_idx, H_S, h_mat, f_surface, alpha=alpha)
        plans[name] = d

    # Reference D0_LEGACY
    plans["D0_LEGACY"] = {
        "method": "D0_LEGACY",
        "selected_frame_ids": d0_fids,
        "n_candidates": n_matched_sfm,
        "n_requested": budget,
        "n_selected": len(d0_fids),
        "shortfall": max(0, budget - len(d0_fids)),
        "objective": "uniform linspace over [min(15, N//10), N-15]",
        "fallback_note": "",
        "select_time_s": 0.0,
        "summary": _summarize_selected(d0_fids, fid_to_idx, H_S, H_A, f_surface, alpha=1.0),
    }

    # Geometry-aware baselines (EXP-4)
    _run("G0_EDGE_COUNT", lambda: select_g0_edge_count(cands, budget))
    _run("G1_GEOMETRY_DIVERSITY", lambda: select_g1_geometry_diversity(cands, budget))
    _run("G2_DT_DOPT", lambda: select_g2_dt_dopt(cands, budget, h_key="H_i"))
    _run("G3_DT_EOPT", lambda: select_g3_dt_eopt(cands, budget, h_key="H_i"))

    # Complementary selectors (EXP-5 / EXP-6)
    _run("SEL_C0_COMP_EOPT", lambda: select_sel_c0_comp_eopt(cands, H_S, budget, alpha=1.0, h_key="H_i"))
    _run("SEL_C1_COMP_DOPT", lambda: select_sel_c1_comp_dopt(cands, H_S, budget, alpha=1.0, h_key="H_i"))
    _run("SEL_C2_WEAK_DIRECTION", lambda: select_sel_c2_weak_direction(cands, H_S, weak_eigvecs, budget, alpha=1.0, h_key="H_i"))
    _run("SEL_C3_COMP_UNUSED", lambda: select_sel_c3_comp_unused(cands, H_S, f_surface, budget, alpha=1.0, h_key="H_i"))
    _run("SEL_C4_COMP_ALL", lambda: select_sel_c4_comp_all(cands, H_S, budget, alpha=1.0, h_key="H_i"))
    _run("SEL_C5_COMP_MIXED", lambda: select_sel_c5_comp_mixed(cands, H_S, f_surface, budget, alpha=1.0, h_key="H_i"))

    # Alpha sensitivity & Jacobian B comparison
    for a in (0.1, 10.0):
        _run(
            f"SEL_C0_COMP_EOPT_a{a:g}",
            lambda a=a: select_sel_c0_comp_eopt(cands, H_S, budget, alpha=a, h_key="H_i"),
            alpha=a,
        )
        _run(
            f"SEL_C1_COMP_DOPT_a{a:g}",
            lambda a=a: select_sel_c1_comp_dopt(cands, H_S, budget, alpha=a, h_key="H_i"),
            alpha=a,
        )
    _run("SEL_C0_COMP_EOPT_JACB", lambda: select_sel_c0_comp_eopt(cands, H_S, budget, alpha=1.0, h_key="H_B"), h_mat=H_B)

    # Robustness variants (EXP-7)
    # R0_SINGLE == SEL_C0_COMP_EOPT (nominal X_C3)
    plans["R0_SINGLE"] = {**plans["SEL_C0_COMP_EOPT"], "method": "R0_SINGLE"}
    _run("R1_GEOMETRY_ONLY", lambda: select_sel_c0_comp_eopt(cands, H_S, budget, alpha=1.0, h_key="H_geom"), h_mat=H_geom)
    if H_hyps.shape[1] > 1:
        _run(
            "R2_MULTIHYPOTHESIS",
            lambda: select_comp_multihypothesis(
                frame_ids,
                [H_S_hyps[m] for m in range(H_hyps.shape[1])],
                [H_hyps[:, m] for m in range(H_hyps.shape[1])],
                budget=budget,
                alpha=1.0,
                quantile=0.25,
            ),
        )
    _run("R3_CONFIDENCE", lambda: select_sel_c0_comp_eopt(cands, H_S, budget, alpha=1.0, h_key="H_conf"), h_mat=H_conf)

    # Diagnostic GT-free temporal-NMS ablation (restoring inter-frame independence):
    # min_gap = max(1, n_raw_total // (2 * budget)), proportional to sequence length, zero GT tuning.
    min_gap = max(1, int(manifest_entry["n_raw_total"]) // (2 * budget))
    _run("G0_EDGE_COUNT_NMS", lambda: select_g0_edge_count(cands, budget, min_frame_gap=min_gap))
    _run("G2_DT_DOPT_NMS", lambda: select_g2_dt_dopt(cands, budget, h_key="H_i", min_frame_gap=min_gap))
    _run("G3_DT_EOPT_NMS", lambda: select_g3_dt_eopt(cands, budget, h_key="H_i", min_frame_gap=min_gap))
    _run("SEL_C0_COMP_EOPT_NMS", lambda: select_sel_c0_comp_eopt(cands, H_S, budget, alpha=1.0, h_key="H_i", min_frame_gap=min_gap))
    _run("SEL_C1_COMP_DOPT_NMS", lambda: select_sel_c1_comp_dopt(cands, H_S, budget, alpha=1.0, h_key="H_i", min_frame_gap=min_gap))
    _run("SEL_C2_WEAK_DIR_NMS", lambda: select_sel_c2_weak_direction(cands, H_S, weak_eigvecs, budget, alpha=1.0, h_key="H_i", min_frame_gap=min_gap))
    _run("SEL_C3_COMP_UNUSED_NMS", lambda: select_sel_c3_comp_unused(cands, H_S, f_surface, budget, alpha=1.0, h_key="H_i", min_frame_gap=min_gap))

    # Overlap / Jaccard diagnostics
    c0_fids = plans["SEL_C0_COMP_EOPT"]["selected_frame_ids"]
    jac_vs_c0 = {m: round(_jaccard(c0_fids, p["selected_frame_ids"]), 4) for m, p in plans.items()}
    jac_vs_d0 = {m: round(_jaccard(d0_fids, p["selected_frame_ids"]), 4) for m, p in plans.items()}

    out = {
        "seq": seq,
        "git_commit": manifest_entry["git_commit"],
        "cache_key": manifest_entry["cache_key"],
        "n_candidates": len(frame_ids),
        "n_valid_dt": int(np.sum(valid)),
        "n_f_surface": len(f_surface),
        "n_f_unused": len(frame_ids) - len(set(frame_ids) & f_surface),
        "f_surface_source": manifest_entry["f_surface_source"],
        "surface_info": manifest_entry["surface_info"],
        "total_select_time_s": round(time.time() - t0, 3),
        "jaccard_vs_C0": jac_vs_c0,
        "jaccard_vs_D0": jac_vs_d0,
        "plans": plans,
    }
    print(
        f"[SELECT seq {seq}] {len(plans)} methods in {out['total_select_time_s']:.2f}s | "
        f"J(C0,JacB)={jac_vs_c0.get('SEL_C0_COMP_EOPT_JACB', -1):.2f} "
        f"J(C0,R2)={jac_vs_c0.get('R2_MULTIHYPOTHESIS', -1):.2f} "
        f"J(C0,G2)={jac_vs_c0.get('G2_DT_DOPT', -1):.2f} "
        f"J(C0,D0)={jac_vs_c0.get('D0_LEGACY', -1):.2f}",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["01", "04", "06", "07", "09"])
    parser.add_argument("--cfg", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    with open(args.cfg) as f:
        cfg = json.load(f)
    budget = int(cfg["dt_budget_frames"])

    with open(args.cache_dir / "latest_manifest.json") as f:
        manifest = json.load(f)

    comp_dir = args.out_dir / "complementary_selection"
    comp_dir.mkdir(parents=True, exist_ok=True)
    for seq in args.seqs:
        res = select_for_seq(seq, manifest[seq], budget=budget)
        out_p = comp_dir / f"seq_{seq}_selection_plans.json"
        with open(out_p, "w") as f:
            json.dump(res, f, indent=2)
    print(f"\nSaved selection plans -> {comp_dir}", flush=True)


if __name__ == "__main__":
    main()
