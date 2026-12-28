#!/usr/bin/env python3
"""Unit tests for SPADE-EXP-110 runtime, evaluation, solver, and runner."""
from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp110_common import CONFIG_VERSION, METHODS, empty_match_stats, pack_match_result
from exp110_evaluation import (
    PAIRED_COMPARISONS,
    compute_overall_table,
    compute_paired_comparisons,
    extract_dt6_diag_fields,
)
from exp110_runtime import (
    atomic_write_csv,
    atomic_write_json,
    probe_system_resources,
    read_json_safe,
    recommend_workers,
)
from exp110_solver import run_fixed_state_audit, solve_p2plane_exp110
from run_exp110_all11 import (
    build_bundle_list,
    fixed_ckpt_path,
    is_valid_fixed_checkpoint,
    is_valid_run_checkpoint,
    run_ckpt_path,
    _run_bundle_worker,
)


def test_recommend_workers_bounds():
    assert recommend_workers(16, 64000.0, est_worker_ram_mb=1800.0, max_workers=11) == 11
    assert recommend_workers(6, 64000.0, est_worker_ram_mb=1800.0, max_workers=11) == 5
    # 0.70 * 10000 = 7000; 7000 // 1800 = 3
    assert recommend_workers(16, 10000.0, est_worker_ram_mb=1800.0, max_workers=11) == 3
    # Clamps to at least 1 even under low RAM or 1 core
    assert recommend_workers(1, 64000.0) == 1
    assert recommend_workers(0, 500.0) == 1
    with pytest.raises(ValueError):
        recommend_workers(4, 16000.0, est_worker_ram_mb=0.0)


def test_probe_system_resources():
    res = probe_system_resources(ROOT)
    assert res["phys_cores"] >= 1
    assert res["logical_cores"] >= 1
    assert res["disk_free_gb"] > 0.0
    assert res["self_rss_mb"] > 0.0


def test_atomic_io_and_corrupt_json(tmp_path: Path):
    jp = tmp_path / "sub" / "state.json"
    atomic_write_json(jp, {"a": 1, "b": np.int64(7), "c": np.float64("nan")})
    assert not list((tmp_path / "sub").glob("*.tmp.*"))
    loaded = read_json_safe(jp)
    assert loaded == {"a": 1, "b": 7, "c": None}

    cp = tmp_path / "sub" / "table.csv"
    rows = [{"x": 1, "y": "a"}, {"x": 2, "y": "b", "z": 3.5}]
    atomic_write_csv(cp, rows)
    assert not list((tmp_path / "sub").glob("*.tmp.*"))
    with cp.open("r", encoding="utf-8", newline="") as f:
        parsed = list(csv.DictReader(f))
    assert len(parsed) == 2
    assert parsed[1]["z"] == "3.5"

    bad = tmp_path / "bad.json"
    bad.write_text("{truncated", encoding="utf-8")
    assert read_json_safe(bad) is None
    assert read_json_safe(tmp_path / "missing.json") is None


def test_evaluation_overall_and_paired_comparisons():
    seqs = ("00", "01", "02", "03")
    calib_e2 = []
    # M0 baseline; M1 strictly better by 0.5 cm on 3 seqs and tied within 0.01 on seq 03;
    # M2 worse on 1 seq, better on 3; M3/M4 exact same as M0 except small noise.
    for i, s in enumerate(seqs):
        base_t = 4.0 + i
        base_r = 0.15 + 0.02 * i
        deltas = {
            "M0_LEGACY": (0.0, 0.0, 0),
            "M1_GATE_FIRST": (-0.5 if i < 3 else -0.005, -0.02 if i < 3 else -0.0005, 0),
            "M2_MIN_PERP": (-0.2 if i < 3 else 0.8, 0.0, 1 if i == 3 else 0),
            "M3_FINITE_PATCH": (-0.3, -0.01, 0),
            "M4_OBS_RAY": (-0.4, -0.015, 0),
        }
        for m in METHODS:
            dt, dr, deg = deltas[m]
            calib_e2.append({
                "seq": s,
                "cond": "E2_PGO_WIN",
                "method": m,
                "c3_t_cm": base_t + 2.0 + dt,
                "c3_r_deg": base_r + 0.05 + dr,
                "dt_t_cm": base_t + dt,
                "dt_r_deg": base_r + dr,
                "c3_deg": deg,
            })

    subsets = {"S4": seqs}
    overall = compute_overall_table(calib_e2, subsets=subsets)
    assert len(overall) == len(METHODS)
    m0 = next(r for r in overall if r["method"] == "M0_LEGACY")
    assert m0["n"] == 4
    assert m0["dt_mean_t_cm"] == pytest.approx(5.5, abs=1e-4)
    assert m0["dt_max_t_cm"] == pytest.approx(7.0, abs=1e-4)
    assert m0["lt_5cm"] == 1
    assert m0["lt_10cm"] == 4
    assert m0["lt_02deg"] == 3
    assert m0["joint_ok"] == 1
    assert m0["n_deg"] == 0

    m2 = next(r for r in overall if r["method"] == "M2_MIN_PERP")
    assert m2["n_deg"] == 1

    paired = compute_paired_comparisons(calib_e2, subsets=subsets, n_boot=2000, seed=0)
    assert len(paired) == len(PAIRED_COMPARISONS) * 3
    p_m1_m0_t = next(
        r for r in paired if r["comparison"] == "M1-M0" and r["metric"] == "dt_t_cm"
    )
    assert p_m1_m0_t["n_imp"] == 3
    assert p_m1_m0_t["n_deg"] == 0
    assert p_m1_m0_t["n_tie"] == 1
    assert p_m1_m0_t["best_imp"] == pytest.approx(-0.5, abs=1e-4)
    assert p_m1_m0_t["worst_deg"] == pytest.approx(-0.005, abs=1e-4)
    assert p_m1_m0_t["ci95_lo"] <= p_m1_m0_t["mean"] <= p_m1_m0_t["ci95_hi"]
    assert 0.0 <= p_m1_m0_t["wilcoxon_p"] <= 1.0

    # Deterministic seed check
    paired2 = compute_paired_comparisons(calib_e2, subsets=subsets, n_boot=2000, seed=0)
    assert paired == paired2

    p_m2_m0_t = next(
        r for r in paired if r["comparison"] == "M2-M0" and r["metric"] == "dt_t_cm"
    )
    assert p_m2_m0_t["n_imp"] == 3
    assert p_m2_m0_t["n_deg"] == 1
    assert p_m2_m0_t["worst_deg"] == pytest.approx(0.8, abs=1e-4)

    # Exact tie tolerance on dt_r_deg (0.001 deg)
    p_m1_m0_r = next(
        r for r in paired if r["comparison"] == "M1-M0" and r["metric"] == "dt_r_deg"
    )
    assert p_m1_m0_r["n_imp"] == 3
    assert p_m1_m0_r["n_tie"] == 1

    # DT6 diagnostic mapping
    dt_f = extract_dt6_diag_fields(
        {"n_dt": 1200, "med_dt_px": 1.45, "oob_ratio": 0.02, "opt_success": False, "opt_status": 0}
    )
    assert dt_f == {
        "dt_n": 1200,
        "dt_med_px": 1.45,
        "dt_oob_ratio": 0.02,
        "dt_opt_success": 0,
        "dt_opt_status": 0,
        "dt_hard_discard": 1,
        "dt_nfev": -1,
    }


def test_runner_dry_run_and_lpt_order():
    cmd = [sys.executable, str(ROOT / "scripts/experiments/run_exp110_all11.py"), "--dry-run"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "total_runs=60" in proc.stdout
    task_lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("[") and "method=" in ln]
    assert len(task_lines) == 60
    assert "seq=00 cond=E2_PGO_WIN method=M0_LEGACY" in task_lines[0]
    assert "seq=04 cond=E3_PGO_SEG method=M4_OBS_RAY" in task_lines[-1]

    # Pilot mode: 3 bundles × 5 methods = 15 runs
    pilot_bundles = build_bundle_list(seqs=None, include_04_e3=False, pilot=True)
    assert len(pilot_bundles) == 3
    assert pilot_bundles[0] == ("06", "E2_PGO_WIN")  # LPT: 06 before 04
    assert pilot_bundles[1] == ("04", "E2_PGO_WIN")
    assert pilot_bundles[2] == ("04", "E3_PGO_SEG")


def test_checkpoint_config_hash_invalidation(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    good_hash = "deadbeef01234567"
    bad_hash = "0000000000000000"

    payload = {
        "config_hash": good_hash,
        "config_version": CONFIG_VERSION,
        "seq": "04",
        "cond": "E2_PGO_WIN",
        "method": "M0_LEGACY",
        "calib_row": {"seq": "04", "cond": "E2_PGO_WIN", "method": "M0_LEGACY", "c3_t_cm": 5.0},
        "iter_rows": [],
        "obs_rows": [],
        "corr_rows": [],
        "rt_row": {"seq": "04"},
    }
    rp = run_ckpt_path(ckpt_dir, "04", "E2_PGO_WIN", "M0_LEGACY")
    atomic_write_json(rp, payload)
    loaded = read_json_safe(rp)
    assert is_valid_run_checkpoint(loaded, good_hash, CONFIG_VERSION)
    assert not is_valid_run_checkpoint(loaded, bad_hash, CONFIG_VERSION)
    assert not is_valid_run_checkpoint(loaded, good_hash, "other_version")

    fpayload = {
        "config_hash": good_hash,
        "config_version": CONFIG_VERSION,
        "seq": "04",
        "cond": "E2_PGO_WIN",
        "methods": list(METHODS),
        "fixed_rows": [],
        "seq04_group_rows": [],
    }
    fp = fixed_ckpt_path(ckpt_dir, "04", "E2_PGO_WIN")
    atomic_write_json(fp, fpayload)
    floaded = read_json_safe(fp)
    assert is_valid_fixed_checkpoint(floaded, good_hash, METHODS, CONFIG_VERSION)
    assert not is_valid_fixed_checkpoint(floaded, bad_hash, METHODS, CONFIG_VERSION)
    assert not is_valid_fixed_checkpoint(floaded, good_hash, ("M0_LEGACY", "UNKNOWN"), CONFIG_VERSION)

    # Matching hash -> fast resume returns cached payload WITHOUT calling load_sequence_bundle
    res = _run_bundle_worker({
        "seq": "04",
        "cond": "E2_PGO_WIN",
        "methods": ["M0_LEGACY"],
        "config_hash": good_hash,
        "config_version": CONFIG_VERSION,
        "ckpt_dir": str(ckpt_dir),
        "resume": True,
        "overwrite": False,
        "skip_fixed_state": False,
        "assert_m0_reg": False,
        "exp106_ref": None,
    })
    assert res["from_cache_methods"] == ["M0_LEGACY"]
    assert res["runs"][0]["calib_row"]["c3_t_cm"] == 5.0


def _make_stub_matcher(pick_first: bool = True):
    def _stub(item, X, *, it, rad, mp_g, mp_w, is_fine, use_m3, cand=None):
        n_pts = int(cand["n_pts"])
        st = empty_match_stats(n_pts)
        cv = cand["c_valid"]
        has_v = np.any(cv, axis=1)
        st["n_in_rad"] = int(np.sum(np.any(cand["valid_cand"], axis=1)))
        st["n_ang_ok"] = int(np.sum(np.any(cand["ang_ok"], axis=1)))
        st["n_valid_any"] = int(np.sum(has_v))
        st["n_pre_m3"] = st["n_valid_any"]
        sel_pts = np.flatnonzero(has_v).astype(np.int64)
        if len(sel_pts) == 0:
            return pack_match_result(
                item, cand, sel_pts, np.empty(0, dtype=np.int32),
                keep_mask=np.empty(0, dtype=bool), use_m3=False, stats=st,
            )
        if pick_first:
            sel_rank = np.argmax(cv[sel_pts], axis=1).astype(np.int32)
        else:
            pm = np.where(cv[sel_pts], cand["perp_all"][sel_pts], np.inf)
            sel_rank = np.argmin(pm, axis=1).astype(np.int32)
        return pack_match_result(
            item, cand, sel_pts, sel_rank,
            keep_mask=np.ones(len(sel_pts), dtype=bool), use_m3=False, stats=st,
        )
    return _stub


def test_solver_and_fixed_state_with_mock_registry():
    rng = np.random.default_rng(42)
    # Construct 3 orthogonal planes (Ground + Wall_X + Wall_Y) with 12 points each
    plane_c = np.array([
        [0.0, 0.0, 0.0],
        [5.0, 0.0, 1.0],
        [0.0, 5.0, 1.0],
    ], dtype=np.float64)
    plane_n = np.array([
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ], dtype=np.float64)
    plane_grp = np.array([0, 1, 2], dtype=np.int64)

    pts, nms, pids = [], [], []
    pid = 1
    for j in range(3):
        for _ in range(12):
            off = rng.uniform(-0.8, 0.8, size=3)
            off -= np.dot(off, plane_n[j]) * plane_n[j]
            pts.append(plane_c[j] + off)
            nms.append(plane_n[j])
            pids.append(pid)
            pid += 1
    pts_a = np.asarray(pts, dtype=np.float64)
    nms_a = np.asarray(nms, dtype=np.float64)
    pids_a = np.asarray(pids, dtype=np.int64)

    item = {
        "seg": 0,
        "anchor_frame": 10,
        "plane_c": plane_c,
        "plane_n": plane_n,
        "plane_grp": plane_grp,
        "tree": cKDTree(plane_c),
        "sfm_c": pts_a,
        "sfm_n": nms_a,
        "sfm_has_n": np.ones(len(pts_a), dtype=bool),
        "sfm_pid": pids_a,
    }
    cl_per_win = [np.array([0, 1, 2], dtype=np.int64)]
    X_gt = np.eye(4, dtype=np.float64)
    X_init = np.eye(4, dtype=np.float64)
    X_init[:3, 3] = np.array([0.05, -0.04, 0.03])

    stub_reg = {m: _make_stub_matcher(pick_first=(i % 2 == 0)) for i, m in enumerate(METHODS)}
    X_fin, diag = solve_p2plane_exp110(
        X_init, [item], cl_per_win, method="M0_LEGACY", X_gt=X_gt, matcher_registry=stub_reg
    )
    assert X_fin.shape == (4, 4)
    assert len(diag["iter_trace"]) == 6
    assert len(diag["obs_summary"]) == 6
    assert len(diag["corr_per_iter"]) == 6
    assert np.linalg.norm(X_fin[:3, 3] - X_gt[:3, 3]) < np.linalg.norm(X_init[:3, 3] - X_gt[:3, 3])

    # Fixed-state audit including Seq 04 E3 4 legacy groups
    z107_e3 = {
        "it0_X_before": X_init,
        "it1_X_before": X_init,
        "it0_win_idx": np.zeros(4, dtype=np.int64),
        "it0_pid": pids_a[12:16],
        "it0_G_id": np.ones(4, dtype=np.int64),
        "it1_win_idx": np.zeros(4, dtype=np.int64),
        "it1_pid": pids_a[12:16],
        "it1_G_id": np.ones(4, dtype=np.int64),
        "it1_cid": np.array([7, 7, 63, 63], dtype=np.int64),
    }
    z107_e2 = {
        "it0_win_idx": np.zeros(2, dtype=np.int64),
        "it0_pid": pids_a[12:14],
        "it0_G_id": np.ones(2, dtype=np.int64),
    }
    fixed_rows, grp_rows = run_fixed_state_audit(
        "04",
        "E3_PGO_SEG",
        [item],
        cl_per_win,
        z107_e3,
        X_gt,
        iters=(0, 1),
        z107_e2=z107_e2,
        matcher_registry=stub_reg,
    )
    assert len(fixed_rows) == 2 * len(METHODS)
    assert len(grp_rows) == 4 * len(METHODS)
    gnames = {r["group"] for r in grp_rows}
    assert gnames == {
        "E2∩E3_shared_WallX_it0",
        "E3_only_new_WallX_it0",
        "E3_it1_WallX_cid7",
        "E3_it1_WallX_cid63",
    }
