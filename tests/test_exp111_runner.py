#!/usr/bin/env python3
"""Standalone unit tests for SPADE-EXP-111 evaluation helpers and parallel runner."""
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
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import exp111_common as c111
import exp111_evaluation as ev111
import run_exp111_all11 as r111


def _make_fake_bundle(seq: str = "04", cond: str = "E2_PGO_WIN") -> dict[str, Any]:
    X_gt = np.eye(4, dtype=np.float64)
    X_he = np.eye(4, dtype=np.float64)
    X_he[:3, 3] = np.array([0.20, 0.0, 0.0])
    X_pre = np.eye(4, dtype=np.float64)
    X_pre[:3, 3] = np.array([0.10, 0.0, 0.0])
    K_dt = np.array([[500.0, 0.0, 50.0], [0.0, 500.0, 50.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dt_map = np.full((100, 100), 2.5, dtype=np.float32)
    pts = np.array([[0.0, 0.0, 10.0], [0.5, -0.2, 12.0], [-0.4, 0.3, 8.0]], dtype=np.float64)
    return {
        "seq": seq,
        "cond": cond,
        "n_clusters": 12,
        "X_gt": X_gt,
        "X_he": X_he,
        "X_pre": X_pre,
        "active": [object(), object()],
        "cl_per_win": [np.array([0, 1]), np.array([0, 2])],
        "K_dt": K_dt,
        "dt_frames": [{"frame": 10, "pts": pts, "dt": dt_map, "W": 100, "H": 100}],
    }


def _install_fake_solver_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    solve_fn: Any,
    dt_fn: Any | None = None,
    bundle_fn: Any | None = None,
) -> None:
    fake_solver_mod = types.ModuleType("exp111_robust_solver")
    fake_solver_mod.solve_p2plane_robust = solve_fn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "exp111_robust_solver", fake_solver_mod)

    if bundle_fn is not None:
        monkeypatch.setattr(c111, "load_exp111_bundle", bundle_fn)

    fake_eval_mod = types.ModuleType("eval_p1_ablation_all11")

    def _pack_eval(Xm: np.ndarray, xgt: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        diff_t = Xm[:3, 3] - xgt[:3, 3]
        t_cm = float(np.linalg.norm(diff_t) * 100.0)
        dR = Xm[:3, :3] @ xgt[:3, :3].T
        r_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(dR).as_rotvec())))
        out = {
            "t_cm": round(t_cm, 2),
            "r_deg": round(r_deg, 3),
            "xyz_cm": [round(float(v * 100.0), 2) for v in diff_t],
            "T_camera_lidar": Xm.tolist(),
        }
        if extra:
            out.update(extra)
        return out

    def _default_dt(
        X_init: np.ndarray,
        dt_frames: list[dict[str, Any]],
        K: np.ndarray,
        *,
        rot_prior_deg: float | None = None,
        oob_penalty: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        X_out = X_init.copy()
        X_out[:3, 3] = X_init[:3, 3] + np.array([0.01, 0.0, 0.0])
        return X_out, {
            "n_dt": 120,
            "med_dt_px": 1.75,
            "oob_ratio": 0.02,
            "opt_success": True,
            "opt_status": 2,
        }

    fake_eval_mod.pack_eval = _pack_eval  # type: ignore[attr-defined]
    fake_eval_mod.solve_dt_refine_v2 = dt_fn if dt_fn is not None else _default_dt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "eval_p1_ablation_all11", fake_eval_mod)


def _make_fake_c3_res(
    *,
    n_total: int = 2087,
    degenerate: bool = False,
    pid_sets: dict[int, set[tuple[int, int]]] | None = None,
) -> dict[str, Any]:
    if pid_sets is None:
        pid_sets = {it: {(0, k) for k in range(10)} for it in range(6)}
    return {
        "c3_diag": {
            "status": "GEOMETRIC_DEGENERACY" if degenerate else "SUCCESS",
            "iteration": 5,
            "n_total": n_total,
            "obs_dim": 3,
            "degenerate": degenerate,
            "used_6dof": True,
            "opt_success": not degenerate,
        },
        "iter_trace": [
            {"iter": it, "stage": "coarse" if it < 3 else "fine", "cost_before": 1.0, "cost_after": 0.5}
            for it in range(6)
        ],
        "obs_summary": [{"iter": it, "obs_dim": 3, "degenerate": int(degenerate)} for it in range(6)],
        "pid_sets": pid_sets,
        "t_cand_search_s": 0.01,
        "t_match_select_s": 0.02,
        "t_opt_solve_s": 0.03,
    }


def test_dry_run_default_and_pilot() -> None:
    script = str(ROOT / "scripts/experiments/run_exp111_all11.py")

    p_def = subprocess.run([sys.executable, script, "--dry-run"], capture_output=True, text=True, check=True)
    assert p_def.returncode == 0
    assert "bundles=13 methods=5 total_runs=65" in p_def.stdout
    task_lines = [ln for ln in p_def.stdout.splitlines() if ln.strip().startswith("[") and "seq=" in ln]
    assert len(task_lines) == 65

    # Check exact LPT bundle order
    seen_bundles: list[tuple[str, str, str]] = []
    for ln in task_lines:
        parts = dict(tok.split("=", 1) for tok in ln.split() if "=" in tok)
        b = (parts["seq"], parts["cond"], parts["matcher"])
        if not seen_bundles or seen_bundles[-1] != b:
            seen_bundles.append(b)
    expected_default = [(s, "E2_PGO_WIN", "M0_LEGACY") for s in c111.LPT_SEQ_ORDER] + [
        ("04", "E2_PGO_WIN", "M3_FINITE_PATCH"),
        ("04", "E3_PGO_SEG", "M0_LEGACY"),
    ]
    assert seen_bundles == expected_default

    p_pil = subprocess.run([sys.executable, script, "--pilot", "--dry-run"], capture_output=True, text=True, check=True)
    assert p_pil.returncode == 0
    assert "bundles=7 methods=5 total_runs=35" in p_pil.stdout
    pil_lines = [ln for ln in p_pil.stdout.splitlines() if ln.strip().startswith("[") and "seq=" in ln]
    assert len(pil_lines) == 35


def test_compute_overall_table_string_deg_and_metrics() -> None:
    # Mimic CSV DictReader strings where bool("0") would wrongly be True!
    calib = [
        {"seq": "00", "method": "R0_BASELINE", "c3_t_cm": "4.0", "c3_r_deg": "0.10", "dt_t_cm": "2.0", "dt_r_deg": "0.05", "c3_deg": "0"},
        {"seq": "01", "method": "R0_BASELINE", "c3_t_cm": "8.0", "c3_r_deg": "0.30", "dt_t_cm": "6.0", "dt_r_deg": "0.25", "c3_deg": "0"},
        {"seq": "02", "method": "R0_BASELINE", "c3_t_cm": "12.0", "c3_r_deg": "0.15", "dt_t_cm": "11.0", "dt_r_deg": "0.10", "c3_deg": "0"},
    ]
    subsets = {"Sub3": ("00", "01", "02")}
    rows = ev111.compute_overall_table(calib, subsets=subsets, methods=("R0_BASELINE",))
    assert len(rows) == 1
    r = rows[0]
    assert r["n"] == 3
    assert r["n_deg"] == 0  # critical: NOT 3 from bool("0")!

    # c3 exact checks
    assert r["c3_mean_t_cm"] == pytest.approx(8.0)
    assert r["c3_med_t_cm"] == pytest.approx(8.0)
    assert r["c3_rmse_t_cm"] == pytest.approx(np.sqrt((16.0 + 64.0 + 144.0) / 3.0), abs=1e-4)
    assert r["c3_max_t_cm"] == pytest.approx(12.0)
    assert r["c3_mean_r_deg"] == pytest.approx((0.10 + 0.30 + 0.15) / 3.0, abs=1e-4)
    assert r["c3_med_r_deg"] == pytest.approx(0.15)
    assert r["c3_lt_5cm"] == 1
    assert r["c3_lt_10cm"] == 2
    assert r["c3_lt_02deg"] == 2
    assert r["c3_joint_ok"] == 1

    # dt6 exact checks
    assert r["dt_mean_t_cm"] == pytest.approx((2.0 + 6.0 + 11.0) / 3.0, abs=1e-4)
    assert r["dt_med_t_cm"] == pytest.approx(6.0)
    assert r["dt_rmse_t_cm"] == pytest.approx(np.sqrt((4.0 + 36.0 + 121.0) / 3.0), abs=1e-4)
    assert r["dt_max_t_cm"] == pytest.approx(11.0)
    assert r["dt_mean_r_deg"] == pytest.approx((0.05 + 0.25 + 0.10) / 3.0, abs=1e-4)
    assert r["dt_med_r_deg"] == pytest.approx(0.10)
    assert r["dt_lt_5cm"] == 1
    assert r["dt_lt_10cm"] == 2
    assert r["dt_lt_02deg"] == 2
    assert r["dt_joint_ok"] == 1

    # Also test "1" string and mixed bool/int/float strings
    calib[1]["c3_deg"] = "1"
    calib[2]["c3_deg"] = "0.0"
    rows2 = ev111.compute_overall_table(calib, subsets=subsets, methods=("R0_BASELINE",))
    assert rows2[0]["n_deg"] == 1


def test_compute_paired_comparisons_exact_and_loso() -> None:
    seqs = ("00", "01", "02", "03")
    # Deltas (R1 - R0):
    #   c3_t_cm:  [-1.0, -0.005 (tie), +0.5 (deg), -5.5 (imp)]  -> mean=-1.5, most influential='03'
    #   dt_t_cm:  [-0.2,  0.000 (tie), -0.3,       -0.4]
    #   dt_r_deg: [-0.01, -0.0005(tie), +0.02,     -0.03]
    r0_c3 = [10.0, 10.0, 10.0, 10.0]
    r1_c3 = [9.0, 9.995, 10.5, 4.5]
    r0_dt = [5.0, 5.0, 5.0, 5.0]
    r1_dt = [4.8, 5.0, 4.7, 4.6]
    r0_rr = [0.10, 0.10, 0.10, 0.10]
    r1_rr = [0.09, 0.0995, 0.12, 0.07]

    calib: list[dict[str, Any]] = []
    for i, s in enumerate(seqs):
        calib.append({"seq": s, "method": "R0_BASELINE", "c3_t_cm": r0_c3[i], "dt_t_cm": r0_dt[i], "dt_r_deg": r0_rr[i]})
        calib.append({"seq": s, "method": "R1_CAUCHY_C2F", "c3_t_cm": r1_c3[i], "dt_t_cm": r1_dt[i], "dt_r_deg": r1_rr[i]})

    out = ev111.compute_paired_comparisons(
        calib,
        subsets={"S4": seqs},
        n_boot=2000,
        seed=42,
        comparisons=(("R1-R0", "R1_CAUCHY_C2F", "R0_BASELINE"),),
    )
    by_m = {r["metric"]: r for r in out}

    c3 = by_m["c3_t_cm"]
    ds_c3 = np.array([-1.0, -0.005, 0.5, -5.5])
    rng = np.random.default_rng(42)
    b_idx = rng.integers(0, len(ds_c3), size=(2000, len(ds_c3)))
    exp_lo, exp_hi = np.percentile(np.mean(ds_c3[b_idx], axis=1), [2.5, 97.5])
    exp_p = float(wilcoxon(ds_c3).pvalue)

    assert c3["n"] == 4
    assert c3["mean"] == pytest.approx(float(np.mean(ds_c3)), abs=1e-4)
    assert c3["median"] == pytest.approx(float(np.median(ds_c3)), abs=1e-4)
    assert c3["ci95_lo"] == pytest.approx(float(exp_lo), abs=1e-4)
    assert c3["ci95_hi"] == pytest.approx(float(exp_hi), abs=1e-4)
    assert c3["wilcoxon_p"] == pytest.approx(exp_p, abs=1e-6)
    assert c3["n_imp"] == 2
    assert c3["n_deg"] == 1
    assert c3["n_tie"] == 1
    assert c3["worst_deg"] == pytest.approx(0.5)
    assert c3["best_imp"] == pytest.approx(-5.5)
    # LOSO means dropping 00, 01, 02, 03:
    #   drop 00: (-0.005 + 0.5 - 5.5) / 3 = -1.6683
    #   drop 01: (-1.0 + 0.5 - 5.5) / 3   = -2.0000
    #   drop 02: (-1.0 - 0.005 - 5.5) / 3 = -2.1683
    #   drop 03: (-1.0 - 0.005 + 0.5) / 3 = -0.1683
    assert c3["loso_min_mean"] == pytest.approx(-2.1683, abs=1e-4)
    assert c3["loso_max_mean"] == pytest.approx(-0.1683, abs=1e-4)
    assert c3["loso_most_influential_seq"] == "03"

    rr = by_m["dt_r_deg"]
    assert rr["tie_tol"] == pytest.approx(0.001)
    assert rr["n_imp"] == 2
    assert rr["n_deg"] == 1
    assert rr["n_tie"] == 1

    # Single-sequence LOSO edge case
    out1 = ev111.compute_paired_comparisons(
        calib[:2],
        subsets={"S1": ("00",)},
        n_boot=200,
        seed=0,
        comparisons=(("R1-R0", "R1_CAUCHY_C2F", "R0_BASELINE"),),
    )
    assert np.isnan(out1[0]["loso_min_mean"])
    assert np.isnan(out1[0]["loso_max_mean"])
    assert out1[0]["loso_most_influential_seq"] == ""


def test_checkpoint_validation_resume_and_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_solve(X_pre: np.ndarray, active: Any, cl_per_win: Any, *, robust_method: str, matcher: str) -> Any:
        calls.append(robust_method)
        X_out = X_pre.copy()
        X_out[:3, 3] = np.array([0.05, 0.0, 0.0])
        return X_out, _make_fake_c3_res()

    _install_fake_solver_modules(monkeypatch, solve_fn=fake_solve, bundle_fn=lambda s, c, m, attach_dt=True: _make_fake_bundle(s, c))

    ckpt_dir = tmp_path / "ckpt"
    cfg_hash = c111.get_config_hash()
    spec = {
        "seq": "03",
        "cond": "E2_PGO_WIN",
        "matcher": "M0_LEGACY",
        "methods": ["R0_BASELINE", "R1_CAUCHY_C2F"],
        "config_hash": cfg_hash,
        "config_version": c111.CONFIG_VERSION,
        "ckpt_dir": str(ckpt_dir),
        "resume": True,
        "overwrite": False,
        "assert_r0_reg": False,
    }

    # 1. Cold run populates checkpoints
    res1 = r111._run_bundle_worker(spec)
    assert calls == ["R0_BASELINE", "R1_CAUCHY_C2F"]
    assert res1["from_cache_methods"] == []
    cp0 = r111.run_ckpt_path(ckpt_dir, "03", "E2_PGO_WIN", "M0_LEGACY", "R0_BASELINE")
    assert cp0.is_file()

    # 2. Resume hits cache with zero solver calls
    calls.clear()
    res2 = r111._run_bundle_worker(spec)
    assert calls == []
    assert set(res2["from_cache_methods"]) == {"R0_BASELINE", "R1_CAUCHY_C2F"}

    # 3. Invalid config_hash triggers recompute only for invalidated checkpoint
    d0 = json.loads(cp0.read_text(encoding="utf-8"))
    d0["config_hash"] = "deadbeef00000000"
    cp0.write_text(json.dumps(d0), encoding="utf-8")
    assert not r111.is_valid_run_checkpoint(d0, cfg_hash, c111.CONFIG_VERSION)
    calls.clear()
    res3 = r111._run_bundle_worker(spec)
    assert calls == ["R0_BASELINE"]
    assert res3["from_cache_methods"] == ["R1_CAUCHY_C2F"]

    # 4. Invalid config_version invalidates checkpoint
    d0_v = json.loads(cp0.read_text(encoding="utf-8"))
    d0_v["config_version"] = "exp111_old"
    cp0.write_text(json.dumps(d0_v), encoding="utf-8")
    assert not r111.is_valid_run_checkpoint(d0_v, cfg_hash, c111.CONFIG_VERSION)
    calls.clear()
    r111._run_bundle_worker(spec)
    assert calls == ["R0_BASELINE"]

    # 5. Corrupt JSON triggers recompute
    cp0.write_text("{corrupt", encoding="utf-8")
    calls.clear()
    r111._run_bundle_worker(spec)
    assert calls == ["R0_BASELINE"]

    # 6. --overwrite ignores valid checkpoints
    calls.clear()
    spec_ow = {**spec, "overwrite": True}
    res6 = r111._run_bundle_worker(spec_ow)
    assert calls == ["R0_BASELINE", "R1_CAUCHY_C2F"]
    assert res6["from_cache_methods"] == []


def test_gt_free_contract_fresh_xpre_pid_overlap_and_regression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_calls: list[dict[str, Any]] = []
    # Ref for ("04", "E2_PGO_WIN", "M0_LEGACY"): c3_t_cm=15.68, dt_t_cm=1.52, c3_n_final=2087, c3_deg=0
    bundle = _make_fake_bundle("04", "E2_PGO_WIN")
    x_pre_orig = bundle["X_pre"].copy()

    def fake_solve(*args: Any, **kwargs: Any) -> Any:
        # Assert GT is NEVER passed in args or kwargs!
        assert len(args) == 3, f"Expected 3 positional args (X_pre, active, cl_per_win), got {len(args)}"
        assert "X_gt" not in kwargs and "x_gt" not in kwargs
        X_in = args[0]
        np.testing.assert_allclose(X_in, x_pre_orig)
        # Mutate X_in intentionally to verify worker passes a fresh copy each method
        X_in[:3, 3] += 999.0

        m = kwargs["robust_method"]
        seen_calls.append({"method": m, "matcher": kwargs["matcher"], "kwargs_keys": sorted(kwargs.keys())})
        X_out = np.eye(4, dtype=np.float64)
        X_out[:3, 3] = np.array([0.1568, 0.0, 0.0])  # exact 15.68 cm
        if m == "R0_BASELINE":
            pids = {it: {(0, k) for k in range(4)} for it in range(6)}  # 0,1,2,3
        else:
            pids = {it: {(0, k) for k in (2, 3, 4, 5)} for it in range(6)}  # overlap=2, union=6
        return X_out, _make_fake_c3_res(n_total=2087, degenerate=False, pid_sets=pids)

    def fake_dt(X_init: np.ndarray, dt_frames: Any, K: Any, *, rot_prior_deg: Any = None, oob_penalty: bool = False) -> Any:
        X_out = np.eye(4, dtype=np.float64)
        X_out[:3, 3] = np.array([0.0152, 0.0, 0.0])  # exact 1.52 cm
        return X_out, {"n_dt": 88, "med_dt_px": 1.25, "oob_ratio": 0.01, "opt_success": True, "opt_status": 1}

    _install_fake_solver_modules(monkeypatch, solve_fn=fake_solve, dt_fn=fake_dt, bundle_fn=lambda s, c, m, attach_dt=True: bundle)

    spec = {
        "seq": "04",
        "cond": "E2_PGO_WIN",
        "matcher": "M0_LEGACY",
        "methods": ["R1_CAUCHY_C2F", "R0_BASELINE"],  # intentionally R1 before R0 in request order
        "config_hash": c111.get_config_hash(),
        "config_version": c111.CONFIG_VERSION,
        "ckpt_dir": str(tmp_path / "ckpt"),
        "resume": False,
        "overwrite": True,
        "assert_r0_reg": True,
    }
    res = r111._run_bundle_worker(spec)
    # R0 ran first internally so pid_overlap works, while output preserves requested order
    assert [c["method"] for c in seen_calls] == ["R0_BASELINE", "R1_CAUCHY_C2F"]
    assert [r["method"] for r in res["runs"]] == ["R1_CAUCHY_C2F", "R0_BASELINE"]
    for c in seen_calls:
        assert c["kwargs_keys"] == ["matcher", "robust_method"]

    r1_run, r0_run = res["runs"]
    assert r0_run["calib_row"]["r0_d_c3_cm"] == pytest.approx(0.0)
    assert r0_run["calib_row"]["r0_d_dt_cm"] == pytest.approx(0.0)
    assert r0_run["calib_row"]["r0_n_match"] == 1
    assert r0_run["calib_row"]["r0_deg_match"] == 1
    assert r0_run["calib_row"]["dt_nfev"] == -1
    assert r0_run["calib_row"]["dt_hard_discard"] == 0
    assert r0_run["calib_row"]["dt_opt_ok"] == 1

    # Overlap check on R1 vs R0: intersection=2, |R0|=4 -> 0.5, union=6 -> 0.33333
    for ir in r1_run["iter_rows"]:
        assert ir["pid_overlap_r0_cnt"] == 2
        assert ir["pid_overlap_r0_frac"] == pytest.approx(0.5)
        assert ir["pid_jaccard_r0"] == pytest.approx(2.0 / 6.0, abs=1e-5)

    # Regression failure assertion when c3_n_final mismatches
    with pytest.raises(AssertionError, match="REGRESSION FAIL"):
        r111._check_r0_regression(
            seq="04",
            cond="E2_PGO_WIN",
            matcher="M0_LEGACY",
            method="R0_BASELINE",
            c3_t_cm=15.68,
            dt_t_cm=1.52,
            c3_n_final=999,
            c3_deg=0,
            assert_reg=True,
        )


def test_compute_dt_init_median_px_readonly_and_pack_dt_audit() -> None:
    # Build exact linear DT map: dt[y, x] = x (so bilinear interpolation at (u, v) equals u)
    H, W = 60, 80
    dt_map = np.tile(np.arange(W, dtype=np.float32)[None, :], (H, 1))
    # Points with z >= 2.0 and u in {4.0, 10.0, 20.0 (gated out > 15)}, plus z = 1.0 (depth rejected)
    K_dt = np.array([[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts = np.array([
        [0.4, 1.0, 10.0],   # u = 4.0,  v = 10.0 -> d = 4.0 (kept)
        [1.0, 1.0, 10.0],   # u = 10.0, v = 10.0 -> d = 10.0 (kept)
        [2.0, 1.0, 10.0],   # u = 20.0, v = 10.0 -> d = 20.0 (gated > 15)
        [0.5, 0.5, 1.0],    # z = 1.0 < 2.0 (rejected)
        [0.01, 1.0, 10.0],  # u = 0.1 < 2.0 (border rejected)
    ], dtype=np.float64)
    X_c3 = np.eye(4, dtype=np.float64)

    # Mark arrays strictly read-only to guarantee zero mutation
    X_c3.setflags(write=False)
    K_dt.setflags(write=False)
    pts.setflags(write=False)
    dt_map.setflags(write=False)
    dt_frames = [{"frame": 0, "pts": pts, "dt": dt_map, "W": W, "H": H}]

    med = ev111.compute_dt_init_median_px(X_c3, dt_frames, K_dt, dt_gate_px=15.0)
    assert med == pytest.approx(7.0, abs=1e-4)  # median([4.0, 10.0])

    # Empty surviving points returns NaN
    med_empty = ev111.compute_dt_init_median_px(X_c3, dt_frames, K_dt, dt_gate_px=1.0)
    assert np.isnan(med_empty)

    # pack_dt_audit exact math
    X_dt = np.eye(4, dtype=np.float64)
    X_dt[:3, :3] = Rotation.from_rotvec(np.array([0.0, 0.0, np.deg2rad(0.5)])).as_matrix()
    X_dt[:3, 3] = np.array([0.03, 0.04, 0.0])  # 5.0 cm
    audit = ev111.pack_dt_audit(
        X_c3,
        X_dt,
        {"n_dt": 200, "med_dt_px": 2.34, "oob_ratio": 0.05, "opt_success": False, "opt_status": 0},
        med,
    )
    assert audit["dt_t_update_cm"] == pytest.approx(5.0, abs=1e-4)
    assert audit["dt_r_update_deg"] == pytest.approx(0.5, abs=1e-4)
    assert audit["dt_init_med_px"] == pytest.approx(7.0, abs=1e-4)
    assert audit["dt_final_med_px"] == pytest.approx(2.34, abs=1e-4)
    assert audit["dt_opt_status"] == 0
    assert audit["dt_opt_ok"] == 0
    assert audit["dt_hard_discard"] == 1
    assert audit["dt_oob_ratio"] == pytest.approx(0.05, abs=1e-4)
    assert audit["dt_n_pts"] == 200
    assert audit["dt_nfev"] == -1


def test_main_merge_outputs_and_no_m3_double_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(r111, "OUT_DIR", out_dir)
    monkeypatch.setattr(r111, "CACHE_DIR", cache_dir)
    # Use small subset of bundles (including all 3 stress bundles) via PILOT_BUNDLES override
    monkeypatch.setattr(
        r111,
        "PILOT_BUNDLES",
        (
            ("04", "E2_PGO_WIN", "M0_LEGACY"),
            ("04", "E2_PGO_WIN", "M3_FINITE_PATCH"),
            ("04", "E3_PGO_SEG", "M0_LEGACY"),
        ),
    )

    def fake_solve(X_pre: np.ndarray, active: Any, cl_per_win: Any, *, robust_method: str, matcher: str) -> Any:
        X_out = np.eye(4, dtype=np.float64)
        if matcher == "M0_LEGACY":
            X_out[:3, 3] = np.array([0.1568, 0.0, 0.0])
            n_tot = 2087
        else:
            X_out[:3, 3] = np.array([0.4643, 0.0, 0.0])
            n_tot = 2065
        return X_out, _make_fake_c3_res(n_total=n_tot)

    def fake_dt(X_init: np.ndarray, dt_frames: Any, K: Any, *, rot_prior_deg: Any = None, oob_penalty: bool = False) -> Any:
        X_out = np.eye(4, dtype=np.float64)
        tx_cm = float(X_init[0, 3]) * 100.0
        if abs(tx_cm - 15.68) < 0.01:
            X_out[:3, 3] = np.array([0.0152, 0.0, 0.0])
        elif abs(tx_cm - 46.43) < 0.01:
            X_out[:3, 3] = np.array([0.4304, 0.0, 0.0])
        else:
            X_out[:3, 3] = np.array([0.3391, 0.0, 0.0])
        return X_out, {"n_dt": 100, "med_dt_px": 1.5, "oob_ratio": 0.0, "opt_success": True, "opt_status": 2}

    def fake_bundle(seq: str, cond: str, matcher: str, attach_dt: bool = True) -> dict[str, Any]:
        return _make_fake_bundle(seq, cond)

    _install_fake_solver_modules(monkeypatch, solve_fn=fake_solve, dt_fn=fake_dt, bundle_fn=fake_bundle)

    # Disable pilot assert just for synthetic E3 tx (since fake_solve keys off matcher only)
    orig_check = r111._check_r0_regression
    monkeypatch.setattr(
        r111,
        "_check_r0_regression",
        lambda **kw: orig_check(**{**kw, "assert_reg": False}),
    )

    rc = r111.main(["--pilot", "--workers", "1"])
    assert rc == 0

    for fname in (
        "calibration_per_condition.csv",
        "iteration_trace.csv",
        "stress_test.csv",
        "paired_comparison.csv",
        "runtime.csv",
        "runner_meta.json",
    ):
        assert (out_dir / fname).is_file(), f"Missing {fname}"

    with (out_dir / "calibration_per_condition.csv").open("r", encoding="utf-8") as f:
        calib_rows = list(csv.DictReader(f))
    with (out_dir / "iteration_trace.csv").open("r", encoding="utf-8") as f:
        iter_rows = list(csv.DictReader(f))
    with (out_dir / "stress_test.csv").open("r", encoding="utf-8") as f:
        stress_rows = list(csv.DictReader(f))
    with (out_dir / "runtime.csv").open("r", encoding="utf-8") as f:
        rt_rows = list(csv.DictReader(f))

    assert len(calib_rows) == 15
    assert len(iter_rows) == 90
    assert len(stress_rows) == 15
    assert len(rt_rows) == 15

    # Verify M3 did NOT pollute overall_table (n == 1 per method on All_11, not 2!)
    meta = json.loads((out_dir / "runner_meta.json").read_text(encoding="utf-8"))
    all11_rows = [r for r in meta["overall_table"] if r["subset"] == "All_11"]
    assert len(all11_rows) == 5
    for r in all11_rows:
        assert r["n"] == 1
        assert r["c3_mean_t_cm"] == pytest.approx(15.68, abs=1e-2)
