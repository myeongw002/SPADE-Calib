#!/usr/bin/env python3
"""Unit tests & Seq 04 smoke test for SPADE-EXP-114 Agent C (exp114_dt_runner.py)."""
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

import json
import sys
import time
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest

cv2.setNumThreads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp113_agent_d_dt_scaling import solve_dt_refine_streaming
from exp114_common import (
    DEFAULT_ALL11_CACHE,
    EXP113_DT_FRAMES_CACHE,
    load_exp113c_reference,
    load_seq_base_meta,
    pose_distance_se3,
)
import exp114_dt_runner as runner


@pytest.fixture(scope="module")
def seq04_bundle() -> dict:
    base = load_seq_base_meta("04")
    ref = load_exp113c_reference("04")
    X_c3 = np.asarray(ref["X_c3_4x4"], dtype=np.float64)
    return {"base": base, "ref": ref, "X_c3": X_c3}


@pytest.fixture(scope="module")
def seq04_f384_cache() -> runner.InMemoryBudgetDTCache:
    return runner.InMemoryBudgetDTCache("04", "F384", workers=1)


def test_f24_dt_map_parity_vs_all11_cache() -> None:
    """Verify exact parity of computed float32 dt_maps against seq_04_base.npz F24."""
    z = np.load(DEFAULT_ALL11_CACHE / "seq_04_base.npz")
    n_dt = int(np.asarray(z["n_dt_frames"]).item())
    cache = runner.InMemoryBudgetDTCache("04", "F24", workers=1)
    assert cache.n_valid_frames == n_dt == 24

    max_diff = 0.0
    for i, fid in enumerate(cache.valid_fids):
        dt_ref = np.asarray(z[f"dt_map_{i}"], dtype=np.float32)
        dt_cur = cache.get_dt_map(fid)
        assert dt_cur.shape == dt_ref.shape
        d = float(np.max(np.abs(dt_cur - dt_ref)))
        if d > max_diff:
            max_diff = d
    print(f"\n[PARITY dt_map F24 vs all11_cache (OpenCV 4.6)] max_abs_diff={max_diff:.6e}")
    # EXP-113 implementation_audit.md documents max_dt_diff ~ 6.714e-4 px between
    # legacy all11_cache (OpenCV 4.6) and .venv (OpenCV 5.0). Verify exact match
    # against re-running the frozen pipeline directly AND <= 1e-3 vs legacy cache.
    assert max_diff < 1e-3, f"F24 dt_map mismatch vs all11_cache: max_abs_diff={max_diff}"
    fid0 = cache.valid_fids[0]
    _, _, dt_re = runner.compute_dt_map_from_image(
        runner.KITTI_ROOT / f"data_odometry_color/sequences/04/image_2/{fid0:06d}.png"
    )
    assert float(np.max(np.abs(cache.get_dt_map(fid0) - dt_re))) == 0.0


def test_inmem_matches_streaming_and_exp113c_seq04_f384(
    seq04_bundle: dict,
    seq04_f384_cache: runner.InMemoryBudgetDTCache,
    tmp_path: Path,
) -> None:
    """Bit-exact parity: solve_dt_refine_inmem vs solve_dt_refine_streaming & EXP-113C F384."""
    K = seq04_bundle["base"]["K"]
    X_gt = seq04_bundle["base"]["X_gt"]
    X_c3 = seq04_bundle["X_c3"]
    ref_f384 = seq04_bundle["ref"]["budgets"]["F384"]

    # 1) Compare in-memory solver against EXP-113C F384 checkpoint (I1 & I2)
    X_inmem, rec_inmem = runner.solve_dt_refine_inmem(X_c3, seq04_f384_cache, K, X_gt)
    assert rec_inmem["I1"] is not None and rec_inmem["I2"] is not None
    assert rec_inmem["failure_class"] in ("F5", "F6", "F7", "F8")

    for lbl in ("I1", "I2"):
        c_it = rec_inmem[lbl]
        r_it = ref_f384[lbl]
        assert c_it["n_dt_active"] == r_it["n_dt_active"]
        assert c_it["n_valid_active_frames"] == r_it["n_valid_active_frames"]
        assert c_it["opt_status"] == r_it["opt_status"]
        assert c_it["nfev"] == r_it["nfev"]
        assert c_it["njev"] == r_it["njev"]
        x_diff = float(
            np.max(
                np.abs(
                    np.asarray(c_it["X_after_4x4"], dtype=np.float64)
                    - np.asarray(r_it["X_after_4x4"], dtype=np.float64)
                )
            )
        )
        assert x_diff < 1e-10, f"{lbl} X_after diff={x_diff}"
        assert abs(c_it["cost_before"] - r_it["cost_before"]) < 1e-7
        assert abs(c_it["cost_after"] - r_it["cost_after"]) < 1e-7

    # 2) Direct check against solve_dt_refine_streaming on Seq 04 F24 (max_abs_diff < 1e-12)
    cache_f24 = runner.InMemoryBudgetDTCache("04", "F24", workers=1)
    X_im24, rec_im24 = runner.solve_dt_refine_inmem(X_c3, cache_f24, K, X_gt)

    # Build a tiny temporary streaming bin strictly inside tmp_path (never touch EXP-113 cache)
    meta_113 = json.loads((EXP113_DT_FRAMES_CACHE / "seq_04/meta.json").read_text(encoding="utf-8"))
    pts_113 = np.load(EXP113_DT_FRAMES_CACHE / "seq_04/pts_data.npy")
    s_dir = tmp_path / "f24_stream"
    s_dir.mkdir()
    out_frames = {}
    off = 0
    with (s_dir / "dt_maps.bin").open("wb") as f:
        for fid in cache_f24.valid_fids:
            rec = dict(meta_113["frames"][str(fid)])
            b = cache_f24.get_dt_map(fid).tobytes()
            f.write(b)
            rec["dt_offset_bytes"] = off
            rec["dt_nbytes"] = len(b)
            off += len(b)
            out_frames[str(fid)] = rec
    s_cache = runner.StreamingDTFrameCache(
        s_dir, {"frames": out_frames}, pts_113
    )
    with s_cache:
        X_st24, rec_st24 = solve_dt_refine_streaming(X_c3, cache_f24.valid_fids, s_cache, K, X_gt)

    diff_f24 = float(np.max(np.abs(X_im24 - X_st24)))
    assert diff_f24 < 1e-12, f"inmem vs streaming F24 diff={diff_f24}"
    assert rec_im24["I1"]["cost_before"] == rec_st24["I1"]["cost_before"]
    assert rec_im24["I2"]["cost_before"] == rec_st24["I2"]["cost_before"]
    assert rec_im24["i1_i2_active_jaccard"] == rec_st24["i1_i2_active_jaccard"]
    # Also verify no giant arrays leaked into JSON-serialized record
    json_s = json.dumps(rec_inmem)
    assert len(json_s) < 50_000


def test_eval_cost_on_external_support_identity(
    seq04_bundle: dict,
    seq04_f384_cache: runner.InMemoryBudgetDTCache,
) -> None:
    """When X_eval == X_support, cost_on_support matches cost_before identically and Jaccard==1."""
    K = seq04_bundle["base"]["K"]
    X_gt = seq04_bundle["base"]["X_gt"]
    X_c3 = seq04_bundle["X_c3"]

    X_fin, rec = runner.solve_dt_refine_inmem(X_c3, seq04_f384_cache, K, X_gt)
    ev_self = runner.eval_cost_on_external_support(X_c3, X_c3, seq04_f384_cache, K)
    assert ev_self["active_set_jaccard"] == 1.0
    assert ev_self["cost_delta"] == 0.0
    assert abs(ev_self["cost_on_support"] - rec["I1"]["cost_before"]) < 1e-8
    assert abs(round(ev_self["cost_on_support"], 8) - rec["init_cost"]) == 0.0

    # When X_eval != X_support, Jaccard should be <= 1.0 and cost finite
    ev_cross = runner.eval_cost_on_external_support(X_fin, X_c3, seq04_f384_cache, K)
    assert 0.0 <= ev_cross["active_set_jaccard"] <= 1.0
    assert ev_cross["cost_on_support"] is not None
    assert ev_cross["n_support"] == rec["I1"]["n_dt_active"]


def test_deduplication_and_common_support_batch(
    seq04_bundle: dict,
    tmp_path: Path,
) -> None:
    """Verify run_seq_batch deduplicates identical X_init and populates 114a common-support."""
    X_c3 = seq04_bundle["X_c3"]
    X_gt = seq04_bundle["base"]["X_gt"]
    init_entries = [
        {"condition_id": "A0_GT_DT", "init_ok": True, "X_init_4x4": X_gt.tolist()},
        {"condition_id": "A5_MULTI_HE_SURFACE_DT", "init_ok": True, "X_init_4x4": X_c3.tolist()},
        {"condition_id": "A5_DUP_ALIAS", "init_ok": True, "X_init_4x4": X_c3.tolist()},
        {"condition_id": "BAD_INIT_F0", "init_ok": False, "X_init_4x4": None},
    ]

    orig_solve = runner.solve_dt_refine_inmem
    calls: list[np.ndarray] = []

    def _counting_solve(*args, **kwargs):
        calls.append(np.asarray(args[0], dtype=np.float64).copy())
        return orig_solve(*args, **kwargs)

    out_p = tmp_path / "seq_04_114a_f384.json"
    with mock.patch.object(runner, "solve_dt_refine_inmem", side_effect=_counting_solve):
        res = runner.run_seq_batch(
            "04",
            "114a_f384",
            init_entries=init_entries,
            save_checkpoint=True,
            out_path=out_p,
        )

    assert len(calls) == 2, f"Expected 2 unique solver calls, got {len(calls)}"
    assert res["counts"]["total"] == 4
    assert res["counts"]["unique_ok"] == 2
    assert res["counts"]["dedup_aliases"] == 1
    assert res["counts"]["f0_failed_init"] == 1
    assert res["runs"]["A5_DUP_ALIAS"]["alias_of"] == "A5_MULTI_HE_SURFACE_DT"
    assert res["runs"]["BAD_INIT_F0"]["failure_class"] == "F0"
    assert res["exp113c_f384_parity"]["all_ok"] is True

    # Common-support metrics populated for 114a_f384
    for cid in ("A0_GT_DT", "A5_MULTI_HE_SURFACE_DT", "A5_DUP_ALIAS"):
        r = res["runs"][cid]
        assert r["common_support_cost_vs_gt_dt"] is not None
        assert r["common_support_cost_vs_full_dt"] is not None
        assert r["active_jaccard_vs_gt_dt"] is not None
        assert r["active_jaccard_vs_full_dt"] is not None
    assert res["runs"]["A0_GT_DT"]["active_jaccard_vs_gt_dt"] == 1.0
    assert out_p.is_file()


def test_fall_streaming_cleanup_and_reuse(
    seq04_bundle: dict,
    tmp_path: Path,
) -> None:
    """FALL streaming builds temp bin under tmp_root, matches EXP-113C, and deletes temp bin."""
    X_c3 = seq04_bundle["X_c3"]
    X_gt = seq04_bundle["base"]["X_gt"]
    K = seq04_bundle["base"]["K"]
    ref_fall = seq04_bundle["ref"]["budgets"]["FALL"]

    cache, valid_fids, info = runner.prepare_fall_streaming_cache(
        "04", workers=1, tmp_root=tmp_path
    )
    bin_path = cache.dt_bin_path
    assert bin_path.is_file()
    try:
        with cache:
            X_fin, sres = solve_dt_refine_streaming(X_c3, valid_fids, cache, K, X_gt)
    finally:
        removed = runner.cleanup_fall_streaming_cache(cache)

    assert removed > 0
    assert not bin_path.exists()
    assert not cache.cache_dir.exists()
    assert sres["I2"]["n_dt_active"] == ref_fall["I2"]["n_dt_active"]
    x_diff = float(
        np.max(np.abs(X_fin - np.asarray(ref_fall["I2"]["X_after_4x4"], dtype=np.float64)))
    )
    assert x_diff < 1e-10

    # Also test EXP-113C reuse shortcut in run_seq_batch(group="114f_FALL")
    res_reuse = runner.run_seq_batch(
        "04",
        "114f_FALL",
        init_entries=[{"condition_id": "A5_FALL", "init_ok": True, "X_init_4x4": X_c3.tolist()}],
        save_checkpoint=False,
    )
    assert res_reuse["counts"]["reused_exp113c"] == 1
    assert res_reuse["runs"]["A5_FALL"]["reused_exp113c"] is True


def test_seq04_f384_speed_and_rss_smoke(
    seq04_bundle: dict,
    seq04_f384_cache: runner.InMemoryBudgetDTCache,
) -> None:
    """Smoke timing: measure ms/pose and peak RSS on Seq 04 F384."""
    K = seq04_bundle["base"]["K"]
    X_gt = seq04_bundle["base"]["X_gt"]
    X_c3 = seq04_bundle["X_c3"]

    t0 = time.perf_counter()
    X_fin, rec = runner.solve_dt_refine_inmem(X_c3, seq04_f384_cache, K, X_gt)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rss_mib = runner.peak_rss_mib()
    dist = pose_distance_se3(X_fin, X_gt)
    print(
        f"\n[SMOKE Seq 04 F384] nf={seq04_f384_cache.n_valid_frames} | "
        f"cache_build={seq04_f384_cache.build_s:.3f}s "
        f"dt_ram={seq04_f384_cache.dt_ram_bytes / (1024**2):.1f} MiB | "
        f"solve={elapsed_ms:.1f} ms/pose (I1={rec['dt_opt_i1_s']*1000:.1f}ms, I2={rec['dt_opt_i2_s']*1000:.1f}ms) | "
        f"final={dist['dT_cm']:.4f}cm/{dist['dR_deg']:.4f}deg | peak_rss={rss_mib:.1f} MiB"
    )
    assert np.isfinite(elapsed_ms) and elapsed_ms > 0.0
