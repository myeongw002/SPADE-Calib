"""Mandatory unit tests for SfM Metric Normalization & Scale Gauge Invariance."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import run_scale_weighting_final as w
from eval_improvements_64ch import exact_within_dp_partition
from spade_calib.handeye.solver import HandEyeSettings
from spade_calib.selection.metric_normalization import (
    estimate_pair_scales_mode,
    estimate_reference_scale,
    exact_within_dp_partition_with_ev,
    normalize_colmap_images_and_tracks,
    normalize_matched_trajectories,
    normalize_motion_pairs,
    pack_scale_metadata,
)
from spade_calib.selection.scale_segmentation import (
    ScaleSegmentationSettings,
    build_frame_lag_pairs,
    estimate_pair_scales,
)
from spade_calib.selection.trajectory import MatchedTrajectories, MotionPairs


def _make_synthetic_problem(n_frames: int = 240, true_s: float = 25.0, drift_factor: float = 1.25, seed: int = 42):
    rng = np.random.default_rng(seed)
    X_gt = np.eye(4)
    X_gt[:3, :3] = Rotation.from_euler("xyz", [3.0, -2.0, 1.5], degrees=True).as_matrix()
    X_gt[:3, 3] = np.array([0.12, -0.35, 0.25])
    X_inv = np.linalg.inv(X_gt)

    L_R = np.zeros((n_frames, 3, 3))
    L_t = np.zeros((n_frames, 3))
    C_R = np.zeros((n_frames, 3, 3))
    C_t_sfm = np.zeros((n_frames, 3))

    T_L = np.eye(4)
    cam_t_acc = np.zeros(3)
    for i in range(n_frames):
        yaw = 0.08 * np.sin(i * 0.09) + 0.03 * np.cos(i * 0.04)
        pitch = 0.04 * np.cos(i * 0.07)
        roll = 0.03 * np.sin(i * 0.11)
        dR = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()
        dt = np.array([0.65, 0.08 * np.cos(i * 0.1), 0.05 * np.sin(i * 0.08)])
        dT = np.eye(4)
        dT[:3, :3] = dR
        dT[:3, 3] = dt
        T_L = T_L @ dT if i > 0 else np.eye(4)
        T_C = T_L @ X_inv
        L_R[i] = T_L[:3, :3]
        L_t[i] = T_L[:3, 3]
        C_R[i] = T_C[:3, :3]
        # Piecewise scale: seg 0 = true_s, seg 1 = true_s * drift_factor
        s_inst = true_s if i < n_frames // 2 else true_s * drift_factor
        if i == 0:
            cam_t_acc = T_C[:3, 3] / s_inst
        else:
            prev_C = (L_t[i - 1])
            dT_C_t = T_C[:3, 3] - (T_L @ np.linalg.inv(dT) @ X_inv)[:3, 3]
            cam_t_acc = cam_t_acc + dT_C_t / s_inst
        C_t_sfm[i] = cam_t_acc + rng.normal(0.0, 1e-4, size=3)

    samples = MatchedTrajectories(
        timestamps_ns=np.arange(n_frames, dtype=np.int64) * 100_000_000,
        image_names=[f"{i:06d}.png" for i in range(n_frames)],
        lidar_R_world=L_R,
        lidar_t_world_m=L_t,
        camera_R_world_sfm=C_R,
        camera_t_world_sfm=C_t_sfm,
        total_registered=n_frames,
        discarded_outside_glim=0,
    )
    pairs = build_frame_lag_pairs(samples, lag=10)
    return samples, pairs, X_gt


def test_reference_scale_estimation():
    _, pairs, _ = _make_synthetic_problem(true_s=25.0, drift_factor=1.0)
    res = estimate_reference_scale(pairs, lidar_min_baseline_m=0.5)
    assert res.valid and res.failure_reason is None
    assert abs(res.s_ref - 25.0) / 25.0 < 0.02
    assert res.n_valid_pairs + res.n_rejected_pairs == res.n_candidate_pairs
    assert res.ratio_p05 <= res.ratio_median <= res.ratio_p95
    assert res.ratio_mad >= 0.0


def test_empty_and_invalid_motion_handling():
    empty = MotionPairs(
        np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros((0, 3, 3)),
        np.zeros((0, 3)), np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64),
    )
    r_empty = estimate_reference_scale(empty)
    assert not r_empty.valid and r_empty.failure_reason == "EMPTY_MOTION_PAIRS"

    _, pairs, _ = _make_synthetic_problem(n_frames=30)
    tb_bad = pairs.tb.copy()
    tb_bad[:] = 0.0
    p_zero = MotionPairs(pairs.Ra, pairs.ta, pairs.Rb, tb_bad, pairs.indices, pairs.starts_ns)
    r_zero = estimate_reference_scale(p_zero)
    assert not r_zero.valid and "INSUFFICIENT_VALID_PAIRS" in r_zero.failure_reason

    tb_nan = pairs.tb.copy()
    tb_nan[:15] = np.nan
    p_nan = MotionPairs(pairs.Ra, pairs.ta, pairs.Rb, tb_nan, pairs.indices, pairs.starts_ns)
    r_nan = estimate_reference_scale(p_nan)
    assert not r_nan.valid


def test_double_scaling_prevention():
    samples, pairs, _ = _make_synthetic_problem(n_frames=60)
    ns = normalize_matched_trajectories(samples, 25.0)
    np_ = normalize_motion_pairs(pairs, 25.0)
    with pytest.raises(ValueError, match="Double-scaling"):
        normalize_matched_trajectories(ns.samples, 25.0, current_unit=ns.unit)
    with pytest.raises(ValueError, match="Double-scaling"):
        normalize_motion_pairs(np_.pairs, 25.0, current_unit=np_.unit)
    imgs = {0: {"R_cw": np.eye(3), "t_cw": np.array([1.0, 2.0, 3.0]), "t_wc": np.array([-1.0, -2.0, -3.0])}}
    trks = [SimpleNamespace(point_id=1, xyz=np.array([0.5, -0.5, 2.0]))]
    # Use dataclass-like replace compatibility via a simple dataclass
    from dataclasses import dataclass

    @dataclass
    class _Trk:
        point_id: int
        xyz: np.ndarray

    nc = normalize_colmap_images_and_tracks(imgs, [_Trk(1, np.array([0.5, -0.5, 2.0]))], 25.0)
    with pytest.raises(ValueError, match="Double-scaling"):
        normalize_colmap_images_and_tracks(nc.images_2d, nc.tracks, 25.0, current_unit=nc.unit)


def test_pose_translation_and_landmark_scaling_consistency():
    from dataclasses import dataclass

    @dataclass
    class _Trk:
        point_id: int
        xyz: np.ndarray

    R_cw = Rotation.from_euler("xyz", [5.0, -10.0, 3.0], degrees=True).as_matrix()
    t_cw = np.array([0.3, -0.7, 1.2])
    t_wc = -R_cw.T @ t_cw
    xyz = np.array([1.4, -0.9, 5.5])
    s_ref = 17.3
    imgs = {0: {"R_cw": R_cw, "t_cw": t_cw, "t_wc": t_wc}}
    nc = normalize_colmap_images_and_tracks(imgs, [_Trk(1, xyz)], s_ref)
    assert np.allclose(nc.images_2d[0]["R_cw"], R_cw)
    assert np.allclose(nc.images_2d[0]["t_wc"], -nc.images_2d[0]["R_cw"].T @ nc.images_2d[0]["t_cw"])
    p_c_raw = R_cw @ xyz + t_cw
    p_c_norm = nc.images_2d[0]["R_cw"] @ nc.tracks[0].xyz + nc.images_2d[0]["t_cw"]
    assert np.allclose(p_c_norm, s_ref * p_c_raw, rtol=1e-12, atol=1e-12)


def test_surface_scale_round_trip():
    s_ref, alpha_k = 24.7, 1.032
    s_raw = s_ref * alpha_k
    p_raw = np.array([[0.2, -0.1, 0.8], [0.5, 0.3, 1.2]])
    p_metric = s_ref * p_raw
    assert np.allclose(alpha_k * p_metric, s_raw * p_raw, rtol=1e-12, atol=1e-12)
    meta = pack_scale_metadata(s_ref, [alpha_k], enabled=True)
    assert np.isclose(meta["scales"][0], s_raw)
    assert meta["sfm_reference_scale"] == s_ref
    assert meta["segment_scale_corrections"] == [alpha_k]
    assert meta["scale_normalization_enabled"] is True


def test_legacy_regression_and_n0_n1_equivalence():
    samples, pairs, X_gt = _make_synthetic_problem(n_frames=240, true_s=25.0, drift_factor=1.3)
    X0 = X_gt.copy()
    X0[:3, 3] = 0.0
    ss = ScaleSegmentationSettings()
    hs = HandEyeSettings()

    # Legacy regression: exact_within_dp_partition_with_ev matches exact_within_dp_partition
    ev0 = estimate_pair_scales_mode(pairs, X0, ss, mode="N0_LEGACY")
    ev_orig = estimate_pair_scales(pairs, X0, ss)
    assert np.array_equal(ev0.valid, ev_orig.valid)
    p0_ref, c0_ref = exact_within_dp_partition(pairs, 240, X0, ss, lag=10, max_k_cap=12, use_eff_bic=True)
    p0, c0 = exact_within_dp_partition_with_ev(pairs, ev0, 240, ss, lag=10, max_k_cap=12, use_eff_bic=True)
    assert p0.boundaries == p0_ref.boundaries
    assert np.isclose(c0[0]["within_sse"], c0_ref[0]["within_sse"], rtol=1e-12)

    # N0 vs N1 exact equivalence
    ref = estimate_reference_scale(pairs, lidar_min_baseline_m=0.5)
    pairs_m = normalize_motion_pairs(pairs, ref.s_ref).pairs
    ev1 = estimate_pair_scales_mode(pairs_m, X0, ss, mode="N1_EQUIVALENT", s_ref=ref.s_ref)
    assert np.array_equal(ev0.valid, ev1.valid)
    p1, _ = exact_within_dp_partition_with_ev(pairs_m, ev1, 240, ss, lag=10, max_k_cap=12, use_eff_bic=True)
    assert p0.boundaries == p1.boundaries

    m0 = ev0.valid & (p0.groups(pairs) >= 0)
    m1 = ev1.valid & (p1.groups(pairs_m) >= 0)
    fit0, _, _, _, _ = w.model(pairs, p0, m0, m0, m0, X0, ev0, ss, hs)
    fit1, _, _, _, _ = w.model(pairs_m, p1, m1, m1, m1, X0, ev1, ss, hs)
    assert np.allclose(fit0.scales, ref.s_ref * fit1.scales, rtol=1e-6, atol=1e-6)
    assert np.linalg.norm(fit0.T_camera_lidar[:3, 3] - fit1.T_camera_lidar[:3, 3]) < 1e-5
    r_err = np.degrees(Rotation.from_matrix(fit0.T_camera_lidar[:3, :3].T @ fit1.T_camera_lidar[:3, :3]).magnitude())
    assert r_err < 1e-5


@pytest.mark.parametrize("mode", ["N2_METRIC", "N3_METRIC_RELATIVE", "N4_LIDAR_BASELINE"])
def test_gauge_invariance_across_beta(mode: str):
    samples, pairs_raw, X_gt = _make_synthetic_problem(n_frames=240, true_s=25.0, drift_factor=1.35)
    X0 = X_gt.copy()
    X0[:3, 3] = 0.0
    ss = ScaleSegmentationSettings()
    hs = HandEyeSettings()
    betas = [0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0]

    base = None
    for beta in betas:
        pairs_b = MotionPairs(pairs_raw.Ra, pairs_raw.ta, pairs_raw.Rb, beta * pairs_raw.tb,
                              pairs_raw.indices, pairs_raw.starts_ns)
        ref = estimate_reference_scale(pairs_b, lidar_min_baseline_m=0.5)
        assert ref.valid
        pairs_m = normalize_motion_pairs(pairs_b, ref.s_ref).pairs
        ev = estimate_pair_scales_mode(pairs_m, X0, ss, mode=mode, s_ref=ref.s_ref)
        part, _ = exact_within_dp_partition_with_ev(pairs_m, ev, 240, ss, lag=10, max_k_cap=12, use_eff_bic=True)
        mask = ev.valid & (part.groups(pairs_m) >= 0)
        fit, _, _, _, _ = w.model(pairs_m, part, mask, mask, mask, X0, ev, ss, hs)

        if base is None:
            base = (beta, ref.s_ref, pairs_m.tb, ev.valid, part.boundaries, fit.scales, fit.T_camera_lidar)
        else:
            b0, s0, tb0, v0, bnd0, a0, X0_fit = base
            assert np.isclose(ref.s_ref * beta, s0 * b0, rtol=1e-12)
            assert np.allclose(pairs_m.tb, tb0, rtol=1e-12, atol=1e-12)
            assert np.array_equal(ev.valid, v0)
            assert part.boundaries == bnd0
            assert np.allclose(fit.scales, a0, rtol=1e-6, atol=1e-6)
            assert np.linalg.norm(fit.T_camera_lidar[:3, 3] - X0_fit[:3, 3]) < 1e-5
            r_err = np.degrees(Rotation.from_matrix(fit.T_camera_lidar[:3, :3].T @ X0_fit[:3, :3]).magnitude())
            assert r_err < 1e-5
