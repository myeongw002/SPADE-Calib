"""GT-free SfM Metric Normalization and gauge-invariant motion pair gating.

Converts arbitrary monocular SfM coordinates (PyCOLMAP trajectory + 3D landmarks)
into approximate meter units using the lag-10 global median motion-length ratio:

    s_ref = median_i ( ||t_Ai|| / ||t_Bi|| )   over ||t_Ai|| >= lidar_min_baseline_m

This removes arbitrary SfM scale gauge dependence from baseline and scale gates
without altering existing DP, Effective-N BIC, robust loss, or Surface/DT solvers.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .scale_segmentation import (
    ScaleEvidence,
    ScalePartition,
    ScaleSegmentationSettings,
    estimate_pair_scales,
    validate_extrinsic,
    validate_pairs,
)
from .trajectory import MatchedTrajectories, MotionPairs

NORMALIZATION_VERSION = "sfm_metric_norm_v1"
UnitTag = Literal["raw_sfm", "approx_metric"]
GateMode = Literal[
    "N0_LEGACY",
    "N1_EQUIVALENT",
    "N2_METRIC",
    "N3_METRIC_RELATIVE",
    "N4_LIDAR_BASELINE",
]

ALL_GATE_MODES: tuple[GateMode, ...] = (
    "N0_LEGACY",
    "N1_EQUIVALENT",
    "N2_METRIC",
    "N3_METRIC_RELATIVE",
    "N4_LIDAR_BASELINE",
)


@dataclass(frozen=True)
class ReferenceScaleResult:
    """Diagnostics for GT-free global reference scale estimation."""

    s_ref: float
    valid: bool
    failure_reason: str | None
    lidar_min_baseline_m: float
    min_sfm_norm: float
    n_candidate_pairs: int
    n_valid_pairs: int
    n_rejected_pairs: int
    ratio_median: float
    ratio_mad: float
    ratio_p05: float
    ratio_p95: float
    normalization_version: str = NORMALIZATION_VERSION


@dataclass(frozen=True)
class NormalizedTrajectories:
    samples: MatchedTrajectories
    unit: UnitTag
    s_ref: float
    scale_normalization_enabled: bool
    normalization_version: str = NORMALIZATION_VERSION


@dataclass(frozen=True)
class NormalizedPairs:
    pairs: MotionPairs
    unit: UnitTag
    s_ref: float
    scale_normalization_enabled: bool
    normalization_version: str = NORMALIZATION_VERSION


@dataclass(frozen=True)
class NormalizedColmapScene:
    images_2d: dict
    tracks: list
    unit: UnitTag
    s_ref: float
    scale_normalization_enabled: bool
    normalization_version: str = NORMALIZATION_VERSION


def estimate_reference_scale(
    pairs: MotionPairs,
    *,
    lidar_min_baseline_m: float = 0.5,
    min_sfm_norm: float = 1e-8,
    min_valid_pairs: int = 10,
) -> ReferenceScaleResult:
    """Estimate s_ref = median(||t_Ai|| / ||t_Bi||) over finite LiDAR-baseline pairs.

    Strictly forbids raw SfM baseline gates, [1, 200] scale gates, GT, and GLOBAL_INIT t.
    """
    n_cand = int(pairs.count)
    if n_cand == 0:
        return ReferenceScaleResult(
            s_ref=float("nan"), valid=False, failure_reason="EMPTY_MOTION_PAIRS",
            lidar_min_baseline_m=float(lidar_min_baseline_m), min_sfm_norm=float(min_sfm_norm),
            n_candidate_pairs=0, n_valid_pairs=0, n_rejected_pairs=0,
            ratio_median=float("nan"), ratio_mad=float("nan"),
            ratio_p05=float("nan"), ratio_p95=float("nan"),
        )

    ta = np.asarray(pairs.ta, dtype=np.float64)
    tb = np.asarray(pairs.tb, dtype=np.float64)
    if ta.shape != (n_cand, 3) or tb.shape != (n_cand, 3):
        return ReferenceScaleResult(
            s_ref=float("nan"), valid=False, failure_reason="INVALID_MOTION_SHAPE",
            lidar_min_baseline_m=float(lidar_min_baseline_m), min_sfm_norm=float(min_sfm_norm),
            n_candidate_pairs=n_cand, n_valid_pairs=0, n_rejected_pairs=n_cand,
            ratio_median=float("nan"), ratio_mad=float("nan"),
            ratio_p05=float("nan"), ratio_p95=float("nan"),
        )

    finite = np.all(np.isfinite(ta), axis=1) & np.all(np.isfinite(tb), axis=1)
    norm_a = np.linalg.norm(np.where(finite[:, None], ta, 0.0), axis=1)
    norm_b = np.linalg.norm(np.where(finite[:, None], tb, 0.0), axis=1)

    valid_mask = finite & (norm_a >= float(lidar_min_baseline_m)) & (norm_b > float(min_sfm_norm))
    n_valid = int(np.sum(valid_mask))
    n_rej = n_cand - n_valid

    if n_valid < int(min_valid_pairs):
        return ReferenceScaleResult(
            s_ref=float("nan"), valid=False,
            failure_reason=f"INSUFFICIENT_VALID_PAIRS ({n_valid} < {min_valid_pairs})",
            lidar_min_baseline_m=float(lidar_min_baseline_m), min_sfm_norm=float(min_sfm_norm),
            n_candidate_pairs=n_cand, n_valid_pairs=n_valid, n_rejected_pairs=n_rej,
            ratio_median=float("nan"), ratio_mad=float("nan"),
            ratio_p05=float("nan"), ratio_p95=float("nan"),
        )

    ratios = norm_a[valid_mask] / norm_b[valid_mask]
    finite_r = np.isfinite(ratios) & (ratios > 0.0)
    if not np.any(finite_r):
        return ReferenceScaleResult(
            s_ref=float("nan"), valid=False, failure_reason="NO_POSITIVE_FINITE_RATIOS",
            lidar_min_baseline_m=float(lidar_min_baseline_m), min_sfm_norm=float(min_sfm_norm),
            n_candidate_pairs=n_cand, n_valid_pairs=0, n_rejected_pairs=n_cand,
            ratio_median=float("nan"), ratio_mad=float("nan"),
            ratio_p05=float("nan"), ratio_p95=float("nan"),
        )

    ratios = ratios[finite_r]
    med = float(np.median(ratios))
    mad = float(np.median(np.abs(ratios - med)))
    p05, p95 = (float(x) for x in np.percentile(ratios, [5.0, 95.0]))
    if not (np.isfinite(med) and med > 0.0):
        return ReferenceScaleResult(
            s_ref=float("nan"), valid=False, failure_reason="INVALID_S_REF",
            lidar_min_baseline_m=float(lidar_min_baseline_m), min_sfm_norm=float(min_sfm_norm),
            n_candidate_pairs=n_cand, n_valid_pairs=int(len(ratios)),
            n_rejected_pairs=n_cand - int(len(ratios)),
            ratio_median=med, ratio_mad=mad, ratio_p05=p05, ratio_p95=p95,
        )

    return ReferenceScaleResult(
        s_ref=med, valid=True, failure_reason=None,
        lidar_min_baseline_m=float(lidar_min_baseline_m), min_sfm_norm=float(min_sfm_norm),
        n_candidate_pairs=n_cand, n_valid_pairs=int(len(ratios)),
        n_rejected_pairs=n_cand - int(len(ratios)),
        ratio_median=med, ratio_mad=mad, ratio_p05=p05, ratio_p95=p95,
    )


def _check_scale_and_unit(s_ref: float, current_unit: UnitTag) -> float:
    if current_unit != "raw_sfm":
        raise ValueError(f"Double-scaling prevented: expected current_unit='raw_sfm', got {current_unit!r}")
    s = float(s_ref)
    if not (np.isfinite(s) and s > 0.0):
        raise ValueError(f"Invalid s_ref={s_ref}; must be finite and > 0")
    return s


def normalize_matched_trajectories(
    samples: MatchedTrajectories,
    s_ref: float,
    *,
    current_unit: UnitTag = "raw_sfm",
) -> NormalizedTrajectories:
    """Scale ONLY camera_t_world_sfm by s_ref; rotations, timestamps, and LiDAR poses untouched."""
    s = _check_scale_and_unit(s_ref, current_unit)
    norm_samples = replace(samples, camera_t_world_sfm=np.asarray(samples.camera_t_world_sfm, dtype=np.float64) * s)
    return NormalizedTrajectories(
        samples=norm_samples, unit="approx_metric", s_ref=s, scale_normalization_enabled=True
    )


def normalize_motion_pairs(
    pairs: MotionPairs,
    s_ref: float,
    *,
    current_unit: UnitTag = "raw_sfm",
) -> NormalizedPairs:
    """Scale ONLY pairs.tb by s_ref; Ra, Rb, ta, indices, timestamps untouched."""
    s = _check_scale_and_unit(s_ref, current_unit)
    norm_pairs = replace(pairs, tb=np.asarray(pairs.tb, dtype=np.float64) * s)
    return NormalizedPairs(
        pairs=norm_pairs, unit="approx_metric", s_ref=s, scale_normalization_enabled=True
    )


def normalize_colmap_images_and_tracks(
    images_2d: dict,
    tracks: list,
    s_ref: float,
    *,
    current_unit: UnitTag = "raw_sfm",
) -> NormalizedColmapScene:
    """In-memory metric normalization of COLMAP camera translations (t_cw) and 3D landmarks (xyz).

    Preserves R_cw, xys, point3D_ids, image_id, intrinsics, and disk files untouched.
    Maintains exact similarity: R_cw @ (s_ref * xyz) + (s_ref * t_cw) == s_ref * (R_cw @ xyz + t_cw).
    """
    s = _check_scale_and_unit(s_ref, current_unit)
    norm_images: dict = {}
    for k, img in images_2d.items():
        cp = dict(img)
        cp["t_cw"] = np.asarray(img["t_cw"], dtype=np.float64) * s
        if "t_wc" in img:
            cp["t_wc"] = np.asarray(img["t_wc"], dtype=np.float64) * s
        norm_images[k] = cp

    norm_tracks = [replace(tr, xyz=np.asarray(tr.xyz, dtype=np.float64) * s) for tr in tracks]
    return NormalizedColmapScene(
        images_2d=norm_images,
        tracks=norm_tracks,
        unit="approx_metric",
        s_ref=s,
        scale_normalization_enabled=True,
    )


def pack_scale_metadata(
    s_ref: float,
    alpha_k: NDArray[np.float64] | list[float],
    *,
    enabled: bool,
) -> dict:
    """Return backward-compatible scale metadata dict.

    Preserves existing `scales` field semantics as raw-SfM-to-meter (`s_ref * alpha_k`).
    """
    alpha = np.asarray(alpha_k, dtype=np.float64)
    s_ref_val = float(s_ref) if enabled else 1.0
    raw_to_metric = s_ref_val * alpha
    return {
        "scales": [float(v) for v in raw_to_metric],
        "sfm_reference_scale": float(s_ref_val),
        "segment_scale_corrections": [float(v) for v in alpha],
        "segment_scales_raw_to_metric": [float(v) for v in raw_to_metric],
        "scale_normalization_enabled": bool(enabled),
        "normalization_version": NORMALIZATION_VERSION,
    }


def estimate_pair_scales_mode(
    pairs: MotionPairs,
    initial_X: NDArray,
    base_ss: ScaleSegmentationSettings,
    *,
    mode: GateMode,
    s_ref: float = 1.0,
    lidar_min_baseline_m: float = 0.5,
    min_sfm_norm: float = 1e-8,
) -> ScaleEvidence:
    """Compute pair-wise scale evidence under the specified normalization gate mode.

    - N0_LEGACY:          raw pairs + base_ss untouched.
    - N1_EQUIVALENT:      normalized pairs + mathematically equivalent rescaled raw gates.
    - N2_METRIC:          normalized pairs + min_sfm_baseline=0.08m, min_cosine=0.95, alpha>0 & finite.
    - N3_METRIC_RELATIVE: normalized pairs + min_sfm_baseline=0.08m, min_cosine=0.95, 0.1<alpha<10.0.
    - N4_LIDAR_BASELINE:  normalized pairs + ||t_Ai||>=0.5m, ||t_Bi||>1e-8, min_cosine=0.95, alpha>0 & finite.
    """
    if mode == "N0_LEGACY":
        return estimate_pair_scales(pairs, initial_X, base_ss)

    s_ref_f = float(s_ref)
    if not (np.isfinite(s_ref_f) and s_ref_f > 0.0):
        raise ValueError(f"Invalid s_ref={s_ref} for mode={mode}")

    if mode == "N1_EQUIVALENT":
        ss_eq = ScaleSegmentationSettings(
            bin_frames=base_ss.bin_frames,
            min_segment_frames=base_ss.min_segment_frames,
            max_segments=base_ss.max_segments,
            min_pairs=base_ss.min_pairs,
            min_sfm_baseline=base_ss.min_sfm_baseline * s_ref_f,
            min_cosine=base_ss.min_cosine,
            min_scale=base_ss.min_scale / s_ref_f,
            max_scale=base_ss.max_scale / s_ref_f,
        )
        return estimate_pair_scales(pairs, initial_X, ss_eq)

    validate_pairs(pairs)
    X = validate_extrinsic(initial_X)
    c = pairs.ta @ X[:3, :3].T - np.einsum("nij,j->ni", pairs.Rb - np.eye(3), X[:3, 3])
    sq = np.einsum("ni,ni->n", pairs.tb, pairs.tb)
    dot = np.einsum("ni,ni->n", pairs.tb, c)
    baseline_sfm = np.sqrt(sq)
    baseline_lidar = np.linalg.norm(pairs.ta, axis=1)
    denom = baseline_sfm * np.linalg.norm(c, axis=1)
    alpha = np.divide(dot, sq, out=np.full(pairs.count, np.nan), where=sq > 1e-16)
    cos = np.divide(dot, denom, out=np.full(pairs.count, np.nan), where=denom > 1e-16)
    finite_alpha = np.isfinite(alpha) & (alpha > 0.0)

    if mode == "N2_METRIC":
        valid = (baseline_sfm > base_ss.min_sfm_baseline) & (cos > base_ss.min_cosine) & finite_alpha
    elif mode == "N3_METRIC_RELATIVE":
        valid = (
            (baseline_sfm > base_ss.min_sfm_baseline)
            & (cos > base_ss.min_cosine)
            & finite_alpha
            & (alpha > 0.1)
            & (alpha < 10.0)
        )
    elif mode == "N4_LIDAR_BASELINE":
        valid = (
            (baseline_lidar >= float(lidar_min_baseline_m))
            & (baseline_sfm > float(min_sfm_norm))
            & (cos > base_ss.min_cosine)
            & finite_alpha
        )
    else:
        raise ValueError(f"Unknown gate mode: {mode!r}")

    return ScaleEvidence(c, alpha, cos, baseline_sfm, valid)


def exact_within_dp_partition_with_ev(
    pairs: MotionPairs,
    ev: ScaleEvidence,
    n_frames: int,
    ss: ScaleSegmentationSettings,
    *,
    lag: int = 10,
    max_k_cap: int = 12,
    use_eff_bic: bool = True,
) -> tuple[ScalePartition, list[dict]]:
    """Exact same DP + Effective-N BIC as eval_improvements_64ch.exact_within_dp_partition,
    taking precomputed ScaleEvidence so N0-N4 share 100% identical DP and BIC code.
    """
    ij = pairs.indices
    valid = ev.valid
    N = int(valid.sum())
    cuts = np.r_[np.arange(0, n_frames, ss.bin_frames), n_frames]
    B = len(cuts) - 1
    starts = np.searchsorted(cuts[1:], ij[valid, 0], side="right")
    ends = np.searchsorted(cuts[1:], ij[valid, 1], side="right")

    tb = pairs.tb[valid]
    c = ev.target_m[valid]
    w_val = np.sum(tb * tb, axis=1)
    v_val = np.sum(tb * c, axis=1)
    c_val = np.sum(c * c, axis=1)

    def integral_2d(vals):
        grid = np.zeros((B, B), dtype=np.float64)
        np.add.at(grid, (starts, ends), vals)
        return np.pad(grid, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    I_cnt = integral_2d(np.ones(N, dtype=np.float64))
    I_W = integral_2d(w_val)
    I_V = integral_2d(v_val)
    I_C = integral_2d(c_val)

    def box(I, a, b):
        return float(I[b, b] - I[a, b] - I[b, a] + I[a, a])

    costs = np.full((B + 1, B + 1), np.inf)
    counts_ab = np.zeros((B + 1, B + 1), dtype=np.int64)
    for a in range(B):
        for b in range(a + 1, B + 1):
            if cuts[b] - cuts[a] < ss.min_segment_frames:
                continue
            cnt = int(round(box(I_cnt, a, b)))
            W = box(I_W, a, b)
            V = box(I_V, a, b)
            C = box(I_C, a, b)
            if cnt >= ss.min_pairs and W > 1e-12 and V > 0:
                costs[a, b] = max(0.0, C - V * V / W)
                counts_ab[a, b] = cnt

    max_k = min(max_k_cap, n_frames // ss.min_segment_frames)
    dp = np.full((max_k + 1, B + 1), np.inf)
    prev = np.full((max_k + 1, B + 1), -1, dtype=int)
    dp[0, 0] = 0.0
    cands = []
    for k in range(1, max_k + 1):
        for b in range(1, B + 1):
            opts = dp[k - 1, :b] + costs[:b, b]
            a = int(np.argmin(opts))
            if np.isfinite(opts[a]):
                dp[k, b], prev[k, b] = opts[a], a
        if not np.isfinite(dp[k, B]):
            continue
        last, bounds = B, [n_frames]
        n_within = 0
        for _ in range(k):
            a_prev = prev[k - len(bounds) + 1, last]
            n_within += int(counts_ab[a_prev, last])
            last = a_prev
            bounds.append(int(cuts[last]))
        bounds.reverse()
        sse = float(dp[k, B])
        if use_eff_bic:
            n_eff = max(n_within / float(lag), 1.0)
            mse = max(sse, 1e-12) / max(3 * n_within, 1)
            score = float(n_eff * np.log(mse) + (2 * k - 1) * np.log(n_eff))
        else:
            score = float(3 * n_within * np.log(max(sse, 1e-12) / max(3 * n_within, 1)) + k * np.log(max(3 * n_within, 1)))
        cands.append(dict(k=k, boundaries=bounds, within_sse=sse, n_within=n_within, bic=score))
    if not cands:
        raise ValueError("No feasible scale partition found under current gates")
    best = min(cands, key=lambda x: x["bic"])
    return ScalePartition(tuple(best["boundaries"])), cands
