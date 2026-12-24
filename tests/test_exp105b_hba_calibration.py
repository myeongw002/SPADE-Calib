#!/usr/bin/env python3
"""Unit and regression tests for SPADE-EXP-105B (20 tests)."""
from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from balm2_wrapper import BALM2Planes
from exp104_map_and_calib import extract_planes_streaming, filter_and_classify_planes
from exp104b_metrics import check_se3_orthonormality
from exp105b_common import (
    ALL_SEQS,
    CACHE_DIR,
    DEFAULT_ALL11_CACHE,
    EXP105A_TRAJ_DIR,
    KITTI,
    OUT_DIR,
    load_glim_se3_with_ts,
    load_hba_se3_with_meta,
    load_odom_lidar_txt,
    sha256_file,
)
from exp_all11_common import load_base_seq
from run_exp105b_calibration import _load_dt_frames_from_base


def _load_manifest() -> dict[str, dict[str, str]]:
    with (OUT_DIR / "input_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        return {r["seq"]: r for r in csv.DictReader(f)}


# 1. HBA loader frame IDs
def test_01_hba_loader_frame_ids() -> None:
    hb = load_hba_se3_with_meta("04")
    fids = hb["frame_ids"]
    assert np.all(np.diff(fids) > 0)
    assert np.array_equal(fids, np.arange(len(fids), dtype=np.int64))


# 2. Timestamp support matching KITTI times.txt + 1.0 and GLIM64
def test_02_timestamp_support() -> None:
    gl = load_glim_se3_with_ts("04")
    hb = load_hba_se3_with_meta("04")
    t_k1 = np.loadtxt(KITTI / "data_odometry_calib/sequences/04/times.txt") + 1.0
    n = min(len(gl["timestamps"]), len(hb["timestamps"]), len(t_k1))
    assert np.allclose(gl["timestamps"][:n], hb["timestamps"][:n], atol=1e-6)
    assert np.max(np.abs(hb["timestamps"][:n] - t_k1[:n])) < 1e-4


# 3. T_world_lidar SE(3) orthonormality
def test_03_t_world_lidar_se3_orthonormality() -> None:
    hb = load_hba_se3_with_meta("04")
    chk = check_se3_orthonormality(hb["T_world_lidar"])
    assert chk["n_nonfinite"] == 0
    assert chk["max_ortho_err"] < 1e-5
    assert abs(chk["min_det"] - 1.0) < 1e-5


# 4. Quaternion / SE(3) round-trip (xyzw)
def test_04_quat_se3_roundtrip(tmp_path: Path) -> None:
    R0 = Rotation.from_euler("xyz", [0.12, -0.34, 1.05]).as_matrix()
    t0 = np.array([1.25, -2.5, 3.75])
    q = Rotation.from_matrix(R0).as_quat()  # xyzw
    p = tmp_path / "odom.txt"
    p.write_text(f"1.5 {t0[0]:.12f} {t0[1]:.12f} {t0[2]:.12f} {q[0]:.12f} {q[1]:.12f} {q[2]:.12f} {q[3]:.12f}\n")
    ts, T = load_odom_lidar_txt(p)
    assert np.isclose(ts[0], 1.5)
    assert np.allclose(T[0, :3, :3], R0, atol=1e-9)
    assert np.allclose(T[0, :3, 3], t0, atol=1e-9)
    assert np.allclose(T[0, 3, :], [0, 0, 0, 1])


# 5. Global rigid invariance of relative poses
def test_05_global_rigid_invariance() -> None:
    T = load_hba_se3_with_meta("04")["T_world_lidar"][:10]
    G = np.eye(4)
    G[:3, :3] = Rotation.from_euler("zyx", [0.7, -0.2, 0.3]).as_matrix()
    G[:3, 3] = np.array([123.4, -56.7, 8.9])
    Tg = G @ T
    rel1 = np.linalg.inv(T[2]) @ T[7]
    rel2 = np.linalg.inv(Tg[2]) @ Tg[7]
    assert np.allclose(rel1, rel2, atol=1e-10)


# 6. Anchor invariance of plane coordinates under global rigid transform
def test_06_anchor_invariance() -> None:
    G = np.eye(4)
    G[:3, :3] = Rotation.from_euler("xyz", [0.2, -0.4, 0.9]).as_matrix()
    G[:3, 3] = np.array([-40.0, 22.0, 5.0])
    T_anc = np.eye(4)
    T_anc[:3, :3] = Rotation.from_euler("z", 0.35).as_matrix()
    T_anc[:3, 3] = np.array([10.0, 3.0, -0.5])
    pw1 = BALM2Planes(
        voxel_id=np.array([0]),
        centroids=np.array([[15.0, 2.0, -1.5]]),
        normals=np.array([[0.0, 0.0, 1.0]]),
        offsets=np.array([1.5]),
        eigenvalues=np.array([[0.0004, 0.2, 0.3]]),
        thickness_m=np.array([0.02]),
        planarity=np.array([0.99]),
        n_points=np.array([200]),
        n_scans=np.array([10]),
    )
    c2 = pw1.centroids @ G[:3, :3].T + G[:3, 3]
    n2 = pw1.normals @ G[:3, :3].T
    pw2 = BALM2Planes(
        voxel_id=pw1.voxel_id, centroids=c2, normals=n2,
        offsets=np.array([-float(np.dot(n2[0], c2[0]))]),
        eigenvalues=pw1.eigenvalues, thickness_m=pw1.thickness_m,
        planarity=pw1.planarity, n_points=pw1.n_points, n_scans=pw1.n_scans,
    )
    f1 = filter_and_classify_planes(pw1, T_anc)
    f2 = filter_and_classify_planes(pw2, G @ T_anc)
    assert np.allclose(f1["plane_c"], f2["plane_c"], atol=1e-9)
    assert np.allclose(f1["plane_n"], f2["plane_n"], atol=1e-9)
    assert np.array_equal(f1["plane_grp"], f2["plane_grp"])


# 7. GLIM scale segmentation regression (S0 vs all11_cache)
def test_07_glim_scale_seg_regression() -> None:
    z = np.load(DEFAULT_ALL11_CACHE / "seq_04_base.npz")
    s2 = json.loads((CACHE_DIR / "seq_04_s2_he.json").read_text())
    assert np.array_equal(np.asarray(s2["boundaries_s0"]), z["boundaries"])
    assert np.isclose(float(s2["s_ref_glim"]), float(np.asarray(z["s_ref"]).item()), atol=1e-6)
    assert np.allclose(np.asarray(s2["alpha_k_s0"]), z["alpha_k_per_seg"], atol=1e-6)


# 8. GLIM HE regression (S0 vs all11_cache)
def test_08_glim_he_regression() -> None:
    z = np.load(DEFAULT_ALL11_CACHE / "seq_04_base.npz")
    s2 = json.loads((CACHE_DIR / "seq_04_s2_he.json").read_text())
    assert np.allclose(np.asarray(s2["X_he_s0"]), z["X_he"], atol=1e-6)


# 9. HBA actually fed to HE (S2 != S0)
def test_09_hba_actually_fed_to_he() -> None:
    s2 = json.loads((CACHE_DIR / "seq_04_s2_he.json").read_text())
    assert float(np.linalg.norm(np.asarray(s2["X_he_s2"])[:3, 3] - np.asarray(s2["X_he_s0"])[:3, 3])) > 1e-3
    assert s2["s_ref_hba"] != s2["s_ref_glim"]


# 10. HBA actually fed to plane extractor (P3_HBA != P0_GLIM)
def test_10_hba_actually_fed_to_plane_extractor() -> None:
    with (OUT_DIR / "plane_quality_per_seq.csv").open("r", encoding="utf-8", newline="") as f:
        rows = {(r["seq"], r["cond"]): r for r in csv.DictReader(f)}
    p0 = float(rows[("04", "P0_GLIM")]["th_all_med_cm"])
    p3 = float(rows[("04", "P3_HBA")]["th_all_med_cm"])
    assert abs(p3 - p0) > 1e-4


# 11. Fixed-pose immutability
def test_11_fixed_pose_immutability() -> None:
    hb = load_hba_se3_with_meta("04")["T_world_lidar"]
    fids = list(range(0, 20, 2))
    poses = np.array([hb[i] for i in fids], dtype=np.float64)
    poses_orig = poses.copy()
    lidar_dir = KITTI / "data_odometry_velodyne/sequences/04/velodyne"
    extract_planes_streaming(fids, poses, lidar_dir, heldout_mod=5, heldout_rem=2)
    assert np.array_equal(poses, poses_orig)


# 12. Identical-pose plane extraction determinism
def test_12_identical_pose_plane_determinism() -> None:
    hb = load_hba_se3_with_meta("04")["T_world_lidar"]
    fids = list(range(0, 20, 2))
    poses = np.array([hb[i] for i in fids], dtype=np.float64)
    lidar_dir = KITTI / "data_odometry_velodyne/sequences/04/velodyne"
    pw1, _ = extract_planes_streaming(fids, poses, lidar_dir, heldout_mod=5, heldout_rem=2)
    pw2, _ = extract_planes_streaming(fids, poses, lidar_dir, heldout_mod=5, heldout_rem=2)
    assert np.array_equal(pw1.voxel_id, pw2.voxel_id)
    assert np.allclose(pw1.centroids, pw2.centroids, atol=1e-12)
    assert np.allclose(pw1.thickness_m, pw2.thickness_m, atol=1e-12)


# 13. Ground / Wall_X / Wall_Y classification
def test_13_plane_group_classification() -> None:
    pw = BALM2Planes(
        voxel_id=np.array([0, 1, 2]),
        centroids=np.array([[10.0, 0.0, -1.7], [15.0, 0.0, 0.5], [10.0, 6.0, 0.5]]),
        normals=np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        offsets=np.array([1.7, -15.0, -6.0]),
        eigenvalues=np.array([[0.0004, 0.2, 0.3]] * 3),
        thickness_m=np.array([0.02, 0.02, 0.02]),
        planarity=np.array([0.99, 0.99, 0.99]),
        n_points=np.array([200, 200, 200]),
        n_scans=np.array([10, 10, 10]),
    )
    fc = filter_and_classify_planes(pw, np.eye(4))
    assert list(fc["plane_grp"]) == [0, 1, 2]


# 14. Held-out scan exclusion
def test_14_heldout_scan_exclusion() -> None:
    hb = load_hba_se3_with_meta("04")["T_world_lidar"]
    fids = list(range(0, 30, 2))
    poses = np.array([hb[i] for i in fids], dtype=np.float64)
    lidar_dir = KITTI / "data_odometry_velodyne/sequences/04/velodyne"
    pw_ho, pm_ho = extract_planes_streaming(fids, poses, lidar_dir, heldout_mod=5, heldout_rem=2)
    pw_all, _ = extract_planes_streaming(fids, poses, lidar_dir, heldout_mod=0, heldout_rem=0)
    assert pm_ho.get("n_fit_scans") == 12
    assert pm_ho.get("n_heldout_scans") == 3
    assert pm_ho.get("heldout", {}).get("heldout_med_m", 0.0) > 0.0
    assert int(np.sum(pw_ho.n_points)) < int(np.sum(pw_all.n_points))


# 15. C3 / Cluster LOO B0 bit-exact parity vs EXP-104 W2/W3
def test_15_c3_baseline_regression() -> None:
    reg_p = OUT_DIR / "baseline_regression.json"
    if not reg_p.is_file():
        pytest.skip("baseline_regression.json not generated yet")
    reg = json.loads(reg_p.read_text())
    assert reg["n_checks"] == 22
    assert reg["max_d_c3_cm"] < 0.05
    assert reg["max_d_dt_cm"] < 0.10
    assert reg["max_d_dt_r_deg"] < 0.01


# 16. DT frame metadata order (fid, W, H) matches exp_all11_common.load_base_seq
def test_16_dt_frame_meta_matches_common_loader() -> None:
    _, _, dt_ref, _ = load_base_seq(DEFAULT_ALL11_CACHE, "04")
    z = np.load(DEFAULT_ALL11_CACHE / "seq_04_base.npz")
    dt_got = _load_dt_frames_from_base(z)
    assert len(dt_got) == len(dt_ref)
    for a, b in zip(dt_got, dt_ref):
        assert a["frame_id"] == b["frame_id"]
        assert a["W"] == b["W"] and a["H"] == b["H"]
        assert a["dt"].shape == (a["H"], a["W"])


# 17. GT exclusion from solver loader & functions
def test_17_gt_excluded_from_common_loaders() -> None:
    src = (ROOT / "scripts/experiments/exp105b_common.py").read_text()
    tree = ast.parse(src)
    fn_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    assert not any("gt" in fn.lower() for fn in fn_names)
    assert "poses/" not in src


# 18. Cache source-mixing guard (distinct S0 vs S2 metadata)
def test_18_cache_source_mixing_guard() -> None:
    s2 = json.loads((CACHE_DIR / "seq_02_s2_he.json").read_text())
    assert "boundaries_s0" in s2 and "boundaries_s2" in s2
    assert "s_ref_glim" in s2 and "s_ref_hba" in s2
    assert s2["s_ref_glim"] != s2["s_ref_hba"]
    assert len(s2["boundaries_s0"]) != len(s2["boundaries_s2"])  # Seq 02 K: 23 -> 24


# 19. Segment-bound guard across all 11 sequences
def test_19_segment_bound_guard_all11() -> None:
    man = _load_manifest()
    for s in ALL_SEQS:
        s2 = json.loads((CACHE_DIR / f"seq_{s}_s2_he.json").read_text())
        n_hba = int(man[s]["n_hba"])
        for key in ("boundaries_s0", "boundaries_s2"):
            b = np.asarray(s2[key], dtype=np.int64)
            assert np.all(np.diff(b) > 0)
            assert b[0] >= 0 and b[-1] <= n_hba


# 20. EXP-105A file immutability (SHA-256 matches manifest)
def test_20_exp105a_immutability_all11() -> None:
    man = _load_manifest()
    for s in ALL_SEQS:
        assert man[s]["hba_meta_sha_ok"] == "True"
        odom_p = EXP105A_TRAJ_DIR / s / "odom_lidar_hba.txt"
        assert sha256_file(odom_p)[:16] == man[s]["hba_sha256_16"]
