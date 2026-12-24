# SPADE-EXP-105B — Implementation & Regression Audit

- **Experiment**: `SPADE-EXP-105B` (*HBA-based Multi-scale Hand-Eye Initialization, Fixed-pose Plane Extraction and End-to-End Extrinsic Calibration Evaluation*)
- **Repository / Branch**: `myeongw002/SPADE-Calib` @ `feat/cmsc-multiscale-07` (base HEAD: `ae39ae8`)
- **HBA Source Label**: **"HBA + numerical guard, EXP-105A"** (`hku-mars/HBA` commit `a0cdd474996fd9bb76888c8d1839b49b70aa0818`, `GPLv2`, `judge_eigen()` `0/0` guard)
- **Held-out Plane Label**: **"Plane-fitting held-out scan consistency"** (`heldout_mod=5, heldout_rem=2`)
- **Frozen Constraints**: Zero edits under `src/`, zero HBA/GLIM/PyCOLMAP re-runs, zero hyperparameter/threshold/voxel/window/DT tuning, zero GT leakage into solvers, read-only on `EXP-105A` outputs.

## 1. Phase 0 Input & Coordinate Manifest (`input_manifest.csv`)

All **11/11** KITTI Odometry sequences (`00–10`) passed every Phase 0 check:

- `n_glim == n_hba == n_kitti - 10` on all 11 sequences (`23,091` total scans).
- `fids_eq_arange = True` (strictly increasing `0..N-1`).
- `ts_glim_hba_match = True`, `glim_kitti_max_dt_ms = 0.0000 ms`, `hba_kitti_max_dt_ms = 0.0000 ms` against `times.txt + 1.0 s`.
- `glim_nonfinite = 0`, `hba_nonfinite = 0` across all 11.
- SE(3) orthonormality: `max_ortho_err <= 1.11e-15`, `min_det >= 0.9999999999999986` on both GLIM64 and HBA.
- `bound_within_hba = True` on all 11 (`glim_bound_end <= n_hba`; Seq `01` has `1,074` COLMAP frames vs `1,091` LiDAR frames).
- `hba_meta_sha_ok = True` on all 11 (disk SHA-256 matches `EXP-105A` `pose_metadata.json`).

## 2. Bugs Caught & Fixed Before Final Evaluation

During regression verification of `scripts/experiments/run_exp105b_calibration.py`, five schema/convention bugs were caught and fixed before generating the final All-11 results:

1. **`_build_item` missing keys**: added `win_idx`, `anchor_frame`, flattened `**plane_dict`, `tree` (`cKDTree`), and `**sfm_d` to match `run_exp104_all11._build_item`.
2. **`_load_dt_frames_from_base` swapped `(H, W)`**: `all11_cache` stores `dt_meta_{i}` as `(fid, W, H)` (verified against `exp_all11_common.load_base_seq`). Fixed order and eliminated the NumPy scalar deprecation warning via `np.asarray(...).item()`.
3. **Diagnostic key names in `_run_calib_method`**: updated `_stage_err` to read `t_l2_cm` (instead of `t_cm`) and `weak_c0` to filter `matrix == "H_tt"` and read `dominance_htt`, `N_eff_htt`, `I_loo_j` from `exp101_cluster_guard`.
4. **Plane extractor held-out parity**: updated `extract_planes_streaming` calls from `heldout_mod=0, heldout_rem=0` to `heldout_mod=5, heldout_rem=2` for exact parity with `EXP-104 W3_OVERLAP_PGO_LOCAL` and `exp105b_plane_quality.py`.
5. **`aggregate_all` propagation key names**: fixed `scale_accuracy_per_segment.csv` column `condition` (was `cond`) and `heldout_scan_residual.csv` column `pooled_med_cm` (was `ho_med_cm`), and removed a dead `if False` placeholder line.

Also verified `load_kitti_K2("06")` vs `all11_cache/seq_06_base.npz["K"]`: `max |K1 - K2| = 0.0`, and `dt_map_0.dtype == float32`, `dt_pts_0.dtype == float64`.

## 3. Regression Verification Summary

| Check | Scope | Result | Notes |
|---|---|---|---|
| `S0_GLIM_ADAPTIVE` scale seg & HE | 11/11 seqs vs `all11_cache` | **PASS** | 11/11 boundaries identical, `max \|d_sref\| = 0.000e+00`, `max \|d_alpha\| = 0.000e+00`, `max \|d_X_he\| = 0.000e+00` |
| `S1`/`S2` HBA feed verification | 11/11 seqs | **PASS** | `cmp_he.inputs(..., g64=HBA_TRAJ_PATTERN)` genuinely loads HBA (`X_he_s2 != X_he_s0` on all 11) |
| `P2_BALM_PGO` fixed-pose planes | 395 `W2` windows vs `EXP-104 W3` | **PASS** | `max \|dn\| = 0`, `max \|d_th_med\| = 0.0000 cm`, `max \|d_ho_win_med\| = 0.0000 cm` |
| C++ vs Python held-out split | 1,580 extractions | **PASS** | `1,495/1,580` exact single-point match (`max \|d_med\| = 0.0048 cm`) |
| `M1_BALM_LOCAL_LEGACY` vs `EXP-104 W2` | 11/11 seqs | **PASS (11/11)** | `max_d_c3_cm = 0.0000 cm`, `max_d_dt_cm = 0.02 cm`, `max_d_dt_r_deg = 0.004°` |
| `M2_BALM_PGO` vs `EXP-104 W3` | 11/11 seqs | **21/22 <0.05 cm (all C3 exact)** | `max_d_c3_cm = 0.0000 cm` on all 22/22 checks; single check above `0.05 cm`: Seq `06` `M2_BALM_PGO` DT `1.75` vs `1.81 cm` (`d_dt_t_cm = 0.06 cm`, `d_dt_r_deg = 0.000°`, identical `dt_med_dt_px = 1.29`, benign SciPy `trf` plateau variance) |

## 4. GT Exclusion, Source Purity & Immutability

- **GT exclusion**: `exp105b_common.py` AST contains no GT helper functions and no `poses/` reference (`test_17` PASS). GT is used strictly post-hoc in `pack_eval` and `eval_scale_consistency_vs_accuracy`.
- **Source purity**: Zero files modified under `src/`. All `EXP-105A` trajectories/metadata verified unchanged via SHA-256 (`test_20` PASS).
- **Cache isolation**: `seq_{s}_s2_he.json` keeps distinct `s_ref_glim` vs `s_ref_hba` and `boundaries_s0` vs `boundaries_s2` (`test_18` PASS).
- **Unit & regression tests**: `pytest tests/test_exp105b_hba_calibration.py -q` → **`20 passed in 0.95s`**.

## 5. Artifacts Generated

- Scripts: `scripts/experiments/exp105b_common.py`, `exp105b_scale_he.py`, `exp105b_plane_quality.py`, `run_exp105b_calibration.py`, `plot_exp105b_calibration.py`
- Tests: `tests/test_exp105b_hba_calibration.py`
- Results (`results/exp105b_hba_calibration_20261224/`): `experiment_config.yaml`, `input_manifest.csv`, `motion_pair_comparison.csv`, `scale_segments_per_seq.csv`, `scale_accuracy_per_segment.csv`, `scale_accuracy_summary.csv`, `he_calibration_per_seq.csv`, `he_observability.csv`, `plane_quality_per_window.csv`, `plane_quality_per_seq.csv`, `heldout_scan_residual.csv`, `plane_support_summary.csv`, `baseline_regression.json`, `window_inventory.csv`, `surface_iteration_trace.csv`, `cluster_guard_diagnostics.csv`, `dt_solver_diagnostics.csv`, `calibration_per_seq.csv` (77 rows), `calibration_summary.csv`, `paired_statistics.csv`, `improvement_propagation.csv`, `runtime_summary.csv`, `exp105b_summary.json`, `extrinsics/*.json` (77 files), `figures/fig{1..7}_*.{png,pdf}` (14 files).
