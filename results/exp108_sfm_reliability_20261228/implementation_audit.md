# SPADE-EXP-108 Implementation Audit

## 1. Scope, Constraints & Base State
- **Experiment ID**: `SPADE-EXP-108` — *SfM Landmark Geometric Reliability Audit and Its Impact on Camera–LiDAR Surface Registration*
- **Base commit**: `04b756e` (`feat/cmsc-multiscale-07`, clean working tree).
- **Mode**: Diagnostic & hypothesis-testing only (**zero** edits to `src/`, prior committed `results/*`, or existing `exp104/106/107` scripts; **zero** re-runs of GLIM, PyCOLMAP, BALM2, PGO, full Visual BA, or full re-triangulation).
- **GT separation**: GT extrinsic (`X_gt`) is strictly excluded from all SfM reliability metrics, uncertainty/covariance computations, trajectory outlier detection, and PCA normal stability. GT is used **only** for post-hoc residual evaluation, oracle comparison (`sigma_plane_oracle`), and outlier detector evaluation.
- **Camera models**: All 11 KITTI sequences (`00..10`) use single-camera distortion-free `PINHOLE` (`n_cams=1`) in `/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0/cameras.bin`.
  - Seq 00–02: `1241×376`, `fx=fy=718.86`, `cx=607.19`, `cy=185.22`
  - Seq 03: `1242×375`, `fx=fy=721.54`, `cx=609.56`, `cy=172.85`
  - Seq 04–10: `1226×370`, `fx=fy=707.09`, `cx=601.89`, `cy=183.11`

## 2. Phase 0 — Code Audit of Active SfM Pipeline (20 Items)

| # | Audit Item | Actual Implementation (File : Function : Lines) | Default Value / Behavior |
|---|---|---|---|
| 1 | SfM Landmark collection | `scripts/experiments/exp104_map_and_calib.py:build_sfm_points_for_windows` (L253–349), called by `exp107_common.py:build_sfm_with_track_meta` (L68–86) | Reads PyCOLMAP `points3D.bin` tracks + `images.bin` poses |
| 2 | Min track length | `exp104_map_and_calib.py:293, 310–312` | Global `len(tr.image_ids) >= 4` AND in-window `n_wo >= 3` over `[frame_ids[0], frame_ids[-1]]` |
| 3 | Max reprojection error | `exp104_map_and_calib.py:293` | Global COLMAP `tr.error_px <= 1.5` px |
| 4 | Min/max distance | `exp104_map_and_calib.py:260, 315–316` | Anchor Euclidean norm `2.0 <= \|\|pc\|\| <= 35.0 m` (`max_cam_dist=35.0`). Does **NOT** enforce `pc[2] > 0`! |
| 5 | Triangulation angle filtering | `exp104_map_and_calib.py:build_sfm_points_for_windows` | **None** (`spade_calib/calibration/segment_geometry.py:metric_local_points` has `min_parallax_deg=1.0`, NOT called by `E2/E3`) |
| 6 | Positive depth check | `exp104_map_and_calib.py:315–316` | **None** (Euclidean norm only; landmarks behind anchor camera are retained) |
| 7 | SfM Pose outlier detection | `exp104_map_and_calib.py` / `metric_normalization.py` | **None** |
| 8 | Segment boundary crossing tracks | `exp104_map_and_calib.py:303–327` | Evaluated independently per `seg_id`; a track with `>=3` obs in windows of two segments enters BOTH (`0.023%–0.422%` cross-seg `D_pid` in `EXP-107`) |
| 9 | Segment scale assignment | `src/spade_calib/selection/metric_normalization.py:215–243` + `exp104_map_and_calib.py:314` | `s_ref` scales `t_cw` & `tr.xyz` globally; then `alpha_k[sp.seg_id]` scales `R_anc @ tr.xyz + t_anc` → `s_k_eff = s_ref * alpha_k[seg_id]` |
| 10 | Anchor frame selection | `exp106_common.py:get_seq_w2_specs` → `exp104_window_and_pgo.py:generate_windows_w2` | `win_size=81, nom_step=60, scan_stride=2`; anchor = window midpoint |
| 11 | `dedup_by_closest_anchor=True` | `exp104_map_and_calib.py:323–327` | Within each `seg_id`, multi-window `point3D_id` assigned to window minimizing `(abs(anchor_frame - median(tr_fids)), win_id)` |
| 12 | PCA neighbor count & radius | `scripts/experiments/eval_normal_c2f_calib.py:attach_sfm_normals` (L54–81) | `k_nn=15`, `max_rad=1.2 m` (`dists[:, -1] <= 1.2`) |
| 13 | PCA planarity threshold | `eval_normal_c2f_calib.py:70–79` | Ascending `l0 <= l1 <= l2` of `cov = (dif^T dif) / k_nn`; requires `l0 / l1 <= 0.10` AND `l1 >= 0.01` |
| 14 | Normal orientation / sign | `eval_normal_c2f_calib.py:74–77` | `eigvecs[:, :, 0]`, flipped so `dot(normal, pts) <= 0` (toward anchor camera origin) |
| 15 | `has_n` flag | `eval_normal_c2f_calib.py:79` | `(dists[:, -1] <= 1.2) & ((l0 / l1) <= 0.10) & (l1 >= 0.01)` |
| 16 | SfM vs LiDAR normal check | `exp107_common.py:176–182`, `eval_c3_degguard_all11.py:167–174` | `n_sfm_l = sfm_n @ R_cl`; `\|n_sfm_l · plane_n\| >= 0.866` (`cos 30°`) |
| 17 | Ray consistency check | `exp107_common.py:178–188` | `ray_l = (pc / \|\|pc\|\|) @ R_cl`; `ray_l · plane_n <= -0.174` (`cos 80°` front-facing) |
| 18 | Current SfM distance weight | `exp104_map_and_calib.py:331` vs `eval_c3_degguard_all11.py` / `exp107_common.py` | **CRITICAL**: `sfm_w = 1 / sqrt(1 + (rng/20)^2)` is computed and stored in `item["sfm_w"]`, **but NEVER USED by the active C3 solver**! Active solver uses uniform `base_weight = 1.0` + Cauchy `f_scale = 0.10 m` (`w_eff = 1/(1+(r0/0.10)^2)`). |
| 19 | Existing uncertainty / covariance | Active `E2/E3` pipeline | **None** |
| 20 | Coarse (`it0..2`) vs Fine (`it3..5`) | `exp107_common.py:134–215`, `eval_c3_degguard_all11.py:112–210` | `radii=[3.0,2.2,1.5,1.2,1.0,0.9]`, `max_perp_wall=[2.20,1.20,0.60,0.40,0.30,0.25]`, `max_perp_gnd=[1.50,1.00,0.40,0.25,0.18,0.15]`, `k_cand=8`. Coarse: `has_n & ndot>=0.866` only, M3 OFF, 3-DoF t. Fine: `has_n` uses `ndot>=0.866` else `rdot<=-0.174`, M3 ON, 6-DoF SE(3) if non-degenerate. |

## 3. Seq 04 Frame 102 Pose Outlier Audit
- Verified in `/home/myungw00/PROJECT/pycolmap/output_kitti04_ov5/sparse/0/images.bin`:
  - `f=100` (`img_id=101`): `n_2d=1,463`, `C_metric=[-42.58, -5.93, -29.52] m`
  - `f=101` (`img_id=102`): `n_2d=1,424`, `C_metric=[-41.48, -5.78, -28.76] m`
  - **`f=102` (`img_id=103`)**: **`n_2d=108`**, **`C_metric=[240.02, -47.91, 43.03] m`** (~294.7 m outlier jump inside `s00_w01`, `frames 60..140, anc=100`)
  - `f=103` (`img_id=104`): `n_2d=1,454`, `C_metric=[-39.27, -5.46, -27.25] m`
  - `f=104` (`img_id=105`): `n_2d=1,570`, `C_metric=[-38.17, -5.30, -26.48] m`
- Track membership: `104` total COLMAP tracks include `f=102`; `61` pass `len>=4 & err<=1.5`.
- Active residual hits:
  - `E2_PGO_WIN`: `it0=0`, `it1=0`, `it5=1`
  - `E3_PGO_SEG`: `it0=0`, `it1=0`, `it5=1`
- GT-free consecutive pose-jump outlier detector (`detect_pose_jumps_gt_free`, threshold `max(10 * med_dt, 20.0 m)` or `45°` vs local neighbor median): **`Seq 04` `n_flagged=1` (`Frame 102`, `TP=1, FP=0, FN=0`)**, and **`0` false positives across all other 10 sequences**.
- Because there is **no** SfM pose outlier detector in the active pipeline, `f=102` enters the pipeline unflagged and is only filtered indirectly if tracks fail `n_wo>=3` / distance / normal checks.

## 4. Cache Parity & Numerical Verification

### 4.1 Bit-Exact Parity vs `EXP-107` (All 11 Sequences)
- `scripts/experiments/exp108_common.py` built `sfm_cache_seq_{00..10}.npz` (`2,810,665` unique active PIDs, `2,844,218` window-local landmarks across all 11 sequences):
  - `max |lm_xyz_anchor - it0_P_c| = 0.00e+00 m` across **all 11/11 sequences** (`n_missing = 0`).
  - `max |r0_recomp - r0_exp107| <= 1.47e-14 m`.
  - `colmap_vs_recomp_err_med_px = 0.0 px` across **all 11/11 sequences**.
  - Duplicate same-frame observations (`dup_same_f`, dual-orientation SIFT matches at `~0.1–2 px`) were detected in `images.bin` (e.g., `1,481` in Seq 04, `8,669` in Seq 06) and deduplicated to the lowest-reprojection observation per unique camera frame before covariance assembly so correlated keypoints never artificially shrink `σ`.

### 4.2 Agent A Covariance & Scale-Invariance Checks
- `max_scale_identity_rel_err (s_eff^2 * Σ_raw vs Σ_metric) = 1.91e-12` across all 11 sequences.
- `n_rank_def_pid = 0` and `n_neg_depth_obs = 0` across all `2,810,665` active unique PIDs.
- Behind-anchor landmarks (`lm_anc_z_m <= 0`) account for `30–47%` of window landmarks (`Seq 04`: `9,557/21,304`, `Seq 01`: `9,797/20,824`), yet all have strictly positive depth in their actual observing cameras.
- Conditional covariance caveat: camera poses, intrinsics, and segment scale are fixed; excludes pose/intrinsic/scale uncertainty, observation correlation, feature bias, and wrong data association.
- Analytical `σ_depth` vs empirical 2D-noise (`σ_px=1.0 px`) RMS displacement Spearman correlation: **`0.962–0.971`** across all 11 sequences (`n=1,000` stratified landmarks/seq).

### 4.3 Pytest Verification (`tests/test_exp108_sfm_reliability.py`)
- **Result**: **`16/16 PASSED` in `0.40 s`**, covering projection Jacobian FD, Hessian symmetry, covariance PSD, `s^2` scaling, `R Σ R^T` rotation transform, synthetic stereo `σ_Z ≈ Z^2 sqrt(2) σ_px / (f B)` (`<1%`), baseline scaling, near-zero parallax rank deficiency, negative-depth exclusion, behind-anchor validity, plane-normal projected variance FD, normal sign invariance, PCA eigenvalue ordering (`P+L+S=1`), synthetic planar normal recovery (`<1e-3 deg`), held-out observation leakage (`0.0` change), and `EXP-107` regression parity.

### 4.4 Output CSV Integrity
| File | Rows | Cols | Notes |
|---|---:|---:|---|
| `sfm_quality_per_seq.csv` | 11 | 22 | 0 blanks, 0 NaN/Inf |
| `landmark_uncertainty_summary.csv` | 176 | 13 | 0 blanks; 2 `nan` in `normal_err_med_deg` (`Seq 01 E2/E3 Fine_it5 Wall_Y`, 0 `has_n=True` pts) |
| `empirical_stability.csv` | 11 | 19 | 0 blanks, 0 NaN/Inf |
| `normal_reliability.csv` | 11 | 17 | 0 blanks, 0 NaN/Inf |
| `correspondence_quality.csv` | 66 | 18 | 0 blanks, 0 NaN/Inf |
| `reliability_prediction.csv` | 108 | 22 | Macro rows leave `prev_*` NaN & non-macro rows leave CI cols blank by design |
| `seq04_failure_groups.csv` | 7 | 16 | 0 blanks, 0 NaN/Inf |
| `optimization_contribution.csv` | 5 | 10 | 0 blanks, 0 NaN/Inf |
