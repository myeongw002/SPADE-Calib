# SPADE-EXP-110 Implementation Audit

## 1. Scope & Non-Mutation Guarantee
- **Experiment ID**: `SPADE-EXP-110` — *Point-to-Plane Correspondence Selection Ablation*
- **Base commit**: `9a16456` (`feat/cmsc-multiscale-07`, clean working tree)
- **Config version / hash**: `exp110_v1` / `05453999a8407df0`
- **Strict non-mutation**: Zero edits to `src/`, prior committed `results/*`, or prior `exp104..109` scripts. Zero GLIM/PyCOLMAP/BALM2/PGO/HBA re-runs. Zero EXP-109 confidence weighting. Zero figures/PNG/PDF generated.

## 2. Verified Active Baseline Parameters (`exp110_common.py`)
Verified verbatim against `eval_c3_degguard_all11.py`, `exp107_common.py`, and `eval_p1_ablation_all11.py`:
- Search radius: `[3.0, 2.2, 1.5, 1.2, 1.0, 0.9]` m
- Ground perp gate (`plane_grp == 0`): `[1.50, 1.00, 0.40, 0.25, 0.18, 0.15]` m
- Wall perp gate (`plane_grp in {1, 2}`): `[2.20, 1.20, 0.60, 0.40, 0.30, 0.25]` m
- `fine_start_it = 3` (`Coarse`: `it=0..2`, `Fine`: `it=3..5`, `use_m3 = is_fine`)
- `normal_cos_thresh = 0.866`, `ray_cos_thresh = 0.174`, `k_cand = min(8, n_planes)`
- Solver: exact `exp107_common.py` `B0` loop (`loss="cauchy"`, `f_scale=0.10`, `eig_thresh=1.0`, `rot_eig_thresh=10.0`, `use_schur_target=is_fine`, `compute_schur_loo=is_fine`, `max_nfev=80/60`, `ftol=xtol=1e-9`)
- DT6: verbatim `eval_p1_ablation_all11.solve_dt_refine_v2(X_c3, dt_frames, K_dt, rot_prior_deg=None, oob_penalty=True)`
  - *API note*: `solve_dt_refine_v2` returns keys `n_dt`, `med_dt_px`, `oob_ratio`, `opt_success`, `opt_status` (does not expose `res.nfev`; `dt_nfev` recorded as `-1`, `hard_discard = int(not opt_success)`, `opt_status == 0` indicates hitting `max_nfev=45`).
  - *Minor reporting-helper note*: `exp110_evaluation.compute_overall_table` uses `bool(r.get("c3_deg", 0))`, so passing raw `csv.DictReader` string `"0"` would evaluate `True`; `analyze_exp110_accuracy.py` casts `int(r["c3_deg"])` explicitly, matching `runner_meta.json` (`n_deg = 0` everywhere). Frozen script left untouched.

## 3. Plane Normal Orientation Audit & Finite Patch Hulls
- **Legacy orientation (`exp106_common.py:325-331`)**: Ground (`grp==0`) oriented to `n_z >= 0`; Wall (`grp in {1, 2}`) oriented to `n · c_anc <= 0` (toward Window Anchor LiDAR origin). Raw octree PCA eigenvector sign is arbitrary.
- **C++ streaming hull extractor (`exp110_patch_hull_cli.cpp`)**: Compiled cleanly (`g++ -O3 -std=c++17 -I/usr/include/eigen3 -Wall -Wextra`, 0 warnings). Pass 1 clones bit-identical 3-layer adaptive octree extraction; Pass 2 collects exact inlier `(u, v)` projections & raw LiDAR sensor-side dot products `n_w · (o_m - p_w_m) / ||...||`, verifies exact `n_collected == n_points`, and computes exact CCW 2D convex hulls via Andrew's monotone chain.
- **All-12 bundle cache verification (`SCRATCH/exp110_cache/patch_hull_seq_*.npz`)**:
  - `1,490,449` exported planes / `430,277` passing planes / **`430,277` valid hulls (`0` invalid)**
  - `exact_order = True` on `12/12` jobs; `max_dc_m = 5.00e-08 m` on `11/12` (`5.00e-07 m` on long highway `Seq 01`, half-ULP of `exp106` `setprecision(10)` CSV); `min_abs_ndot >= 0.999999999918`
  - **`orient_reliable = 425,207 / 430,277` (`98.82%` pooled, range `98.13%–99.08%`, `sensor_side_frac` median `1.00`, p10 `1.00`)**
  - Anchor-origin normal orientation disagrees with true raw LiDAR sensor side on **`4.60%` (`04 E2`), `8.65%` (`04 E3`), and `9.44%` (`06 E2`)** of Wall planes (vs `0.25%–0.48%` of Ground planes).
- **Convex hull limitation**: 2D convex hulls can bridge interior holes or disconnected non-convex regions of a planar support patch.

## 4. Actual Observation Ray Cache (`exp110_observation_cache.py`)
- Built from `exp108_cache/sfm_cache_seq_{00..10}.npz` (`11/11 PASS` in `~6 s` wall / `20.71 s` summed).
- Deduplicates dual-orientation same-frame SIFT matches, keeps behind-anchor landmarks (`xyz_anchor[:, 2] <= 0`), filters to same scale segment (`boundaries[seg] <= fid < boundaries[seg+1]`) and positive observing-camera depth (`z_obs > 0`).
- Verifies exact translation cancellation (`r_l = r_c @ R_cl`) and anchor-frame equivalence (`max_anchor_equiv_err <= 3.14e-13`, `max_unit_norm_err <= 3.33e-16`, `n_lm_lt2_obs = 0` across all 11 sequences).
- Viewing-direction consistency only; does **not** perform occlusion/depth-ordering or physical surface identity verification.

## 5. Verification & Regression Summary
- **Unit tests (`pytest -v tests/test_exp110_*.py`)**: **`54/54 PASSED` in `7.45 s`** (legacy bit-exact parity `10`, gate/perp 9 edge cases `12`, finite patch 10 geometric cases + 3 pilot parity `13`, obs-ray 9 cases + 2 pilot caches + live patch integration `12`, runner/stats/checkpoint `7`).
- **`M0_LEGACY` regression vs `EXP-106`**: **12/12 bundles EXACT** (`max |a0_d_c3_vs_106_cm| = 0.0`, `max |a0_d_dt_vs_106_cm| = 0.0`, `a0_deg_match = 1`).
- **Execution integrity**: `60/60` calibration runs, `0` NaNs, `360/360` C3 `opt_status = 2`, `60/60` DT6 `opt_success = 1`, `0/60` DT6 hard discards, `0/60` DT6 OOB, `0` hull fallbacks, `0` obs-ray fallbacks.
