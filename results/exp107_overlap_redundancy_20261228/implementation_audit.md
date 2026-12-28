# SPADE-EXP-107 Implementation Audit

## 1. Scope, Constraints & Non-Mutation Check
- **Experiment ID**: `SPADE-EXP-107` — *Overlapping Window Information Redundancy and Its Impact on Extrinsic Calibration*
- **Base commit**: `5d9de30` (`feat/cmsc-multiscale-07`)
- **Mode**: Diagnostic & root-cause analysis only (**zero** edits to `src/`, prior committed `results/*`, or `exp104/106` CLIs/scripts; **zero** new weighting/filtering/DegGuard/hyperparameter tuning; **zero** GLIM/PyCOLMAP/BALM2/PGO re-runs).
- **GT separation**: GT extrinsic (`X_gt`) is used **solely** for post-hoc evaluation metrics (`c3_t_cm`, `dt_t_cm`, `|r_GT|`) and never enters solver residuals, weighting, provenance classification, or clustering.
- **Artifact hygiene**: Raw `.npz` caches, compiled C++ binary (`exp107_plane_provenance_cli`), and `seg_overlap/` dumps remain strictly inside the scratch cache (`/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp107_cache/`). Only compact CSVs, JSON summaries, Markdown reports, and 3 PNG/PDF figures are tracked under `results/exp107_overlap_redundancy_20261228/`.

## 2. Phase 0 — Code-Verified Facts (Answers 1–10)
1. **Scan multiplicity (`E2_PGO_WIN`, 117 segments / 11,542 unique scans)**: `{1: 7,075, 2: 4,452, 3: 15}` (max 3 overlapping windows per scan).
2. **Active residual deduplication (`dedup_by_closest_anchor=True`)**: Cross-window duplicates of the same SfM landmark (`pid`) are removed before solver evaluation by retaining only the closest-anchor window observation. Only rare cross-segment duplicates remain (`D_pid = 1.00422` at `it0`, `1.00023` at `it5` for `E2_PGO_WIN`).
3. **Plane ID scoping (`spid`)**: In `E2_PGO_WIN`, `spid` corresponds to a window-local `voxel_id` (unique per window, so `query_plane_reuse = 1.0000` by definition). In `E3_PGO_SEG`, `spid` indexes segment-level planes shared across windows (`query_plane_reuse = 1.0234` at `it0`, `1.0163` at `it5`).
4. **Classification frame**: `balm2_wrapper.transform_and_classify_planes` classifies `Ground` (`|nz| >= 0.90` & `z in [-2.6, -1.0]`), `Wall_X` (`|nz| <= 0.35`, `|nx| >= |ny|`), and `Wall_Y` (`|nz| <= 0.35`, `|nx| < |ny|`) in the window-anchor LiDAR frame `T_world_anchor`.
5. **Physical cluster definition**: Transitive connected-component clustering across planes yields clusters that can chain spatially disjoint patches (`A4_NONSHARED` midpoint offset median `44.59 cm`, p90 `320.66 cm`) without requiring raw LiDAR point overlap.
6. **Solver objective & Cauchy convention**: `Phi(xi) = 0.5 * sum_i c^2 * log(1 + (r_i / c)^2)` with `c = 0.10 m`, left-perturbation `R = Exp(phi) @ R0`, `t = t0 + dt`. Coarse optimizes 3-DoF translation; Fine optimizes 6-DoF SE(3) with Schur marginalization `H_t_marg = H_tt - H_tr @ pinv(H_rr, rcond=1e-9) @ H_rt`.
7. **`N_eff` definition**: `N_eff = 1 / sum_g p_g^2` is strictly a **contribution concentration proxy** (effective number of equally contributing groups along a direction), **never** an independent statistical sample count.
8. **Fine-stage Schur decomposition**: Computed **only** on the full system. Per-group Schur complements are **never** summed. Exact additive Fine gradient decomposition uses the fixed full-system operator `K = H_tr @ pinv(H_rr, rcond=1e-9)`: `g_t_marg_g = g_t_g - K @ g_r_g`.
9. **LOO influence**: Evaluated both via fixed-subspace linear step (`infl_fixed_t_cm`) and rank-recomputed observable-subspace linear step (`infl_recomp_t_cm`), plus 1-step exact nonlinear solver re-runs on 46 cross-window clusters across `Seq 01, 04, 06, 07`.
10. **Exact provenance CLI**: `scripts/experiments/exp107_plane_provenance_cli.cpp` replays the exact voxel/plane-fitting inputs using `g++ -O3 -std=c++17 -I/usr/include/eigen3` and emits per-plane raw LiDAR point IDs (`(scan_id, pt_idx)`).

## 3. Parity, Numerical & Unit Verification

### 3.1 Bit-Exact Regression vs `EXP-106`
- **C++ Provenance CLI parity (`Seq 04 E2_PGO_WIN`, all 4 windows vs `exp106_cache/planes_seq_04.npz`)**: `5,766 / 5,766` planes matched, `max |dc| = 0.00e+00 m`.
- **Diagnostic solver replay (`scripts/experiments/exp107_common.py`, 11 seqs × 2 conds = `22/22`)**:
  - `d_C3 = 0.0000 cm` across all 22 runs
  - `d_DT = 0.0000 cm` across all 22 runs
  - `deg_match = True` across all 22 runs (`regression_all_pass = true`)
- **End-to-end reproduction check**:
  - `E2_PGO_WIN`: Mean T = `3.1182 cm`, Median T = `2.56 cm`, Mean R = `0.1825°` (exact match to `EXP-106`).
  - `E3_PGO_SEG`: Mean T = `6.0955 cm`, Median T = `2.62 cm`, Mean R = `0.1732°` (exact match to `EXP-106`).

### 3.2 Finite-Difference Gradient & Additivity Checks (All 132 Configs)
- **Cauchy Jacobian FD check (`eps = 1e-7`)**:
  - `max |J_R - J_R_fd| = 7.694e-8` (`< 1e-7`: **PASS**)
  - `max |J_t - J_t_fd| = 7.681e-8` (`< 1e-7`: **PASS**)
- **Objective FD relative error (`eps = 1e-7`)**:
  - Coarse 3-DoF `max_rel = 4.074e-9` (**PASS**)
  - Fine 6-DoF `max_rel = 2.967e-8` (**PASS**)
  - Note: Objective absolute FD error (`max = 2.087e-6` Coarse / `1.242e-6` Fine) reflects `O(1e-7)` roundoff scaled by `H_rr ~ 1e7` on long sequences; direct Jacobian FD errors and objective relative errors are all strictly `< 1e-7`.
- **Group additivity checks (`pid`, `voxel_plane`, `cluster`, `window`, `seg`, `group`, 132 configs)**:
  - `max_rel_err(H_tt) = 2.950e-14` (**PASS**)
  - `max_rel_err(H_6) = 2.835e-14` (**PASS**)
  - `max_rel_err(g_6) = 5.715e-13` (**PASS**)
  - `max_abs_err(g_marg) = 4.320e-11` (**PASS**)
  - `max_abs_err(linearized step) = 2.186e-15` (**PASS**)
  - `max_abs_err(Fine Schur vs 6×6) = 2.415e-15` (**PASS**)
  - `full 1-step NL repro max err = 2.776e-17 m` (**PASS**)

### 3.3 Pytest Verification (`tests/test_exp107_redundancy.py`)
- **Result**: **`19/19 passed` in `0.29 s`** (15 unit tests + 4 synthetic Tests A/B/C/D).
- **Test fix note**: Initial run flagged `test_synth_C_duplicated_biased_plane_leverage` (`0.09999999999999995 > 0.09999999999999996`) because `Jx = [1,0,0]` and `Jxz = [1/sqrt(2),0,1/sqrt(2)]` decoupled identically (`x = -0.10, z = +0.10` for all `mult_x`). Fixed the synthetic setup so biased `Jx` competes against an unbiased `Jx_clean = [1,0,0]` on the same axis (`e1 = 0.0500 m`, `e5 = 0.0833 m`, strictly increasing with duplication).

## 4. Artifact & Data-Integrity Check
| File | Rows | Cols | Validation |
|---|---:|---:|---|
| `observation_redundancy.csv` | 144 | 31 | 0 blanks, 0 NaN/Inf |
| `plane_support_overlap.csv` | 192 | 34 | 0 blanks, 0 NaN/Inf |
| `physical_cluster_inventory.csv` | 7,486 | 20 | 0 blanks, 0 NaN/Inf |
| `information_contribution.csv` | 132 | 85 | 0 blanks, 0 NaN/Inf |
| `gradient_contribution.csv` | 132 | 68 | 0 blanks, 0 NaN/Inf |
| `loo_update_influence.csv` | 660 | 46 | 659/660 merged with Agent A provenance (1 unmatched: `Seq 01 E2 Coarse_it1 cid=285 Ground`, 6 res — active only at `it1`, absent from `it0`/`it5` inventory); 614 rows `nl_verified=0` have empty `nl_*` cols as expected; 0 NaN/Inf |
| `seq04_e2_e3_comparison.csv` | 6 | 43 | 0 blanks, 0 NaN/Inf |
| `exp107_summary.json` | — | — | Valid JSON, cross-agent merge & correlations verified |
