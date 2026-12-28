# SPADE-EXP-109 Implementation Audit

## 1. Scope & Base State
- **Experiment ID**: `SPADE-EXP-109` — *Distance and PCA Confidence-aware Surface Registration* (paired with `EXP-108` Evaluation Correction)
- **Base commit**: `cd3973a` (`feat/cmsc-multiscale-07`, clean working tree)
- **Strict non-mutation**: Zero edits to `src/`, prior committed `results/*` (including `results/exp108_sfm_reliability_20261228/`), or prior `exp104/106/107/108` scripts. Zero GLIM/PyCOLMAP/BALM2/PGO/HBA/Visual BA re-runs.

## 2. Phase 0 Audit — `sfm_w` Usage Path (10 Items)
1. **Where computed**: `scripts/experiments/exp104_map_and_calib.py:build_sfm_points_for_windows` (L314–316, L331) → `pts_w = 1.0 / sqrt(1.0 + (rng / 20.0)^2)` stored in `item["sfm_w"]`.
2. **Optical depth?**: **No** (`pc[2]` is NOT used).
3. **Anchor-camera Euclidean range?**: **Yes** (`rng = np.linalg.norm(pc)` where `pc = alpha_k[seg_id] * (R_anc @ tr.xyz_norm + t_anc_norm)`).
4. **Observing-camera distance?**: **No**.
5. **Metric distance after segment scale?**: **Yes** (`s_k_eff = s_ref * alpha_k[seg_id]`, hard range gate `2.0 <= rng <= 35.0 m`).
6. **Used in Ground Pre-alignment?**: **No** (`eval_ground_prealign_all11.py:estimate_ground_offset_prealign` L52–120 uses only hard range `2.0 <= ||sfm_c|| <= 30.0 m`).
7. **Used in Coarse / Fine C3 solver?**: **No** (`eval_c3_degguard_all11.py`, `exp101_cluster_guard.py`, `exp107_common.py` all use uniform `base_weight = 1.0` + Cauchy `f_scale = 0.10 m`).
8. **Used in D1 DegGuard?**: **No**.
9. **Any other distance weighting in active C3/DegGuard?**: **None**.
10. **Why unused (Git history verified: `005f5b5` → `e951cb9`)**:
    - In `005f5b5:scripts/experiments/run_balm2_p2plane_calib.py:149,224`, `sfm_w` **was** multiplied inside `w_qual = sfm_w * w_vox * w_th` inside the residual.
    - In `e951cb9:scripts/experiments/eval_normal_c2f_calib.py:13`, the pipeline intentionally switched to **`L0_unweighted`** (dropping `w_qual`), while `sfm_w` remained computed and stored in window dicts for backward compatibility.

## 3. Existing PCA Processing
- `eval_normal_c2f_calib.py:attach_sfm_normals` (L54–81): `k_nn=15`, `cov = (dif^T dif) / 15`, `eigh` ascending `[l3, l2, l1]` (`l1 >= l2 >= l3 >= 0`).
- `has_n = (dists[:, -1] <= 1.2) & (l3 / l2 <= 0.10) & (l2 >= 0.01)`.
- Coarse (`it0..2`) requires `has_n == True & |n_sfm_l · n_lidar| >= 0.866`, so **all Coarse correspondences already satisfy `l3/l2 <= 0.10` (`w_pca in [0.90, 1.0]`)**!
- Fine (`it3..5`) permits `has_n == False` via front-facing ray check (`ray_l · n_lidar <= -0.174`), where `l3/l2` spans `[0, 1]` and `w_pca` produces much wider differentiation!

## 4. Robust Optimization & External Confidence Formulation
- Built-in SciPy `1.11.4` `least_squares(..., method="trf", loss="cauchy", f_scale=0.10, x_scale="jac", ftol=1e-9, xtol=1e-9)` minimizes:
  `0.5 * f_scale^2 * sum_i log(1 + (r_i / f_scale)^2)`
- `exp109_weighted_solver.py:make_weighted_cauchy_loss(c_tilde)` multiplies `rho(z), rho'(z), rho''(z)` **externally** by `c_tilde_i`, minimizing:
  `0.5 * f_scale^2 * sum_i c_tilde_i * log(1 + (r_i / f_scale)^2)`
  preserving the exact robust transition scale `f_scale = 0.10 m`.
- Verified equivalence on SciPy `1.11.4`:
  - `c_tilde = 1` vs built-in `loss="cauchy"`: `x diff = 4.3e-11`, `cost diff = 2.2e-16`
  - Weighted objective exact match: `0.0`
  - Weighted gradient FD error: `2.6e-10`
  - Constant scaling `c = 2.0` vs `c = 1.0`: `x diff = 3.0e-10`
  - External `c_i * rho(r_i^2)` vs internal `rho(c_i * r_i^2)`: `x diff = 0.0168` (strictly distinct!)
- Per-outer-iteration normalization against existing IRLS weights `a_i = 1 / (1 + (r_i / 0.10)^2)`:
  `c_tilde_i = c_i * sum(a_j) / sum(a_j * c_j)`, ensuring `sum(a_i * c_tilde_i) == sum(a_i)`.
  Caveat: mean normalization preserves total scalar weight mass, NOT per-direction eigenvalues or group shares.
- DegGuard uses the **exact same** `w_eff = a_irls * c_tilde` as the solver; `orig`, `unnormalized`, and `normalized` observability are logged side by side at every iteration.

## 5. Verification & Regression Status
- **EXP-108 Evaluation Correction (`exp108_eval_correction.py`, `32.89 s`)**:
  - Bit-exact replay of `EXP-108` `P→NP R_any` (`70.03%–96.02%`, diff `0.00%`) and `ang_rms_med_deg` (`9.635°–16.395°`, diff `0.000°`) across all 11 sequences.
- **EXP-109 Pilot & All-11 Regression (`run_exp109_ablation.py`, `69.98 s`)**:
  - `A0_BASELINE` reproduced `EXP-106/107` bit-exact across all 11 `E2_PGO_WIN` + `Seq 04 E3_PGO_SEG` runs (`|ΔC3| <= 0.02 cm`, `|ΔDT6| <= 0.10 cm`, `deg_match = 1`).
  - `n_unnorm_only_deg_flips = 0`, `n_norm_fallback_events = 0`.
- **Pytest (`tests/test_exp109_confidence_weighting.py`)**: **`20/20 PASSED` in `0.23 s`**.
- **Runtime overhead (`E2_PGO_WIN`, All 11 total)**: `conf_overhead = 0.075–0.076 s`, `c3_solve = 2.20–2.37 s` (baseline `2.30 s`), `dt6 = 3.42–3.63 s`.
