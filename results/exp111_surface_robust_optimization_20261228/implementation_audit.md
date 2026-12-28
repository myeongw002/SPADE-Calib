# SPADE-EXP-111 Implementation Audit

- **Experiment**: `SPADE-EXP-111` — *Surface Robust Optimization and Convergence Basin Audit*
- **Config Version / Hash**: `exp111_v1` / `a9fd968ecc98cbb5`
- **Repository Branch / Base Commit**: `feat/cmsc-multiscale-07` / `223b791`
- **Output Directory**: `results/exp111_surface_robust_optimization_20261228/`
- **Python / SciPy**: Python 3.12 / SciPy `1.11.4`
- **Single-thread BLAS**: `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1` (set prior to NumPy/SciPy import in all `exp111` modules).

---

## 1. `f_scale` Git Provenance Audit

| Commit | Date | File / Line | Behavior |
|---|---|---|---|
| `e951cb9` | 2026-12-18 | `scripts/experiments/eval_normal_c2f_calib.py:242-276` | Coarse-to-Fine schedule `f_it = 0.30 (it=0), 0.20 (it=1), 0.10 (it>=2)` via custom `outer_cauchy(z)` passed to `scipy.optimize.least_squares(..., method="trf")`. |
| `0bf52a9` | 2026-12-18 | `scripts/experiments/eval_c3_degguard_all11.py:61,187-188` | Switched solver loss to fixed `f_scale = 0.10 m`, while DegGuard used widened coarse scale `c_scale = max(f_scale, 0.5 * mp_g)` (`is_fine=False`) vs `f_scale` (`is_fine=True`). |
| `3d7670d` | 2026-12-23 | `scripts/experiments/eval_c3_degguard_all11.py:108,261` | Promoted **EXP-097 / DEC-021 (D1)** unified consistent scale `c_scale = f_scale = 0.10 m` as default (`legacy_coarse_c_scale=False`). |

**Key implication**: `R1_CAUCHY_C2F` (`0.30/0.20/0.10 m`) in EXP-111 directly tests the historical `e951cb9` C2F schedule against the current `3d7670d` fixed `0.10 m` baseline (`R0_BASELINE`).

---

## 2. SciPy `1.11.4` Loss Definitions & Parity Verification

In `scripts/experiments/exp111_common.py`, `eval_loss_terms(r, loss_name, f_scale, weights)` mirrors SciPy `1.11.4` `least_squares` robust loss convention exactly. For residual $r_i$ and scale $c$ ($c = 1$ for `linear`, $c = \text{f\_scale}$ otherwise), let $z_i = (r_i / c)^2$:

$$
L_i(r_i) = \tfrac{1}{2} w_i c^2 \rho(z_i), \qquad
L'_i(r_i) = w_i r_i \rho'(z_i), \qquad
w_i^{\mathrm{IRLS}} = w_i \rho'(z_i), \qquad
L''_i(r_i) = w_i \bigl(\rho'(z_i) + 2 z_i \rho''(z_i)\bigr).
$$

| Loss | $\rho(z)$ | $\rho'(z)$ | $\rho''(z)$ | Concavity / Note |
|---|---|---|---|---|
| `linear` | $z$ | $1$ | $0$ | Convex; scale-invariant ($c=1$). |
| `cauchy` | $\ln(1+z)$ | $(1+z)^{-1}$ | $-(1+z)^{-2}$ | Non-convex; redescending. $L''(r) < 0$ for $|r| > c$. |
| `soft_l1` | $2(\sqrt{1+z}-1)$ | $(1+z)^{-1/2}$ | $-\tfrac{1}{2}(1+z)^{-3/2}$ | Convex, $C^\infty$; $L''(r) = (1+z)^{-3/2} > 0$. |
| `huber` | $z$ ($z\le 1$), $2\sqrt{z}-1$ ($z>1$) | $1$ ($z\le 1$), $z^{-1/2}$ ($z>1$) | $0$ ($z\le 1$), $-\tfrac{1}{2}z^{-3/2}$ ($z>1$) | Convex, $C^1$; at $|r|=c$ ($z=1$), uses SciPy's left-derivative convention ($z\le 1 \Rightarrow \rho''=0, L''=1$). |

**Triggs second-order modification** (`scipy_mod_weight`): matches SciPy `_lsq/common.py:scale_for_robust_loss_function`:
$$
\gamma_i = \max\!\left(0,\; 1 + 2 z_i \frac{\rho''(z_i)}{\rho'(z_i)}\right), \qquad w_i^{\mathrm{scipy\_mod}} = w_i \rho'(z_i)\gamma_i.
$$
When $\gamma_i = 0$ (e.g., Cauchy $|r_i| > c$), SciPy clamps the negative curvature contribution to $0$.

**Verified parity**:
- Unit tests (`tests/test_exp111_robust_solver.py`, `tests/test_exp111_landscape.py`): SciPy `1.11.4` loss parity error $< 10^{-14}$ across all 4 losses.
- Full 10-case landscape run (`landscape_meta.json`): `max_cost_parity_err = 5.684e-14`.

---

## 3. Exact Coarse Residual Linearity & Curvature Matrix Definitions

During the 3-DoF translation-only Coarse stage (`Coarse_it0/1/2`, rotation $R_0$ fixed), the point-to-plane residual is strictly affine in camera-frame translation $t$:
$$
r_i(t) = n_i^\top \bigl(R_0^\top(P_i^c - t) - C_i^p\bigr) = a_i^\top t + b_i,
$$
with $a_i = -R_0 n_i$ (`J_t = -U_c`, where $U_c = N_p R_0^\top$) and $b_i = n_i^\top (R_0^\top P_i^c - C_i^p)$.

Because $\nabla_t^2 r_i(t) = 0$ identically, the four $3\times 3$ matrices compared in `exp111_landscape.py` and `exp111_robust_solver.py` are:

1. **Exact Hessian**: $H_{\mathrm{exact}}(t) = A^\top \operatorname{diag}\!\bigl(L''(r(t))\bigr) A$ (can be indefinite/negative definite under Cauchy when $|r_i|>c$).
2. **IRLS Gauss-Newton matrix**: $H_{\mathrm{IRLS}}(t) = A^\top \operatorname{diag}\!\bigl(w^{\mathrm{IRLS}}(r(t))\bigr) A$ (always PSD).
3. **SciPy Triggs-modified matrix**: $H_{\mathrm{scipy\_mod}}(t) = A^\top \operatorname{diag}\!\bigl(w^{\mathrm{scipy\_mod}}(r(t))\bigr) A$ (always PSD).
4. **DegGuard matrix**: $H_{\mathrm{degguard}}(t)$ computed by `compute_robust_observability(...)` in `exp111_robust_solver.py`.

**Parity check**: `max |H_degguard - H_irls| = 2.910e-11` across all 30 case-stage pairs (`analysis_mechanism.json`).

---

## 4. Numerical Fixes & Bonus Discovery

### 4.1 Cauchy IRLS ULP Expression-Order Fix (`exp111_robust_solver.py:203`)
- **Symptom (Pilot 1)**: On `Seq 04 E2_PGO_WIN M3_FINITE_PATCH R0_BASELINE`, `X_c3` differed from `exp101_cluster_guard` B0 by only `4.39e-9 m` (`4.39 nm`, `dc3 = 0.00000 cm`), yet `solve_dt_refine_v2` flipped by **`+18.31 cm`** (`43.04 cm, med_px=2.97, status=2` → `61.35 cm, med_px=2.99, status=2`).
- **Root cause**: Floating-point evaluation order difference (`1.0 / (1.0 + r*r / f_scale**2)` vs `1.0 / (1.0 + (r / f_scale)**2)`) introduced a `~1e-16` ULP drift in `w_eff` → `H_tt` → `eigh` / `V_obs`, which propagated to a `4.39 nm` change in `X_c3` and crossed a chaotic basin boundary inside the ill-conditioned `DT6` solver on `Seq 04 E2 M3`.
- **Fix**: Aligned line 203 of `scripts/experiments/exp111_robust_solver.py` to match `exp101_cluster_guard` B0's exact expression order for Cauchy:
  ```python
  w_eff = (1.0 / (1.0 + (r0 / f_scale) ** 2)) if loss_name == "cauchy" else lt["w_irls"]
  ```
- **Post-fix verification**: `max |X_c3 - X_ref| = 0.0`, `DT6 = 43.04 cm` exact, **`7/7` `R0_BASELINE` targets pass with `0.00000 cm` diff** (`analysis_accuracy.json:r0_regression_check`, `tests/test_exp111_robust_solver.py` `31/31 PASS`).
- **Research significance**: Demonstrates extreme initial-condition sensitivity in `solve_dt_refine_v2` on `Seq 04` (`4.39 nm` input perturbation → `18.31 cm` DT6 output jump between two converged `opt_status=2` solutions with nearly identical `med_px=2.97` vs `2.99`!).

### 4.2 Local `M4_OBS_RAY` `attach_patches` Workaround (`exp111_landscape.py`)
- `exp111_common.load_exp111_bundle` passes `attach_patches=(matcher == "M3_FINITE_PATCH")`, which omits `plane_U` needed by `M4_OBS_RAY`.
- To avoid modifying frozen `exp111_common.py`, `exp111_landscape.py:_load_bundle_for_variant` handles `attach_patches=True` locally for `M4_OBS_RAY`.

### 4.3 Optional N/A Columns in Per-Iteration CSVs
- In `iteration_trace.csv` (390 rows) and `observability_summary.csv` (390 rows):
  - `eig_exact_0/1/2` is strictly finite on **`195/195` Coarse iterations** (where the residual is affine in $t$); it is intentionally N/A on the `195` Fine iterations (`105` empty from initial batch + `90` `nan` from resumed batch).
  - `gt_res_med_cm`, `gt_res_p90_cm`, `t_cm`, `r_deg`, `tx_cm`, `ty_cm`, `tz_cm` in `iteration_trace.csv` are intentionally unpopulated because the solver loop runs strictly GT-free.
- All required numeric columns across all **13 CSVs** have exact expected row counts and **`0` unexpected NaN/Inf values** (`analyze_exp111.py`: `CSV audit all_ok=True`, `Cross-checks all_pass=True`).

---

## 5. Verification & Constraint Compliance

- **Zero modifications** to `src/`, prior `results/*`, or prior `scripts/experiments/*exp104..110*.py`.
- **Zero figures/PNG/PDF/SVG/NPZ/NPY/PKL** created in `results/exp111_surface_robust_optimization_20261228/`.
- **Zero random HE noise**, zero new correspondence matchers, zero EXP-109 weighting, zero DT solver edits, zero threshold/scale tuning, zero GLIM/PyCOLMAP/BALM2/PGO/HBA re-runs, zero `EXP-112`.
- **Zero GT leakage**: GT is used solely for post-hoc evaluation and diagnostic reporting.
- **Unit test suite**: `pytest tests/test_exp111_*.py` → **`56/56 PASSED` in `10.33 s`** (`landscape: 6`, `robust_solver: 31`, `crossover: 12`, `runner: 7`).
- **Exact replay checks**:
  - `R0_BASELINE` vs EXP-110: **`7/7` exact `0.00000 cm` diff**.
  - Table 6 vs `runner_meta.json`: **`20/20` exact match (`0` mismatches)**.
  - Table 9 vs `paired_comparison.csv`: **`48/48` exact match (`max_abs_diff = 0.0`)**.
  - `E_profile(tz) <= E_slice(tz)`: **`303/303` exact (`max violation = 0.0`)**.
  - `Seq 04` EXP-110 crossover replay (`K00`, `K33`): **both PASS** (`dtz`, `tz_err`, `nfev` exact).
