# SPADE-EXP-112 Implementation Audit — Active DT Refinement Code Path

- **Experiment**: `SPADE-EXP-112` — *DT Refinement Pipeline Audit & Failure Mechanism Diagnosis*
- **Config Version / Hash**: `exp112_v1` / `d2835f4cf4f51232`
- **Repository / Branch / Base Commit**: `SPADE-Calib` / `feat/cmsc-multiscale-07` / `b879735`
- **Mode**: Diagnostic-only (zero edits to `src/`, prior `results/*`, or prior `exp104..111` scripts; zero figures/plots)
- **Single-thread BLAS**: `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB_MAXIMUM_THREADS=1` prior to NumPy/SciPy/OpenCV import

---

## 1. Exact Active Call Path (Verified Line by Line)

1. **Extraction & Caching**:
   - `scripts/experiments/extract_all11_shared_cache.py:236` invokes `eval_p1_ablation_all11.extract_dt_frames_angular(n_frames, lidar_dir, img_dir, n_keyframes=24, max_adj_deg=1.5)` (`eval_p1_ablation_all11.py:60-128`).
   - Downstream experiments (`EXP-106~111`) read cached arrays from `scratch/all11_cache/seq_{seq}_base.npz` (`dt_pts_0..23`, `dt_map_0..23`, `dt_meta_0..23`).
2. **DT Sampling**:
   - `eval_p1_ablation_all11.py:165,204,215,242` call `eval_joint_3way_dt.bilinear_sample_dt(dt_map, u, v)` (`eval_joint_3way_dt.py:113-126`).
3. **Optimization**:
   - `run_exp111_all11.py:385`, `run_exp110_all11.py:255`, `run_exp105b_calibration.py:208`, `exp104_map_and_calib.py:534` all call `eval_p1_ablation_all11.solve_dt_refine_v2(X_c3, dt_frames, K_dt, rot_prior_deg=None, oob_penalty=True)` (`eval_p1_ablation_all11.py:131-251`).

---

## 2. Exact Mathematical Formulation

### 2.1 Active-Set Gating (`eval_p1_ablation_all11.py:152-170`)
For each outer iteration (`outer_iters = 2`), using current camera-from-LiDAR pose $X = (R_{\mathrm{cur}}, t_{\mathrm{cur}})$:
$$
p_i^c = R_{\mathrm{cur}} p_i^l + t_{\mathrm{cur}}, \qquad
u_i = f_x \frac{x_i^c}{z_i^c} + c_x, \qquad
v_i = f_y \frac{y_i^c}{z_i^c} + c_y.
$$
A point enters the active set iff:
- $z_i^c \ge 2.0\text{ m}$ (`line 155`),
- $2.0 \le u_i < W - 2.0$ and $2.0 \le v_i < H - 2.0$ (`line 161`),
- $D_{\mathrm{blur}}(u_i, v_i) \le 15.0\text{ px}$ (`line 166`).
If total active count $N < 50$, the loop breaks immediately (`line 171-172`).

### 2.2 Parameterization, Residual, OOB Penalty & Loss (`lines 174-225`)
Left-perturbed camera-frame update:
$$
R(\xi) = \exp([\xi_r]_\times)\, R_0, \qquad t(\xi) = t_0 + \xi_t, \qquad \xi = (\xi_r^\top, \xi_t^\top)^\top \in \mathbb{R}^3 \times \mathbb{R}^3.
$$
Scaled residual (with $f_{\mathrm{scale}} = 3.0\text{ px}$, `oob_penalty = True`):
$$
z_{\mathrm{clamp}} = \max(z_{\mathrm{raw}}, 1.0), \qquad
d_{\mathrm{in}} = D_{\mathrm{blur}}(u, v),
$$
$$
\mathrm{is\_oob} = (z_{\mathrm{raw}} < 1.0) \lor (u < 0) \lor (u > W - 1) \lor (v < 0) \lor (v > H - 1),
$$
$$
r_i(\xi) = \frac{1}{f_{\mathrm{scale}}}
\begin{cases}
15.0 + \sqrt{\Delta x_{\mathrm{out}}^2 + \Delta y_{\mathrm{out}}^2} + 20.0 \max(0, 1.0 - z_{\mathrm{raw}}), & \mathrm{is\_oob}, \\
d_{\mathrm{in}}, & \text{otherwise}.
\end{cases}
$$
**Exact placement of `1/N` weight (`lines 174, 179-183`)**:
$$
E(\xi) = \frac{1}{2} \sum_{i=1}^{N} \frac{1}{N} \ln\!\bigl(1 + r_i(\xi)^2\bigr).
$$
- `w_dt = 1/N` multiplies **OUTSIDE** $\ln(1 + z)$ (custom `loss_fn`), so the Cauchy transition scale remains fixed at **`3.0 px` independent of $N$**, while total cost is normalized to $O(1)$.
- Solver: `scipy.optimize.least_squares(..., method="trf", loss=loss_fn, x_scale="jac", diff_step=1e-4, max_nfev=45, ftol=1e-7, xtol=1e-7)` (default `jac="2-point"` forward finite differences).
- Note: `rot_prior_deg=None` in active pipeline (`use_rp = False`).

### 2.3 Hard-Discard Acceptance Logic (`lines 226-231`)
```python
opt_ok = bool(res.success) and np.all(np.isfinite(res.x))
if opt_ok:
    X = X_new
```
- When `max_nfev = 45` is exhausted (`res.status == 0`), `opt_ok` is `False` and the proposed update is **completely discarded even when `res.cost < cost_before`** (`8/8` discarded steps across the 4 natural failure cases in `EXP-109/111` reduced cost).
- If `outer_iter 0` succeeded and `outer_iter 1` hit `status = 0`, `X` keeps `outer_iter 0`'s update; however, in all `4/4` natural failures observed across `EXP-109/110/111`, **both** `it0` and `it1` hit `status = 0`, leaving `X = X_C3`.
- Also note API omission: `solve_dt_refine_v2` does not return `res.nfev` or per-outer-iter traces.

### 2.4 Analytic Jacobian Derivation (`exp112_common.py:compute_analytic_dt_jacobian`)
For smooth interior non-OOB points with $q = R(\xi) p^l$ and $p^c = q + t$:
$$
\frac{\partial p^c}{\partial \xi_r} = -[q]_\times J_l(\xi_r), \qquad \frac{\partial p^c}{\partial \xi_t} = I_3,
$$
giving $J_i = \frac{1}{f_{\mathrm{scale}}} \bigl[\,(q \times g_{p^c})^\top J_l(\xi_r),\; g_{p^c}^\top\,\bigr]$, where $g_{p^c} = \bigl(\tfrac{\partial D}{\partial u}\tfrac{f_x}{z},\; \tfrac{\partial D}{\partial v}\tfrac{f_y}{z},\; -\tfrac{f_x x}{z^2}\tfrac{\partial D}{\partial u} - \tfrac{f_y y}{z^2}\tfrac{\partial D}{\partial v}\bigr)^\top$.
- Verified against central FD (`h = 1e-6`) on `Seq 02` & `Seq 04` at both `xi = 0` and `xi != 0`: **`med_abs = 2.14e-9`**, **`p99 <= 3.54e-8`**.
- **Runtime speedup**: `analytic_bilinear` is **`3.185×` faster** than active `forward_2pt_1e-4` (`2.722` vs `8.670 ms/pose`, 22-pose total `0.0606` vs `0.1915 s`).

---

## 3. Verified Implementation Bugs, Quirks & Approximations

| # | Location | Severity | Finding | Impact |
|---|---|---|---|---|
| 1 | `extract_all11_shared_cache.py:408` | Minor (metadata bug) | Reads `df.get("frame_id", df.get("fid", di))`, whereas `extract_dt_frames_angular` stores key `"frame"`. Saved `dt_meta_i[0]` = loop index `0..23` on **264/264** frames (`11/11` seqs). | Zero optimization impact (`solve_dt_refine_v2` never reads `frame_id`); corrupts downstream audit metadata if not reconstructed via `reconstruct_legacy_dt_fids`. |
| 2 | `eval_p1_ablation_all11.py:91` | Moderate (bias/floor) | `cv2.GaussianBlur(dt_map, (3,3), 0.7)` after `distanceTransform` lifts exact edge pixels from `0.0` to **`dt_blur_edge_zero_med = 0.418907 px`** on **11/11** seqs (`p95 = 0.556 px`). | Equals **`22.5%–32.6%`** of `X_C3` median DT residual (`16.6%–34.9%` at `X_DT`), softening true-edge valleys. |
| 3 | `cv2.distanceTransformWithLabels` (`maskSize=5`) | Minor (approx) | OpenCV `distanceTransformWithLabels` always uses 5×5 chamfer internally (even if `DIST_MASK_PRECISE` is requested), causing **`3.447–6.949 px`** max error vs exact Euclidean in sky/far regions (near-edge median diff is small: `-0.0074 to -0.0099 px`). | Negligible inside active gate, noticeable in diagnostic far-field comparisons. |
| 4 | `eval_p1_ablation_all11.py:224` | Moderate (numerical) | Default forward 2-point FD (`diff_step = 1e-4`) yields `smooth_interior` `abs_err p95 = 0.230` (max `431.7`, `gn_cos min = 0.592`), `kink_or_oob` `gn_cos min = -0.713`, and amplifies `4.42 nm` ULP perturbation to **`20.04 cm`** on `Seq 04 E2 M3 R0`. | Zero run-to-run divergence on `M0_LEGACY` (`0.0020 cm`), but `3.185×` slower and fragile on multi-basin ridges. |
| 5 | `KITTI times.txt` vs `T_glim` | Minor (metadata) | `raw_times_n_frames - n_total_frames = +10` on 10/11 seqs and **`+27` on `Seq 01`** (`1,101` vs `1,074`); all `times.txt` monotonic. | Confirmed consistent with prior GLIM batch truncation; no non-monotonicity. |
| 6 | `eval_p1_ablation_all11.py:131-251` | Architectural | Single-scan raw `.bin` (no BALM2, no PGO, no deskew, no intensity, no ring ID), Canny `(60,150)` with no ROI/dynamic masking, implicit DT only (no orientation, no occlusion, no multi-view), `max_pts=600` uniform `linspace` index subsampling. | Explains `71.0%` orient-unknown, `77.2%` edge switching, and `11/11` `E_DT < E_GT` bias. |

---

## 4. Exact Parity & Constraint Verification

- `solve_dt_refine_v2_audited` vs unmodified `eval_p1_ablation_all11.solve_dt_refine_v2`: **`max_abs_diff = 0.0`** on **11/11** sequences.
- `solve_dt_refine_v2_audited` vs `EXP-111` checkpoint `X_dt_4x4`: **`max_abs_diff = 0.0`** on **11/11** sequences.
- Freshly extracted `extract_dt_frames_angular` vs cached `seq_{seq}_base.npz`: **`pts_max_diff = 0.0`, `dt_max_diff = 0.0`** on **11/11** sequences.
- `Seq 04 E2 M3 R0` ULP pair: **`dt_norm_m = 4.423e-9 m`**, `dR_rad = 0.0`, `max_abs_diff = 4.386e-9 m`, `max_abs_R_diff = 4.388e-11` → **`43.04 cm (med_px=2.97, status=2)` vs `61.35 cm (med_px=2.99, status=2)`** exact reproduction.
- `pytest -q tests/test_exp112_*.py`: **`17/17 PASSED` in `22.60 s`**.
- `analyze_exp112.py`: **`CSV audit all_ok=True`**, **`Cross-checks all_pass=True`**, `12/12` CSVs verified, `0` unexpected NaN/Inf, `0` PNG/PDF/SVG/NPZ/NPY/PKL files.
