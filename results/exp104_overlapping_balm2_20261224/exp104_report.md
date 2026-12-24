# SPADE-EXP-104: Overlapping-Window BALM2 Optimization and Segment-Level LiDAR Map Integration

- **Date**: 2026-12-24
- **Branch / Base Commit**: `feat/cmsc-multiscale-07` / `1df2a67`
- **Dataset**: KITTI Odometry `00–10` (All 11), Camera2 PyCOLMAP sparse model, GLIM64 `batch64_times`, `times.txt + 1s`
- **Fixed Downstream Pipeline**: `N3_METRIC_RELATIVE`, Adaptive DP + Effective-N BIC, Multi-scale HE (`X_HE`), Ground Pre-alignment, Normal-guided Two-Stage C3, **D1 DegGuard** (`c_scale = f_scale = 0.10 m`), **Always 6-DoF DT** (`EXP-098 A2` mode).
- **Exclusions**: No Camera Pose BA, no SfM landmark re-triangulation, no Cluster Guard modification, no HE/Scale/DT solver edits, no production default changes.
- **Run Health**: `66/66` runs completed (`600.1 s` Phase B wall time), **0 BALM2 failures** across `W0/W1/W2`, **117/117** PGO segments converged (`n_cc = 1`, `used_glim_prior = 0`, `max_gauge_err = 0.0`, median cost reduction `98.73%`).
- **Regression Check**: `W0_LEGACY` reproduces `EXP-103 C0_ORIG_D1` (`All 11: 4.76 / 2.66 cm, 0.186°` vs `4.76 / 2.67 cm, 0.188°`).

---

## Executive Summary

**`W3_OVERLAP_PGO_LOCAL`** (100% GT-free, overlapping BALM2 windows + Segment Sparse SE(3) PGO + local per-window streaming plane re-extraction) achieves the best overall calibration accuracy across all 11 KITTI sequences: **Mean `3.12 cm`, Median `2.56 cm`, RMSE `3.58 cm`, Mean R `0.182°`, `<5 cm = 9/11`, `<10 cm = 11/11`, Joint (`T<5 cm & R<0.2°`) = `6/11`**. It resolves **Seq 04 (`18.80 → 1.52 cm`)**, improves **Seq 01 (`7.93 → 7.09 cm`)**, and recovers **Seq 03** from `W2`'s DT non-convergence (`9.99 → 2.05 cm`).

However, two crucial negative/nuanced findings must be stated explicitly:
1. **Statistical significance (n=11)**: Because `Normal 9` is already saturated (`~2.85 cm`), paired Wilcoxon tests on All 11 are marginal or non-significant (`W3-W2`: mean `-0.779 cm`, `p = 0.0644`, `3/0/8`; `W3-W0`: mean `-1.633 cm`, `p = 0.5772`, `3/3/5`). Gains are concentrated in `04`, `01`, and `03`.
2. **Short-range RPE vs. long-range drift**: Segment PGO significantly improves **short-range RPE (`lag=2`: `-0.453 cm`, `114/117` segs; `lag=10`: `-0.244 cm`, `80/117` segs)** and **held-out plane residual (`1.373/1.381` vs `1.436 cm` for raw GLIM64)**, **but does NOT reduce long-range yaw/endpoint drift** without loop closures (`lag=60` T `+0.331 cm`, R `+0.0914°`, `Seq 01 seg 0` endpoint error: GLIM `235.78 m` vs PGO `288.95 m`).

---

## Core Quantitative Results (Tables 1–5)

### Table 1. Window & Map Configuration (All 11 Sequences, `117` Segments)

| Method | Windows | Range Cov. / Opt Scan Cov. | Unique Scans | Planes (Sum / Mean) | Clusters (Sum / Mean) | Cold Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| `W0_LEGACY` | 163 | 61.37% / 31.07% | 6,683 | 148,032 / 13,457 | 10,293 / 936 | 318.9 |
| `W1_FULL_NONOVERLAP` | 344 | 100.00% / 50.02% | 11,542 | 284,161 / 25,833 | 14,653 / 1,332 | 498.7 |
| `W2_FULL_OVERLAP` | 395 | 100.00% / 50.02% | 11,542 | 358,123 / 32,557 | 16,211 / 1,474 | 695.0 |
| `W3_OVERLAP_PGO_LOCAL` | 395 | 100.00% / 50.02% | 11,542 | 339,166 / 30,833 | 15,140 / 1,376 | 865.5 |
| `W4_OVERLAP_PGO_GLOBAL` | 395 | 100.00% / 50.02% | 11,542 | 361,029 / 32,821 | 13,169 / 1,197 | 819.5 |
| `W5_GLIM_GLOBAL` | 395 | 100.00% / 50.02% | 11,542 | 359,177 / 32,652 | 13,008 / 1,183 | 129.9 |

*Notes*: `W2` has `16,024` total scan slots (`4,482` overlap slots). `W3–W5` use the streaming fixed-pose plane extractor (`exp104_plane_extract_cli`); `PGO` itself takes only `17.87 s` across all 117 segments. Peak RSS across workers was `3.92–4.01 GB`.

### Table 2. LiDAR Trajectory Accuracy (Median Across `117` Segments; Opt-Only Grid vs Full Interp)

| Method | RPE2 T / R | RPE10 T / R | RPE30 T / R | RPE60 T / R | Anchor Err T / R | Endpoint Err T / R | Boundary Disc. T / R |
|---|---|---|---|---|---|---|---|
| `W5_GLIM64` (opt-only) | 2.540 cm / 0.0519° | 8.685 cm / 0.1030° | 22.659 cm / 0.2356° | 45.766 cm / 0.4202° | 37.45 cm / 0.3601° | 144.59 cm / 0.9989° | N/A |
| `W2_BALM2_local` (within-win) | 2.183 cm / 0.0447° | 8.853 cm / 0.1085° | 23.533 cm / 0.2734° | 44.242 cm / 0.5032° | 21.36 cm / 0.2278° | 63.85 cm / 0.6408° | 7.92 cm / 0.1409° (p90: 22.09 cm / 0.326°) |
| `W4_PGO_opt` (opt-only) | **2.115 cm / 0.0442°** | **8.474 cm** / 0.1051° | 23.240 cm / 0.2641° | 45.200 cm / 0.5005° | 39.92 cm / 0.3937° | 162.18 cm / 1.1909° | 0 cm / 0° (unified) |
| `W5_GLIM64_full` (lag=1) | 1.919 cm / 0.0438° (lag=1) | — | — | — | 37.57 cm / 0.3591° | 146.62 cm / 1.0065° | N/A |
| `W4_PGO_interp` (lag=1) | **1.762 cm / 0.0425°** (lag=1) | — | — | — | 39.82 cm / 0.3922° | 163.59 cm / 1.2074° | 0 cm / 0° (unified) |

*Paired `W4_PGO_opt - W5_GLIM64` across 117 segments*:
- `lag=2`: `ΔT = -0.453 cm (114/117 improved)`, `ΔR = -0.0076° (105/117 improved)`
- `lag=10`: `ΔT = -0.244 cm (80/117 improved)`, `ΔR = +0.0043° (34/117 improved)`, `ΔAnc_T = +1.54 cm (31/117 improved)`
- `lag=30`: `ΔT = -0.071 cm (62/117 improved)`, `ΔR = +0.0358° (9/117 improved)`
- `lag=60`: `ΔT = +0.331 cm (51/117 improved)`, `ΔR = +0.0914° (10/117 improved)`

*Warning on `W2_BALM2_local` Anchor/Endpoint*: Values are computed **within individual 81-frame windows** (anchored per window), NOT over full segment lengths — so they are **not directly comparable** to segment-length `W5`/`W4` anchor/endpoint errors.

*`Seq 01 seg 0` Outlier (470 highway scans, straight road)*: `W5_GLIM64` (`anc_T=32.96 m, end_T=235.78 m, end_R=12.60°`) vs `W4_PGO_opt` (`anc_T=36.93 m, end_T=288.95 m, end_R=15.06°`, `med_diff_vs_glim = 42.64 m`).

### Table 3. Plane Quality (Median Across All 11 Sequences)

| Method | All Thick. Med (p90) | Ground Thick. | WX Thick. | WY Thick. | `n_scans` Med | Area Med (m²) | Held-out Res. Med (p90) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `W0_LEGACY` | 2.595 cm (6.007) | 1.874 cm | 4.179 cm | 4.458 cm | 20.0 | 0.45 | N/A |
| `W1_FULL_NONOVERLAP` | 2.592 cm (5.882) | 1.953 cm | 4.256 cm | 4.375 cm | 18.0 | 0.62 | N/A |
| `W2_FULL_OVERLAP` | 2.668 cm (5.920) | 1.955 cm | 4.221 cm | 4.407 cm | 20.0 | 0.48 | N/A |
| `W3_OVERLAP_PGO_LOCAL` | **2.560 cm** (5.876) | 1.877 cm | 4.232 cm | 4.402 cm | 16.0 | 0.51 | 1.381 cm (4.798) |
| `W4_OVERLAP_PGO_GLOBAL` | 2.679 cm (5.873) | 1.978 cm | 4.285 cm | 4.525 cm | 21.0 | 0.52 | **1.373 cm (4.741)** |
| `W5_GLIM_GLOBAL` | 2.691 cm (5.886) | 2.066 cm | 4.388 cm | 4.551 cm | 21.0 | 0.57 | 1.436 cm (4.874) |

*Note*: Held-out residual evaluates unseen scans (`idx % 5 == 2`) against planes fitted on the remaining 80% of scans. `W4/W3` reduce held-out median residual by `3.8%–4.4%` compared with raw GLIM64 (`W5`).

### Table 4. All-11 Calibration Summary (Plus Non-Hwy 10 & Normal 9 Subsets)

#### All 11 Sequences (Primary)

| Method | Surface (C3) T / R | DT6 Mean T | Median T | RMSE T | Mean R | T<5 cm | T<10 cm | R<0.2° | Joint Success |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `W0_LEGACY` | 11.27 cm / 0.189° | 4.76 cm | 2.66 cm | 6.76 cm | 0.186° | 8/11 | 10/11 | **7/11** | **6/11** |
| `W1_FULL_NONOVERLAP` | 22.34 cm / 0.172° | 19.83 cm | 3.02 cm | 45.92 cm | 0.173° | 8/11 | 9/11 | 6/11 | 5/11 |
| `W2_FULL_OVERLAP` | **9.14 cm** / 0.225° | 3.90 cm | 2.64 cm | 4.71 cm | 0.182° | 8/11 | **11/11** | 6/11 | 5/11 |
| **`W3_OVERLAP_PGO_LOCAL`** | 9.70 cm / 0.221° | **3.12 cm** | **2.56 cm** | **3.58 cm** | 0.182° | **9/11** | **11/11** | 6/11 | **6/11** |
| `W4_OVERLAP_PGO_GLOBAL` | 13.87 cm / 0.200° | 6.09 cm | 2.62 cm | 10.82 cm | **0.173°** | 8/11 | 10/11 | **7/11** | **6/11** |
| `W5_GLIM_GLOBAL` | 25.23 cm / 0.189° | 25.97 cm | 2.61 cm | 63.65 cm | 0.337° | 8/11 | 9/11 | 6/11 | **6/11** |

#### Subset Breakdown (`Non-Hwy 10` = excl. 01; `Normal 9` = excl. 01, 04)

| Subset | Method | C3 T / R | DT6 Mean T | Med T | RMSE T | Mean R | T<5 | T<10 | Joint |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Non-Hwy 10 | `W0_LEGACY` | 10.67 / 0.185° | 4.44 cm | 2.50 cm | 6.63 cm | 0.174° | 8/10 | 9/10 | 6/10 |
| Non-Hwy 10 | `W1_FULL_NONOVERLAP` | 11.20 / 0.166° | 7.30 cm | 2.81 cm | 14.60 cm | 0.167° | 8/10 | 9/10 | 5/10 |
| Non-Hwy 10 | `W2_FULL_OVERLAP` | 7.86 / 0.178° | 3.54 cm | 2.60 cm | 4.32 cm | 0.171° | 8/10 | **10/10** | 5/10 |
| Non-Hwy 10 | **`W3_OVERLAP_PGO_LOCAL`** | 8.67 / 0.175° | **2.73 cm** | **2.45 cm** | **3.01 cm** | 0.172° | **9/10** | **10/10** | **6/10** |
| Non-Hwy 10 | `W4_OVERLAP_PGO_GLOBAL` | 12.09 / 0.162° | 5.96 cm | 2.58 cm | 11.11 cm | **0.165°** | 8/10 | 9/10 | 6/10 |
| Non-Hwy 10 | `W5_GLIM_GLOBAL` | 11.42 / 0.181° | 8.25 cm | 2.59 cm | 18.15 cm | 0.196° | 8/10 | 9/10 | 6/10 |
| Normal 9 | `W0_LEGACY` | 7.21 / 0.180° | 2.84 cm | 2.35 cm | 3.09 cm | 0.152° | 8/9 | 9/9 | 6/9 |
| Normal 9 | `W1_FULL_NONOVERLAP` | 6.46 / 0.158° | 3.10 cm | 2.61 cm | 3.37 cm | 0.156° | 8/9 | 9/9 | 5/9 |
| Normal 9 | `W2_FULL_OVERLAP` | 7.06 / 0.167° | 3.74 cm | 2.64 cm | 4.52 cm | **0.146°** | 7/9 | 9/9 | 5/9 |
| Normal 9 | `W3_OVERLAP_PGO_LOCAL` | 7.89 / 0.167° | 2.86 cm | 2.56 cm | 3.13 cm | 0.151° | 8/9 | 9/9 | 6/9 |
| Normal 9 | `W4_OVERLAP_PGO_GLOBAL` | 8.09 / 0.156° | 2.86 cm | 2.55 cm | 3.13 cm | 0.153° | 8/9 | 9/9 | 6/9 |
| Normal 9 | `W5_GLIM_GLOBAL` | 7.20 / 0.179° | 2.88 cm | 2.57 cm | 3.15 cm | 0.149° | 8/9 | 9/9 | 6/9 |

### Table 5. Per-Sequence Final DT6 Calibration (`Translation cm / Rotation deg`, All 11 Sequences)

| Seq | `W0_LEGACY` | `W1_FULL_NONOVERLAP` | `W2_FULL_OVERLAP` | `W3_OVERLAP_PGO_LOCAL` | `W4_OVERLAP_PGO_GLOBAL` | `W5_GLIM_GLOBAL` |
|---|---|---|---|---|---|---|
| 00 | 2.33 / 0.055° | 2.33 / 0.055° | 2.57 / 0.062° | 2.56 / 0.061° | 2.55 / 0.059° | 2.57 / 0.059° |
| 01 | 7.93 / 0.298° | 145.13 / 0.230° | 7.57 / 0.288° | **7.09 / 0.283°** | 7.35 / 0.254° | 203.17 / 1.742° |
| 02 | 5.88 / 0.182° | 5.89 / 0.187° | 6.04 / 0.201° | 6.05 / 0.201° | 6.01 / 0.199° | 6.06 / 0.202° |
| 03 | 2.04 / 0.115° | 4.55 / 0.209° | 9.99 / 0.085°* | **2.05 / 0.116°** | 2.04 / 0.115° | 2.30 / 0.103° |
| 04 | 18.80 / 0.379° | 45.05 / 0.261° | 1.65 / 0.399° | **1.52 / 0.359°** | 33.86 / 0.270° | 56.60 / 0.622° |
| 05 | 2.35 / 0.148° | 2.36 / 0.140° | 2.32 / 0.146° | 2.34 / 0.146° | 2.34 / 0.148° | 2.35 / 0.149° |
| 06 | 1.74 / 0.185° | 1.81 / 0.164° | 1.82 / 0.166° | 1.81 / 0.187° | 1.73 / 0.189° | 1.73 / 0.189° |
| 07 | 3.03 / 0.125° | 3.02 / 0.107° | 3.03 / 0.124° | 3.02 / 0.124° | 3.02 / 0.122° | 3.02 / 0.109° |
| 08 | 2.66 / 0.267° | 2.61 / 0.258° | 2.64 / 0.257° | 2.63 / 0.256° | 2.62 / 0.257° | 2.61 / 0.259° |
| 09 | 1.91 / 0.052° | 1.65 / 0.047° | 1.61 / 0.034° | 1.61 / 0.034° | 1.74 / 0.049° | 1.62 / 0.034° |
| 10 | 3.64 / 0.236° | 3.70 / 0.240° | 3.68 / 0.238° | 3.67 / 0.237° | 3.71 / 0.240° | 3.68 / 0.238° |

*`Seq 03 W2_FULL_OVERLAP`: DT6 failed to terminate cleanly (`dt_opt_ok=False, status=0`, `max_nfev` hit), retaining Surface C3 (`9.99 cm / 0.085°`). `W3_OVERLAP_PGO_LOCAL` converged cleanly (`status=2`) to `2.05 cm / 0.116°`.

---

## Statistical Analysis (Paired Comparisons, `All 11` / `Non-Hwy 10` / `Normal 9`)

| Subset | Contrast | Mean `ΔT` (cm) | Med `ΔT` (cm) | 95% Bootstrap CI | Wilcoxon `p` | imp / wor / tie | LOOSO Range (cm) | Mean `ΔR` |
|---|---|---:|---:|---|---:|---:|---|---:|
| All 11 | `W1 - W0` | +15.072 | +0.010 | [+0.011, +42.136] | 0.1602 | 2 / 5 / 4 | [+2.859, +16.605] | -0.0131° |
| All 11 | `W2 - W1` | -15.925 | +0.010 | [-44.398, +1.027] | 0.8984 | 2 / 3 / 6 | [-18.062, -3.762] | +0.0093° |
| All 11 | `W2 - W0` | -0.854 | +0.000 | [-4.697, +2.134] | 1.0000 | 3 / 4 / 4 | [-1.734, +0.776] | -0.0038° |
| All 11 | `W3 - W2` | -0.779 | -0.010 | [-2.254, -0.005] | 0.0644 | 3 / 0 / 8 | [-0.859, -0.063] | +0.0004° |
| All 11 | `W3 - W0` | -1.633 | -0.010 | [-4.823, +0.048] | 0.5772 | 3 / 3 / 5 | [-1.819, -0.068] | -0.0035° |
| All 11 | `W4 - W3` | +2.965 | +0.000 | [-0.010, +8.860] | 0.5703 | 1 / 3 / 7 | [+0.028, +3.270] | -0.0093° |
| All 11 | `W4 - W5` | -19.885 | -0.010 | [-57.513, +0.003] | 0.2031 | 3 / 1 / 7 | [-21.886, -2.292] | -0.1640° |
| Non-Hwy 10 | `W3 - W0` | -1.712 | +0.000 | [-5.200, +0.080] | 0.9219 | 2 / 3 / 5 | [-1.928, +0.018] | -0.0023° |
| Normal 9 | `W3 - W0` | +0.018 | +0.010 | [-0.080, +0.103] | 0.7344 | 1 / 3 / 5 | [-0.009, +0.057] | -0.0003° |
| Seq 01 | `W3 - W2` / `W3 - W0` | -0.48 / -0.84 | — | — | — | — | — | -0.005° / -0.015° |
| Seq 04 | `W3 - W2` / `W3 - W0` | -0.13 / -17.28 | — | — | — | — | — | -0.040° / -0.020° |

---

## Phase A Matched Controls (`DIAG_W2_REVOXEL`, `DIAG_W2_RAW_OVERLAP`, `DIAG_W0_DEDUP`)

| Seq | `W2_FULL_OVERLAP` | `DIAG_W2_REVOXEL` (Stream, no PGO) | `W3_OVERLAP_PGO_LOCAL` (Stream + PGO) | `DIAG_W2_RAW_OVERLAP` (No dedup) | `dup_red%` (`W2` dedup) |
|---|---|---|---|---|---:|
| 04 | C3 `15.10` → DT `1.65` | C3 `15.55` → DT `1.69` (`ho=1.371 cm`) | C3 `15.68` → DT **`1.52`** (`ho=1.377 cm`) | C3 `15.10` → DT `1.65` (identical) | 0.0% |
| 06 | C3 `3.87` → DT `1.82` | C3 `5.73` → DT `1.81` (`ho=1.462 cm`) | C3 `5.65` → DT `1.81` (`ho=1.462 cm`) | C3 `3.58` → DT `1.73` | 3.1% |
| 01 | C3 `21.91` → DT `7.57` | C3 `25.02` → DT `7.70` (`ho=1.180 cm`) | C3 **`20.05`** → DT **`7.09`** (`ho=1.176 cm`) | C3 `21.91` → DT `7.57` (identical) | 0.0% |
| 07 | C3 `7.71` → DT `3.03` | C3 `6.73` → DT `3.02` (`ho=1.405 cm`) | C3 `7.23` → DT `3.02` (`ho=1.406 cm`) | C3 `5.89` → DT `3.02` | 25.9% |

*Takeaway*: On `Seq 01`, `W3` clearly beats `DIAG_W2_REVOXEL` (`C3: 25.02 → 20.05 cm`, `DT6: 7.70 → 7.09 cm`), confirming that **PGO pose integration itself** contributes beyond the streaming extractor. On `04` and `01`, `raw == kept` (`0.0%` dedup), ruling out duplicate SfM landmark weighting as the cause of their improvement.

---

## Hypothesis Verdicts (`H1–H6`)

- **H1 (Full-coverage windows increase valid planes & structural diversity)**: **SUPPORTED** — All-11 mean planes `13,457 → 25,833 (W1) / 32,557 (W2)`, clusters `936 → 1,332 / 1,474`.
- **H2 (Overlapping windows improve boundary pose consistency vs independent windows)**: **SUPPORTED** — Before PGO, `W2` overlap pairs exhibit median `0.0039 m / 0.0131°` relative disagreement, yet anchor-frame boundary discontinuities of `7.92 cm / 0.1409°` (p90 `22.09 cm / 0.326°`); Sparse SE(3) PGO eliminates discontinuities across all `117/117` segments (`max_gauge_err=0.0`, median cost reduction `98.73%`).
- **H3 (Segment PGO preserves short-range RPE while reducing long-range drift)**: **PARTIALLY SUPPORTED / REFUTED FOR LONG-RANGE** — Short-range RPE improves (`lag=2`: `-0.453 cm, 114/117`; `lag=10`: `-0.244 cm, 80/117`), **but long-range drift (`lag=60` and segment endpoint) does NOT improve** without loop closures (`Seq 01 seg 0` GLIM `235.78 m` vs PGO `288.95 m`).
- **H4 (Re-accumulating scans with integrated poses improves plane thickness & correspondences)**: **PARTIALLY SUPPORTED** — Held-out plane residual improves vs raw GLIM64 (`1.373/1.381` vs `1.436 cm`, `~4%`), and `W3` beats `DIAG_W2_REVOXEL` on `01/04`, but global segment planes (`W4`) degrade `Seq 04` calibration (`33.86 cm` vs `1.52 cm` local `W3`).
- **H5 (LiDAR map quality improves final calibration T/R)**: **PARTIALLY SUPPORTED (NOT STATISTICALLY SIGNIFICANT AT n=11)** — `W3` lowers All-11 DT mean from `4.76 → 3.12 cm` (`9/11 < 5 cm`, `11/11 < 10 cm`), driven by `04`, `01`, and `03`, but `Normal 9` is flat (`+0.018 cm, p=0.7344`) and `W3-W0` Wilcoxon is `p=0.5772`.
- **H6 (Full coverage & integration mitigate Seq 04 single-structure monopoly)**: **PARTIALLY SUPPORTED** — `W2/W3` increase Seq 04 `Wall_X` planes (`47 → 108/100`), physical clusters (`73 → 150/136`), and `obs_b2` (`2 → 3`), flipping/shrinking C3 error (`41.84 → 15.10/15.68 cm`, entering DT6's basin → `1.52 cm`). **However**, single-structure concentration (`c0_weak_neff_cluster = 1.16–1.18`, `dom = 0.920–0.927`) and `Wall_X` residual bias (`rgt_wx = +33.09 cm`) are **NOT eliminated**.

---

## Direct Answers to the 15 Research Questions

1. **기존 Window 사이에서 실제로 얼마나 많은 관측이 누락됐는가?** `[실험에서 확인된 결과]` `W0_LEGACY`는 전체 117개 세그먼트에서 범위 커버리지 평균 **`61.37%`**(최소 `36.82%`), 실제 stride-2 최적화 스캔 커버리지 **`31.07%`**(`6,683`개 유니크 스캔)에 불과했습니다. `W1/W2`는 범위 커버리지 **`100.00%`**, 최적화 스캔 커버리지 **`50.02%`**(`11,542`개, **+72.7%**)로 확대되었습니다.
2. **Full coverage만으로 Calibration이 개선되는가?** `[실험에서 확인된 결과]` **아니요.** 비중첩 균등 분할(`W1_FULL_NONOVERLAP`)은 All-11 DT6 평균이 **`19.83 cm`**(`01: 145.13 cm`, `04: 45.05 cm`)로 `W0`(`4.76 cm`)보다 크게 악화되었습니다.
3. **Overlap이 추가적인 효과를 제공하는가?** `[실험에서 확인된 결과]` **예.** 동일한 `11,542`개 유니크 스캔을 쓰면서 중첩 윈도우(`W2_FULL_OVERLAP`)로 바꾸면 All-11 평균이 `19.83 → 3.90 cm`(`<10 cm: 11/11`)로 급감합니다(`01: 145.13 → 7.57 cm`, `04: 45.05 → 1.65 cm`). 다만 `Normal 9`에서는 유의하지 않으며 `W2`는 `Seq 03`에서 DT 미수렴(`status=0`, `9.99 cm`)을 보였습니다.
4. **중첩된 BALM2 Pose 사이의 실제 불일치는 얼마나 되는가?** `[실험에서 확인된 결과]` 278개 인접 중첩 쌍에서 상대 회전/이동 불일치 중앙값은 `0.0131° / 0.0039 m`로 작지만, 정렬 잔차 중앙값은 `0.0179° / 0.0673 m`, 윈도우 경계 불연속성(boundary discontinuity)은 중앙값 **`7.92 cm / 0.1409°`**(`p90: 22.09 cm / 0.3259°`)입니다.
5. **PGO는 overlap alignment뿐 아니라 실제 GT trajectory도 개선하는가?** `[실험에서 확인된 결과]` **단기 구간에서만 예, 장거리에서는 아니요.** `lag=2`(`-0.453 cm, 114/117`), `lag=10` 이동(`-0.244 cm, 80/117`)에서는 GT RPE를 개선하지만, `lag=10` 회전(`+0.0043°`), `lag=30` 회전(`+0.0358°`), `lag=60`(`+0.331 cm / +0.0914°`), 앵커 오차(`+1.54 cm, 31/117 개선`)에서는 개선되지 않았습니다.
6. **Local RPE 향상과 장거리 drift 사이에 trade-off가 있는가?** `[실험에서 확인된 결과]` **예.** 루프 클로저가 없는 직진 위주 세그먼트(특히 `Seq 01 seg 0`, 470 스캔)에서 국소 BALM2 평면 정합은 단기 RPE를 줄이면서도 장기 yaw/endpoint drift를 키울 수 있습니다(`GLIM64 end_T=235.78 m` vs `PGO end_T=288.95 m`).
7. **Segment 전체 Map의 Plane이 Local Plane보다 정확한가?** `[실험에서 확인된 결과]` **held-out 잔차는 근소하게 우수하나(`W4: 1.373 cm` vs `W3: 1.381 cm`), 캘리브레이션은 Local(`W3`)이 훨씬 안정적입니다(`3.12` vs `6.09 cm`, `Seq 04: 1.52` vs `33.86 cm`).** `[원인에 대한 추론]` 세그먼트 전역으로 합치면 `max_anchor_dist=65 m` 필터 후에도 장거리 드리프트가 섞인 앵커 원거리 평면이 `W4`의 `Wall_X/Y` 균형을 해치기 때문으로 해석됩니다.
8. **통합 Map이 물리 구조물 다양성을 증가시키는가?** `[실험에서 확인된 결과]` 커버리지 확대(`W0→W2/W3`)는 전체 클러스터 수를 `936 → 1,474/1,376`개(시퀀스 평균)로 증가시키지만, `W4` 전역 맵은 인접 중복 평면 병합으로 클러스터 수가 `1,197`개로 오히려 `W3`보다 줄어듭니다.
9. **Seq 04의 단일 Wall_X 독점이 완화되는가?** `[실험에서 확인된 결과]` **아니요(완화 미달).** `Wall_X` 평면 수(`47 → 100`)와 `obs_b2`(`2 → 3`)는 늘었지만, 약한 방향 유효 클러스터 수 `c0_weak_neff_cluster`는 `W0=1.51` 대비 `W2=1.16`, `W3=1.18`, `W4=1.50`(`dominance=0.807–0.927`)로 여전히 단일 구조물 집중이 남습니다.
10. **Seq 04의 기존 Wall_X 편향 -35.57 cm는 감소하는가?** `[실험에서 확인된 결과]` **크기 자체는 유지되며 부호가 반전되었습니다.** `W0 = -35.57 cm` → `W1 = +48.76 cm`, `W2 = +34.83 cm`, `W3 = +33.09 cm`, `W4 = +29.50 cm`, `W5 = +37.91 cm`. `[원인에 대한 추론]` `W2/W3`는 `C3` 최종 오차(`tz`)를 `-38.60 → +10.16/+10.94 cm`로 줄여 DT6의 수렴 분지(basin) 내부에 진입시킴으로써 최종 `1.65/1.52 cm`를 달성했습니다.
11. **Seq 01의 약한 관측 방향이 개선되는가?** `[실험에서 확인된 결과]` **예.** `W0_LEGACY`(`c3_deg=True, obs_dim=2, eig_min_htt=0.570, WX=15, WY=0, neff=2.16`) 대비 **`W3_OVERLAP_PGO_LOCAL`**은 **`c3_deg=False, obs_dim=3, eig_min_htt=20.760, WX=207, WY=5, neff=3.08`**로 개선되었고 최종 오차도 `7.93 → 7.09 cm`로 낮아졌습니다.
12. **GLIM 원본 Map 대비 BALM2 + PGO의 실질적인 기여는 무엇인가?** `[실험에서 확인된 결과]` 동일한 `11,542`개 유니크 스캔에서 `W5_GLIM_GLOBAL`은 All-11 평균 **`25.97 cm`**(`01: 203.17 cm, 04: 56.60 cm`), held-out 잔차 `1.436 cm`인 반면, `W4_OVERLAP_PGO_GLOBAL`은 **`6.09 cm`**(`01: 7.35 cm, 04: 33.86 cm`), held-out 잔차 `1.373 cm`로 개선되며, 로컬 재추출 결합(`W3`) 시 **`3.12 cm`**까지 안정화됩니다.
13. **개선 효과가 단순 scan 수 증가 또는 중복 가중치 때문인가?** `[실험에서 확인된 결과]` **아니요.** `W1`은 `W2/W3`와 정확히 같은 `11,542`개 유니크 스캔을 쓰지만 실패(`19.83 cm`)했습니다. 또한 `Seq 01, 04`에서 SfM 랜드마크 중복 제거율은 `0.0%`(`raw == kept`)여서 `DIAG_W2_RAW_OVERLAP`과 `W2` 결과가 완전히 동일합니다.
14. **전체 실행 시간 대비 어떤 방식이 가장 합리적인가?** `[실험에서 확인된 결과]` Cold 전체 합산 실행 시간은 `W0=318.9 s`, `W2=695.0 s`, `W3=865.5 s`, `W4=819.5 s`, `W5=129.9 s`입니다. 정확도(`3.12 cm`, `11/11 <10 cm`, `Seq 03` 수렴 회복)와 비용(`+170.5 s` over `W2`, Seq당 평균 `+15.5 s`)의 균형상 **`W3_OVERLAP_PGO_LOCAL`**이 가장 합리적입니다(단, `Normal 9`만 보면 `W0` 대비 이득이 없으므로 사용자 검토 후 채택 여부 결정 권장).
15. **이후 Window-local Camera BA에 사용할 LiDAR Pose로 어느 조건을 채택하는 것이 타당한가?** `[원인에 대한 추론]` **단기 window-local BA(`≤81 frames`)의 상대 모션 제약에는 `W4_PGO_opt`/`W3`(PGO 통합 포즈)를 채택하는 것이 타당합니다.** 이유는 `lag=2` (`-0.453 cm, 114/117`), `lag=10` (`-0.244 cm, 80/117`) 단기 RPE가 가장 우수하고 경계 불연속성이 `0`이기 때문입니다. 단, `[미검증 가설]` 장거리 직진 세그먼트(`Seq 01 seg 0` 등)에서는 전역 yaw 드리프트를 보정하는 루프 클로저/IMU/GLIM 우선 제약 없이 절대 위치 제약으로 쓰면 안 됩니다.

---

## Figures

All 4 required figures are stored under `results/exp104_overlapping_balm2_20261224/figures/` (PNG + PDF):
1. `fig1_window_timeline.{png,pdf}` — Window coverage & anchor timeline (`W0/W1/W2` on `Seq 04` and `Seq 01`).
2. `fig2_lidar_trajectory_error.{png,pdf}` — Multi-lag RPE & per-sequence RPE@10 (`W5` vs `W2_local` vs `W4_PGO`).
3. `fig3_seq04_local_vs_integrated_map.{png,pdf}` — `Seq 04` plane/cluster diversity, `Wall_X` GT residual (`r_GT`), and `C3`/`DT6` error.
4. `fig4_all11_calibration_and_runtime.{png,pdf}` — All-11 calibration T/R, joint success rate, and stacked cold runtime breakdown.

---

## Reproducibility

```bash
bash scripts/experiments/run_exp104_all11.sh
```

Unit tests (`tests/test_exp104_overlapping_balm2.py`, 16 tests) and regression suite (`EXP-100~103`, 48 tests): **64/64 PASS**.
No production default solver under `src/` was modified pending user review.
