# SPADE-EXP-105B — HBA-based End-to-End Extrinsic Calibration Evaluation Report

> **HBA Source**: **"HBA + numerical guard, EXP-105A"** (`hku-mars/HBA` `a0cdd474996fd9bb76888c8d1839b49b70aa0818`, `GPLv2`, `judge_eigen()` `0/0` guard).
> **Held-out Plane Metric**: **"Plane-fitting held-out scan consistency"** (`heldout_mod=5, heldout_rem=2`).
> **Dataset**: KITTI Odometry `00–10` (Camera2, PyCOLMAP monocular SfM, GLIM64 `batch64_times`, `23,091` scans).

## Executive Verdict: **D — Do Not Adopt HBA-Only Replacement (Retain `M2_BALM_PGO` / `EXP-104 W3`)**

Replacing GLIM64 + Overlapping BALM2/PGO (`M2_BALM_PGO`) directly with **"HBA + numerical guard, EXP-105A"** (`M3_HBA`) **degrades** end-to-end calibration accuracy while **doubling** total runtime:

- **All 11 (`DT6`, Always 6-DoF)**:
  - `M2_BALM_PGO` (**best current baseline**): **`3.118 cm` mean / `2.56 cm` median / `3.579 cm` RMSE | `0.1825°` mean / `0.187°` median | `<5 cm: 9/11`, `<10 cm: 11/11`, `Joint (<5 cm & <0.2°): 6/11`** (`788.3 s` total incl. LiDAR opt).
  - `M3_HBA` (`"HBA + numerical guard, EXP-105A"`): **`27.169 cm` mean / `2.62 cm` median / `70.036 cm` RMSE | `0.2480°` mean / `0.164°` median | `<5 cm: 8/11`, `<10 cm: 9/11`, `Joint: 6/11`** (`1,599.8 s` total incl. LiDAR opt).
  - `M0_GLIM_FIXED` (raw GLIM64, matched extractor): `21.319 cm` mean / `2.64 cm` median | `0.1717°` | `<5 cm: 8/11`, `<10 cm: 9/11`, `Joint: 6/11` (`204.8 s`).
- **Normal 9 (excl. `01`, `04`)**: `M3_HBA` (`2.914 cm / 0.1456°`) is essentially at parity with `M2_BALM_PGO` (`2.852 cm / 0.1516°`) and `M0_GLIM_FIXED` (`2.842 cm / 0.1523°`).
- **Why `M3_HBA` fails on `01` (`227.70 cm`) and `04` (`44.93 cm`)**: Mirroring `EXP-105A`'s trajectory finding, HBA improves long-range drift (`100–400 m`, `FF-end`) and eliminates `>2 m` BALM2 window slips, **but loses `BALM2`'s very short-lag (`RPE@1/2`) local smoothing**. As a result, `P3_HBA` planes are locally **thicker** than `P2_BALM_PGO` (and even `P0_GLIM`) across common 2 m cells (`212,367` voxels), and on weakly constrained corridors (`01`, `04`) `M3_HBA` behaves like raw `M0_GLIM_FIXED` rather than `M1/M2` BALM2.
- **No production default change**: `src/` untouched. **Hybrid `HBA (global) → Local BALM2 (short-lag)`** is noted only as an untested future hypothesis, not implemented or promoted here.

---

## Table 1 — Full Per-Sequence Extrinsic Comparison (`DT6`, KITTI `00–10`)

| Seq | `M0_GLIM_FIXED` T/R (cm/°) | `M1_BALM_LEG` T/R | `M1_BALM_MAT` T/R | `M2_BALM_PGO` T/R | `M3_HBA` T/R | `M3_HBA_B2` T/R | `M3-M2` ΔT (cm) | `M3-M2` ΔR (°) | `M2` Signed `[tx,ty,tz]` | `M3` Signed `[tx,ty,tz]` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | 2.56 / 0.061 | 2.56 / 0.061 | 2.57 / 0.061 | 2.56 / 0.061 | 2.58 / 0.060 | 2.58 / 0.060 | +0.02 | -0.001 | [+0.20, -2.47, +0.66] | [+0.21, -2.49, +0.67] |
| 01 | 164.36 / 0.451* | 7.57 / 0.287 | 7.56 / 0.287 | **7.11 / 0.284** | 227.70 / 1.203 | 227.70 / 1.203 | **+220.59** | **+0.919** | [+5.89, -0.84, +3.90] | [+227.22, -13.78, -5.32] |
| 02 | 6.03 / 0.200 | 6.05 / 0.201 | 6.04 / 0.200 | 6.06 / 0.201 | 6.05 / 0.201 | 6.05 / 0.201 | -0.01 | 0.000 | [-2.59, +5.47, +0.18] | [-2.56, +5.48, +0.18] |
| 03 | 2.00 / 0.125 | 9.99 / 0.085* | 1.97 / 0.128 | 2.04 / 0.117 | 2.21 / 0.108 | 2.21 / 0.108 | +0.17 | -0.009 | [-0.99, -1.71, -0.52] | [-1.36, -1.71, -0.35] |
| 04 | 44.57 / 0.067* | 1.67 / 0.400 | 1.59 / 0.352 | **1.52 / 0.359** | 44.93 / 0.215 | 44.95 / 0.215† | **+43.41** | -0.144 | [-0.97, -0.45, -1.08] | [+12.50, -12.18, -41.40] |
| 05 | 2.34 / 0.146 | 2.31 / 0.146 | 2.34 / 0.146 | 2.32 / 0.146 | 2.34 / 0.146 | 2.34 / 0.146 | +0.02 | 0.000 | [-0.21, +1.05, +2.05] | [-0.14, +1.06, +2.08] |
| 06 | 1.73 / 0.185 | 1.81 / 0.164 | 1.74 / 0.187 | 1.75 / 0.187 | 1.81 / 0.164 | 1.81 / 0.164 | +0.06 | -0.023 | [-1.46, -0.02, +0.95] | [-1.45, -0.51, +0.95] |
| 07 | 3.02 / 0.124 | 3.03 / 0.124 | 3.02 / 0.123 | 3.02 / 0.124 | 3.02 / 0.123 | 3.02 / 0.123 | 0.00 | -0.001 | [-1.55, -0.12, +2.59] | [-1.54, -0.17, +2.59] |
| 08 | 2.64 / 0.259 | 2.62 / 0.256 | 2.62 / 0.256 | 2.63 / 0.256 | 2.62 / 0.259 | 2.62 / 0.259 | -0.01 | +0.003 | [+0.29, +2.18, +1.43] | [+0.30, +2.18, +1.43] |
| 09 | 1.61 / 0.034 | 1.65 / 0.030 | 1.61 / 0.034 | 1.61 / 0.034 | 1.89 / 0.009 | 1.89 / 0.009 | +0.28 | -0.025 | [+0.23, -0.91, +1.31] | [-0.21, -1.55, +1.06] |
| 10 | 3.65 / 0.237 | 3.68 / 0.238 | 3.68 / 0.238 | 3.68 / 0.238 | 3.71 / 0.240 | 3.71 / 0.240 | +0.03 | +0.002 | [-3.07, +1.33, +1.53] | [-3.08, +1.41, +1.50] |

`*` `dt_opt_ok = False` (`opt_status = 0`, `max_nfev = 45` hit). `†` `c3_deg = True` triggered under `B2`.

---

## Table 2 — Scale Segmentation & Accuracy (`scale_accuracy_summary.csv`, `n = 11`)

| Condition | Segs | `C_MAD` med (%) | `E_k` med / mean / max (%) | `E_seqEq` mean / med (%) | `B_k` med (%) | `E > 0.5%` | `E > 1%` | HC-LA `<1% / <0.5%` | Spearman `C` vs `E` (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_GLIM_ADAPTIVE` | 117 | 0.907 | 0.189 / 0.251 / 3.074 | 0.251 / 0.218 | +0.041 | 10 | 1 | 0 / 4 | 0.227 (`0.014`) |
| `S1_HBA_FIXED_BOUNDARY` | 117 | 0.907 | 0.174 / 0.243 / 2.903 | 0.236 / 0.196 | +0.042 | 8 | 1 | 0 / 3 | 0.258 (`0.005`) |
| `S2_HBA_ADAPTIVE` | 118 | 0.906 | **0.168 / 0.237 / 2.903** | **0.233 / 0.193** | +0.039 | 8 | 1 | 0 / 3 | 0.250 (`0.006`) |

- **Boundary changes**: Identical `S0 == S2` on **10/11** sequences; only **Seq `02`** changed (`K: 23 → 24`, `W2` windows still `79`, unique scans still `2,326`, `E_med: 0.211% → 0.146%`).
- **Post-gate valid motion pairs**: Identical between GLIM and HBA on all 11/11 sequences (`motion_pair_comparison.csv`).

---

## Table 3 — Multi-Scale Hand-Eye Comparison (`he_calibration_per_seq.csv`)

| Condition | All 11 T mean / med (cm) | All 11 R mean / med (°) | `01` T/R | `04` T/R | `06` T/R | `03` T/R |
|---|---:|---:|---:|---:|---:|---:|
| `S0_GLIM_ADAPTIVE` | 32.11 / 25.12 | 0.308 / 0.211 | 24.50 / 0.230 | 24.41 / 1.242 | 82.58 / 0.204 | 40.75 / 0.120 |
| `S2_HBA_ADAPTIVE` | 32.55 / 31.40 | 0.335 / 0.247 | 31.86 / 0.248 | 19.79 / 1.312 | 83.87 / 0.225 | 36.70 / 0.140 |

- **HE Rotation Paradox (negative finding)**: HBA lowers LiDAR `RPE@10` rotation error **and** lowers internal HE RMS rotation residual on **11/11** sequences (`04: 0.1225° → 0.0994°`, `01: 0.1634° → 0.1527°`, `09: 0.1233° → 0.1153°`), **yet `X_HE` geodesic rotation error against KITTI `X_GT` increases uniformly by `+0.011°` to `+0.069°` on ALL 11/11 sequences!** Consistent with a small systematic relative-rotation bias between HBA/GLIM and KITTI `X_GT` (or PyCOLMAP-vs-LiDAR lever/calibration frame offset); exact root cause not proven in EXP-105B.
- **Observability (`H_t_marg`)**: Nearly identical between GLIM and HBA on `01, 04, 06, 08, 09` (`04`: `λ_min = 2.8`, weak dir forward `z`; `01/06/08/09`: weak dir vertical `y`).

---

## Table 4 — Fixed-Pose Plane Quality Across 395 `W2` Windows (`ALL11_POOLED`)

Held-out metric label: **"Plane-fitting held-out scan consistency"** (`heldout_mod=5, heldout_rem=2`, `385,906,736` total held-out points).

| Condition | G+W Planes | `B2` Clusters | `th_all` med/p90 (cm) | `th_G` / `th_W` med (cm) | HO med / rmse / p90 / p95 (cm) | HO `<=5 cm` (%) | Coverage (%) | Common `212,367` cells `all / G / W` (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P0_GLIM` | 339,613 | 14,912 | 2.578 / 5.874 | 1.911 / 4.364 | 1.458 / 3.418 / 4.924 / 6.670 | 90.31 | 44.84 | 2.586 / 2.013 / 4.388 |
| `P1_BALM_LOCAL` | 339,184 | 15,186 | 2.577 / 5.877 | 1.891 / 4.329 | 1.381 / 3.376 / 4.844 / 6.603 | 90.62 | 44.98 | 2.601 / 2.026 / 4.343 |
| `P2_BALM_PGO` | 339,166 | 15,361 | 2.578 / 5.878 | **1.891 / 4.328** | **1.381 / 3.374 / 4.843 / 6.600** | **90.63** | **44.99** | **2.597 / 2.023 / 4.341** |
| `P3_HBA` | 338,400 | 14,724 | 2.624 / 5.872 | 2.012 / 4.371 | 1.508 / 3.463 / 5.013 / 6.749 | 89.95 | 44.86 | 2.604 / 2.080 / 4.394 |

- **Not selection bias**: The 4-way common-voxel intersection (`212,367` cells) confirms `P3_HBA` planes are genuinely thicker locally (`G = 2.080 vs 2.023 cm`, `W = 4.394 vs 4.341 cm`) than `P2_BALM_PGO` — matching `EXP-105A`'s finding that HBA does not perform BALM2's very short-lag `RPE@1/2` denoising.
- **Focused windows**: On `Seq 01 s0 w7` (slip window), `P3_HBA` recovers `WY=21` vs `7/8` in `P1/P2` (avoiding the >2 m slip). On `Seq 04`, `P3_HBA` yields `WX=107 vs 100` (`gw_cond: 31.90 vs 35.95`), yet thicker `Ground` (`1.809 vs 1.550 cm`).

---

## Table 5 — Subset Calibration Summary (`calibration_summary.csv`)

| Subset | Method | `n` | C3 mean T/R | DT6 mean / med / RMSE T (cm) | DT6 mean / med R (°) | `<5 cm` | `<10 cm` | `<0.2°` | Joint OK | Max T / R |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `All_11` | `M0_GLIM_FIXED` | 11 | 24.86 / 0.211 | 21.319 / 2.64 / 51.423 | 0.1717 / 0.146 | 8 | 9 | 7 | 6 | 164.36 / 0.451 |
| `All_11` | `M1_BALM_LOCAL_LEGACY` | 11 | 9.14 / 0.226 | 3.904 / 2.62 / 4.709 | 0.1811 / 0.164 | 8 | 11 | 6 | 5 | 9.99 / 0.400 |
| `All_11` | `M1_BALM_LOCAL_MATCHED` | 11 | 9.51 / 0.218 | 3.158 / 2.57 / 3.659 | 0.1829 / 0.187 | **9** | **11** | 6 | 6 | 7.56 / 0.352 |
| `All_11` | **`M2_BALM_PGO`** | 11 | 9.70 / 0.221 | **3.118 / 2.56 / 3.579** | 0.1825 / 0.187 | **9** | **11** | 6 | 6 | **7.11 / 0.359** |
| `All_11` | `M3_HBA` | 11 | 30.24 / 0.224 | 27.169 / 2.62 / 70.036 | 0.2480 / 0.164 | 8 | 9 | 6 | 6 | 227.70 / 1.203 |
| `All_11` | `M2_BALM_PGO_B2` | 11 | 9.70 / 0.221 | 3.118 / 2.56 / 3.579 | 0.1825 / 0.187 | 9 | 11 | 6 | 6 | 7.11 / 0.359 |
| `All_11` | `M3_HBA_B2` | 11 | 30.24 / 0.225 | 27.171 / 2.62 / 70.038 | 0.2480 / 0.164 | 8 | 9 | 6 | 6 | 227.70 / 1.203 |
| `Non_Hwy_10` | `M2_BALM_PGO` | 10 | 8.67 / 0.176 | **2.719 / 2.44 / 3.006** | 0.1723 / 0.167 | **9** | **10** | 6 | 6 | 6.06 / 0.359 |
| `Non_Hwy_10` | `M3_HBA` | 10 | 12.32 / 0.217 | 7.116 / 2.60 / 14.522 | 0.1525 / 0.155 | 8 | 9 | 6 | 6 | 44.93 / 0.259 |
| `Normal_9` | `M0_GLIM_FIXED` | 9 | 6.70 / 0.176 | 2.842 / 2.56 / 3.116 | 0.1523 / 0.146 | 8 | 9 | 6 | 6 | 6.03 / 0.259 |
| `Normal_9` | `M2_BALM_PGO` | 9 | 7.89 / 0.167 | 2.852 / 2.56 / 3.128 | 0.1516 / 0.146 | 8 | 9 | 6 | 6 | 6.06 / 0.256 |
| `Normal_9` | `M3_HBA` | 9 | 8.00 / 0.201 | 2.914 / 2.58 / 3.166 | 0.1456 / 0.146 | 8 | 9 | 6 | 6 | 6.05 / 0.259 |

---

## Table 6 — Paired Statistics (`paired_statistics.csv`, 10,000 bootstrap reps, seed=0)

| Subset | Contrast | Metric | Mean Δ | Med Δ | 95% CI | Wilcoxon `p` | Imp / Deg / Tie |
|---|---|---|---:|---:|---:|---:|---:|
| `All_11` | `M3-M2` | `dt_t_cm` | +24.051 | +0.030 | [+0.039, +64.196] | `0.0124` | 0 / 5 / 6 |
| `All_11` | `M3-M2` | `dt_r_deg` | +0.066 | -0.001 | [-0.042, +0.246] | `0.4409` | 4 / 1 / 6 |
| `All_11` | `M3-M0` | `dt_t_cm` | +5.850 | +0.060 | [+0.047, +17.376] | `0.0177` | 0 / 6 / 5 |
| `All_11` | `M3-M1_MAT` | `dt_t_cm` | +24.011 | +0.030 | [+0.046, +64.076] | `0.0117` | 0 / 5 / 6 |
| `All_11` | `M3-M1_LEG` | `dt_t_cm` | +23.266 | +0.020 | [-1.388, +64.021] | `0.1230` | 1 / 3 / 7 |
| `All_11` | `M3_B2-M3` | `dt_t_cm` | +0.002 | 0.000 | [0.000, +0.006] | `0.3173` | 0 / 0 / 11 |
| `Normal_9` | `M3-M2` | `dt_t_cm` | +0.062 | +0.020 | [+0.010, +0.128] | `0.0352` | 0 / 3 / 6 |
| `Normal_9` | `M3-M2` | `dt_r_deg` | -0.006 | -0.001 | [-0.013, 0.000] | `0.2359` | 3 / 0 / 6 |

> Note: With `n = 11` (`6` ties in `dt_t_cm`), Wilcoxon `p`-values are interpreted cautiously alongside the raw per-sequence deltas (`01: +220.59 cm`, `04: +43.41 cm`).

### Stage-to-Stage Propagation (`improvement_propagation.csv`, `n = 11`, Exploratory)

- `ΔAncR vs ΔHO`: Spearman `ρ = -0.427`, `p = 0.190` (n.s.)
- `ΔHO vs ΔC3`: Spearman `ρ = +0.023`, `p = 0.947` (n.s.)
- `ΔC3 vs ΔDT6`: Spearman `ρ = +0.810`, `p = 0.0025` (driven largely by Seq `01`: `+45.12 → +63.34 cm`; see `fig7` inset for the remaining 10 sequences)
- `ΔRPE@10 vs ΔScaleE`: Spearman `ρ = +0.318`, `p = 0.340` (n.s.)
- `ΔAncT vs ΔHE_T`: Spearman `ρ = +0.236`, `p = 0.484` (n.s.)

---

## Table 7 — Runtime Summary (`runtime_summary.csv`, All 11 Sequences)

| Method | LiDAR Opt (s) | Plane Extract (s) | GndPre (s) | Surface C3 (s) | DT6 (s) | Cached Inc. (s) | Total incl. LiDAR Opt (s) | Max RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_GLIM_FIXED` | 0.0 | 173.9 | 0.3 | 25.9 | 4.6 | 204.8 | 204.8 | 4,306.4 |
| `M1_BALM_LOCAL_LEGACY` | 667.0 | 0.0 | 0.2 | 25.8 | 3.9 | 29.9 | 696.9 | 4,306.4 |
| `M1_BALM_LOCAL_MATCHED` | 667.0 | 102.1 | 0.2 | 24.3 | 3.5 | 130.2 | 797.1 | 4,306.4 |
| **`M2_BALM_PGO`** | **667.0** | 93.6 | 0.2 | 24.1 | 3.4 | 121.3 | **788.3** | 4,306.4 |
| `M3_HBA` | **1,475.1** | 96.5 | 0.2 | 24.1 | 3.9 | 124.6 | **1,599.8** | 4,306.4* |

`*` `M3_HBA` upstream peak RSS in `EXP-105A` was `14,662.8 MiB` (Seq `02`); `4,306.4 MiB` is the Python calibration runner RSS.

---

## Answers to the 17 Research Questions (with Epistemic Tags)

1. **Q1 (Adapter & Input Parity)**: `[Measured]` 11/11 PASS (`n_glim == n_hba`, `dt_max = 0.0000 ms`, `fids == arange`, `nonfinite = 0`, SHA-256 verified).
2. **Q2 (Scale Accuracy `S0` vs `S2`, H1)**: `[Supported]` Modest improvement (`E_k` med `0.189% → 0.168%`, mean `0.251% → 0.237%`, `E > 0.5%: 10 → 8`).
3. **Q3 (DP Boundaries, H2)**: `[Observed]` Unchanged on 10/11 sequences; only Seq `02` changed (`K: 23 → 24`, `E_med: 0.211% → 0.146%`).
4. **Q4 (HE Rotation/Translation, H3)**: `[Refuted]` Despite lower `RPE@10` rot and lower internal HE rot residual on **11/11**, `X_HE` rotation error vs `X_GT` increased by `+0.011°–0.069°` on **11/11** (`0.308° → 0.335°` mean); translation L2 mean `32.11 → 32.55 cm`.
5. **Q5 (HE Observability `H_t_marg`)**: `[Observed]` Virtually unchanged between GLIM and HBA on `01, 04, 06, 08, 09`.
6. **Q6 (Plane Thickness & Support)**: `[Observed]` `P3_HBA` yields **thicker** local planes (`th_G: 2.012 vs 1.891 cm`, `th_W: 4.371 vs 4.328 cm`) and slightly fewer clusters (`14,724 vs 15,361`). Confirmed on `212,367` common 2 m voxels.
7. **Q7 (Held-out Scan Consistency)**: `[Observed]` `P3_HBA` worse than both `P2_BALM_PGO` and `P0_GLIM` (`1.508` vs `1.381` / `1.458 cm` med; `89.95%` vs `90.63%` / `90.31%` `<=5 cm`).
8. **Q8 (Focused Slip Windows `01 s0 w7/w8`)**: `[Observed]` `P3_HBA` recovers `WY` planes (`w7: 21 vs 7/8`) and the sole `WX` plane (`w8: 1 vs 0`, `cond: 2922 → 692`) at the window level, **but** this did not rescue end-to-end `M3_HBA` on Seq `01` (`227.70 cm`).
9. **Q9 (Stage-wise Error `HE → GndPre → Coarse → C3 → DT6`)**: `[Measured]` On `All_11`, `M3_HBA` diverges during `Coarse/C3` (`22.57 → 28.41 → 30.24 → 27.17 cm`) while `M2_BALM_PGO` monotonically converges (`23.51 → 15.24 → 9.70 → 3.12 cm`). On `Normal_9`, all four follow virtually identical trajectories (`→ 2.84–2.91 cm`).
10. **Q10 (Final Extrinsic `M3` vs `M2/M0/M1`)**: `[Measured]` `M3_HBA` (`27.169 cm / 0.248°`) is substantially worse than `M2_BALM_PGO` (`3.118 cm / 0.183°`), `M1_BALM_LOCAL_MATCHED` (`3.158 cm / 0.183°`), and `M0_GLIM_FIXED` (`21.319 cm / 0.172°`) on `All_11`.
11. **Q11 (Cluster-Aware `B2` Effect)**: `[Observed]` Negligible difference (`M3_B2 - M3`: `0 imp / 0 deg / 11 tie` at `0.05 cm` tol; only Seq `04` flipped `c3_deg: False → True` with `44.93 → 44.95 cm`). `M2_B2 == M2` identically on all 11.
12. **Q12 (`DT` Behavior & Failures)**: `[Observed]` `M3_HBA` had `0/11` `dt_opt_ok=False` (`M0_GLIM_FIXED` had 2: `01, 04`; `M1_LEG` had 1: `03`), yet `M3_HBA` still converged to the wrong basin on `01` (`px=2.75`, `227.70 cm`) and `04` (`px=3.27`, `44.93 cm`).
13. **Q13 (Statistical Significance)**: `[Measured]` `M3-M2` `dt_t_cm` shows `0 imp / 5 deg / 6 tie` (`p = 0.0124` `All_11`, `p = 0.0352` `Normal_9`), cautioning small `n=11` & ties; `dt_r_deg` is n.s. (`p = 0.441` `All_11`).
14. **Q14 (Improvement Propagation / Causality)**: `[Inconclusive]` Only `ΔC3 vs ΔDT6` correlates (`ρ = 0.810, p = 0.0025`, dominated by `01`); upstream links (`ΔAncR→ΔHO`, `ΔHO→ΔC3`, `ΔRPE10→ΔScaleE`) are all non-significant. No causal claim can be made on `n=11`.
15. **Q15 (Runtime / Memory Trade-off)**: `[Measured]` `M3_HBA` requires **`2.03×`** the total runtime of `M2_BALM_PGO` (`1,599.8 s` vs `788.3 s`) and **`3.7×`** peak upstream RAM (`14.7 GiB` vs `~3.9 GiB` in `EXP-104`) with worse accuracy.
16. **Q16 (Why Did Global Trajectory Gains Not Help Calibration?)**: `[Supported]` Local window calibration depends primarily on short-lag (`RPE@1/2`) pose smoothness and plane sharpness (which `BALM2` improves and `HBA` slightly degrades), not global `100–400 m` loop/endpoint drift.
17. **Q17 (Production Recommendation)**: `[Supported]` **D — Do not adopt `HBA`-only.** Keep `M2_BALM_PGO` (`EXP-104 W3`) as the best current experimental baseline. Future work could test a **hybrid `HBA (global init) → Local BALM2`** pipeline and investigate the `+0.011°–0.069°` HE rotation bias.
