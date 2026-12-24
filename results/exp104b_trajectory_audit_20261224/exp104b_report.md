# SPADE-EXP-104B: Fair LiDAR Trajectory Evaluation via Window-level and Segment-level SE(3) Umeyama Alignment

- **Date**: 2026-12-24
- **Branch / Base Commit**: `feat/cmsc-multiscale-07` / `26745c1` (`4049fcc`, `26745c1`)
- **Dataset**: KITTI Odometry `00–10`, `117` Scale Segments, `395` Overlapping `W2` Windows (`win_size=81`, `nom_step=60`, `scan_stride=2`).
- **Evaluation Conditions**: Exact common frame IDs, exact common anchors, rigid SE(3) Umeyama (`scale=1`), `100%` reuse of cached `EXP-104` BALM2 poses (`0` BALM2 re-runs, `117/117` PGO converged with `n_cc=1`, `max_gauge_err=0.0`).
- **Phase 0 Audit**: **PASS on all 11 sequences** — `direct_idx_dt_max = 0.000 ms`, `bad_parity = 0`, `bad_dup = 0`, `bad_oob = 0`, `GLIM ortho <= 1.1e-15`, `GT ortho <= 2.7e-15`, `BALM2 ortho <= 1.3e-11`.

---

## Executive Summary

1. **Median vs Mean Gap Explained — Rare Catastrophic BALM2 Slip**: On **typical** 81-frame windows (`395` windows), `L2_BALM_PGO` achieves the **lowest median SE(3) ATE (`8.53 cm`)** and **lowest short-range RPE (`RPE@2: 2.87 cm / 0.061°`, `10/11` seqs improved over `GLIM64`, `p=0.0537`)**. However, **BALM2 slips longitudinally by up to `20–23 m` in a few high-speed highway windows** (`Seq 01 s0 w7/w8/w13`, `Seq 02 s9 w1`, `Seq 02 s22 w2`), inflating `L1_BALM_LOCAL` mean ATE to `14.99 cm` (seq-balanced `16.96 cm`).
2. **Segment PGO Statistically Rescues Local BALM2 (`L2 vs L1`)**: Across `n=11` independent sequences, `L2_BALM_PGO` significantly beats `L1_BALM_LOCAL` on **mean window ATE (`-3.377 cm / -19.92%`, `p=0.0020`, `10/0/1` — zero degradations!)**, **mean anchor-relative T (`-2.850 cm / -8.64%`, `p=0.0186`, `9/2/0`)**, and **RPE@2 (`-0.049 cm / -1.55%`, `p=0.0322`, `8/3/0`)**.
3. **GLIM64 Remains Better for Segment-Length & Rotation Drift**: On `117` full segments, `L0_GLIM` outperforms `L2_BALM_PGO` on **segment anchor T (`+22.78 cm`, `p=0.0322`, `1/10/0`)**, **endpoint T (`+282.99 cm`, `p=0.0186`, `1/10/0`)**, and **window anchor R (`+0.022°`, `p=0.0186`, `1/10/0`)**.
4. **`Seq 01 Segment 0` Root Cause Confirmed**:
   - **GLIM `235.78 m / 12.60°` endpoint error** is **real, uniform highway yaw drift** (`RPE10 med=24.51 cm, RMSE=24.43 cm`, `top5_sq_pct=2.81%`).
   - **PGO `RPE10 RMSE = 186.40 cm` (vs `med = 25.59 cm`)** is **NOT** a timestamp bug, GT conversion bug, or boundary jump (`n_boundary_in_top20 = 0`); **`92.23%` of squared error** comes from **just 10 pairs inside `w7` and `w8`** where BALM2 slipped `16–23 m` at `~96 km/h` (`26.6 m / 10 frames`).

---

## Core Quantitative Tables (Tables 1–5)

### Table 1. Window-level Trajectory Accuracy (`395` Overlapping Windows, Exact Common Frame IDs)

| Method | ATE T RMSE (Med / Mean / Seq-Bal) | ATE R RMSE* (Med) | Anchor T RMSE (Med / Mean) | Anchor R RMSE (Med) | RPE2 T / R (Win-Med RMSE) | RPE10 T / R (Win-Med RMSE) | RPE40 T / R (Win-Med RMSE) |
|---|---|---|---|---|---|---|---|
| `L0_GLIM` | 8.84 / **10.96 / 10.24** cm | 2.425° | **20.84 / 27.12** cm | **0.200°** | 3.36 cm / 0.078° | 10.89 cm / 0.124° | 32.42 cm / **0.308°** |
| `L1_BALM_LOCAL` | 8.62 / 14.99 / 16.96 cm | 2.831° | 21.12 / 31.62 cm | 0.227° | **2.87** cm / 0.062° | 10.63 cm / **0.123°** | 32.61 cm / 0.360° |
| **`L2_BALM_PGO`** | **8.53** / 12.66 / 13.58 cm | 2.821° | 20.93 / 29.65 cm | 0.225° | **2.87 cm / 0.061°** | **10.57 cm / 0.123°** | **32.39 cm** / 0.361° |

*\*Warning*: **`264/395` windows (`66.8%`)** are straight-line degenerate under position-only SE(3) Umeyama (`s2/s1 < 0.05`). Do **NOT** evaluate rotation using `ATE R RMSE`; use Anchor R and RPE R.

*Pooled unique window-pair RPE (GT-free closest-anchor dedup)*:
- `lag=2 (n=11,425)`: `L0` `5.03 (med 2.66) cm / 0.132°` | `L1` `49.04 (med 2.16) cm / 0.118°` | `L2` `36.58 (med 2.15) cm / 0.117°`
- `lag=10 (n=10,957)`: `L0` `19.24 (med 9.03) cm / 0.294°` | `L1` `51.69 (med 8.78) cm / 0.292°` | `L2` `42.63 (med 8.78) cm / 0.292°`
- `lag=40 (n=7,740)`: `L0` `67.13 (med 31.22) cm / 0.428°` | `L1` `86.22 (med 31.02) cm / 0.473°` | `L2` `75.62 (med 31.03) cm / 0.471°`

### Table 2. Segment-level Trajectory Accuracy (`117` Segments, Medians; Means in Parentheses)

| Method | ATE T / R (Med) | Anchor T / R (Med) | Endpoint T / R (Med) | Endpoint Drift % (Med) | ATE / Path % | Full-Seq ATE |
|---|---|---|---|---:|---:|---|
| **`L0_GLIM`** | **18.77 cm** (40.41) / **1.785°** | **37.45 cm / 0.360°** | **144.59 cm** (473.97) / **0.999°** | **1.031%** | **0.128%** | Ref. below |
| `L2_BALM_PGO` | 19.23 cm (44.08) / 2.065° | 39.92 cm / 0.394° | 162.18 cm (562.94) / 1.191° | 1.178% | 0.135% | N/A (disconnected) |

*Segment length bins (Median ATE T / Endpoint T / Drift %)*:
- `<=100 (n=30)`: `L0` `13.23 / 67.65 cm (0.832%)` vs `L2` `13.34 / 74.45 cm (0.877%)`
- `101-200 (n=49)`: `L0` `14.33 / 134.24 cm (0.976%)` vs `L2` `14.78 / 140.18 cm (1.122%)`
- `201-400 (n=32)`: `L0` `33.37 / 289.71 cm (1.344%)` vs `L2` `36.91 / 363.62 cm (1.652%)`
- `>=401 (n=6)`: `L0` `83.20 / 1522.76 cm (2.820%)` vs `L2` `102.90 / 1849.71 cm (3.513%)`

*Full-sequence `L0_GLIM` ATE reference (m)*: `00: 5.06`, `01: 21.34 (degen)`, `02: 8.94`, `03: 1.01`, `04: 0.51 (degen, ATE_R=119.18°)`, `05: 2.31`, `06: 0.94`, `07: 0.63`, `08: 4.21`, `09: 2.03`, `10: 2.13`.

### Table 3. Per-sequence Window-level SE(3) Umeyama ATE (`00–10` Complete, Median cm; Mean cm)

| Seq (`n_win`) | `L0_GLIM` (Med / Mean) | `L1_BALM_LOCAL` (Med / Mean) | `L2_BALM_PGO` (Med / Mean) |
|---|---:|---:|---:|
| **00** (78) | 8.67 / 10.52 | 8.50 / 10.40 | **8.42 / 10.39** |
| **01** (18) | **14.00 / 14.69** | 27.31 / 87.43 | 23.30 / 54.81 |
| **02** (79) | **11.35 / 12.76** | 12.14 / 17.04 | 11.97 / 12.85 |
| **03** (14) | 9.13 / 10.82 | **8.88** / 10.07 | 8.98 / **10.07** |
| **04** (4) | **8.73** / 11.29 | 9.48 / 9.70 | 9.06 / **9.45** |
| **05** (47) | 4.44 / 4.91 | **4.43** / 4.86 | **4.43 / 4.84** |
| **06** (18) | 6.44 / 6.40 | 6.10 / 5.69 | **6.08 / 5.66** |
| **07** (20) | **6.14** / 6.54 | 6.37 / 6.38 | 6.39 / **6.36** |
| **08** (70) | 11.90 / 16.00 | 11.67 / 15.69 | **11.66 / 15.68** |
| **09** (27) | 8.66 / 9.96 | 7.72 / 9.76 | **7.67 / 9.74** |
| **10** (20) | **7.02 / 8.76** | 7.13 / 9.51 | 7.12 / 9.50 |
| **Seq-Bal Mean** | **10.24 cm** | 16.96 cm | 13.58 cm |

### Table 4. Anchor Distance vs Relative Pose Error (`395` Windows; RMSE cm (Med cm) / RMSE deg)

| Distance Bin (`n`) | `L0_GLIM` T / R | `L1_BALM_LOCAL` T / R | `L2_BALM_PGO` T / R |
|---|---|---|---|
| **Frame `1–10`** (3,950) | **13.64** (5.24) / 0.209° | 51.70 (**5.02**) / **0.203°** | 51.69 (**5.02**) / **0.203°** |
| **Frame `11–20`** (3,950) | **30.75** (13.41) / **0.292°** | 44.12 (13.29) / 0.298° | 43.79 (**13.27**) / 0.298° |
| **Frame `21–30`** (3,950) | **47.69** (**21.52**) / **0.287°** | 73.53 (21.71) / 0.311° | 56.55 (21.66) / 0.312° |
| **Frame `31–40`** (3,779) | **64.68** (**29.43**) / **0.413°** | 86.18 (29.64) / 0.457° | 73.36 (29.62) / 0.452° |
| **Path `0–10 m`** (4,370) | **46.68** (5.62) / 0.241° | 56.37 (**5.38**) / **0.237°** | 56.37 (5.39) / **0.237°** |
| **Path `10–20 m`** (4,215) | **41.51** (13.37) / **0.301°** | 50.23 (13.19) / 0.306° | 50.22 (**13.16**) / 0.305° |
| **Path `20–40 m`** (5,639) | **37.09** (**23.48**) / **0.338°** | 45.67 (23.60) / 0.364° | 45.62 (23.59) / 0.364° |
| **Path `40–60 m`** (1,165) | **48.51** (**36.39**) / **0.346°** | 85.15 (37.73) / 0.415° | 69.14 (37.49) / 0.402° |
| **Path `>=60 m`** (240) | **90.77** (**83.95**) / **0.507°** | 309.18 (97.18) / 0.626° | 196.62 (94.51) / 0.628° |

*Takeaway*: **Medians** favor `L1/L2` up to `11–20` frames (`0–20 m`), then flip to `L0_GLIM` beyond `20` frames / `20 m`; **RMSE** is higher for `L1/L2` even at `1–10` frames solely because of `Seq 01 w7/w8` slips.

### Table 5. `Seq 01 Segment 0` Outlier & Drift Diagnosis (`A–H`)

| Error Source | Evidence | Contribution | Conclusion |
|---|---|---|---|
| **A. Real GLIM long-range drift** | Uniform RPE10 across 465 pairs (`med=24.51 cm`, `RMSE=24.43 cm`, `top5=2.81%`, `end_T=235.78 m`, `end_R=12.60°`) | Dominant for GLIM endpoint (`235.8 m`) | **CONFIRMED** |
| **B. Specific BALM2 window slip** | `w7 [401,482)` `GLIM 12.80 → BALM2 448.13 cm`; `w8 [458,539)` `GLIM 8.97 → BALM2 411.04 cm`; `444→454` `19.84 m` err; `474→484` `22.88 m` err | **Top-1 = `24.35%`, Top-5 = `82.22%`, Top-10 = `92.23%`** of PGO RPE10 sq. err | **PRIMARY ROOT CAUSE** |
| **C. PGO graph/transform bug** | `n_cc=1`, `max_gauge_err=0.0`, `117/117` converged; PGO actually *reduces* `w7 (448→396 cm)`, `w8 (411→215 cm)`, `w13 (284→33 cm)`, `474→484 (22.88→4.40 m)` | Reduces error (does not cause it) | **RULED OUT** |
| **D. Window boundary pose jump** | `n_boundary_in_top20 = 0`; all Top-10 pairs lie strictly inside `w7` or `w8` | `0%` of Top-20 pairs | **RULED OUT** |
| **E. Timestamp mismatch** | `direct_idx_dt_max = 0.000 ms` across all 11 seqs (`n_glim = n_kitti - 10`) | `0.000 ms` | **RULED OUT** |
| **F. KITTI GT conversion bug** | `L = G @ T_c0_l`, `gt_ortho <= 2.7e-15`, `test_12` matches `EXP-104` RPE10 identically | `0` | **RULED OUT** |
| **G. Few extreme pairs dominating RMSE** | Removing Top-5/Top-10 cuts `PGO RPE10 RMSE` from `186.40 → 79.02 → 52.54 cm` (`GLIM`: `24.43 → 24.22 → 24.05 cm`) | `92.23%` from 10/465 pairs | **CONFIRMED** |
| **H. Heading error amplification** | Linear yaw drift `0° → 12.6° (GLIM) / 15.1° (PGO)` over `~1.8 km` highway produces quadratic lateral arc | Drives `235.8 m / 288.9 m` endpoint | **CONFIRMED** |

---

## Sequence-Level Paired Statistical Tests (`n = 11` Independent Sequences)

| Level | Contrast | Metric | Mean Diff (`%`) | 95% Bootstrap CI | Wilcoxon `p` | `imp / deg / tie` |
|---|---|---|---:|---|---:|---:|
| Window Mean (n=11) | `L1 - L0` | `ATE_t RMSE mean` | +6.716 cm (+65.6%) | [-0.478, +20.207] | 0.7646 | 8 / 3 / 0 |
| Window Mean (n=11) | `L2 - L0` | `ATE_t RMSE mean` | +3.339 cm (+32.6%) | [-0.637, +10.831] | 0.3203 | 8 / 3 / 0 |
| Window Mean (n=11) | **`L2 - L1`** | **`ATE_t RMSE mean`** | **-3.377 cm (-19.9%)** | **[-9.326, -0.015]** | **0.0020** | **10 / 0 / 1** |
| Window Mean (n=11) | **`L2 - L1`** | **`Anchor T mean`** | **-2.850 cm (-8.6%)** | **[-7.892, -0.011]** | **0.0186** | **9 / 2 / 0** |
| Window Mean (n=11) | `L2 - L0` | `Anchor R mean` | +0.022° (+10.0%) | [+0.008, +0.038] | **0.0186** | 1 / 10 / 0 |
| Window Mean (n=11) | **`L2 - L0`** | **`RPE@2 T med`** | **-0.433 cm (-12.1%)** | **[-0.663, -0.090]** | 0.0537 | **10 / 1 / 0** |
| Window Mean (n=11) | **`L2 - L1`** | **`RPE@2 T med`** | **-0.049 cm (-1.6%)** | **[-0.099, -0.010]** | **0.0322** | **8 / 3 / 0** |
| Segment (n=11) | `L2 - L0` | `Seg Anchor T` | +22.784 cm (+10.9%) | [+0.201, +60.923] | **0.0322** | 1 / 10 / 0 |
| Segment (n=11) | `L2 - L0` | `Seg Endpoint T` | +282.99 cm (+20.5%) | [+14.78, +789.31] | **0.0186** | 1 / 10 / 0 |

*Note*: We explicitly avoid treating the `395` overlapping windows as independent samples; all p-values above are computed at the `n = 11` independent sequence level.

---

## Direct Answers to the 10 Required Questions

1. **BALM2는 실제 Window-local LiDAR Pose를 개선하는가?** `[실험에서 확인된 결과]` **전형적인 윈도우(중앙값) 및 단기 RPE에서는 개선하지만(`ATE med: 8.84 → 8.62 cm`, `RPE2: 3.36 → 2.87 cm`, `10/11` 시퀀스 개선), 고속 직진 윈도우 슬립으로 평균값은 악화됩니다(`mean: 10.96 → 14.99 cm`, `p=0.7646`).**
2. **PGO는 BALM2보다 Window-local 정확도를 개선하는가?** `[실험에서 확인된 결과]` **예(통계적으로 유의).** `n=11` 시퀀스 기준 `L2 - L1`에서 평균 ATE **`-3.377 cm (-19.9%, p=0.0020, 10/0/1)`**, Anchor T **`-2.850 cm (-8.6%, p=0.0186, 9/2/0)`**, `RPE@2` **`-0.049 cm (p=0.0322, 8/3/0)`** 개선되었습니다. 중첩 윈도우 제약이 `Seq 02 s9 w1 (201→12 cm)`, `Seq 02 s22 w2 (153→14 cm)`, `Seq 01 s0 w13 (284→33 cm)` 같은 BALM2 슬립을 구제합니다.
3. **Segment-level trajectory에서는 어떤 방법이 가장 정확한가?** `[실험에서 확인된 결과]` **`L0_GLIM`이 더 정확합니다.** (`ATE med: 18.77 vs 19.23 cm`, `Anchor T: 37.45 vs 39.92 cm, p=0.0322`, `Endpoint T: 144.59 vs 162.18 cm, p=0.0186`, `Drift: 1.031% vs 1.178%`).
4. **장거리 누적 drift가 가장 작은 방법은 무엇인가?** `[실험에서 확인된 결과]` **`L0_GLIM`.** 특히 세그먼트 길이가 길어질수록(`>=401 frames`) `L0` (`2.820%`)와 `L2` (`3.513%`) 격차가 벌어집니다.
5. **기존 EXP-104의 Anchor Error 악화가 평가 범위 차이 때문인가?** `[실험에서 확인된 결과]` **예(일부).** `EXP-104`에서 `W2_BALM2_local` (`21.36 cm`)은 81-frame 윈도우 내부, `W4/W5` (`39.92 / 37.45 cm`)는 전체 세그먼트 기준이라 직접 비교가 부당했습니다. 동일 윈도우 기준에서는 `L0 20.84 / L1 21.12 / L2 20.93 cm`로 거의 동일하며, 동일 세그먼트 기준에서는 `L0`가 `L2`보다 소폭 우세합니다.
6. **Seq 01의 235~289m Endpoint Error가 실제 drift인가?** `[실험에서 확인된 결과]` **예.** `GLIM`의 `235.78 m / 12.60°`는 약 `1.8 km` 직진 고속도로에서의 실제 균일한 yaw drift 누적입니다(`RPE10 med=24.51 cm, RMSE=24.43 cm`). `PGO`의 `288.95 m / 15.06°`는 여기에 `w7/w8` 슬립과 추가 yaw 드리프트가 더해진 실제 출력 오차입니다.
7. **Seq 01의 PGO RPE10 RMSE가 큰 실제 원인은 무엇인가?** `[실험에서 확인된 결과]` 타임스탬프(`0.000 ms`), GT 변환, 경계 점프(`0/20`)가 아니라 **고속(`~96 km/h`) 직진 구간인 `w7 [401,482)`와 `w8 [458,539)` 내부에서 발생한 BALM2 종방향 슬립(최대 `19.8–22.9 m`)**이며, 상위 10개 쌍(`2.1%`)이 제곱 오차의 **`92.23%`**를 차지합니다.
8. **현재 81 frame Window 길이가 타당한가?** `[원인에 대한 추론]` **도심·일반 구간(`<=20 frames` / `<=20 m`)에서는 중앙값 기준 `L1/L2`가 `L0`보다 우수해 타당하지만**, `>=21 frames` / `>=40 m`(특히 고속도로 `>=60 m`)에서는 회전·이동 드리프트가 커지며 BALM2 슬립 위험도 급증합니다. 향후 **거리 기반(예: `<=40 m`) 윈도우 또는 슬립 가드** 검토가 타당합니다.
9. **LiDAR Plane 재구성용으로 가장 타당한 Pose는 무엇인가?** `[실험에서 확인된 결과]` `EXP-104`의 held-out 평면 잔차(`W3: 1.381 cm, W4: 1.373 cm` vs `W5_GLIM: 1.436 cm`) 및 본 실험의 `L2-L1` 슬립 구제(`p=0.0020`)를 종합하면, **국소 평면 재추출에는 `L2_BALM_PGO`**가 가장 타당합니다(단, `Seq 01 w7/w8`처럼 GLIM 대비 큰 상대 변위가 발생한 윈도우의 탐지/게이팅이 추후 과제).
10. **이후 Window-local Camera BA의 Motion Constraint로 무엇을 권장하는가?** `[원인에 대한 추론]` **단기(`lag <= 10`, 특히 `lag = 2`) 상대 모션 제약에는 `L2_BALM_PGO`를 1순위로 권장**합니다(`RPE@2` `10/11` 시퀀스 개선, `L1` 대비 `p=0.0020` 슬립 완화, 경계 불연속성 `0`). 단, **장거리(`>=40 m` 또는 `lag >= 20`) 상대 모션이나 절대 회전/위치 prior로는 `L0_GLIM`이 더 안전**하며, `||Δt_BALM - Δt_GLIM||` 기반 이상치 게이팅을 추가하는 것을 권장합니다.

---

## Figures

Stored under `results/exp104b_trajectory_audit_20261224/figures/` (PNG + PDF):
1. `fig1_window_ate_all11.{png,pdf}`
2. `fig2_anchor_distance_error.{png,pdf}`
3. `fig3_segment_length_vs_drift.{png,pdf}`
4. `fig4_seq01_outlier_diagnosis.{png,pdf}`

## Reproducibility

```bash
bash scripts/experiments/run_exp104b_trajectory_audit.sh
```

Unit tests (`tests/test_exp104b_trajectory_audit.py`): **12/12 PASS**. No production solver under `src/` was modified.
