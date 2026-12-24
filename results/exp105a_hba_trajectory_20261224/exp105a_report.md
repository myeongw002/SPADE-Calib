# SPADE-EXP-105A: Sequence-level Hierarchical LiDAR Bundle Adjustment (HBA) Integration and Trajectory Accuracy Evaluation

- **Date**: 2026-12-24
- **Branch / Base Commit**: `feat/cmsc-multiscale-07` / `a2a1766`
- **Official HBA Reference**: `https://github.com/hku-mars/HBA`, commit `a0cdd474996fd9bb76888c8d1839b49b70aa0818`, license `GPLv2`.
- **Dataset**: KITTI Odometry `00–10` (All 11), `23,091` matched LiDAR scans (`scan_stride=1`, KITTI `times.txt + 1s`), initial poses `GLIM64 batch64_times`.
- **Scope**: LiDAR trajectory optimization and evaluation **only** (NO Scale Segmentation, HE, Plane Extraction, Surface C3, DT Refinement, or `src/` edits).
- **Regression Check**: `EXP-104B` `L0/L1/L2` exact reproduction **`PASS (63/63, max_err = 0.00e+00)`**. Unit tests: **`30/30 PASS`** (`18` EXP-105A + `12` EXP-104B).

---

## Executive Verdict: **`GO` (Proceed to `SPADE-EXP-105B` Calibration Evaluation)**

> *Note*: `GO` recommends running **`SPADE-EXP-105B`** (Scale Segmentation / HE / Fixed-pose Plane Extraction / C3 / DT evaluation with `L3_HBA` poses). It does **NOT** promote HBA to default production solver yet.

1. **Numerically spotless across all 11 sequences (`23,091` scans)**: `0` NaN/Inf, `0` ortho/det/dup violations, `0` LDLT failures, `0` Hessian near-zero failures, bit-exact `.bin`/`.pcd` parity, bit-exact memory-optimization parity (`0.000e+00`).
2. **Eliminates all BALM2 highway longitudinal slips (ZERO new slips)**: Across `395` W2 windows, `>2 m` ATE windows drop from **`4 (L1) / 2 (L2) → 0 (L3_HBA)`**, `>0.5 m` drops from **`9 / 4 → 2`**, and **`0 / 395` windows degrade by more than `+5 cm` vs GLIM64** (worst single delta: `+4.03 cm` on `Seq 01 s0 w8`, where `L1=411.04 cm` and `L2=215.03 cm`!).
3. **Statistically unanimous medium/long-range improvements (`n=11` independent sequences)**:
   - Sequence ATE RMSE: **`10/11` improved** (`-0.093 m / -2.08%`, `p=0.0020`).
   - First-frame endpoint: **`11/11` improved** (`-2.444 m / -7.10%`, `p=0.0010`).
   - Distance drift `100 / 200 / 300 / 400 m`: **`11/11` (`p=0.0010`)**, **`-9.1% / -14.8% / -15.2% / -10.3%`**.
   - `RPE@10` (Multi-scale HE lag): **`T` `-0.162 cm` (`p=0.0186`, `9/2/0`), `R` `-0.0041°` (`p=0.0186`, `9/2/0`)**.
   - Window `Anchor-Rel R`: **`11/11` improved vs both `L0` (`-0.0191°, p=0.0010`) and `L2` (`-0.0411°, p=0.0010`)**.
   - Window `RPE@40`: **`11/11` improved vs `L0` (`T: -1.60 cm, R: -0.0375°, p=0.0010`)**.
4. **Honest trade-off (`RPE@1/2`)**: **`L3_HBA` does NOT retain `BALM2`'s very short-lag `RPE@2` denoising gain** (`L3-L2` `RPE@2 T med: +0.461 cm, p=0.0020, 1/10/0`; `L3-L0`: `p=0.70`), directly explained by official HBA's source code (`layers[0]` PGO uses unmodified `init_pose` relative measurements while `global_ba` updates only sparse `5^(L-1)=25`-frame keyframes).

---

## Core Tables (Tables 1–5)

### Table 1. Sequence-level Trajectory Accuracy (`L0_GLIM` vs `L3_HBA`, Exact Common Frame IDs)

| Seq | Frames | GLIM ATE RMSE (m) | HBA ATE RMSE (m) | GLIM RPE10 T (cm) | HBA RPE10 T (cm) | GLIM RPE10 R (°) | HBA RPE10 R (°) | FF End G → H (m) | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **00** | 4531 | 5.064 | **5.006** | 9.15 | **9.04** | 0.1134 | **0.1106** | 14.18 → **13.78** | 243.1 |
| **01*** | 1074 | 21.340 | **21.152** | 23.12 | **22.13** | 0.1497 | **0.1372** | 204.22 → **188.56** | 129.0 |
| **02** | 4651 | 8.938 | **8.896** | 11.67 | **11.50** | 0.1127 | **0.1079** | 70.85 → **67.69** | 269.6 |
| **03** | 791 | 1.008 | **0.914** | 9.12 | **8.98** | 0.0817 | **0.0781** | 11.39 → **10.90** | 49.1 |
| **04*** | 261 | 0.509 | **0.327** | 9.73 | **9.67** | 0.1047 | **0.0783** | 8.35 → **5.01** | 32.4 |
| **05** | 2751 | 2.306 | **2.218** | **5.34** | 5.39 | 0.0828 | **0.0791** | 11.76 → **10.89** | 155.6 |
| **06** | 1091 | 0.944 | **0.814** | 6.79 | **6.57** | 0.0809 | **0.0699** | 6.23 → **5.01** | 99.4 |
| **07** | 1091 | 0.626 | **0.518** | 5.80 | **5.78** | 0.0862 | **0.0819** | 1.65 → **1.29** | 51.6 |
| **08** | 4061 | **4.213** | 4.216 | **12.18** | 12.21 | 0.0965 | **0.0928** | 30.67 → **29.99** | 247.5 |
| **09** | 1581 | 2.029 | **1.928** | 8.33 | **8.21** | 0.1051 | **0.0989** | 5.08 → **4.94** | 126.3 |
| **10** | 1191 | 2.133 | **2.102** | 6.92 | **6.89** | 0.1000 | **0.0970** | 14.27 → **13.70** | 71.5 |

*\*Straight-line Umeyama degenerate (`s2/s1 < 0.05`): `Seq 01`, `Seq 04` (`Seq 04` `ATE_R = 119.18° / 110.01°`). RPE10 values are sequence medians.*

*Multi-lag Sequence-level RPE Median (`11` seqs, `L0 → L3`)*:
- `lag=1`: T `2.136 → 2.141 cm (+0.21%)` | R `0.0425° → 0.0421° (-0.82%)`
- `lag=2`: T `2.723 → 2.716 cm (-0.28%)` | R `0.0497° → 0.0495° (-0.43%)`
- `lag=5`: T `4.892 → 4.839 cm (-1.07%)` | R `0.0662° → 0.0644° (-2.68%)`
- `lag=10`: T `9.124 → 8.984 cm (-1.53%)` | R `0.1000° → 0.0928° (-7.17%)`
- `lag=20`: T `16.039 → 15.818 cm (-1.37%)` | R `0.1568° → 0.1438° (-8.27%)`
- `lag=40`: T `28.349 → 27.262 cm (-3.83%)` | R `0.2950° → 0.2441° (-17.24%)`
- `lag=80`: T `63.528 → 56.442 cm (-11.15%)` | R `0.5173° → 0.4565° (-11.75%)`

*KITTI-style Distance Drift (Mean across valid seqs, `L0 → L3`)*: `100 m`: `0.868→0.789% (-9.1%)`, `200 m`: `1.034→0.881% (-14.8%)`, `300 m`: `1.236→1.049% (-15.1%)`, `400 m`: `1.294→1.161% (-10.3%)`, `500 m`: `1.398→1.276% (-8.7%)`, `600 m`: `1.343→1.246% (-7.3%)`, `700 m`: `1.469→1.375% (-6.4%)`, `800 m`: `1.447→1.364% (-5.7%)`. (Rotation `°/100m`: `-6.0%` to `-15.6%` at every distance.)

### Table 2. Window-level Comparison (`395` `W2_OVERLAP` Windows, Exact Common Support)

| Method | ATE T Med | ATE T Mean (Seq-Eq) | Anchor T Med | Anchor R Med | RPE2 T / R | RPE10 T / R | RPE40 T / R |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L0_GLIM` | 8.84 cm | 10.96 (10.24) cm | 20.84 cm | 0.200° | 3.36 cm / 0.078° | 10.89 cm / 0.124° | 32.42 cm / 0.308° |
| `L1_BALM_LOCAL` | 8.62 cm | 14.99 (16.96) cm | 21.12 cm | 0.227° | **2.87** cm / 0.062° | 10.63 cm / 0.123° | 32.61 cm / 0.360° |
| `L2_BALM_PGO` | 8.53 cm | 12.66 (13.58) cm | 20.93 cm | 0.225° | **2.87 cm / 0.061°** | **10.57 cm** / 0.123° | 32.39 cm / 0.361° |
| **`L3_HBA`** | **8.45 cm** | **10.70 (9.80) cm** | **20.34 cm** | **0.184°** | 3.37 cm / 0.078° | 10.75 cm / **0.121°** | **31.40 cm / 0.282°** |

*Note*: `L3_HBA` uses `scan_stride=1` (all frames) during optimization, whereas `L1/L2` used `scan_stride=2`. Thus this is a **practical pipeline comparison** rather than an isolated test of hierarchy alone.

### Table 3. Subset Comparison (`seq_equal_mean` cm; `win_med` in Parentheses)

| Method | All 11 | Non-Hwy 10 | Normal 9 | Seq 01 | Seq 02 | Seq 04 |
|---|---:|---:|---:|---:|---:|---:|
| `L0_GLIM` | 10.24 (8.84) | 9.80 (8.54) | 9.63 (8.54) | 14.69 (14.00) | 12.76 (11.35) | 11.29 (8.73) |
| `L1_BALM_LOCAL` | 16.96 (8.62) | 9.91 (8.23) | 9.93 (8.17) | 87.43 (27.31) | 17.04 (12.14) | 9.70 (9.48) |
| `L2_BALM_PGO` | 13.58 (8.53) | 9.46 (8.31) | 9.46 (8.25) | 54.81 (23.30) | 12.85 (11.97) | **9.45** (9.06) |
| **`L3_HBA`** | **9.80 (8.45)** | **9.42 (8.24)** | **9.36 (8.33)** | **13.64** (14.40) | **12.43 (10.85)** | 9.91 (**7.69**) |

### Table 4. Slip & Tail Error (`395` Windows, `ATE_t RMSE` cm)

| Method | P95 | P99 | Max | `>0.5 m` | `>1 m` | `>2 m` | `>5 m` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L0_GLIM` | 25.35 | 35.93 | **106.89** | 3 (`02, 08`) | 1 (`08`) | **0** | **0** |
| `L1_BALM_LOCAL` | 29.62 | 156.09 | 448.13 | 9 (`01, 02, 08`) | 6 (`01, 02, 08`) | 4 (`01, 02`) | 0 |
| `L2_BALM_PGO` | 27.45 | 51.00 | 395.56 | 4 (`01, 08`) | 3 (`01, 08`) | 2 (`01`) | 0 |
| **`L3_HBA`** | **23.69** | **35.27** | 107.09 | **2 (`08`)** | 1 (`08`) | **0** | **0** |

*Known `EXP-104B` slip windows (`ATE_t RMSE` cm)*:
- `Seq 01 s0 w7`: `L0 12.80` | `L1 448.13` | `L2 395.56` | **`L3_HBA 14.88`**
- `Seq 01 s0 w8`: `L0 8.97` | `L1 411.04` | `L2 215.03` | **`L3_HBA 13.01`**
- `Seq 01 s0 w13`: `L0 24.87` | `L1 284.40` | `L2 33.43` | **`L3_HBA 19.93`**
- `Seq 02 s9 w1`: `L0 13.60` | `L1 201.31` | `L2 12.15` | **`L3_HBA 10.74`**
- `Seq 02 s22 w2`: `L0 14.90` | `L1 153.20` | `L2 14.43` | **`L3_HBA 14.62`**

*New slip check*: **`0 / 395` windows** have `L3_HBA - L0_GLIM > +5 cm` (largest single regression: `+4.03 cm` on `Seq 01 s0 w8`).

### Table 5. Computational Cost (Actual Fresh Optimization Time, NOT Cache Loads)

| Method | Total Runtime (s) | Runtime / Frame | Peak RAM | Windows | Keyframes |
|---|---:|---:|---:|---:|---:|
| **`L3_HBA`** (All 11, `23,091` scans, 16 threads) | 1,475.1 s (core 1,472.3 s) | 63.9 ms/frame | 14,663 MiB (`Seq 02`) | 5,544 (`L1=4,616`, `L2=917`, `G=11`) | 917 global KFs |
| *Ref.* `W2_BALM2` (`EXP-104`, `11,542` unique scans, stride=2) | 649.1 s | 56.2 ms/unique scan | ~3,921 MiB | 395 | — |
| *Ref.* `W3_PGO` (`EXP-104`, incl. extract+calib) | 865.5 s (`PGO`: 17.9 s) | — | ~3,921 MiB | 395 | — |

---

## Direct Answers to the 14 Research Questions

1. **HBA가 GLIM64보다 Sequence-level ATE를 개선했는가?** `[실험으로 확인한 결과]` **예.** `10/11` 시퀀스 개선, 평균 `-0.093 m (-2.08%)`, `p=0.0020`, first-frame endpoint **`11/11` 개선 (`-2.444 m, -7.10%, p=0.0010`)**, `100–400 m` drift **`11/11` 개선 (`-9.1%` ~ `-15.2%`)**.
2. **HBA가 기존 BALM2의 단기 RPE 개선 효과를 유지하는가?** `[실험으로 확인한 결과]` **아니요(`lag=1, 2`).** `RPE@2`는 `L0 3.36` / `L3 3.37` vs `L1/L2 2.87 cm` (`L3-L2`: `+0.461 cm, p=0.0020, 1/10/0`). `[코드에서 확인한 사실]` 공식 HBA는 `layers[0]` PGO 상대 측정값을 Local BA가 아닌 **초기 GLIM64 포즈**에서 생성하기 때문입니다.
3. **HBA가 Multi-scale HE에 중요한 `RPE@10` T/R을 모두 개선하는가?** `[실험으로 확인한 결과]` **예.** Sequence-level `L3-L0`에서 `T med: -0.162 cm (-1.64%, p=0.0186, 9/2/0)`, `R RMSE: -0.0041° (-2.26%, p=0.0186, 9/2/0)`, `T RMSE: -0.114 cm (-0.78%, p=0.0029, 10/1/0)`.
4. **HBA가 Anchor-relative Pose 정확도를 개선하는가?** `[실험으로 확인한 결과]` **예.** `Anchor T`: `20.84 → 20.34 cm` (`mean: -0.409 cm, p=0.0029, 10/1/0`), **`Anchor R`: `0.200° → 0.184°` (`11/11` 개선, `p=0.0010` vs `L0` 및 `L2`)**.
5. **기존 Seq 01의 심각한 종방향 Slip이 복구되는가?** `[실험으로 확인한 결과]` **예.** `w7 (448.1→14.9 cm)`, `w8 (411.0→13.0 cm)`, `w13 (284.4→19.9 cm)`, `Seq 01` 평균 ATE `87.43 (L1) / 54.81 (L2) → 13.64 cm (L3)`.
6. **Seq 02 및 다른 시퀀스에서 새로운 Slip이 발생하는가?** `[실험으로 확인한 결과]` **아니요.** `L3-L0 > +5 cm` 윈도우가 **`0/395`**이며, `>2 m` ATE 윈도우가 `0`건입니다.
7. **기존 BALM2 + PGO 대비 HBA의 장점은?** `[실험으로 확인한 결과]` `>0.5 m` tail `4→2`, `>2 m` `2→0`, `Anchor T` (`-5.30 cm mean, p=0.0098, 9/2/0`), `Anchor R` (`-0.041°, p=0.0010, 11/0/0`), `RPE@40 R` (`-0.081°, p=0.0010, 11/0/0`), 및 시퀀스 전체 일관성(세그먼트 단절 없음).
8. **Local BA / Hierarchical BA / Global BA / PGO 기여 분리 가능 여부**: `[코드에서 확인한 사실]` 현재 단일 풀 파이프라인(`L3_HBA`, stride=1)으로는 각 계층 기여를 엄밀히 분리할 수 없습니다. 특히 `layers[1].hessians`는 계산만 되고 PGO에서 무시됩니다.
9. **HBA Hessian 기반 PGO 가중치의 수학적/수치적 문제**: `[코드에서 확인한 사실]` `FULL_HESS`는 `Hess.block<6,6>(6*j,6*k).diagonal()`의 역수 `fabs(1.0/cov)`를 GTSAM 대각 분산으로 넘기며 개별 성분 zero guard가 없고, `judge_eigen()`에 `0/0 = NaN` 위험이 있습니다(이번 11개 시퀀스에서는 `[COMPAT]` guard로 `num_all==0`을 `2,872,073`회 안전 처리했고 `hess_tiny_comp_cnt=0`으로 수치 오류 없음).
10. **특정 시퀀스에만 의존하는가?** `[실험으로 확인한 결과]` **아니요.** `Seq 01` 제외 `Non_Hwy_10` 및 `Normal_9`에서도 일관되게 최저 평균/중앙값을 기록하며, `ATE/RPE@10/RPE@40/Anchor R/100–400 m drift`가 `9~11/11` 시퀀스에서 동시에 개선됩니다.
11. **연산 비용 및 Peak RAM 실용성**: `[실험으로 확인한 결과]` 총 `1,475.1 s` (`63.9 ms/frame`, 24.6분), 최대 RAM **`14.66 GiB`** (`Seq 02`, 4,651 스캔). 오프라인 캘리브레이션 용도로는 실용적이나 `W2_BALM2` (`3.9 GiB`) 대비 메모리가 큽니다.
12. **Scale Segmentation 및 HE 입력 타당성**: `[실험으로 확인한 결과]` `RPE@10` T/R이 모두 유의하게 개선(`p=0.0029–0.0186`)되고 슬립이 `0`건이므로 **실험적 사용 근거가 충분합니다.** (단, `[미검증 가설]` 실제 HE 오차 개선 여부는 `EXP-105B`에서 측정해야 합니다.)
13. **Fixed-pose Plane Extraction 입력 타당성**: `[원인에 대한 추론]` `Anchor T/R` 및 `100–400 m` drift가 모두 개선되고 슬립이 없어 `EXP-105B`에서 평가할 가치가 충분합니다. 단, **`RPE@1/2`는 GLIM 수준**이고 `[미검증 가설]` 실제 평면 두께·held-out 잔차 개선은 아직 측정하지 않았습니다.
14. **EXP-105B 진행 근거 충분성**: `[실험으로 확인한 결과]` **충분합니다 (`GO`).** 단, `EXP-105A` 결과만으로 Plane Quality나 Extrinsic Accuracy가 개선됐다고 주장할 수 없으며 반드시 `EXP-105B`에서 검증해야 합니다.

---

## Figures (`PNG 300 dpi + PDF`)

1. `figures/fig1_hba_hierarchy_pipeline.{png,pdf}`
2. `figures/fig2_seq_trajectories_bev.{png,pdf}`
3. `figures/fig3_multilag_rpe.{png,pdf}`
4. `figures/fig4_window_ate_anchor.{png,pdf}`
5. `figures/fig5_seq01_02_slip_study.{png,pdf}`
6. `figures/fig6_paired_improvement.{png,pdf}`

## Reproducibility

```bash
bash scripts/experiments/exp105a_hba_standalone/build.sh
python3 scripts/experiments/exp105a_hba_runner.py --resume
python3 scripts/experiments/eval_exp105a_hba_trajectory.py
python3 scripts/experiments/plot_exp105a_hba.py
pytest tests/test_exp105a_hba.py tests/test_exp104b_trajectory_audit.py -q
```
