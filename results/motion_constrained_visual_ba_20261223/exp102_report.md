# SPADE-EXP-102: LiDAR Motion Constrained Visual Bundle Adjustment

- **Date**: 2026-12-23
- **Base commit**: `24bbfa2` (branch `feat/cmsc-multiscale-07`)
- **Dataset**: KITTI Odometry Camera2 (`Seq 04` failure, `Seq 06` normal control), `GLIM64 batch64_times`, `times.txt + 1s`, `N3_METRIC_RELATIVE`, `BALM2`, `GndPre`, D1 DegGuard, **Always 6-DoF DT** (`EXP-098 A2`; **EXP-101 Cluster-aware Guard excluded**).
- **Backend**: Exact vectorized **Sparse Schur-Complement Levenberg-Marquardt Joint BA** in NumPy/SciPy (Ceres/pycolmap/torch not installed in this environment). Simultaneously optimizes world-to-camera SE(3) poses AND 3D landmarks with analytical Jacobians (verified against central finite differences `< 1e-6`), Cauchy robust loss (`c = 2.0`), trimmed-RMS lag-10 scale gauge, and fixed GT-free uncertainties.

---

## Overall Verdict: **NO-GO** for Standalone Seq 04 Calibration Fix *(CONDITIONAL on Joint BA as a Pose/Planarity-Preserving Reconstruction Tool)*

1. **Joint BA (`V3`) genuinely succeeds at trajectory & visual reconstruction**:
   - `Seq 04 f=0..35→65` longitudinal `t_z` error drops **`+33.62 → +9.83 cm`** (`norm 41.87 → 23.12 cm`, **3.4× lower than `V0`**, **6.6× lower than `V1`**).
   - `Seq 04` frame-102 PyCOLMAP outlier (`294.7 m`) snaps straight down to **`3.2 cm`**.
   - `Seq 06` within-segment `RPE10` drops **`0.1070 → 0.0743 m` (`−30.6%`)**.
   - **Visual reprojection & planarity preserved** vs EXP-100 open-loop replacement: held-out `0.2457 px` (04) / `0.2435 px` (06) (vs `P3: 0.417 / 0.475 px`), `P→NP = 4.1%` (04) / `3.8%` (06) (vs `P3: 27.7% / 15.1%`).
2. **Yet on `Seq 04`, calibration STILL fails** (`V1: 38.56 / 43.43 cm`, `V2: 41.66 / 18.76 cm`, **`V3: 50.61 / 26.83 cm`**; fixed `Wall_X r_GT` worsens `-35.57 → -46.55 cm` under `V3`!).
3. **Why**: Camera Pose quality is **no longer** the bottleneck on Seq 04 — `GLIM64`/`R_HE` errors + the remaining zero-lever-arm `L_27` offset (`EXP-099`) still inject bias into the **single-cluster `Wall_X`** (`wx_cl = 2`), which `EXP-101 B2` already resolves (`DT6 = 1.55 cm`).

---

## Verification & Sanity Checks

- **Unit tests**: `tests/test_exp102_joint_ba.py` **`14/14 PASS`** (`0.60 s`) — all analytical Jacobians (`visual`, `r_dist`, `r_angle`, `r_R`, `r_t`, `r_scale`) verified against central finite differences, synthetic pose+landmark recovery under `V1/V2/V3`, anchor invariance `== 0`, scale gauge preserved, `T_glim` & `X_he` immutable, `V0 == EXP-100 P0`.
- **World round-trip**: `<= 1.28e-13 m`; **`V0` regression**: `C3 = 41.84 / DT6 = 18.75 cm` (04), `C3 = 4.60 / DT6 = 1.74 cm` (06); `100%` valid landmarks (`0` negative-depth failures).

---

## Table 1 — Joint BA Execution (`ba_execution_summary.csv`, Full-Observation)

| Seq | Seg | Cond | Free/Tot Cams | Pts | Obs | Iters | Termination | Time (s) | RSS (MB) | Cost (`init → final`) | `L_fin / L_init` | `\|dc\|` / `\|dp\|` |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|
| 04 | 0 | `V1` | 212/261 | 10,584 | 95,139 | 14 | `rel_cost_tol` | 5.64 | 432 | `12051.5 → 11734.1` | 1.0000 | `13.78 / 40.50` |
| 04 | 0 | `V2` | 260/261 | 10,584 | 95,139 | 25 | `max_iters` | 18.69 | 432 | `12348.7 → 11977.7` | 1.0005 | `217.74 / 1.45` |
| 04 | 0 | `V3` | 260/261 | 10,584 | 95,139 | 13 | `rel_cost_tol` | 6.35 | 432 | `12563.5 → 11794.5` | 0.9998 | `206.36 / 51.71` |
| 06 | 0 | `V3` | 299/300 | 15,484 | 121,270 | 20 | `rel_cost_tol` | 11.97 | 503 | `15525.0 → 15056.2` | 1.0015 | `8.79 / 47.09` |
| 06 | 1 | `V3` | 199/200 | 4,050 | 30,685 | 19 | `rel_cost_tol` | 3.22 | 503 | `4225.9 → 3936.4` | 1.0009 | `6.72 / 4.02` |
| 06 | 2 | `V3` | 199/200 | 4,460 | 32,222 | 19 | `rel_cost_tol` | 3.17 | 503 | `4391.1 → 4137.2` | 0.9999 | `15.80 / 7.61` |
| 06 | 3 | `V3` | 390/391 | 22,866 | 175,525 | 20 | `rel_cost_tol` | 21.97 | 715 | `22839.6 → 21907.0` | 1.0001 | `80.71 / 101.57` |

*(Costs across different residual blocks are NOT directly comparable. Full `V1/V2/V3` rows for Seq 06 `seg 0..3` are in `ba_execution_summary.csv`. Note `V2` hit `max_iters=25` on all 5/5 segments due to weaker directional conditioning of scalar `(dist, angle)` residuals.)*

---

## Table 2 — Within-Segment Paired Camera Pose Quality (`camera_pose_quality.csv`)

| Seq | Method | RPE1 T (m) | RPE10 T (m) | RPE30 T (m) | RPE60 T (m) | RPE10 R (°) | `f=0..35→65` `t_z` / `norm` (m) |
|---|---|---:|---:|---:|---:|---:|---|
| **04** | `V0` | 0.0111 | 0.1028 | 0.2913 | 0.4452 | 0.0359 | `+0.3362` / `0.4187` |
| **04** | `V1` | 0.0182 | 0.1725 | 0.4810 | 1.0373 | 0.0504 | `+0.6489` / `0.6918` |
| **04** | `V2` | 0.0164 | 0.1119 | 0.3084 | 0.5051 | 0.0503 | `+0.3118` / `0.3944` |
| **04** | **`V3`** | 0.0142 | **`0.0861`** | **`0.2387`** | **`0.3914`** | 0.0565 | **`+0.0983` / `0.2312`** |
| **06** | `V0` | 0.0110 | 0.1070 | 0.2919 | 0.5470 | 0.0361 | — *(7 windows)* |
| **06** | `V1` | 0.0183 | 0.1583 | 0.4678 | 0.8883 | 0.0561 | — |
| **06** | `V2` | 0.0172 | 0.1204 | 0.3371 | 0.6665 | 0.0541 | — |
| **06** | **`V3`** | 0.0110 | **`0.0743`** | **`0.2016`** | **`0.3702`** | 0.0556 | — |

---

## Table 3 — SfM Reconstruction, Held-Out Reprojection & PCA (`landmark_quality.csv`, `heldout_reprojection.csv`, `pca_normal_transition.csv`)

| Seq | Method | Train Reproj (px) | Held-out Med (px) | Planar % | `P→NP %` | kNN Jaccard | Normal Δ (°) | Scale Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **04** | `V0` | 0.2479 | 0.2165 *(saw BA)* | 19.16% | 0.00% | 1.000 | 0.000 | 1.0000 |
| **04** | `V1` | 0.2443 | **0.2443** | 18.93% | 5.23% | 0.964 | 0.416 | 1.0000 |
| **04** | `V2` | 0.2444 | 0.2447 | 19.17% | 1.78% | 0.988 | 0.122 | 1.0005 |
| **04** | `V3` | 0.2444 | 0.2457 | 19.13% | **4.14%** | 0.966 | 0.366 | 0.9998 |
| **06** | `V0` | 0.2403 | 0.2129 *(saw BA)* | 24.82% | 0.00% | 1.000 | 0.000 | 1.0000 |
| **06** | `V1` | 0.2354 | **0.2418** | 25.01% | 3.70% | 0.965 | 0.259 | 1.0000–1.0012 |
| **06** | `V2` | 0.2360 | 0.2430 | 24.85% | 1.83% | 0.983 | 0.084 | 0.9996–1.0029 |
| **06** | `V3` | 0.2353 | 0.2435 | 24.83% | **3.81%** | 0.965 | 0.258 | 0.9999–1.0015 |

*(Reference from EXP-100 correction: `P0R` held-out `0.2539 px` [04] / `0.2448 px` [06]; open-loop `P3` held-out `0.417 px` [04] / `0.475 px` [06] and `P→NP = 27.7% / 15.1%`.)*

---

## Table 4 — Seq 04 Fixed `Wall_X` (`n = 122`, `wallx_fixed_correspondence.csv`)

| Method | Med `r_GT` (cm) | Abs Med `r_GT` (cm) | MAD (cm) | Normal Angle (°) | `dt_z` from `X_GT` | `dt_z` from `X_GndPre` |
|---|---:|---:|---:|---:|---:|---:|
| `V0` | -35.57 | 35.57 | 8.36 | 5.516 | -36.10 cm | -56.43 cm |
| `V1` | **-30.46** | **30.46** | 8.19 | 5.349 | **-31.00 cm** | **-51.34 cm** |
| `V2` | -35.52 | 35.52 | 7.79 | 5.539 | -35.89 cm | -56.24 cm |
| `V3` | -46.55 *(worse)* | 46.55 | 8.08 | 5.435 | -46.96 cm | -67.29 cm |

*(Note: on **Seq 06** control, `V2` and `V3` halved `Wall_X` dispersion: `|r_GT|`: `11.48 → 6.28 / 6.02 cm`, `MAD: 15.36 → 9.45 / 8.88 cm`.)*

---

## Table 5 — Final Calibration (`calibration_per_condition.csv`, D1 + Always 6-DoF DT)

| Seq | Method | HE T (cm) | GndPre T (cm) | C3 T (cm) | C3 R (°) | `DT6` T (cm) | `DT6` R (°) | `DT6` px |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **04** | `V0` | 24.41 | 24.32 | 41.84 | 0.227 | **18.75** | 0.379 | 2.54 |
| **04** | `V1` | 24.41 | 24.31 | **38.56** | 0.327 | 43.43 *(worse)* | 0.824 | 3.02 |
| **04** | `V2` | 24.41 | 24.31 | 41.66 | 0.230 | 18.76 | 0.379 | 2.54 |
| **04** | `V3` | 24.41 | 24.32 | 50.61 *(worse)* | **0.154** | 26.83 | **0.194** | 2.81 |
| **06** | `V0` | 82.58 | 63.99 | 4.60 | 0.229 | **1.74** | 0.185 | 1.28 |
| **06** | `V1` | 82.58 | 64.18 | **3.16** | 0.236 | 1.77 | **0.164** | 1.29 |
| **06** | `V2` | 82.58 | 63.99 | 6.04 | 0.226 | 1.89 | 0.188 | 1.29 |
| **06** | `V3` | 82.58 | 64.03 | 5.20 | 0.233 | 1.89 | 0.167 | 1.29 |

*Reference from EXP-100 (different method: fixed pose replacement + point-only re-triangulation)*: Seq 04 `P1: 40.59/18.32`, `P3: 39.88/39.88`, `P5 (GT): 36.18/12.85 cm`; Seq 06 `P1: 4.64/1.89`, `P3: 5.12/1.79`, `P5 (GT): 9.74/1.90 cm`.

---

## Answers to All 14 Questions (Section 12)

1. **Camera Pose와 Landmark가 실제로 공동 최적화되었는가?**
   - `[코드에서 확인된 사실]` + `[실험 결과]` **그렇다.** `212–390`개 변수 카메라와 `4,050–22,866`개 변수 3D 점을 Sparse Schur-Complement LM으로 동시 최적화했고, `|dc| = 1.57–217.7`, `|dp| = 0.21–147.9`, 단위 테스트 `14/14 PASS`.
2. **Visual BA만 수행한 `V1`이 의미 있는 개선을 제공하는가?**
   - `[실험 결과]` **아니다.** Surface-window 트랙만 사용한 `V1`은 오히려 전역 드리프트가 악화(`Seq 04 lag=60: 0.445 → 1.037 m`, `Seq 06: 0.547 → 0.888 m`)되었고 `Seq 04 DT6`도 `18.75 → 43.43 cm` (`r=0.824°`)로 크게 악화되었다.
3. **LiDAR Motion Constraint를 추가한 `V2`가 metric drift를 감소시키는가?**
   - `[실험 결과]` **제한적이다.** `V1` 대비 drift는 막고(`f=0..35→65 tz: 0.649 → 0.312 m`) `Seq 06 Wall_X MAD`는 `15.36 → 9.45 cm`로 줄였으나, 스칼라 `(dist, angle)` 제약의 약한 방향성으로 5개 세그먼트 전부 `max_iters=25`에 도달했고 `V0` 대비 `RPE10`은 개선되지 않았다(`0.103→0.112` [04], `0.107→0.120` [06]).
4. **Joint BA가 EXP-100 직접 Pose 교체보다 Visual Reprojection 일관성을 잘 유지하는가?**
   - `[실험 결과]` **확실히 그렇다(`H1` 강하게 지지).** Held-out 재투영이 `P3: 0.417 / 0.475 px` → **`V3: 0.2457 / 0.2435 px`** (EXP-100 `P0R`보다도 낮음!)로 유지되었다.
5. **Full Motion `V3`에서 기존 HE Extrinsic 오차 전파가 존재하는가?**
   - `[실험 결과]` **그렇다(`H5` 지지).** `V3`는 `Seq 04` 포즈(`tz: +33.6 → +9.8 cm`, `RPE10: 0.103 → 0.086 m`)를 크게 개선하고 프레임 102 이상치(`294.7 m`)를 `3.2 cm`로 복구했지만, `X_HE` 회전 오차(`1.242°`)와 `GLIM64` 드리프트(`0.386°`)의 결합이 `Wall_X r_GT`를 **`-35.57 → -46.55 cm`**로 오히려 악화시켰다.
6. **Camera Pose 개선이 Landmark 구조 개선으로 이어지는가?**
   - `[실험 결과]` **대조군(`Seq 06`)에서는 그렇고, 단일 편향 구조(`Seq 04`)에서는 아니다.** `Seq 06` `Wall_X |r_GT|`는 `11.48 → 6.02 cm`(`MAD 15.36 → 8.88 cm`)로 절반 줄었으나, `Seq 04`는 `-35.57 → -46.55 cm`로 커졌다.
7. **기존 PCA 평면성 판정의 변화가 감소하는가?**
   - `[실험 결과]` **대폭 감소한다(`H3` 강하게 지지).** `P→NP %`가 `EXP-100 P3` `27.7%` (04) / `15.1%` (06)에서 **`V3: 4.1% / 3.8%`**로 ~6배 줄고 `kNN Jaccard >= 0.965`로 유지되었다.
8. **동일한 `Wall_X`의 `-35.57 cm` 편향을 GT-free 방식으로 줄였는가?**
   - `[실험 결과]` **아니다.** `V1: -30.46 cm`, `V2: -35.52 cm`, `V3: -46.55 cm`.
9. **`Coarse_it0`의 `-56.43 cm` Z 업데이트가 감소하는가?**
   - `[실험 결과]` **아니다.** `V1: -51.30 cm`, `V2: -56.13 cm`, `V3: -67.27 cm`.
10. **Surface 개선이 최종 DT 개선으로 이어지는가?**
    - `[실험 결과]` **반드시 이어지지 않는다(`H6` 지지).** `Seq 04 V1`은 `C3: 41.84 → 38.56 cm`로 소폭 줄었으나 `DT6: 18.75 → 43.43 cm`로 악화되었고, `V3`는 `C3: 50.61 cm`에서 `DT6: 26.83 cm`로 회복했지만 여전히 `V0(18.75 cm)`보다 나쁘다.
11. **정상 대조군 `Seq 06`의 정확도가 유지되는가?**
    - `[실험 결과]` **그렇다.** `DT6` `1.74–1.89 cm / 0.164–0.188°`로 전 조건 안정 유지.
12. **기존 PyCOLMAP 구조를 유지하는 것보다 추가 BA를 수행할 실질적 가치가 있는가?**
    - `[실험 결과]` **Calibration 정확도 관점에서는 없다.** `Seq 04`를 해결하지 못하고 `Seq 06` `DT6`도 `1.74 → 1.89 cm`로 동일하며 약 40–60 s의 추가 연산만 든다. (단, `PyCOLMAP` 포즈 이상치 복구 및 `RPE10 −30%` 등 **mapping 품질 개선 목적**에서는 `V3`의 가치가 뚜렷하다.)
13. **다음 단계에서 EXP-101 Cluster-aware Guard와 결합할 근거가 있는가?**
    - `[원인에 대한 추론]` `Seq 04`의 근본 실패는 포즈/BA가 아닌 **단일 구조물 독점(`wx_cl=2`)**이므로, `V3`와 `B2`를 결합하더라도 `Seq 04`의 개선은 사실상 `B2` 단독(`DT6 = 1.55 cm`)에서 나온다. 따라서 **캘리브레이션 목적의 결합 우선순위는 낮다.**
14. **어느 단계에서 효과가 단절되는가?**
    - `[실험 결과]` `Seq 04`에서는 **포즈 최적화(성공) · Visual 재투영(성공) · PCA 평면성(성공) → `Wall_X` Plane Correspondence 잔차(`-46.55 cm`로 악화) 및 Surface C3(`50.61 cm`)** 구간에서 단절된다. `[원인에 대한 추론]` 이는 `V3`가 `X_HE`·`GLIM64` 드리프트와 `L_27` 잔여 오프셋(`EXP-099`)을 **단일 `Wall_X` 주택 벽면**에 투영해 방향성 없는 편향을 고착시켰기 때문이다.

---

## Recommendation (1 Item, Implementation Deferred)

- **권고 (1건, 구현 보류)**: **Motion-Constrained Visual BA(`V2/V3`)를 기본 캘리브레이션 파이프라인에 넣지 말고, `EXP-101`에서 입증된 `B2 (cluster_loo)` (`All 11 Mean T: 4.76 → 3.76 cm`, `Non-Hwy 10: 4.44 → 2.72 cm`, `Normal 9: 0.00 cm` 무회귀)의 교차 데이터셋 일반화(`16ch / KISS-ICP / 실제 VLP-16`) 및 `Seq 01 DT6 (+6.29 cm)` 트레이드오프 원인 분리에 연구 역량을 집중**할 것을 권고합니다. *(구현 보류)*

---

## Figures

- [fig1_seq04_ba_pose_error.png](file:///home/myungw00/PROJECT/SPADE-Calib/results/motion_constrained_visual_ba_20261223/figures/fig1_seq04_ba_pose_error.png) ([PDF](file:///home/myungw00/PROJECT/SPADE-Calib/results/motion_constrained_visual_ba_20261223/figures/fig1_seq04_ba_pose_error.pdf))
- [fig2_seq04_wallx_ba_reconstruction.png](file:///home/myungw00/PROJECT/SPADE-Calib/results/motion_constrained_visual_ba_20261223/figures/fig2_seq04_wallx_ba_reconstruction.png) ([PDF](file:///home/myungw00/PROJECT/SPADE-Calib/results/motion_constrained_visual_ba_20261223/figures/fig2_seq04_wallx_ba_reconstruction.pdf))
- [fig3_ba_calibration_comparison.png](file:///home/myungw00/PROJECT/SPADE-Calib/results/motion_constrained_visual_ba_20261223/figures/fig3_ba_calibration_comparison.png) ([PDF](file:///home/myungw00/PROJECT/SPADE-Calib/results/motion_constrained_visual_ba_20261223/figures/fig3_ba_calibration_comparison.pdf))
