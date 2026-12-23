# SPADE-EXP-100: LiDAR Motion-Guided Camera Pose Refinement and SfM Reconstruction

- **Date**: 2026-12-23
- **Base commit**: `935da0e` (branch `feat/cmsc-multiscale-07`)
- **Dataset**: KITTI Odometry Camera2 (`Seq 04` failure, `Seq 06` normal control), `GLIM64 batch64_times`, `times.txt + 1s`, `N3_METRIC_RELATIVE`, default D1 DegGuard, **Always 6-DoF DT** (`EXP-098 A2`).
- **Scope**: Camera pose candidate generation (`P0, P0R, P1..P5`) + full-window SfM re-triangulation + PCA/Normal + Fixed/Full Surface C3 & DT6 evaluation. No bundle adjustment, no new solver, no threshold tuning.
- **LiDAR Motion Source**: Continuous **`GLIM64` (`T_glim`)** across all frames `0..N-1` (selected over disjoint BALM2 windows because BALM2 only optimizes `stride=2` inside `[25..105]`/`[155..235]`, whereas `w0` feature tracks observe `0..35`). Within BALM2 windows, GLIM64 vs BALM2 median RPE (`stride=2`): Seq 04 `lag1=0.0241 m / 0.024°`, `lag5=0.0369 m / 0.040°`; Seq 06 `lag1=0.0150 m / 0.018°`, `lag5=0.0182 m / 0.029°`.

---

## Overall Verdict: **CONDITIONAL GO (towards constrained/joint BA or diversity-aware surface, NOT standalone open-loop pose replacement)**

1. **GT-free `P1` (SfM R + LiDAR step distance)** genuinely improves Seq 04's longitudinal camera trajectory (`f=0..35 -> 65` `t_z` error `0.336 -> 0.114 m`, `norm 0.419 -> 0.273 m`) and holds `Seq 06` (`RPE10 2.456 -> 0.069 m`; `DT6 = 1.89 cm`), **yet fails to fix Seq 04 Calibration** (`C3: 41.84 -> 40.59 cm`, `DT6: 18.75 -> 18.32 cm`).
2. **GT-free `P2/P3` (`GLIM64 + HE R/X`)** degrade anchor-relative `t_x` (`0.237 -> 0.308 m`), increase `P -> NP` planarity flips (`27.6%` on 04, `15.1%` on 06), and **worsen Seq 04 final `DT6` (`18.75 -> 24.83 / 39.88 cm`)**.
3. **Even `P5` (Oracle GT Camera2 poses)** leaves `C3 = 36.18 cm` and `DT6 = 12.85 cm` on Seq 04 — proving **open-loop Camera Pose replacement alone is NOT sufficient** to solve Seq 04's longitudinal bias.

---

## Table 1 — Camera Pose Quality (`camera_pose_quality.csv`)

### KITTI Seq 04 (`n_eval = 500` held-out landmarks, `100% ok`)
| Method | RPE1 T (m) | RPE10 T (m) | RPE30 T (m) | RPE60 T (m) | RPE10 R (°) | Anc-Rel Med (m) | `f=0..35→65` `[tx, ty, tz]` (m) | Held Reproj Med (px) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `P0` | 0.0111 | 0.1039 | 0.2951 | 0.4438 | 0.0359 | 0.5268 | `[+0.237, -0.072, +0.336]` (`0.419`) | 0.216 *(saw BA)* |
| `P0R` | 0.0111 | 0.1039 | 0.2951 | 0.4438 | 0.0359 | 0.5268 | `[+0.237, -0.072, +0.336]` (`0.419`) | 0.254 |
| **`P1`** | 0.0204 | 0.0920 | 0.2585 | 0.6258 | 0.0359 | **0.5093** | **`[+0.238, -0.066, +0.114]` (`0.273`)** | 0.303 |
| `P2` | 0.0228 | **0.0839** | **0.2225** | **0.3879** | 0.1064 | 0.5755 | `[+0.308, +0.285, +0.285]` (`0.435`) | 0.415 |
| `P3` | 0.0228 | 0.0850 | 0.2210 | 0.3891 | 0.1064 | 0.5703 | `[+0.308, +0.281, +0.281]` (`0.433`) | 0.417 |
| `P4` *(Oracle)* | 0.0227 | 0.0961 | 0.2751 | 0.5711 | 0.1047 | 0.8569 | `[+0.416, +0.446, +0.132]` (`0.623`) | 0.395 |
| `P5` *(Oracle)* | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | `[0, 0, 0]` (`0.000`) | 0.418 |

### KITTI Seq 06 (`n_eval = 500` held-out landmarks, `100% ok`)
| Method | RPE1 T (m) | RPE10 T (m) | RPE30 T (m) | RPE60 T (m) | RPE10 R (°) | Anc-Rel Med (m) | Held Reproj Med (px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `P0 / P0R` | 0.2463 | 2.4562 | 7.2886 | 14.4508 | 0.0371 | 0.7100 | 0.213 / 0.245 |
| `P1` | 0.0129 | 0.0691 | 0.2007 | 0.4110 | 0.0371 | 0.5272 | 0.312 |
| `P2` | 0.0162 | 0.0626 | 0.1625 | 0.3276 | 0.0822 | **0.4092** | 0.476 |
| `P3` | 0.0167 | 0.0648 | 0.1675 | 0.3473 | 0.0822 | 0.4274 | 0.475 |
| `P4` *(Oracle)* | 0.0163 | 0.0679 | 0.2011 | 0.4583 | 0.0809 | 0.6739 | 0.504 |
| `P5` *(Oracle)* | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.394 |

---

## Table 2 — SfM Reconstruction Quality (`landmark_reconstruction_quality.csv`)

All `10,584` (Seq 04) and `46,860` (Seq 06) window landmarks succeeded (`100.0% ok`, `0` negative-depth failures in observing cameras, `0` small-parallax failures).

| Seq | Method | Valid / Total | Reproj Med (px) | 3D Disp vs P0 (m) | Obs Depth Δ (m) | Behind Anchor |
|---|---|---|---:|---:|---:|---:|
| **04** | `P0` / `P0R` | 10,584 / 10,584 | 0.268 / 0.248 | 0.000 / 2.5e-10 | 0.000 | 5,826 |
| **04** | `P1` | 10,584 / 10,584 | 0.320 | 0.071 | +0.005 | 5,824 |
| **04** | `P2` / `P3` | 10,584 / 10,584 | 0.451 / 0.453 | 0.126 / 0.125 | +0.049 / +0.049 | 5,732 |
| **04** | `P4` / `P5` *(Oracle)* | 10,584 / 10,584 | 0.417 / 0.401 | 0.184 / 0.314 | +0.014 / +0.145 | 5,767 / 5,857 |
| **06** | `P0` / `P0R` | 46,860 / 46,860 | 0.259 / 0.240 | 0.000 / 1.9e-8 | 0.000 | 22,072 |
| **06** | `P1` | 46,860 / 46,860 | 0.301 | 0.095 | -0.010 | 22,057 |
| **06** | `P2` / `P3` | 46,860 / 46,860 | 0.453 / 0.454 | 0.130 / 0.123 | -0.003 / -0.002 | 22,048 |
| **06** | `P4` / `P5` *(Oracle)* | 46,860 / 46,860 | 0.463 / 0.485 | 0.172 / 0.214 | +0.005 / -0.015 | 22,008 / 22,103 |

---

## Table 3 — PCA Planarity & Normal Transitions (`pca_normal_transition.csv`)

| Seq | Method | Planar % (`has_n`) | `P→NP %` | `NP→P %` | Normal Δ Both-Planar (°) | 15-NN Jaccard | `Wall_X` `has_n %` (Rebuilt / Fixed kNN) | `Wall_X` vs LiDAR `N_p` (°) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **04** | `P0 / P0R` | 19.16% | 0.00% | 0.00% | 0.000 | 1.000 / 1.000 | 100.0 / 100.0% | 5.516 |
| **04** | `P1` | 16.69% | 20.46% | 1.79% | 0.988 | 0.890 | 91.8 / 91.8% | 5.279 |
| **04** | `P2` | 15.67% | 27.56% | 2.22% | 1.593 | 0.832 | 87.7 / 84.4% | 5.299 |
| **04** | `P3` | 15.70% | 27.66% | 2.28% | 1.572 | 0.831 | 87.7 / 84.4% | 5.381 |
| **04** | `P4` *(Oracle)* | 16.57% | 23.37% | 2.26% | 1.375 | 0.842 | 83.6 / 82.8% | 5.448 |
| **04** | `P5` *(Oracle)* | 13.71% | **38.81%** | 2.36% | 1.724 | 0.815 | **56.6 / 54.9%** | 6.068 |
| **06** | `P0 / P0R` | 24.82% | 0.00 / 0.03% | 0.00 / 0.02% | 0.000 | 1.000 / 1.000 | 100.0 / 100.0% | 10.000 |
| **06** | `P1` | 23.51% | 8.74% | 1.13% | 0.946 | 0.918 | 87.5 / 88.7% | 11.133 |
| **06** | `P2` | 22.10% | 14.83% | 1.27% | 1.441 | 0.849 | 82.3 / 82.3% | 12.275 |
| **06** | `P3` | 22.07% | 15.09% | 1.31% | 1.425 | 0.851 | 82.3 / 81.4% | 11.908 |
| **06** | `P4` *(Oracle)* | 21.85% | 16.17% | 1.37% | 1.540 | 0.843 | 81.4 / 79.8% | 12.148 |
| **06** | `P5` *(Oracle)* | 21.21% | 19.16% | 1.51% | 1.656 | 0.837 | 78.9 / 76.5% | 10.056 |

---

## Table 4 — Seq 04 Fixed `Wall_X` Correspondence (`n = 122`, `wallx_fixed_correspondence.csv`)

| Method | Valid N | Med `r_GT` (cm) | Abs Med `r_GT` (cm) | Normal Angle (°) | `dt_z` from `X_GT` (cm) | `dt_z` from `X_GndPre` (cm) |
|---|---:|---:|---:|---:|---:|---:|
| `P0 / P0R` | 122 | -35.57 | 35.57 | 5.516 | -36.10 | -56.43 |
| `P1` | 122 | -35.01 | 35.01 | 5.279 | -35.55 | -55.87 |
| `P2` | 122 | -34.91 | 34.91 | 5.299 | -35.42 | -55.70 |
| `P3` | 122 | -34.55 | 34.55 | 5.381 | -35.08 | -55.34 |
| `P4` *(Oracle)* | 122 | -42.37 | 42.37 | 5.448 | -43.37 | -63.48 |
| `P5` *(Oracle)* | 122 | **-24.55** | **24.55** | 6.068 | **-24.02** | **-44.52** |

---

## Table 5 — Final Calibration (`calibration_per_condition.csv`, Full Re-matching + Always 6-DoF DT)

| Seq | Method | HE T (cm) | GndPre T (cm) | C3 T (cm) | C3 R (°) | `DT6` T (cm) | `DT6` R (°) | `DT6` med px | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **04** | `P0` | 24.41 | 24.32 | 41.84 | 0.227 | 18.75 | 0.379 | 2.54 | 0.43 |
| **04** | `P0R` | 24.41 | 24.32 | 41.84 | 0.227 | 18.76 | 0.383 | 2.54 | 0.40 |
| **04** | `P1` | 24.41 | 24.32 | 40.59 | 0.194 | **18.32** | 0.326 | 2.50 | 0.36 |
| **04** | `P2` | 24.41 | 24.32 | 40.27 | 0.339 | 24.83 | **0.168** | 2.50 | 0.41 |
| **04** | `P3` | 24.41 | 24.32 | 39.88 | 0.313 | 39.88 *(opt_ok=False)* | 0.311 | 2.48 | 0.35 |
| **04** | `P4` *(Oracle)* | 24.41 | 24.32 | 50.11 | **0.116** | 50.63 | 0.629 | 3.23 | 0.35 |
| **04** | `P5` *(Oracle)* | 24.41 | 24.34 | **36.18** | 0.400 | **12.85** | 0.255 | 2.25 | 0.37 |
| **06** | `P0` | 82.58 | 63.99 | 4.60 | 0.229 | 1.74 | 0.185 | 1.28 | 0.68 |
| **06** | `P0R` | 82.58 | 63.99 | 4.60 | 0.229 | 1.73 | 0.186 | 1.29 | 0.71 |
| **06** | `P1` | 82.58 | 64.04 | 4.64 | 0.199 | 1.89 | 0.167 | 1.29 | 0.67 |
| **06** | `P2` | 82.58 | 64.01 | 5.27 | 0.257 | 1.89 | 0.167 | 1.29 | 0.58 |
| **06** | `P3` | 82.58 | 64.03 | 5.12 | 0.247 | 1.79 | 0.164 | 1.29 | 0.62 |
| **06** | `P4` *(Oracle)* | 82.58 | 63.89 | 5.05 | 0.303 | 1.72 | 0.181 | 1.28 | 0.70 |
| **06** | `P5` *(Oracle)* | 82.58 | 63.88 | 9.74 | 0.393 | 1.90 | 0.193 | 1.29 | 0.67 |

---

## Answers to All 14 Questions (Section 10)

1. **LiDAR Motion으로 PyCOLMAP보다 정확한 Camera trajectory를 GT 없이 생성할 수 있는가?**
   - `[실험 결과]` **부분적으로만 가능하다.** `P1`은 Seq 04의 `f=0..35→65` 종방향 `t_z` 오차를 `+33.6 → +11.4 cm`로 줄이고(`RPE10: 0.104 → 0.092 m`), Seq 06 `RPE10`도 `2.456 → 0.069 m`로 크게 줄였다. 그러나 `GLIM64` 포즈를 직접 옮긴 `P2/P3`는 `GLIM64` 자체의 횡/회전 드리프트(`0.386°`)와 `R_HE`(`1.242°`) 오차가 `t_x`로 투영되어 `Anc-Rel Med`가 Seq 04에서 오히려 악화(`0.527 → 0.570–0.576 m`)되었다.
2. **Translation magnitude만 보정하는 `P1`이 의미 있는 SfM 구조 개선을 제공하는가?**
   - `[실험 결과]` **미미하다.** 3D 변위는 `0.071 m`(04), `0.095 m`(06)이지만 관측 깊이 변화는 `+0.005 m` / `-0.010 m`에 그쳤고, Seq 04 `Wall_X` 편향은 `-35.57 → -35.01 cm`로 거의 변하지 않았다.
3. **저회전 환경에서 `(I - R_B) t_X`를 생략한 `P2`가 Full HE `P3`보다 안정적인가?**
   - `[실험 결과]` **거의 동일하다(대신 `DT6` 수렴성에서 차이).** `P2`와 `P3`의 Pose RPE(`0.084 vs 0.085 m`), Landmark 3D 변위(`0.126 vs 0.125 m`), `Wall_X r_GT`(`-34.91 vs -34.55 cm`), `C3` 오차(`40.27 vs 39.88 cm`)는 사실상 같다. (`P3`는 Seq 04 `DT6`가 `opt_ok=False`로 `39.88 cm`에 머물렀고 `P2`는 `24.83 cm`로 내려왔다.) `[수학적 성질]` 저회전 구간에서는 `||delta_t_B|| <= 2 sin(theta/2) ||t_X||`이므로 `t_X` 생략 영향이 극히 작기 때문이다.
4. **`P3`와 `P4`의 차이는 얼마나 크며, 초기 HE 오차가 Landmark에 얼마나 전파되는가?**
   - `[실험 결과]` (`Part F`) `X_HE`에 `±10 cm` translation 섭동 시 Landmark 변위는 **`0.11–0.14 cm`** (`sensitivity = 1.06–1.42%`), `r_GT` 변화는 **`±0.05 cm`** 로 극히 작다 (`H2` 지지). 반면 `±0.2°` LiDAR-Z yaw 섭동 시 Landmark 변위는 **`32.4 cm`**, `r_GT` 변화는 **`±15.7 cm`** 로 매우 크다. 즉 **`t_HE` 오차는 거의 전파되지 않지만, `R_HE` 회전 오차(`1.242°`)가 `R_X t_A`를 통해 42–90 m lever arm에 걸쳐 크게 전파된다.** (`P4`가 오히려 `C3=50.11 cm`로 악화된 이유는 `GLIM64` 자체의 `f=27→65` 드리프트 `+0.39° / 50.5 cm`가 `X_GT`에서도 그대로 남기 때문.)
5. **Camera Pose 변경으로 SfM Landmark의 깊이가 실제로 얼마나 변경되는가?**
   - `[실험 결과]` Anchor-free 관측 카메라 기준 깊이 변화 중앙값은 `P1: +0.5 cm`, `P2/P3: +4.9 cm`, `P5: +14.5 cm` (Seq 04), `-1.0 / -0.3 / -1.5 cm` (Seq 06)이다. (3D 위치 변위 중앙값은 Seq 04 `0.071 → 0.314 m`, Seq 06 `0.095 → 0.214 m`.)
6. **기존 planar Landmark가 non-planar로 바뀌거나(`P→NP`) 반대가 되는(`NP→P`) 비율은?**
   - `[실험 결과]` `P0R`은 `≤0.03%`로 동일하나, `P1..P5`에서는 Seq 04 `P→NP = 20.5% (P1) → 27.7% (P3) → 38.8% (P5)`, `NP→P = 1.8–2.4%`; Seq 06 `P→NP = 8.7% (P1) → 15.1% (P3) → 19.2% (P5)`, `NP→P = 1.1–1.5%`이다. `fixed_knn`과 `rebuilt_knn`의 `P→NP` 비율이 거의 같아(예: 04 `P5` `45.1% vs 43.4%`), **이웃 전환이 아니라 Point 위치 이동 자체가 2D reprojection 최적화된 기존 SfM의 국소 평면성을 깨뜨림**을 확인했다.
7. **이러한 PCA 및 Normal 변화가 LiDAR Plane과의 실제 기하 일치도 개선으로 이어지는가?**
   - `[실험 결과]` **아니다.** Seq 04 `Wall_X` `sfm_n` vs `N_p` 각도는 `5.52° (P0)` → `5.28–5.45° (P1–P4)` → `6.07° (P5)`로 큰 변화가 없고, Seq 06에서는 오히려 `10.00° (P0)` → `11.13–12.28° (P1–P4)`로 소폭 악화되며, `Wall_X has_n` 유지율만 감소한다(04 `P5` `56.6%`).
8. **Seq 04의 기존 `Wall_X` `-35.57 cm` 편향이 GT-free 조건에서 감소하는가?**
   - `[실험 결과]` **사실상 감소하지 않는다.** `P0: -35.57` → `P1: -35.01` → `P2: -34.91` → `P3: -34.55 cm` (최대 `1.0 cm` 감소; `P4`는 `-42.37 cm`로 악화, `P5`만 `-24.55 cm`).
9. **Seq 04의 최초 `Coarse dtz = -56.43 cm`가 개선되는가?**
   - `[실험 결과]` GT-free 조건에서는 `-56.43` → `-55.87 (P1)` / `-55.70 (P2)` / `-55.34 (P3)` cm로 `~1 cm` 수준에 머문다(`P5`에서만 `-44.52 cm`).
10. **Fixed Correspondence 개선과 Full Re-matching 개선 중 어느 효과가 더 큰가?**
    - `[실험 결과]` 두 경로 모두 큰 차이를 만들지 못하나, `P5`에서는 Fixed `Wall_X`가 `-35.57 → -24.55 cm` (`+11.0 cm`) 개선된 반면 Full Re-matching `C3`는 `41.84 → 36.18 cm` (`+5.7 cm`)로 개선폭이 더 작았다(`P1–P3`는 두 경로 모두 `1–2 cm` 차이).
11. **Surface 정확도 개선이 최종 DT 정확도 개선으로 연결되는가?**
    - `[실험 결과]` **반드시 연결되지 않는다.** Seq 04에서 `P3`는 `C3 = 39.88 cm`로 `P0(41.84 cm)`보다 소폭 낮지만 `DT6`가 `opt_ok=False`로 `39.88 cm`에 멈췄고(`P0: 18.75 cm`), Seq 06에서도 `P5` `C3=9.74 cm`가 `DT6=1.90 cm`로 수렴한다.
12. **정상 대조군 Seq 06의 성능을 유지할 수 있는가?**
    - `[실험 결과]` `DT6`는 `1.72–1.90 cm / 0.164–0.193°`로 전 조건에서 유지되나, `C3`는 `P0(4.60 cm)` 대비 `P2/P3(5.27/5.12 cm)`, `P5(9.74 cm)`로 소폭 증가한다.
13. **LiDAR Motion과 재구성 Landmark 사이의 상관관계로 인해 독립적인 Calibration 정보가 감소할 가능성이 있는가?**
    - `[수학적 성질]` + `[실험 결과]` **그렇다(`H6` 부분 지지).** `P2/P3`처럼 LiDAR motion과 `X_HE`로 카메라 포즈를 고정하면, 재삼각측량된 점들이 `R_HE` 회전 오차(`±0.2° → ±15.7 cm`)와 `GLIM64` 드리프트를 그대로 3D 구조에 투영한다. (`t_HE`에 대한 순환 종속성은 저회전에서 `~1.1–1.4%`로 약하지만 `R_HE` 종속성은 매우 크다.)
14. **다음 단계로 LiDAR Motion Constrained Visual BA를 구현할 근거가 충분한가?**
    - `[실험 결과]` + `[원인에 대한 추론]` **단독 Camera Pose 교체형은 근거 불충분(No-Go), 단 Window-local 앵커·공동 Visual-LiDAR BA 또는 Diversity-aware Surface Guard와 결합할 경우에만 조건부 탐색 가치 있음.** 이유는 (1) Open-loop LiDAR 포즈(`GLIM64`) 자체에 0.39°/50cm 드리프트가 있고, (2) 2D 관측과 분리된 pose-fixed 재삼각측량은 기존 SfM의 국소 평면성(`P→NP 20–39%`)을 훼손하며, (3) `P5` GT 카메라 포즈에서도 Seq 04 `C3=36.18 cm / DT6=12.85 cm`가 남기 때문이다.

---

## Recommendation (1 Item, Implementation Deferred)

- **권고**: EXP-099와 EXP-100 결과를 종합할 때, 다음 단계로는 **Camera Pose를 open-loop으로 교체하는 대신 (1) Cluster/Window 다양성 기반 Surface 관측성 게이트(Cluster-Aware Surface Observability Guard)를 우선 검증**하고, Visual BA 계열을 탐색한다면 **독립 2D reprojection을 유지한 채 `R_X`와 `anchor-local` 포즈를 공동 제약하는 Window-local Constrained Visual BA**만 제한적으로 검토할 것을 권고합니다. *(구현은 보류)*

---

## Figures

- [fig1_seq04_camera_pose_error.png](file:///home/myungw00/PROJECT/SPADE-Calib/results/lidar_guided_sfm_reconstruction_20261223/figures/fig1_seq04_camera_pose_error.png) ([PDF](file:///home/myungw00/PROJECT/SPADE-Calib/results/lidar_guided_sfm_reconstruction_20261223/figures/fig1_seq04_camera_pose_error.pdf))
- [fig2_sfm_pca_and_normals.png](file:///home/myungw00/PROJECT/SPADE-Calib/results/lidar_guided_sfm_reconstruction_20261223/figures/fig2_sfm_pca_and_normals.png) ([PDF](file:///home/myungw00/PROJECT/SPADE-Calib/results/lidar_guided_sfm_reconstruction_20261223/figures/fig2_sfm_pca_and_normals.pdf))
- [fig3_calibration_p0_to_p5.png](file:///home/myungw00/PROJECT/SPADE-Calib/results/lidar_guided_sfm_reconstruction_20261223/figures/fig3_calibration_p0_to_p5.png) ([PDF](file:///home/myungw00/PROJECT/SPADE-Calib/results/lidar_guided_sfm_reconstruction_20261223/figures/fig3_calibration_p0_to_p5.pdf))
