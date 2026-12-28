# SPADE-EXP-109 Report: Distance and PCA Confidence-Aware Surface Registration

## 1. Executive Summary & Decision

**최종 권고안: `A` (기존 `A0_BASELINE` 유지 — `A1/A2/A3` 모두 채택 불가)**

- **보조 결론**: `EXP-108`의 평가 정정(`results/exp108_evaluation_correction_20261228/`)에서 `pca_normal_std_true` (`AUC25 = 0.6728`), `pca_normal_rms` (`0.6659`), `1/sfm_w` (`0.6604`), `l3/l2` (`0.6432`)는 모두 높은 AUROC를 보였고, `Distance`와 `PCA (l3/l2)`는 사실상 직교(`Spearman = 0.0498`)였다. **그러나 실제 End-to-End 2×2 Ablation (`KITTI 00–10`, `44`회 + `Seq 04 E3` stress test `4`회) 결과, 세 가중치 조건 모두 `A0_BASELINE`을 악화시켰다.**
- **핵심 원인 (`Seq 04 E2` & `E3`)**:
  - `A1_DISTANCE` / `A3_DISTANCE_PCA`: `Seq 04` `E2`를 `1.52 cm → 55.87 / 57.06 cm`로 폭발시켰고(`All-11 Mean = 8.07 / 8.18 cm`), `Seq 04 E3`에서도 정상 `cid=63` 가중치를 `1.385% → 0.956%` (`-31%`)로 더 크게 깎아 식생 이상치 `cid=7`의 `|g_z|` 비중을 오히려 **`29.54% → 32.75%`**로 키웠다. (핵심 구조적 원인: `sfm_w`는 관측 카메라 깊이가 아닌 **anchor 카메라 유클리드 거리**이며, 정규화가 이상치 비중을 되살림.)
  - `A2_PCA`: `Mean R`만 소폭 개선(`0.1825° → 0.1707°`)했으나 `Seq 04 E2 DT6`를 `1.52 → 15.63 cm`로 악화(`All-11 Mean = 4.41 cm`, `<5 cm = 8/11`). 또한 `Wall_X` 그룹에서 **`l3/l2` 예측력이 역전(`AUROC25 = 0.3993`, `Spearman = -0.0949`)**됨을 확인했다.
  - **`unnorm_only_deg_flips = 0`**: 이 악화는 DegGuard 임계값 전환이나 전체 가중치 축소 아티팩트가 아닌 순수 가중치 효과다.

---

## 2. Tables 1–8 (All Units Explicit)

### Table 1 & Table 2 (EXP-108 Evaluation Correction Summary)
- 상세 원본: [correction_report.md](file:///home/myungw00/PROJECT/SPADE-Calib/results/exp108_evaluation_correction_20261228/correction_report.md)
- **Table 1 (`P→NP` Flip & `RMS` vs `STD`)**: `EXP-108`의 `70.03%–96.02%`는 16회 중 ≥1회 전환율(`R_any`)이며, **실제 시행당 전환율(`R_trial`)은 `30.81%–65.78%`** (`Seq 04`: `R_any = 96.02%` vs `R_trial = 63.41%`, `Seq 01`: `92.81%` vs `65.78%`). `EXP-108`의 `9.64°–16.40°`는 `RMS`이며 **실제 표준편차 `STD (ddof=1)`는 `3.80°–5.25°`** (`Seq 04`: `16.40°` vs `5.25°`).
- **Table 2 (`Common-Support Macro`, `n=7,023`, `uniq=3,550`, `B=10,000, seed=0`)**:
  - `pca_normal_std_true`: `AUC25 = 0.6728 [0.6119, 0.7297]`, `AP25 = 0.2108`, `Sp = +0.2141`
  - `pca_normal_rms`: `AUC25 = 0.6659 [0.6072, 0.7235]`, `AP25 = 0.1996`, `Sp = +0.2020`
  - `existing_sfm_dist_risk (1/sfm_w)`: `AUC25 = 0.6604 [0.6169, 0.7102]`, `AP25 = 0.1925`, `Sp = +0.2193`
  - `pca_native_ratio (l3/l2)`: `AUC25 = 0.6432 [0.6052, 0.6810]`, `AP25 = 0.1355`, `Sp = +0.2192`
  - `sigma_plane`: `AUC25 = 0.6260 [0.5679, 0.6812]`, `AP25 = 0.2085`, `Sp = +0.1510`
  - `sigma_depth`: `0.5291` · `tri_angle`: `0.4965` · `reproj_err`: `0.4844` · `track_len`: `0.4618`

### Table 3 & Table 4. Per-Sequence Surface C3 & Final DT6 Calibration (`E2_PGO_WIN`)
| Seq | A0 C3 (cm/°) | A1 C3 (cm/°) | A2 C3 (cm/°) | A3 C3 (cm/°) | A0 DT6 (cm/°) | A1 DT6 (cm/°) | A2 DT6 (cm/°) | A3 DT6 (cm/°) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | 9.36 | 9.34 | 9.22 | 9.17 | 2.56 / 0.061 | 2.54 / 0.061 | 2.57 / 0.062 | 2.58 / 0.060 |
| 01 | 20.05 | 19.59 | 19.46 | 18.89 | 7.11 / 0.284 | 7.19 / 0.284 | 7.12 / 0.282 | 7.15 / 0.283 |
| 02 | 8.21 | 9.04 | 8.62 | 9.34 | 6.06 / 0.201 | 6.08 / 0.204 | 6.06 / 0.201 | 6.08 / 0.204 |
| 03 | 16.96 | 14.15 | 16.95 | 13.68 | 2.04 / 0.117 | 2.05 / 0.117 | 2.06 / 0.115 | 2.07 / 0.116 |
| **04** | **15.68** | **46.53** | **15.63** | **47.25** | **1.52 / 0.359** | **55.87 / 0.625** | **15.63 / 0.255** | **57.06 / 0.623** |
| 05 | 4.78 | 4.79 | 5.85 | 5.76 | 2.32 / 0.146 | 2.32 / 0.146 | 2.32 / 0.146 | 2.33 / 0.146 |
| 06 | 5.65 | 4.76 | 5.61 | 4.69 | 1.75 / 0.187 | 1.81 / 0.164 | 1.81 / 0.164 | 1.81 / 0.164 |
| 07 | 7.23 | 6.88 | 7.32 | 6.89 | 3.02 / 0.124 | 3.02 / 0.123 | 3.03 / 0.124 | 3.03 / 0.123 |
| 08 | 3.51 | 3.82 | 3.82 | 4.10 | 2.63 / 0.256 | 2.62 / 0.256 | 2.60 / 0.256 | 2.59 / 0.256 |
| 09 | 6.98 | 6.90 | 6.93 | 6.84 | 1.61 / 0.034 | 1.61 / 0.034 | 1.61 / 0.034 | 1.61 / 0.034 |
| 10 | 8.31 | 8.68 | 8.45 | 8.83 | 3.68 / 0.238 | 3.68 / 0.238 | 3.68 / 0.239 | 3.68 / 0.239 |

### Table 5. Overall Calibration Summary (`E2_PGO_WIN`, KITTI All 11)
| Method | Surface Mean T (cm) | DT6 Mean T (cm) | Median T (cm) | RMSE T (cm) | Max T (cm) | Mean R (°) | `<5 cm` | `<10 cm` | Joint (`<5 & <0.2°`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A0_BASELINE`** | **9.702** | **3.1182** | **2.560** | **3.579** | **7.11** | 0.1825 | **9/11** | **11/11** | **6/11** |
| `A1_DISTANCE` | 12.226 | 8.0718 | 2.620 | 17.219 | 55.87 | 0.2047 | 8/11 | 10/11 | 6/11 |
| `A2_PCA` | 9.806 | 4.4082 | 2.600 | 5.903 | 15.63 | **0.1707** | 8/11 | 10/11 | 6/11 |
| `A3_DISTANCE_PCA` | 12.313 | 8.1809 | 2.590 | 17.570 | 57.06 | 0.2044 | 8/11 | 10/11 | 6/11 |

### Table 6. Observability & DegGuard Control Summary
- `unnorm_only_deg_flips = 0` across all 44 `E2` runs + 4 `Seq 04 E3` runs × 6 iterations!
- `n_norm_fallback_events = 0`.
- Per-method G/WX/WY weight share, `N_eff` proxy, `λ_min`, and `obs_dim` are logged completely in [confidence_distribution.csv](file:///home/myungw00/PROJECT/SPADE-Calib/results/exp109_confidence_weighting_20261228/confidence_distribution.csv) and [observability_comparison.csv](file:///home/myungw00/PROJECT/SPADE-Calib/results/exp109_confidence_weighting_20261228/observability_comparison.csv).

### Table 7. `Seq 04 E3_PGO_SEG` Stress Test (`Coarse_it1` Fixed-State + Full Rematching)
| Method | `cid=7` w% | `cid=63` w% | `cid=7` `|g_z|`% | `cid=63` `|g_z|`% | `lin_dtz` (cm) | `C0` `dtz` (cm) | `C1` `dtz` (cm) | Surface (cm/°) | DT6 (cm/°) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A0_BASELINE`** | 0.245 | 1.385 | 29.54 | 35.32 | -0.63 | -20.85 | -36.21 | **48.05 / 0.216** | **33.91 / 0.271** |
| `A1_DISTANCE` | 0.237 | **0.956** | **32.75** | **28.17** | -2.41 | **-56.80** | -1.26 | 48.16 / 0.259 | 42.41 / 0.434 |
| `A2_PCA` | 0.236 | 1.336 | 29.20 | 35.03 | -0.57 | -20.61 | -36.50 | 48.63 / 0.232 | 42.20 / 0.431 |
| `A3_DISTANCE_PCA` | 0.227 | **0.921** | **32.33** | **27.90** | -2.35 | **-56.82** | -1.28 | 48.55 / 0.271 | 47.17 / 0.477 |

### Table 8. Paired Effects (`All_11`, `B=10,000, seed=0`) & Runtime Totals
| Comparison | `ΔSurface` Mean (cm) | `ΔDT6` Mean (cm) [95% CI] | Wilcoxon `p` (`DT6`) | `I/D/T` (`DT6`) | Worst Deg (cm) | Conf Overhead (s) |
|---|---:|---:|---:|---:|---:|---:|
| `A1-A0` | +2.5236 | +4.9536 [+0.0009, +14.8400] | 0.1562 | 1/4/6 | +54.35 (`04`) | 0.0754 |
| `A2-A0` | +0.1036 | +1.2900 [-0.0009, +3.8582] | 0.1562 | 1/3/7 | +14.11 (`04`) | 0.0753 |
| `A3-A0` | +2.6109 | +5.0627 [+0.0036, +15.1636] | 0.0742 | 1/7/3 | +55.54 (`04`) | 0.0760 |
| `A3-A1` | +0.0873 | +0.1091 [-0.0082, +0.3291] | 0.5781 | 2/4/5 | +1.19 (`04`) | — |
| `A3-A2` | +2.5073 | +3.7727 [+0.0018, +11.3064] | 0.0781 | 1/5/5 | +41.43 (`04`) | — |

*Factorial Main Effects (`DT6`, `All_11`)*: `Distance_Main = +4.3632 cm [+0.0023, +13.0723]` (`p=0.0781`), `PCA_Main = +0.6995 cm [-0.0032, +2.0932]` (`p=0.3125`), `Interaction_DxP = -1.1809 cm [-3.5327, +0.0036]` (`p=0.3125`). *Caveat*: `n=11` 개발셋 기준이며, 다중 비교 및 `Seq 04` 단일 극단치 영향에 유의해야 한다.

---

## 3. Hypotheses `H1–H7` Verdicts
- **H1 (`A1` Distance 개선)**: **기각** — `Surface +2.52 cm`, `DT6 +4.95 cm`, `Seq 04` `1.52 → 55.87 cm`. (단 `Seq 01/03/06/07` Surface는 소폭 개선.)
- **H2 (`A2` PCA 개선)**: **기각** — `DT6 +1.29 cm`, `Seq 04` `1.52 → 15.63 cm` (단 `Mean R` `-0.0117°`).
- **H3 (`A3` 결합 추가 이득)**: **기각** — `A3`가 `A1/A2` 단독보다 모두 악화(`DT6 Mean = 8.18 cm`).
- **H4 (Coarse 오업데이트 감소)**: **기각** — `Seq 04 E3 Coarse_it0 dtz`: `-20.85 → -56.80 cm` (`A1/A3`).
- **H5 (Surface 개선이 DT6까지 유지)**: **기각** — `Seq 01/03/06/07`의 소폭 Surface 개선(`0.35–3.28 cm`)이 DT6에서 `0.00–0.08 cm` 차이로 소멸; 오히려 `Seq 04` 악화는 증폭됨.
- **H6 (정상 시퀀스 유지 + 퇴화 개선)**: **기각** — `Seq 00/05/07/08/09/10`은 거의 유지되었으나 `Seq 04`가 심각하게 악화.
- **H7 (단순 가중치 크기/DegGuard 전환 아님)**: **지원** — `unnorm_only_deg_flips = 0`, `n_norm_fallback_events = 0`.

## 4. Answers to 15 Questions (with Epistemic Tags)
1. `EXP-108`의 `70–96%` 해석: 16회 중 ≥1회 전환율(`R_any`)이며 실제 시행당 전환율이 아님. `[코드에서 확인된 사실 + 실험에서 측정된 결과]`
2. 실제 시행당 `P→NP` 전환율(`R_trial`): **`30.81%–65.78%`** (`Seq 04 = 63.41%`, `Seq 01 = 65.78%`). `[실험에서 측정된 결과]`
3. 공통 표본에서도 Normal RMS/STD가 1위인가: 예(`std_true = 0.6728`, `rms = 0.6659`, `1/sfm_w = 0.6604`, `l3/l2 = 0.6432`). `[실험에서 측정된 결과]`
4. `l3/l2`가 거리와 독립적인 추가 정보를 주는가: 예(`Spearman = 0.0498`, `2–10 m` 구간 `AUC25 = 0.7395`, 단 `Wall_X`는 `0.3993` 역전!). `[실험에서 측정된 결과]`
5. 기존 `sfm_w` 미사용 이유: `005f5b5`에서는 `w_qual`로 쓰였으나 `e951cb9`에서 `L0_unweighted`로 의도적 전환 후 저장 코드만 잔존. `[코드에서 확인된 사실]`
6. `A1`이 Surface를 개선하는가: `All-11` 평균은 악화(`+2.52 cm`), 중앙값은 `-0.02 cm` (`I/D/T = 6/4/1`). `[실험에서 측정된 결과]`
7. `A2`가 Surface를 개선하는가: `All-11` 평균 `+0.10 cm`, 중앙값 `-0.01 cm` (`I/D/T = 6/5/0`). `[실험에서 측정된 결과]`
8. `A3`가 단독보다 우수한가: 아니오(`DT6 Mean = 8.18 cm`, `I/D/T = 1/7/3`). `[실험에서 측정된 결과]`
9. 단순 Hessian 크기/DegGuard 전환 때문인가: 아니오(`unnorm_only_deg_flips = 0`). `[실험에서 측정된 결과 + 수학적으로 확인된 성질]`
10. 정상 시퀀스 성능 유지 여부: `00/03/05/06/07/08/09/10`의 DT6 변화는 `<= 0.06 cm`로 유지되었으나 `Seq 04`가 붕괴(`+54.35 cm`). `[실험에서 측정된 결과]`
11. `Seq 04 E3 cid=7` 영향력을 GT 없이 줄일 수 있었는가: 아니오(`A1`에서 `|g_z|`가 `29.54% → 32.75%`로 오히려 증가!). `[실험에서 측정된 결과]`
12. 유해/유용 대응을 선택적으로 구분했는가: 아니오(`Wall_X`에서 `l3/l2` 역전, `A1`에서 정상 `cid=63` 가중치가 `cid=7`보다 더 감소). `[원인에 대한 추론]`
13. Surface 개선이 DT6까지 유지되는가: 아니오(`Seq 03` Surface `-2.81 cm` → DT6 `+0.01 cm`). `[실험에서 측정된 결과]`
14. 연산 비용 대비 개선 충분한가: 오버헤드는 `0.075 s`로 미미하지만 개선이 없고 악화됨. `[실험에서 측정된 결과]`
15. 다음 단계에서 Normal RMS 기반 가중치 구현 근거 충분한가: **아니오.** `AUROC` 우위가 곧 Calibration 개선으로 이어지지 않았으며, 먼저 **anchor-distance 편향 및 `Wall_X` 식생/비평면 correspondence 분리**가 필요하다. `[추가 검증이 필요한 가설]`

## 5. Figures
- `figures/fig1_exp108_correction_common_auroc.{png,pdf}` — `R_any` vs `R_trial`, `RMS` vs `STD`, 공통 표본 `AUROC25`.
- `figures/fig2_confidence_dist_and_cam2.{png,pdf}` — `w_dist` vs `w_pca`, `Wall_X` 역전 vs `Fine_it5` 강세, `Seq 04/06` Camera2 confidence overlay.
- `figures/fig3_all11_calibration_comparison.{png,pdf}` — `All-11` `A0–A3` Surface / DT6 / Rotation 비교.
- `figures/fig4_seq04_e3_failure_mechanism.{png,pdf}` — `Seq 04 E3` `cid=7/63` 가중치 및 `|g_z|` 비중, `t_z` 궤적, 최종 오차.
