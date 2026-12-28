# SPADE-EXP-112 Report — DT Refinement Pipeline Audit & Failure Mechanism Diagnosis

- **실험 ID**: `SPADE-EXP-112`
- **Config Version / Hash**: `exp112_v1` / `d2835f4cf4f51232`
- **브랜치 / 기준 커밋**: `feat/cmsc-multiscale-07` / `b879735` (`SPADE-EXP-111`)
- **평가 데이터셋 주의**: **KITTI 00–10 전체 11개 시퀀스는 개발셋(development set)이며 held-out 분할이 없음.**
- **감사 상세**: [implementation_audit.md](file:///home/myungw00/PROJECT/SPADE-Calib/results/exp112_dt_refinement_audit_20261229/implementation_audit.md) · **요약 JSON**: [exp112_summary.json](file:///home/myungw00/PROJECT/SPADE-Calib/results/exp112_dt_refinement_audit_20261229/exp112_summary.json)

---

## 핵심 5대 질문에 대한 즉답

1. **현재 DT가 실제로 어떻게 동작하는가?**
   - `[코드에서 확인된 사실]` `extract_dt_frames_angular` (`eval_p1_ablation_all11.py:60-128`)가 **BALM2/PGO/Deskew를 전혀 쓰지 않고** 균등 간격 **24개 raw 단일 스캔(`.bin`)**에서 거리 불연속(`dr > 0.6 m`, `Δθ ≤ 1.5°`, 전경점, `x∈[3,28], |y|≤18, z≥-1.2`, 최대 600점/프레임)을 뽑고, `image_2`의 `GaussianBlur((3,3),0.8) → Canny(60,150) → distanceTransform(DIST_L2,5) → GaussianBlur((3,3),0.7)` 맵에 **암시적 2D DT 잔차**만 최소화한다 (`outer_iters=2`, `f_scale=3.0 px`, `gate=15.0 px`, `w_dt=1/N` 로그 외부 정규화, `forward_2pt FD diff_step=1e-4`, `max_nfev=45`, `oob_penalty=True`).
2. **구현상 오류가 존재하는가?**
   - `[코드에서 확인된 사실]` **최적화 수식 자체의 치명적 버그는 없음**(`11/11` 원본 `solve_dt_refine_v2` 및 `EXP-111` 대비 오차 **`0.0`**, 해석적 Jacobian `med = 2.14e-9`). 다만 **(a)** `extract_all11_shared_cache.py:408` 메타데이터 버그(`dt_meta_i[0]`에 실제 프레임 ID 대신 `0..23` 저장, `264/264`, 최적화 영향 0), **(b)** `GaussianBlur(dt_map,(3,3),0.7)`로 인한 **`0.418907 px` 바닥 편향** (`11/11` 동일), **(c)** `forward_2pt_1e-4` FD의 비매끄러운 점 오차(`gn_cos min = -0.713`) 및 `M3` 능선 민감도(`4.42 nm → 20.04 cm`), **(d)** `max_nfev=45` 시 비용 감소 업데이트도 폐기(`hard-discard`), **(e)** `cv2.distanceTransformWithLabels` 5×5 chamfer 근사(`3.45–6.95 px` 원거리 오차)가 확인됨.
3. **가장 큰 정확도 병목은 무엇인가?**
   - `[실험에서 측정된 결과]` **(1) 목적함수 자체의 구조적 편향**: 동일 `fixed_gt` support에서 **`11/11` 전 시퀀스가 `E_DT < E_GT`**이며, GT에서의 GN 편향 벡터가 실제 `(X_DT - X_GT)`와 **T `10/11`(중앙값 `cos=0.924`) · R `11/11`(`cos=0.930`)** 양의 정렬을 보임. **(2) `outer_iter 1` 동적 재게이팅 오버슈트**: `DT_it0`은 **`Joint = 8/11`, `R = 0.1572°`, `<5 = 10/11`**이나, `DT_it1`에서 **`Joint = 6/11`, `R = 0.1821°`, `<5 = 9/11`**으로 악화(`Seq 02` `2.34→6.06 cm`, `ty +1.79→+5.47 cm`). **(3) 불균형 레버리지 & 무방향 암시적 대응**: `<10 m`(`26.8%` 점)가 `H_tt`의 **`68.2%`**를 독점하고, `71.0%`가 방향 미추정(`unknown`), `C3→DT` 최근접 엣지 변경이 **`77.2%`**, `DT→GT`도 **`62.2%`**에 달함.
4. **현재 baseline(`E2 M0 R0`)의 신뢰성은 어느 수준인가?**
   - `[실험에서 측정된 결과]` **`All_11` 평균 `3.1181 cm` / 중앙값 `2.5620 cm` / `<10 cm = 11/11` / `hard-discard = 0/11`**이며, `Seq 04 E2 M0` ULP 제어군에서도 안정적(`1.52 cm`, `gap = 0.0020 cm`)이다. **그러나** `Joint = 6/11`에 불과하고, `Seq 02`는 단일 프레임(`fid=004234`, `n=339`) LOFO 제거만으로 `6.06 → 2.25 cm`로 급변하며, 스트레스 조건(`E2 M3`, `EXP-109/111` 일부)에서는 다중 basin 능선(`4.42 nm → 20.04 cm`) 및 `hard-discard` (`4/148`)가 발생하므로 **수치적·기하학적 마진이 얇은 개발셋 기준선**이다.
5. **EXP-113에서 무엇을 먼저 개선해야 하는가?**
   - **최우선 권고: `E` — DT Objective 및 Weighting 개선** (`11/11` `E_DT < E_GT` 편향, `0.419 px` 블러 바닥, `<10 m` `68.2%` `H_tt` 편중, `Seq 02 f21` 단일 프레임 과도 레버리지 직접 공략). 직교적 저비용 공학 개선으로 **`F`(Analytic Jacobian, `3.185×` 가속 + 능선 발산 제거)**와 **`H`(`DT_it0` vs `it1` 재게이팅 제어, 단 맹목적 `max_nfev=100`은 금지)**를 병행 비교할 가치가 높다. *(본 작업에서는 `EXP-113` 미구현.)*

---

## Table 1. Actual DT Implementation Audit

| Component | Source File | Function / Line | Active Parameter | Mathematical Definition | Potential Issue |
|---|---|---|---|---|---|
| LiDAR Edge | `eval_p1_ablation_all11.py` | `extract_dt_frames_angular:60-128` | `24` frames, `dr>0.6 m`, `Δθ≤1.5°`, `max 600` | Raw single-scan foreground range jumps in `x∈[3,28], \|y\|≤18, z≥-1.2` | No BALM2/PGO/deskew/ring/intensity; 71.0% orient-unknown |
| Image Edge & DT | `eval_p1_ablation_all11.py` | `extract_dt_frames_angular:88-91` | `Blur(3,0.8)`, `Canny(60,150)`, `L2/5`, `Blur(3,0.7)` | Smoothed chamfer DT map (`float32`) | `+0.418907 px` edge floor (`22.5–32.6%` of `X_C3` med); 5×5 chamfer error `3.45–6.95 px` |
| DT Sampling | `eval_joint_3way_dt.py` | `bilinear_sample_dt:113-126` | `clip([0, W-1.001])` | 4-neighbor bilinear interpolation | Non-differentiable at pixel grid lines |
| Active Gate | `eval_p1_ablation_all11.py` | `solve_dt_refine_v2:152-172` | `z≥2.0 m`, `2 px` border, `d≤15.0 px`, `N≥50` | Dynamic re-gating per outer iter | Discontinuous; `it1` causes `Seq 02` overshoot (`2.34→6.06 cm`) |
| Objective | `eval_p1_ablation_all11.py` | `solve_dt_refine_v2:174-220` | `outer=2`, `f_scale=3.0 px`, `oob=True` | `0.5 * (1/N) * sum(log1p(r_i^2))` | `1/N` outside `log1p`; `<10 m` dominates `68.2% H_tt`; `11/11 E_DT < E_GT` |
| Solver & Jac | `eval_p1_ablation_all11.py` | `solve_dt_refine_v2:222-231` | `trf`, `2-pt FD 1e-4`, `max_nfev=45`, `ftol=xtol=1e-7` | Left-pert `R=exp(ξ_r)R0`, `t=t0+ξ_t` | `3.185×` slower than analytic; amplifies `4.42 nm→20.04 cm` (`M3`); hard-discards cost-lowering `st=0` steps |
| Cache Meta | `extract_all11_shared_cache.py` | `:408` | `df.get("frame_id", df.get("fid", di))` | Stores frame ID | Stored `0..23` (`264/264` mismatch; 0 opt impact) |

---

## Table 2. Edge Extraction Statistics (KITTI 00–10; `pts/dt` cache parity `0.0` on `11/11`)

| Seq | Frames | Raw LiDAR pts | Extracted edges | Projected `X_C3` | Img edge density | Active `X_C3 / X_DT` | Depth `p50` (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 00 | 24 | 2,915,787 | 14,400 | 8,429 | 0.0819 | 6,797 / 6,891 | 14.35 |
| 01 | 24 | 2,534,685 | 11,022 | 5,678 | 0.0478 | 4,669 / 4,780 | 16.07 |
| 02 | 24 | 3,018,694 | 14,374 | 7,572 | 0.0875 | 4,859 / 4,944 | 15.18 |
| 03 | 24 | 2,981,805 | 14,097 | 7,611 | 0.1115 | 6,436 / 6,542 | 15.48 |
| 04 | 24 | 3,022,214 | 14,400 | 7,523 | 0.0768 | 3,121 / 3,239 | 17.73 |
| 05 | 24 | 3,008,395 | 14,344 | 8,372 | 0.0824 | 7,046 / 7,102 | 13.86 |
| 06 | 24 | 2,942,438 | 14,400 | 9,115 | 0.0689 | 8,058 / 8,082 | 14.11 |
| 07 | 24 | 2,903,551 | 14,310 | 8,221 | 0.0844 | 6,701 / 6,665 | 15.06 |
| 08 | 24 | 2,942,928 | 14,400 | 7,857 | 0.1006 | 6,925 / 6,984 | 14.26 |
| 09 | 24 | 2,997,376 | 13,989 | 7,291 | 0.0900 | 5,767 / 5,813 | 13.95 |
| 10 | 24 | 3,017,544 | 14,108 | 8,704 | 0.0917 | 6,649 / 6,729 | 11.95 |
| **Sum / Mean** | **264** | **32.29M** | **153,844** | **86,373** | **0.0839** | **67,028 / 67,771** | **14.73** |

- `frac_colmap_registered = 1.00 (264/264)`, `frac_in_balm_window = 0.50 (132/264)`, `dt_blur_edge_zero_med = 0.418907 px` (`11/11` 동일), `visibility_reject_ratio_c3` mean `0.4396`, `times.txt` offset `+10` (10개) / **`+27` (`Seq 01`)**.

---

## Table 3. All-11 Calibration & `DT_it0` vs `DT_it1` (Development Set; `0.0` Exact Parity)

| Seq | C3 T (cm) / R (°) | `DT_it0` T / R (J) | `DT_it1 (=DT6)` T / R | ΔT / ΔR | Signed `[tx, ty, tz]` (cm) | J | St | `nfev` (`0+1`) | Class |
|---|---|---|---|---|---|---:|---:|---|:---:|
| 00 | 9.36 / 0.209 | 3.29 / 0.084 (1) | 2.56 / 0.063 | -6.80 / -0.146 | [+0.20, -2.47, +0.66] | 1 | 2 | 17+16 | A |
| 01 | 20.05 / 0.675 | 5.97 / 0.295 (0) | 7.11 / 0.284 | -12.94 / -0.391 | [+5.89, -0.84, +3.90] | 0 | 2 | 23+21 | A |
| **02** | 8.21 / 0.196 | **2.34 / 0.075 (1)** | **6.06 / 0.202** | -2.16 / +0.005 | [-2.59, **+5.47**, +0.18] | **0** | 2 | 15+25 | B |
| 03 | 16.96 / 0.084 | 3.33 / 0.150 (1) | 2.04 / 0.117 | -14.92 / +0.033 | [-0.99, -1.71, -0.52] | 1 | 2 | 25+14 | B |
| **04** | 15.68 / 0.248 | 3.12 / **0.211** (0) | **1.52 / 0.359** | -14.16 / +0.111 | [-0.97, -0.45, -1.08] | 0 | 3 | 26+20 | B |
| 05 | 4.78 / 0.120 | 1.78 / 0.132 (1) | 2.32 / 0.146 | -2.46 / +0.026 | [-0.21, +1.05, +2.05] | 1 | 2 | 18+14 | B |
| 06 | 5.65 / 0.232 | 2.15 / 0.158 (1) | 1.75 / 0.186 | -3.91 / -0.046 | [-1.46, -0.02, +0.95] | 1 | 2 | 23+18 | A |
| 07 | 7.23 / 0.238 | 3.66 / 0.129 (1) | 3.02 / 0.123 | -4.20 / -0.115 | [-1.55, -0.12, +2.59] | 1 | 2 | 27+16 | A |
| 08 | 3.51 / 0.122 | 2.21 / 0.237 (0) | 2.63 / 0.256 | -0.88 / +0.133 | [+0.29, +2.18, +1.43] | 0 | 2 | 27+11 | B |
| 09 | 6.98 / 0.170 | 3.27 / 0.068 (1) | 1.61 / 0.030 | -5.37 / -0.140 | [+0.23, -0.91, +1.31] | 1 | 2 | 24+34 | A |
| **10** | 8.31 / 0.132 | **3.64 / 0.188 (1)** | 3.68 / 0.238 | -4.63 / +0.106 | [-3.07, +1.33, +1.53] | **0** | 2 | 27+23 | B |

- **All_11**: `C3 = 9.7024 cm / 0.2206° / J=2` → **`DT_it0 = 3.1606 cm (RMSE 3.3419, max 5.97) / 0.1572° / <5=10/11 / J=8/11`** → `Final_DT6 = 3.1181 cm (med 2.5620, RMSE 3.5793, max 7.1141) / 0.1821° / <5=9/11 / <10=11/11 / J=6/11`.
- **Non_Hwy_10**: `DT_it0 = 2.8792 cm / 0.1433° / J=8/10` → `DT6 = 2.7184 cm / 0.1719° / J=6/10`. **Normal_9**: `DT_it0 = 2.8525 cm / 0.1358° / J=8/9` → `DT6 = 2.8514 cm / 0.1511° / J=6/9`.
- **T/R Trade-off**: `C3→DT6`: `{A:5, B:6}`; `it0`: `{A:7, B:4}`; **`it1`: `{A:4, B:2, C:1, D:4}`** (`02, 10` Joint 상실, `0` 회복).

---

## Table 4. Correspondence Quality (`fixed_c3` vs `dynamic` med px, turnover, orientation)

*주의: GT에서 DT 거리가 작다는 사실만으로 물리적으로 올바른 대응이라고 단정할 수 없음.*

| Seq | `fixed_c3` med `C3/DT/GT` | `dynamic` med `C3/DT/GT` | `dyn DT p90` | Edge Chg `C3→DT / DT→GT` | Orient med (`est`) | Gate Surv (`dyn DT`) |
|---|---|---|---|---|---|---:|
| 00 | 1.38 / 1.22 / 1.20 | 1.38 / 1.23 / 1.21 | 7.28 | 0.807 / 0.642 | 26.2° (0.29) | 0.809 |
| 01 | 1.59 / 1.40 / 1.41 | 1.59 / 1.45 / 1.44 | 9.63 | 0.874 / 0.663 | 34.3° (0.19) | 0.825 |
| 02 | 1.86 / 1.77 / 1.75 | 1.86 / 1.81 / 1.77 | 10.15 | 0.707 / 0.428 | 30.6° (0.29) | 0.647 |
| 03 | 1.56 / 1.32 / 1.34 | 1.56 / 1.34 / 1.37 | 8.47 | 0.701 / 0.741 | 33.3° (0.22) | 0.842 |
| 04 | 3.24 / 2.25 / 2.27 | 3.24 / 2.52 / 2.39 | 11.87 | 0.877 / 0.742 | 22.1° (0.28) | 0.429 |
| 05 | 1.46 / 1.31 / 1.33 | 1.46 / 1.32 / 1.33 | 8.13 | 0.777 / 0.638 | 35.0° (0.28) | 0.841 |
| 06 | 1.44 / 1.28 / 1.28 | 1.44 / 1.29 / 1.28 | 7.57 | 0.816 / 0.686 | 13.4° (0.38) | 0.887 |
| 07 | 1.28 / 1.21 / 1.26 | 1.28 / 1.20 / 1.24 | 7.81 | 0.648 / 0.646 | 21.4° (0.36) | 0.815 |
| 08 | 1.42 / 1.41 / 1.38 | 1.42 / 1.42 / 1.39 | 8.53 | 0.754 / 0.555 | 34.1° (0.28) | 0.884 |
| 09 | 1.50 / 1.39 / 1.39 | 1.50 / 1.40 / 1.40 | 9.60 | 0.734 / 0.461 | 34.2° (0.26) | 0.792 |
| 10 | 1.49 / 1.32 / 1.34 | 1.49 / 1.33 / 1.34 | 9.21 | 0.793 / 0.637 | 35.7° (0.29) | 0.763 |

- **All-11 `dynamic`**: `C3→DT` 최근접 엣지 변경 평균 **`77.15%`**, `DT→GT` **`62.17%`**, `dt_blur_mean`이 **`9/11` 시퀀스에서 `X_DT < X_GT`** (`3.1635` vs `3.1755 px`).
- **Orientation (`X_C3`)**: `unknown` **`71.00%`** (`grad_t = 67.39%`, `grad_r = 70.42%`, `H_tt = 64.09%`), 추정 가능 중 `22.7–24.6%`가 **`>60°` 직교 오대응**. `<30°` 정렬+추정 가능 합은 전체의 **`14.57%`**뿐.
- **Depth (`X_C3`)**: `0–5 m` (`3.13%`) → **`H_tt 20.68%`**, `5–10 m` (`23.71%`) → **`H_tt 47.53%`** (`<10 m` 합계 **`68.21% H_tt`**!), `20–30 m` (`24.99%`) → `H_tt 4.84%`. `30+ m = 0%`.

---

## Table 5. Observability (`outer_iter 0`; **`H = J^T W J` IRLS GN PSD, NOT exact Hessian**)

| Seq | `H_{t\|R}` eig (m⁻²) | `H_{R\|t}` eig (rad⁻²) | Weak `t/R` | Coupling | GN Pred (`T/R`) | TRF Prop (`T/R`) |
|---|---|---|---|---:|---|---|
| 00 | [9.5, 10.8, 23.5] | [1317, 1849, 2042] | x / rx | 0.890 | 1.46 cm / 0.048° | 8.11 cm / 0.210° |
| 01 | [3.3, 8.6, 11.1] | [1008, 1661, 3327] | x / ry | 0.894 | 2.14 cm / 0.045° | 15.76 cm / 0.396° |
| 02 | [6.2, 9.4, 21.4] | [1230, 1462, 1769] | x / rx | 0.893 | 2.11 cm / 0.040° | 8.89 cm / 0.248° |
| 03 | [6.9, 7.8, 18.3] | [1305, 1668, 2129] | x / rx | 0.895 | 1.58 cm / 0.036° | 13.79 cm / 0.125° |
| 04 | [1.6, 5.0, 13.5] | [787, 1146, 1816] | x / rx | 0.889 | 1.91 cm / 0.061° | 17.37 cm / 0.189° |
| 05 | [13.1, 16.6, 35.8] | [1524, 1934, 2496] | x / rx | 0.856 | 0.89 cm / 0.047° | 6.51 cm / 0.224° |
| 06 | [11.1, 17.4, 30.2] | [1317, 1381, 2847] | y / rx | 0.888 | 0.78 cm / 0.047° | 4.39 cm / 0.257° |
| 07 | [11.8, 12.2, 28.2] | [1358, 1461, 2296] | y / rx | 0.881 | 0.99 cm / 0.050° | 3.68 cm / 0.142° |
| 08 | [9.9, 14.5, 19.3] | [1664, 1937, 2073] | x / rx | 0.869 | 0.64 cm / 0.045° | 5.24 cm / 0.315° |
| 09 | [7.3, 11.1, 24.5] | [1313, 1591, 2102] | x / rx | 0.876 | 1.10 cm / 0.023° | 5.28 cm / 0.132° |
| 10 | [14.5, 25.0, 34.0] | [1179, 1800, 2170] | x / rz | 0.862 | 1.07 cm / 0.023° | 9.18 cm / 0.185° |

- `eff_rank_tol = 6` (`22/22`); 혼합 단위 `[rad, m]` `cond_H` med `1528.0`, `cond_{t|R}` med `2.71`, `cond_{R|t}` med `1.64`, `coupling_ratio` med **`0.888`**, **`schur_t_retention` med `0.396`**, `schur_R_retention` med `0.736`. `trf / gn_t` med `7.33×` (`it0`).

---

## Table 6. GT Objective Diagnosis (`fixed_gt` support; **support 간 raw E 직접 비교 금지**)

| Seq | `E_GT` | `E_DT` | `\|\|g_t\|\| / \|\|g_R\|\|` at GT | GN Bias `T` (`cos`) | GN Bias `R` (`cos`) | Actual `X_DT - X_GT` (cm) |
|---|---:|---:|---|---|---|---|
| 00 | 0.29092 | **0.28821** | 0.262 / 3.443 | 0.34 cm (`0.34`) | 0.024° (`0.52`) | [+0.20, -2.47, +0.66] |
| 01 | 0.37397 | **0.37079** | 0.146 / 2.124 | 0.92 cm (`0.98`) | 0.034° (`1.00`) | [+5.89, -0.84, +3.90] |
| 02 | 0.41100 | **0.40906** | 0.153 / 1.324 | 0.82 cm (`0.84`) | 0.027° (`0.91`) | [-2.59, +5.47, +0.18] |
| 03 | 0.33779 | **0.33256** | 0.300 / 5.113 | 0.54 cm (`-0.08`) | 0.039° (`0.95`) | [-0.99, -1.71, -0.52] |
| 04 | 0.51645 | **0.51193** | 0.383 / 5.180 | 0.46 cm (`0.74`) | 0.031° (`0.93`) | [-0.97, -0.45, -1.08] |
| 05 | 0.31785 | **0.31457** | 0.229 / 2.700 | 0.50 cm (`0.98`) | 0.035° (`0.99`) | [-0.21, +1.05, +2.05] |
| 06 | 0.29666 | **0.29198** | 0.262 / 3.138 | 0.58 cm (`0.85`) | 0.052° (`0.99`) | [-1.46, -0.02, +0.95] |
| 07 | 0.28975 | **0.28308** | 0.367 / 3.098 | 1.09 cm (`0.95`) | 0.042° (`0.90`) | [-1.55, -0.12, +2.59] |
| 08 | 0.33905 | **0.33530** | 0.155 / 2.282 | 0.42 cm (`0.95`) | 0.036° (`0.99`) | [+0.29, +2.18, +1.43] |
| 09 | 0.36966 | **0.36885** | 0.114 / 1.114 | 0.33 cm (`0.92`) | 0.005° (`0.81`) | [+0.23, -0.91, +1.31] |
| 10 | 0.34570 | **0.34230** | 0.206 / 0.444 | 0.66 cm (`0.98`) | 0.034° (`0.76`) | [-3.07, +1.33, +1.53] |

- **`fixed_gt` 및 `fixed_c3` 모두 `11/11` 전 시퀀스에서 `E_DT < E_GT`**. `fixed_gt`에서 `cos(gn_bias, X_DT - X_GT) > 0`이 **T `10/11` (med `0.924`) · R `11/11` (med `0.930`)**.
- **Objective Profile (`profile_5dof`, `210/210` `E_profile ≤ E_slice`)**: `Seq 02 ty` `X_GT` 최소점 **`+4.5 cm`** (`gap=0.000927`); `Seq 04` `rx` **`+0.10°`** (`gap=0.000659`); `Seq 01 weak_t_eigvec` **`+6.0 cm`** (`gap=0.001398`).

---

## Table 7. `Seq 02 ty` Contribution & GT-free Nonlinear LOFO (`-3.88 → +1.79 [it0] → +5.47 cm [it1]`)

- **`fixed_support` vs `dynamic`**: `it0` active(`n=4859`) 고정 시 **`2.34 cm, ty=+1.79 cm`** 유지; `dynamic` 재게이팅(`n=4925`, Jaccard `0.9658`)만으로 **`+3.6862 cm` `ty` / `+0.1326°` R** 점프 (`it1` 전체 점프와 거의 동일).
- **`g_y` at `X_GT`**: `-0.07230` (`gn_step_ty = +0.4343 cm`), 주원인은 수평 엣지(`g_y=-0.08637`, `n=1106`)와 비지면점 `z>-0.5 m`(`g_y=-0.05239`, `n=3517`).

| Frame (GT-free rank reason) | Edges | Depth (m) | H / V | `H_yy` | `g_y` | Lin infl `Δty` (cm) | Actual LOFO `Δty` (cm) |
|---|---:|---:|---|---:|---:|---:|---|
| `f01_fid000216` (top6_infl) | 59 | 25.6 | 13 / 10 | 0.47 | +0.0076 | -0.131 | -1.242 (`err→5.04 cm`) |
| `f03_fid000618` (top6_infl) | 230 | 15.0 | 53 / 57 | 1.53 | -0.0059 | -0.177 | -0.372 (`err→5.79 cm`) |
| `f05_fid001020` (top4_gy) | 322 | 17.7 | 57 / 102 | 1.80 | +0.0382 | -0.059 | -0.683 (`err→5.05 cm`) |
| `f10_fid002024` (all 3) | 216 | 10.2 | 55 / 38 | 4.05 | -0.0458 | -0.121 | -1.039 (`err→4.88 cm`) |
| `f11_fid002225` (all 3) | 132 | 8.9 | 29 / 30 | 4.62 | -0.0336 | -0.133 | +0.030 (`err→6.09 cm`) |
| `f12_fid002426` (top6_infl) | 200 | 13.4 | 85 / 17 | 3.26 | +0.0060 | +0.175 | +0.264 (`err→6.32 cm`) |
| `f14_fid002828` (top6_infl) | 239 | 15.0 | 42 / 93 | 1.68 | +0.0023 | -0.113 | -0.403 (`err→5.58 cm`) |
| `f18_fid003631` (top4_Hyy) | 313 | 12.8 | 107 / 69 | 3.28 | -0.0256 | -0.092 | -0.364 (`err→5.52 cm`) |
| **`f21_fid004234` (top4_Hyy)** | **339** | **11.2** | **59 / 30** | **7.84** | **+0.0012** | **-0.060** | **`-6.647` (`err→2.25 cm`)** |
| `f23_fid004636` (top4_gy) | 180 | 10.6 | 13 / 67 | 1.58 | -0.0264 | +0.009 | -0.757 (`err→5.03 cm`) |

---

## Table 8. `Seq 04` Numerical Sensitivity (`M3` Stress vs `M0` Baseline Control)

| Matcher | Replay Mode | Init `Δt` (m) | First `div_xi` | Act diff `0/1` | Final `A / B` T (cm) (gap) | Status `A/B` |
|---|---|---:|---:|---|---|---|
| `M3_FINITE_PATCH` | `baseline_default` | `4.42e-09` | 8 | 0 / 133 | `43.04 / 61.35` (`20.04`) | `2/2` |
| `M3_FINITE_PATCH` | `repeat_identical_init` | `0.00` | -1 | 0 / 0 | `43.04 / 43.04` (`0.00`) | `2/2` |
| `M3_FINITE_PATCH` | `fixed_active_set_from_A` | `4.42e-09` | 8 | 0 / 0 | `43.51 / 55.13` (`19.77`) | `2/2` |
| `M3_FINITE_PATCH` | `fixed_gate_mode` | `4.42e-09` | 8 | 0 / 0 | `43.51 / 55.13` (`19.77`) | `2/2` |
| `M3_FINITE_PATCH` | `central_fd_3pt (1e-4)` | `4.42e-09` | 14 | 0 / 0 | `61.33 / 61.35` (`0.02`) | `2/2` |
| `M3_FINITE_PATCH` | `central_fd_3pt_1e-6` | `4.42e-09` | 14 | 0 / 0 | `45.96 / 45.96` (`0.00`) | `2/2` |
| `M3_FINITE_PATCH` | **`analytic_jacobian`** | `4.42e-09` | 2 | 0 / 0 | **`61.38 / 61.38` (`0.00`)** | `2/2` |
| `M3_FINITE_PATCH` | `max_nfev_100` | `4.42e-09` | 8 | 0 / 133 | `43.04 / 61.35` (`20.04`) | `2/2` |
| `M0_LEGACY` | `baseline_default` | `2.20e-09` | 8 | 0 / 0 | `1.52 / 1.52` (`0.00`) | `3/2` |
| `M0_LEGACY` | `central_fd_3pt (1e-4)` | `2.20e-09` | 14 | 0 / 0 | `1.52 / 1.65` (`0.14`) | `3/3` |
| `M0_LEGACY` | **`analytic_jacobian`** | `2.20e-09` | 2 | 0 / 0 | **`1.53 / 1.53` (`0.00`)** | `2/2` |

- **Hard-Discard 요약 (`hard_discard_analysis.csv`, `148` unique natural `X_c3`)**: `All-11` baseline **`0/11`**. 전체 `148`건 중 **`4/148` (`2.70%`)** — 모두 `Seq 04`, 모두 `it0+it1` 연속 `status=0` (`8/8` `did_reduce_cost=1`). **`max_nfev=100` 재실행 결과**: `EXP-109 A2_PCA` `1/4` 개선(`15.63→1.63 cm`, `st=2`), **`EXP-111 M0_R3 / M0_R4 / M3_R1` `3/4` 악화(`46.4→61.4 cm`, `R=0.72°`)**.

---

## Table 9. Runtime & Resources (`single_thread_blas=True`, `Swaps: 0`)

| Component | Wall / Sum Time (s) | Peak RSS (MB) | Note |
|---|---:|---:|---|
| Edge preprocessing (LiDAR+Canny) | `3.118` | `240.9` (`edge` part) | 11 seqs, 264 keyframes |
| DT construction + Gaussian blur | `1.106` | `240.9` | `distanceTransform` + `Blur(3,0.7)` |
| Jacobian eval (22 poses, `analytic` vs `fwd_2pt`) | `0.0606` vs `0.1915` | — | **`3.185×` speedup** (`central_3pt`: `0.3088 s`) |
| Optimization (DT6 All-11 baseline) | `3.461` | — | EXP-111 `R0` reference |
| Correspondence audit (`corr`) | `28.798` | `795.1` | Labels + 3D PCA + breakdowns |
| Objective & profile (`obj`) | `29.817` | `334.7` | `jac=6.44, obs=4.80, gt=1.35, prof=17.22` |
| `Seq 04` sensitivity (`sens`) | `12.903` | `220.3` | 16 replays |
| Calib + EXP-109 12-bundle pool (`calib`) | `245.851` | `2597.7` | `148` unique `X_c3` + LOFO + `nfev=100` |
| **Total part wall sum** | **`329.714`** | **`2597.7`** | `swap_used = 1.85 MB` |

---

## Q1–Q16 핵심 답변 (인식론적 태그 구분)

- **Q1. 3D LiDAR edge 추출 방식?** `[코드에서 확인된 사실]` Raw 단일 스캔(`.bin`) 인접 포인트 거리 점프(`dr > 0.6 m`), 각도 인접(`Δθ ≤ 1.5°`), 전경점 선택, 박스 필터(`x∈[3,28], |y|≤18, z≥-1.2`), 프레임당 최대 600점 `linspace` 샘플링.
- **Q2. BALM2/PGO 결과가 DT edge에 사용되는가?** `[코드에서 확인된 사실]` **아니오.** 전혀 사용되지 않으며(`deskew` 없음), 균등 간격 raw `.bin` 24프레임만 사용 (`balm_window` 중첩은 우연히 `50%`).
- **Q3. 2D image edge 생성 방식?** `[코드에서 확인된 사실]` `image_2` Grayscale → `GaussianBlur((3,3),0.8)` → `Canny(60,150)` → `distanceTransform(DIST_L2,5)` (`float32`) → `GaussianBlur((3,3),0.7)` (ROI/동적 물체 마스킹/Multi-scale 없음).
- **Q4. 명시적 vs 암시적 대응?** `[코드에서 확인된 사실]` Distance Transform 기반 **완전 암시적 대응** (nearest-edge ID 미추적).
- **Q5. 타 물체 오대응 방지 장치?** `[코드에서 확인된 사실]` `d ≤ 15.0 px` 거리 게이트와 Cauchy `f_scale = 3.0 px` 외에 없음. `[실험에서 측정된 결과]` `C3→DT` 최근접 엣지 변경 **`77.15%`**, `DT→GT` **`62.17%`**.
- **Q6. Visibility/occlusion/orientation/depth consistency 활용?** `[코드에서 확인된 사실]` 단순 `z ≥ 2.0 m` 및 이미지 경계(`2 px`) 가시성 검사만 수행; occlusion/orientation/depth consistency **전혀 미사용**.
- **Q7. DT residual과 Jacobian 수학적 일치 여부?** `[수학적으로 확인된 성질]` 해석적 Jacobian은 `med=2.14e-9`로 중앙차분과 일치. `[실험에서 측정된 결과]` 활성 `forward_2pt_1e-4`는 `smooth` `p95=0.230` (max `431.7`), `kink_or_oob` `gn_cos min = -0.713` 오차 보유, `analytic_bilinear`가 **`3.185×` 빠름**.
- **Q8. Robust loss와 normalization이 의도대로 적용되는가?** `[코드에서 확인된 사실]` `w_dt = 1/N`이 `log1p(z)` **외부**에 곱해져 유효 Cauchy scale `3.0 px`가 `N`과 무관하게 유지됨. 단, `[실험에서 측정된 결과]` `Blur(3,0.7)`이 `0.418907 px` 바닥을 추가하며, `<10 m`(`26.8%` 점)가 `H_tt` `68.2%`를 과다 지배.
- **Q9. DT 목적함수가 GT 주변에 최소점을 형성하는가?** `[실험에서 측정된 결과]` **아니오.** `fixed_gt` 및 `fixed_c3` 모두 **`11/11` 전 시퀀스에서 `E_DT < E_GT`**이며, `profile_5dof` 최소점이 `Seq 02 ty = +4.5 cm`, `Seq 04 rx = +0.10°`, `Seq 01 weak_t = +6.0 cm`로 이동해 있음.
- **Q10. GT에서도 체계적인 gradient가 존재하는가?** `[실험에서 측정된 결과]` **예.** `fixed_gt`에서 GN 편향 벡터가 실제 `(X_DT - X_GT)`와 T `10/11`(`cos med=0.924`) · R `11/11`(`cos med=0.930`) 정렬됨.
- **Q11. `Seq 02 ty` 편향 발생 관측 그룹?** `[실험에서 측정된 결과]` **`DT_it1` 동적 재게이팅**이 `it0` `2.34 cm (+1.79)` → `6.06 cm (+5.47)` 점프 전체(`+3.69 cm`)를 유발; GT `g_y`는 수평 엣지(`-0.0864`)와 비지면점(`z>-0.5 m`, `-0.0524`)이 주도; 단일 프레임 **`f21_fid004234`(`n=339`)** LOFO 제거 시 `6.06 → 2.25 cm`.
- **Q12. `Seq 04` 극미세 입력 차이가 수십 cm로 확대되는 직접 원인?** `[실험에서 측정된 결과]` `M3`의 `4.42 nm` 차이가 **`forward_2pt_1e-4` FD 비대칭 + 다중 basin 능선**에서 `20.04 cm` (`43.04` vs `61.35 cm`)로 증폭됨 (`fixed_active_set`/`fixed_gate`/`max_nfev=100` 모두 여전히 `19.77–20.04 cm` 발산; **`analytic_jacobian` 사용 시 gap `0.00 cm` (`3.71e-9 cm`)**).
- **Q13. `E2 M0 R0` baseline에도 동일 문제 존재?** `[실험에서 측정된 결과]` `Seq 04 E2 M0`의 `2.20 nm` ULP 제어군은 전 모드 안정(`1.52–1.75 cm`, `baseline gap = 0.0020 cm`). 다만 `[원인에 대한 추론]` `11/11` `E_DT < E_GT` 편향과 `Seq 02` 단일 프레임 레버리지로 인해 일반 환경의 편향 위험은 공유함.
- **Q14. T 개선 시 R 악화 이유?** `[원인에 대한 추론]` 높은 R–T 결합(`coupling_ratio=0.888`, `schur_t_retention=0.396`)과 `<10 m` 비대칭 레버리지(`68.2% H_tt`), `71.0%` 무방향 암시적 대응 하에서 `DT_it1`이 잘못된 엣지로 수렴하며 회전으로 평행이동 잔차를 보상(`02, 04, 05, 06, 08, 10`).
- **Q15. `Joint = 6/11` 주된 병목?** `[실험에서 측정된 결과]` **`DT_it1`에서의 회전 악화 및 `Seq 02/10` 오버슈트** (`DT_it0`는 이미 **`Joint = 8/11`**, `01, 04, 08`만 미달; `it1`에서 `02, 10`을 추가 상실).
- **Q16. 개선 우선순위?** `[원인에 대한 추론]` **`E` (DT Objective & Weighting)** → 직교 동반 **`F` (Analytic Jacobian)** + **`H` (outer-iter/re-gating 제어)** → 차순위 **`A/C` (LiDAR 3D edge 밀도 & 방향성)**.

---

## Decision A–J 비교 및 `EXP-113` 최우선 권고

| Code | 후보 방향 | 기대 효과 | 구현 복잡도 | 근거 강도 | 판정 |
|:---:|---|---|---|---|---|
| A | LiDAR Edge Extraction 개선 | High | Medium | Moderate-Strong | 차순위 (`71%` unknown 해결) |
| B | Image Edge Extraction 개선 | Medium | Low | Moderate | 보조 (`0.419 px` blur 제거 포함) |
| C | Orientation-aware Correspondence | Medium-High | Medium | Moderate-Strong | 차순위 (`A` 선행 시 효과 극대화) |
| D | Visibility / Occlusion-aware Correspondence | Medium | Medium-High | Weak-Moderate | 보류 (occlusion 비율 미측정) |
| **E** | **DT Objective 및 Weighting 개선** | **High** | **Low-Medium** | **Strongest (`11/11`)** | **★ 최우선 권고** |
| F | Analytic Jacobian 및 Numerical Stability 개선 | 안정성 High / 편향 Low | Low | Strong (`3.185×`, `0.00 cm` gap) | 직교 동반 적용 추천 |
| G | Rotation–Translation Coupling 제어 | Medium | Medium | Moderate (`0.888`) | 보조 |
| H | Solver termination 및 Update Acceptance 개선 | Joint Medium | Low | Strong (`it0=8/11` vs `it1=6/11`) | 동반 검증 (단 `nfev=100` 금지) |
| I | 기존 DT 유지 | None | None | Rejected | 미채택 |
| J | 추가 원인 진단 필요 | Low | Low | Sufficient to act | 불필요 |

> **최종 권고 (`E`)**: `EXP-113`에서는 **`E` (DT Objective & Weighting 개선: unblurred exact DT, 깊이/프레임 균형 가중치, 과다 레버리지 억제)**를 1순위로 검증하고, 직교적 공학 개선 **`F` (`analytic_bilinear` Jacobian)**와 **`H` (`it0`/고정 support 재게이팅 제어)**를 분리된 ablation으로 함께 검증한다.
