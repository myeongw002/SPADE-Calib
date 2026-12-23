# SPADE-Calib — SPADE-EXP-098: D1 Integration, DT Mode Decoupling & Seq 04 Rotation–Translation Coupling

- **기준 환경:** `feat/cmsc-multiscale-07` (`base commit: d227df4` → **Commit 1: `3d7670d` D1 기본 반영**), `N3_METRIC_RELATIVE`, `GLIM64 batch64_times` (`times.txt + 1s`), KITTI Camera2
- **Part 0 (D1 기본 반영):** `scripts/experiments/eval_c3_degguard_all11.py`에 `legacy_coarse_c_scale: bool = False` 추가 (`c_scale = f_scale` 참조, 하드코딩 `0.10` 제거). `pytest` **`17/17`**, `test_p0_p1_unit.py` **전체 통과**, 실데이터 `01/04/06/07` 회귀 검증 **`5.0e-12 ~ 3.4e-9 m`** 통과.

---

## 1. Part A — DT Mode Decoupling (KITTI `00–10`)

### 시퀀스별 결과 (`dt_mode_ablation_per_seq.csv`)

| Seq | HE T | C3 D1 T | `A0` DT T (`D0+Auto`) | `A1` DT T (`D1+Auto`, mode) | `A2` DT T (`D1+6dof`) | `A1` R (°) | `A2` R (°) | `A3` `rfixed` (T / R) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 00 | 9.08 | 8.97 | 2.36 | 2.40 (`6dof`) | 2.40 | 0.058 | 0.058 | — |
| **01** | 24.50 | 17.29 | 123.60 | 30.00 (`rfixed`)* | **7.92** | 0.230 | 0.297 | 30.00 / 0.230 |
| 02 | 25.12 | 7.42 | 5.90 | 5.88 (`6dof`) | 5.88 | 0.183 | 0.183 | — |
| 03 | 40.75 | 17.64 | 2.04 | 2.03 (`6dof`) | 2.03 | 0.115 | 0.115 | — |
| **04** | 24.41 | 41.84 | 18.76 | 18.76 (`6dof`) | 18.76 | 0.383 | 0.383 | 38.98 / 0.227 |
| 05 | 22.59 | 10.35 | 2.31 | 2.32 (`6dof`) | 2.32 | 0.148 | 0.148 | — |
| 06 | 82.58 | 4.60 | 1.80 | 1.73 (`6dof`) | 1.73 | 0.187 | 0.187 | — |
| 07 | 35.67 | 2.85 | 3.01 | 3.03 (`6dof`) | 3.03 | 0.125 | 0.125 | — |
| 08 | 23.48 | 3.06 | 2.68 | 2.68 (`6dof`) | 2.68 | 0.269 | 0.269 | — |
| 09 | 30.81 | 4.89 | 1.88 | 1.90 (`6dof`) | 1.90 | 0.051 | 0.051 | — |
| 10 | 34.21 | 5.08 | 3.64 | 3.64 (`6dof`) | 3.64 | 0.237 | 0.237 | — |

*\*`Seq 01 A1 (rfixed)` 민감도 참고: `3d7670d` 기본 D1의 `X_c3`는 `EXP-097` 실험용 D1과 `4.997e-12 m` 차이(동일 `17.29 cm`)이나, `solve_dt_rfixed`는 bilinear DT 불연속 및 `diff_step=1e-4`로 `17.10 cm (opt_ok=False)` → `30.00 cm (opt_ok=True, status=2;2;2)`로 크게 흔들렸습니다.*

### 전체 및 부분집합 요약

| Subset | Method | Mean T | Med T | RMSE T | Mean R | Med R | `<5cm` | `<10cm` | `<0.2°` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All 11** | `A0` | 15.27 | 2.68 | 37.80 | 0.180° | 0.185° | 8/11 | 9/11 | 7/11 |
| **All 11** | `A1` | 6.76 | 2.68 | 11.03 | 0.181° | 0.183° | 8/11 | 9/11 | 7/11 |
| **All 11** | **`A2`** | **4.75** | **2.68** | **6.75** | **0.187°** | **0.183°** | **8/11** | **10/11** | **7/11** |
| **Non-Hwy 10** | `A1 / A2` | 4.44 | 2.54 | 6.62 | 0.176° | 0.165° | 8/10 | 9/10 | 7/10 |
| **Normal 9** | `A1 / A2` | 2.85 | 2.40 | 3.09 | 0.153° | 0.148° | 8/9 | 9/9 | 7/9 |

- **`A1` vs `A2` 실제 모드 변경 시퀀스 수:** **`1/11` (`Seq 01`만 변경)**. 나머지 10개는 모두 `c3_deg=False`로 동일 실행.
- **`max_nfev=45` 정체:** `A1/A2/A3` 모두 **`0`건**.
- **두 DT solver의 구현 차이 (`코드에서 확인된 사실`):** `solve_dt_rfixed` vs `solve_dt_refine_v2`는 자유도(3 vs 6) 외에도 `outer_iters(3 vs 2)`, `f_scale(4.0 vs 3.0 px)`, `dt_gate(30 vs 15 px)`, Cauchy 정규화(`raw` vs `1/N`), `oob_penalty` divisor가 다릅니다. 따라서 `01`의 `30.00→7.92 cm` 개선을 순수 자유도 효과만으로 단정할 수 없습니다.

---

## 2. Part B — Seq 04 Rotation–Translation Coupling 진단 (`D1` 기반)

### R0–R3 비교 (`seq04_rotation_coupling.csv`, 동일 Fine & 6-DoF DT)

| Method | `Coarse_it0` T (cm) | `Coarse_it0` `tz` (cm) | C3 T (cm) | C3 R (°) | DT T (cm) | DT R (°) | Extra Rot (`nfev/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R0`** (`R_HE`, trans Coarse) | 42.69 | -39.33 | **41.84** | 0.227 | 18.78 | 0.379 | 0 / 0.000 |
| **`R1` (Oracle `R_GT`)** | 40.26 | -36.72 | **42.15** | 0.142 | 18.70 | 0.338 | 0 / 0.000 |
| **`R2`** (`RotOnly` + Coarse) | 40.08 | -36.41 | **42.15** | 0.142 | 18.77 | 0.338 | 9 / 0.007 |
| **`R3`** (`6-DoF Joint` Coarse) | 39.86 | -35.79 | **42.08** | 0.131 | 18.73 | 0.340 | 0 / 0.000 |

### Fixed Correspondence (F) vs Re-matching (M) (`Coarse_it0`)

| Condition | Fixed `dtx` | Fixed `dtz` | Rematch `dtx` | Rematch `dtz` |
| :--- | :---: | :---: | :---: | :---: |
| **`HE Rotation`** | -0.85 cm | **-56.43 cm** | -0.85 cm | **-56.43 cm** |
| **`GT Rotation`** | -0.69 cm | **-53.20 cm** | -0.80 cm | **-53.82 cm** |

### 선형화 Coupling 예측 vs 실제 (`rotation_coupling_prediction.csv`)
- 중앙 차분 검증: `max|J_R - J_R_fd| = 2.0e-9`, `cos(r_GT - r_HE, J_R δθ) = +0.9995`.
- 선형화 예측 `δt_pred = -pinv(H_tt) H_tR δθ = [-0.56, +1.12, -6.44] cm` (`Ground: -9.28`, **`Wall_X: +3.17`**, `Wall_Y: -0.33 cm`).
- 실제 `R1_fixed - R0 = [+0.15, +2.69, +3.23] cm`, `R1_rematch - R0 = [+0.05, +2.75, +2.61] cm` (재매칭 효과는 **`-0.62 cm`**뿐).
- **부호 반전 원인 (`수학적 성질` + `실험 결과`):** 초기 `t0`에서 `Wall_X`는 `r ≈ -56 cm`로 Cauchy에 의해 `w_sum=3.83`까지 약화되어 `Ground`(`w_sum=619.5`)의 `-9.28 cm` 예측에 덮이지만, 비선형 IRLS 중 `t_z`가 `Wall_X` 모드로 스냅되며 `Wall_X` 가중치가 **`24×`(`3.83→91.86`)** 폭증해 실제 Z 이동(`+3.23 cm`)은 **`Wall_X` 자체의 선형 coupling(`+3.17 cm`)**과 `0.06 cm` 이내로 일치합니다.

---

## 3. 10개 핵심 질문 답변

1. **D1 정식 반영 결과가 EXP-097의 실험용 D1과 동일한가? (`실험 결과`)** — **예.** 단위 테스트 `17/17` + P0/P1 통과, 실데이터 `01/04/06/07` `C3` 차이 `5.0e-12 ~ 3.4e-9 m`, `obs_dim` 완전 일치.
2. **Always 6-DoF DT(`A2`)에서 All 11 평균 약 4.75 cm가 실제 통합 실행으로 재현되는가? (`실험 결과`)** — **예.** 정확히 **`4.75 cm`** (`RMSE 6.75 cm`, `<10cm: 10/11`, `0.187°`)로 재현되었습니다.
3. **`01`에서 DT Translation 개선 대신 Rotation 악화 정도는? (`실험 결과`)** — `A1(rfixed) 30.00 cm / 0.230°` → `A2(6dof) 7.92 cm / 0.297°` (**T `-22.08 cm` 개선, R `+0.067°` 상승**, `med_px: 2.06 → 1.45 px`).
4. **현행 Surface degenerate flag를 DT mode에 직접 연결할 실험적 근거가 충분한가? (`코드/실험 사실`)** — **아니오.** Surface(점–평면)와 DT(이미지–Depth Edge)는 관측성이 다르며 `01`에서 `A1`과 `A2`의 모드 변경은 **1개 시퀀스(`01`)뿐**이고 두 DT solver 간 하이퍼파라미터 차이도 존재하므로, 일반적 우월성·직결 정책 모두 근거가 부족합니다. *(현재 기본값 유지)*
5. **`Seq 04`의 초기 `1.242°` 회전 오차가 Camera Z 이동을 얼마나 설명하는가? (`실험 결과`)** — **약 `+3.23 cm` (전체의 ~5.7%)**만 설명합니다.
6. **GT Rotation만 제공했을 때 기존 `-38.60 cm`의 C3 Z 편향이 얼마나 감소하는가? (`실험 결과`)** — **감소하지 않습니다** (`-38.60 cm → -38.93 cm`, `C3 L2: 41.84 → 42.15 cm`).
7. **직접적인 Rotation–Translation coupling과 correspondence 변경 효과 중 어느 쪽이 지배적인가? (`실험 결과`)** — 둘 다 작으며(회전 `+3.23 cm`, 재매칭 `-0.62 cm`), **기존 `Wall_X`의 `-52.57 cm` 종방향 잔차 편향 자체가 압도적으로 지배적**입니다.
8. **`R2` 또는 `R3`가 GT 없이 기존 `R0`를 개선하는가? (`실험 결과`)** — 회전은 크게 개선(`1.242° → 0.142° / 0.131°`, `R2`는 `7 ms`)하나, **이동 오차(`~42.1 cm` C3 / `~18.7 cm` DT)는 개선하지 못합니다**.
9. **GT Rotation에서도 남는 구조적 오차는 얼마인가? (`실험 결과`)** — `Coarse_it0` 사전 `Wall_X` 잔차 **`-52.57 cm`(F) / `-53.13 cm`(M)**, `Coarse_it0` 이후 `L2 = 39.74 / 40.26 cm`, 최종 `C3 = 42.15 cm (tz = -38.93 cm)`, 최종 `DT = 18.70 cm`.
10. **다음 연구의 최우선 방향 2개 (구현 보류):**
    1. **`Seq 04` `Wall_X` `-53 cm` 종방향 잔차 기원 직접 분리** (깊이·삼각측량 각도·프레임/윈도우·SfM vs BALM2 평면 오차 분리 — 초기 회전 개선보다 압도적 우선순위).
    2. **통합된 단일 6-DoF/R-fixed DT 설정 하에서 `A1 vs A2` 재비교 및 `rfixed` 민감도 진단** (`outer_iters, f_scale, dt_gate, Cauchy 1/N` 통일 후 순수 자유도 효과만 분리 검증).

---

## 4. 생성 파일
- [dt_mode_ablation_per_seq.csv](dt_mode_ablation_per_seq.csv), [dt_mode_summary.json](dt_mode_summary.json)
- [seq04_rotation_coupling.csv](seq04_rotation_coupling.csv), [seq04_fixed_vs_rematch.csv](seq04_fixed_vs_rematch.csv), [seq04_iteration_trace.csv](seq04_iteration_trace.csv), [rotation_coupling_prediction.csv](rotation_coupling_prediction.csv)
- Figures (PNG + PDF): [fig1_dt_mode_all11.png](figures/fig1_dt_mode_all11.png), [fig2_seq04_r0_r3_trace.png](figures/fig2_seq04_r0_r3_trace.png), [fig3_seq04_coupling_fixed_vs_rematch.png](figures/fig3_seq04_coupling_fixed_vs_rematch.png)
