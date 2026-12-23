# SPADE-EXP-101: Cluster-Aware Surface Observability Guard

- **Date**: 2026-12-23
- **Base commit**: `6fd2ab2` (branch `feat/cmsc-multiscale-07`)
- **Dataset**: KITTI Odometry Camera2, PyCOLMAP `sparse/0` (`P0`), `GLIM64 batch64_times`, `times.txt + 1s`, `N3_METRIC_RELATIVE`, `BALM2`, `GndPre`, D1 (`c_scale = f_scale = 0.10 m`, `eig_thresh = 1.0`), **Always 6-DoF DT** (`EXP-098 A2`).
- **Scope**: Independent wrapper (`scripts/experiments/exp101_cluster_guard.py`) testing `B0 (D1)` vs `B1 (voxel_loo)`, `B2 (cluster_loo)`, `B3 (window_loo)`. Default solver `eval_c3_degguard_all11.py` is **untouched** and B2 is **NOT** promoted yet.
- **GT-free Audit**: `B2` transforms BALM2 planes from anchor LiDAR frames into the common GLIM64 world frame via `T_glim[anchor_frame]`, uses unsigned folded dot `|n_i · n_j|`, treats **all** `Ground`/`Wall_X`/`Wall_Y` planes identically, and uses fixed EXP-099 thresholds (`norm_deg < 10.0`, `offset < 0.5 m`, `centroid_dist < 5.0 m`). Zero GT usage and zero threshold tuning.

---

## Verification & Numerical Integrity

- **Unit tests**: `tests/test_exp101_cluster_guard.py` **`12/12 PASS`** (`0.41 s`).
- **`B0` Regression vs `EXP-098 A2` (All 11)**: **`C3` diff = `0.00 cm` on all 11/11 sequences**; `DT6` diff within `±0.02 cm`.
- **Linear algebra checks across all real runs**: `max ||V_obs^T V_obs - I|| = 1.110e-15`, `max add_err_htt = 5.095e-10`, `max add_err_hrt = 4.657e-09`, `max add_err_hrr = 3.325e-07` (`~1e-15` relative).
- **Phase 2 Gate**: **PASSED** (`B2` and `B3` tied on Phase 1; `B2` selected for remaining 7 sequences `00, 02, 03, 05, 08, 09, 10`).

---

## Table 1 — Surface Calibration (Phase 1 `C3`, T cm / R deg)

| Seq | HE T / R | GndPre T / R | B0 (D1) | B1 (Voxel) | **B2 (Cluster)** | B3 (Window) |
|---|---|---|---|---|---|---|
| **01** | `24.50 / 0.230°` | `17.93 / 0.230°` | `17.29 / 0.230°` (`obs=2`) | `18.12 / 0.230°` (`obs=2`) | `16.48 / 0.230°` (`obs=1`) | `16.48 / 0.230°` (`obs=1`) |
| **04** | `24.41 / 1.242°` | `24.32 / 1.242°` | `41.84 / 0.227°` (`obs=3`) | `41.84 / 0.227°` (`obs=3`) | **`23.26 / 0.458°`** (`obs=2`) | **`23.26 / 0.458°`** (`obs=2`) |
| **06** | `82.58 / 0.204°` | `63.99 / 0.204°` | `4.60 / 0.229°` (`obs=3`) | `4.60 / 0.229°` (`obs=3`) | `4.60 / 0.229°` (`obs=3`) | `4.60 / 0.229°` (`obs=3`) |
| **07** | `35.67 / 0.214°` | `22.21 / 0.214°` | `2.85 / 0.282°` (`obs=3`) | `2.85 / 0.282°` (`obs=3`) | `2.85 / 0.282°` (`obs=3`) | `2.85 / 0.282°` (`obs=3`) |

---

## Table 2 — Final Always 6-DoF DT Calibration (Phase 1 `DT6`, T cm / R deg)

| Seq | B0 T / R | B1 T / R | **B2 T / R** | B3 T / R |
|---|---|---|---|---|
| **01** | **`7.93 / 0.298°`** | `7.96 / 0.300°` | `14.22 / 0.339°` *(+6.29 cm)* | `14.22 / 0.339°` |
| **04** | `18.78 / 0.397°` | `18.78 / 0.397°` | **`1.55 / 0.507°`** *(−17.23 cm)* | **`1.55 / 0.507°`** |
| **06** | `1.75 / 0.185°` | `1.75 / 0.185°` | `1.75 / 0.185°` *(0.00)* | `1.75 / 0.185°` |
| **07** | `3.03 / 0.126°` | `3.03 / 0.126°` | `3.03 / 0.126°` *(0.00)* | `3.03 / 0.126°` |

---

## Table 3 — Observability (`Seq 04 Coarse_it0`, `H_tt`, `f_scale = 0.10 m`)

| Method | Groups | `λ_min` | Dominance (`d0`) | `N_eff` (`d0`) | `I_LOO` (`d0`) | `obs_dim` | `acc_dtz` (cm) | `tz_err` after it0 | `L2` after it0 | `sub_min_LOO` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` (D1) | 1 | `4.6896` | `1.000` | `1.00` | `0.0000` | **3** | `-56.43` | `-39.33 cm` | `42.69 cm` | `0.00` |
| `B1` (`voxel_loo`) | 195 | `4.6896` | `0.344` | `4.58` | `3.0783` | **3** | `-56.43` | `-39.33 cm` | `42.69 cm` | `3.08` |
| **`B2` (`cluster_loo`)** | 7 | `4.6896` | **`0.807`** | **`1.52`** | **`0.9051`** | **2** | **`-0.10`** | **`+17.00 cm`** | **`24.15 cm`** | `77.31` |
| `B3` (`window_loo`) | 2 | `4.6896` | `0.921` | `1.17` | `0.3688` | **2** | **`-0.10`** | **`+17.00 cm`** | **`24.15 cm`** | `75.98` |

*Cluster inventory highlights*: `mixed_GW == 0` on all 11 sequences (`Ground` never merged with walls); `ground_merged_single_cluster == False` on all 11 sequences (though flat straight roads put `99%` of Ground into 1 cluster on `03` and `06`, `B2` still retained `obs_dim = 3` at every iteration on all 9 normal sequences).

---

## Table 4 — Phase 2 All-11 Summary (`B0` vs `B2`, Always 6-DoF DT)

| Subset | Method | C3 Mean / Med (cm) | DT Mean / Med (cm) | DT Mean R (°) | `<5 cm` | `<10 cm` | Paired `ΔDT` (imp/deg/same) |
|---|---|---:|---:|---:|---:|---:|---|
| **All 11** | `B0` | `11.27 / 7.42` | `4.76 / 2.67` | `0.188°` | `8/11` | `10/11` | — |
| **All 11** | **`B2`** | **`9.51 / 7.42`** | **`3.76 / 2.39`** | `0.202°` | **`9/11`** | `10/11` | **`−0.995 cm`** (`1/1/9`) |
| **Non-Hwy 10** | `B0` | `10.67 / 6.25` | `4.44 / 2.53` | `0.177°` | `8/10` | `9/10` | — |
| **Non-Hwy 10** | **`B2`** | **`8.81 / 6.25`** | **`2.72 / 2.37`** | `0.188°` | **`9/10`** | **`10/10`** | **`−1.723 cm`** (`1/0/9`) |
| **Normal 9** | `B0 / B2` | `7.21 / 5.08` | **`2.85 / 2.39`** | `0.153°` | `8/9` | `9/9` | **`0.000 cm`** (`0/0/9`) |
| **Remaining 7** | `B0 / B2` | `8.20 / 7.42` | **`2.98 / 2.39`** | `0.152°` | `6/7` | `7/7` | **`0.000 cm`** (`0/0/7`) |

*Per-sequence (`00, 02, 03, 05, 08, 09, 10`)*: exact `0.00 cm / 0.000°` change on all 7 sequences (`00: 2.39`, `02: 5.88`, `03: 2.03`, `05: 2.34`, `08: 2.67`, `09: 1.90`, `10: 3.64 cm`).

---

## Answers to All 13 Questions (Section 10)

1. **EXP-100 Seq 06 `RPE10` 개선 폭이 공정한 Multi-scale 비교에서도 유지되는가?**
   - `[실험에서 확인된 결과]` 기존 `2.456 → 0.069 m`는 단일 `s_ref` 버그로 23배 과대평가됐으나, 공정한 within-segment `P0_Multi` (`0.1070 m`) 대비에도 `P1` (`0.0687 m`)은 **`−35.8%`** (4개 세그먼트 전부 개선) 개선된다. (Seq 04는 `lag=10/30` 개선, `lag=1/60` 악화.)
2. **EXP-100의 기존 결론을 수정해야 하는가?**
   - `[실험에서 확인된 결과]` **아니다(`CONDITIONAL GO` 유지).** 정정 대상은 Seq 06 `P0` global RPE 수치(`2.456 m → 0.107 m`)와 `P0` held-out BA 누출 표기뿐이다. 상세는 [correction_report.md](file:///home/myungw00/PROJECT/SPADE-Calib/results/exp100_evaluation_correction_20261223/correction_report.md).
3. **기존 D1은 단일 물리 구조물의 반복 제약으로 독립 정보량을 과대평가하는가?**
   - `[수학적 성질]` + `[실험에서 확인된 결과]` **그렇다.** Seq 04 `Coarse_it0`에서 `λ_min(H_tt) = 4.6896`은 단일 주택 벽면 클러스터가 `80.7%` (`N_eff = 1.52`)를 차지해 만든 값이며, 해당 클러스터 제거 시 `I_LOO = 0.9051 < 1.0`으로 떨어진다.
4. **`B2`가 Seq 04 단일 구조물 집중을 GT 없이 감지하는가?**
   - `[실험에서 확인된 결과]` **그렇다.** `Wall_X` 특수 처리 및 GT 없이 `Coarse_it0`에서 `I_LOO = 0.9051 < 1.0`, `Fine_it3`에서도 `I_LOO(S) = 0.6552 < 1.0`을 감지해 전 반복에서 Z축을 차단했다(`obs_dim = 2`).
5. **기존 `-56.43 cm`의 잘못된 Z 업데이트를 얼마나 억제하는가?**
   - `[실험에서 확인된 결과]` **`-56.43 cm → -0.10 cm`** (`99.8%` 억제).
6. **`Voxel / Physical Cluster / Window` 중 어떤 grouping이 가장 타당한가?**
   - `[실험에서 확인된 결과]` **`Physical Plane Cluster (B2)`가 가장 타당하다.** `B1 (voxel)`은 동일 벽면이 여러 voxel로 쪼개져 `dom=0.344, I_LOO=3.08`로 실패한다. `B2`와 `B3`는 All 11 결과가 동일했으나, `B3`는 단일 윈도우 시퀀스에서 모든 방향이 `I_LOO=0`이 되는 구조적 한계가 있다.
7. **정상적인 단일 구조물 제약까지 과도하게 제거하는가?**
   - `[실험에서 확인된 결과]` 정상 9개 시퀀스(`00, 02, 03, 05, 06, 07, 08, 09, 10`)에서는 **`0/9` 건** 제거(`obs_dim = 3` 전 반복 유지, `0.00 cm` 회귀 없음). **단, 고속도로 Seq 01에서는 `Z`축을 추가 차단(`obs_dim: 2→1`, `DT6: 7.93 → 14.22 cm`)**했다.
8. **방향별 `I_LOO`와 실제 retained subspace 최악 정보량 사이에 차이가 존재하는가?**
   - `[수학적 성질]` + `[실험에서 확인된 결과]` **그렇다.** `Seq 04 Coarse_it0 (B2)`에서 제거 전 `d0`는 `I_LOO=0.9051`, 제거 후 유지된 2D 부분공간의 `subspace_min_loo = 77.31`로 방향성 분리가 매우 뚜렷하다. (제거 이후 eigenvector 회전 가능성은 여전히 남는다.)
9. **Seq 01의 기존 D1 개선 효과가 유지되는가?**
   - `[실험에서 확인된 결과]` **부분 유지(트레이드오프 존재).** 레거시 `D0` 발산(`123.6 cm`)은 완전히 막았고 `C3`도 `17.29 → 16.48 cm`로 개선됐지만, `C3 tz`가 `-11.84 → +10.74 cm`로 남아 `DT6`가 `7.93 → 14.22 cm` (`+6.29 cm`, `R: 0.298° → 0.339°`)로 악화되었다.
10. **Surface 개선이 실제 최종 DT 성능으로 이어지는가?**
    - `[실험에서 확인된 결과]` **Seq 04에서 극적으로 이어졌다 (`C3: 41.84 → 23.26 cm`, `DT6: 18.78 → 1.55 cm`).** 단, `Seq 01`은 `C3` 개선(`17.29 → 16.48`)에도 `tz` 부호 반전으로 `DT6`가 악화되어, `DT` 수렴 basin의 방향 의존성이 함께 작용함을 보여준다.
11. **단순히 Surface 업데이트를 포기하는 방식과 어떤 차이가 있는가?**
    - `[실험에서 확인된 결과]` `B2`는 정상 9개 시퀀스에서 Surface 업데이트(`obs_dim=3`)를 **100% 그대로 수행**하고(`Normal 9 C3: 7.21 cm`, `HE` 대비 대폭 개선), 오직 **단일 클러스터에 의존하는 특정 축만 선택적으로 보류**한다. (Seq 04에서도 `X, Y`와 `Fine` 회전은 계속 최적화함.)
12. **기존 D1을 대체할 가치가 있는가?**
    - `[실험에서 확인된 결과]` **강한 후보이나 아직 기본 승격 전 추가 검증이 필요하다.** `All 11 Mean T: 4.76 → 3.76 cm`, `Non-Hwy 10: 4.44 → 2.72 cm` (`<10cm: 10/10`), `Normal 9: 0.00 cm` 무회귀는 매우 고무적이지만, `Seq 01 DT6` 악화(`+6.29 cm`) 및 `Seq 04 R` 소폭 증가(`0.397° → 0.507°`)와 **11개 시퀀스 표본 한계**를 고려해야 한다.
13. **논문 알고리즘 기여 후보로 발전시킬 근거가 있는가?** *(실험적 유효성 vs 학술적 신규성 구분)*
    - `[실험에서 확인된 결과]` **실험적 유효성**: 강하다 — GT 없이 단일 구조물 편향(`Seq 04`)을 차단해 `All 11` 평균을 `1.0 cm`(`−21%`), `Non-Hwy 10` 평균을 `1.72 cm`(`−39%`) 줄이면서 정상 9개 무회귀를 달성했다.
    - `[미검증 가설]` **학술적 신규성**: 본 작업에서는 별도 선행연구 조사를 수행하지 않았으므로 **최초 제안이나 신규성이 확정되었다고 주장할 수 없다.** 후속으로 타겟리스 보정/SLAM 퇴화 방어 문헌과의 대비 검증이 필요하다.

---

## Recommendation (1 Item, Implementation Deferred)

- **권고 (1건, 구현 보류)**: **`B2` (`cluster_loo`)를 기본 승격하기 전에, 고속도로/저관측 시퀀스(`Seq 01`)와 `Seq 04` 회전(`0.458°`)에서 발생한 `obs_dim` 축소 부작용의 원인(reduced-DoF `5-DoF` 결합 및 `DT6` basin)을 분리 검증하고, 16ch / KISS-ICP / 실제 VLP-16 데이터셋에 대한 교차 일반화 실험을 수행**할 것을 권고합니다. *(구현은 보류)*

---

## Figures

- [fig1_cluster_info_distribution.png](file:///home/myungw00/PROJECT/SPADE-Calib/results/cluster_aware_degguard_20261223/figures/fig1_cluster_info_distribution.png) ([PDF](file:///home/myungw00/PROJECT/SPADE-Calib/results/cluster_aware_degguard_20261223/figures/fig1_cluster_info_distribution.pdf))
- [fig2_seq04_loo_iteration_trace.png](file:///home/myungw00/PROJECT/SPADE-Calib/results/cluster_aware_degguard_20261223/figures/fig2_seq04_loo_iteration_trace.png) ([PDF](file:///home/myungw00/PROJECT/SPADE-Calib/results/cluster_aware_degguard_20261223/figures/fig2_seq04_loo_iteration_trace.pdf))
- [fig3_calibration_b0_to_b3.png](file:///home/myungw00/PROJECT/SPADE-Calib/results/cluster_aware_degguard_20261223/figures/fig3_calibration_b0_to_b3.png) ([PDF](file:///home/myungw00/PROJECT/SPADE-Calib/results/cluster_aware_degguard_20261223/figures/fig3_calibration_b0_to_b3.pdf))
