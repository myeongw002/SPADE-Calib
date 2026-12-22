# SPADE-Calib — SPADE-EXP-097: DegGuard Consistency & Update Safety

- **기준 환경:** `feat/cmsc-multiscale-07` (`base commit: 75b7f85`), `N3_METRIC_RELATIVE`, `GLIM64 batch64_times` (`times.txt + 1s`), KITTI Camera2
- **단위 테스트:** `tests/test_degguard_consistency.py` **`7/7 passed`** (`0.28s`)
- **기존 solver 수정 없음:** 독립 wrapper(`scripts/experiments/eval_degguard_consistency.py`)로 검증.
- **회귀 참고:** `D0`의 `C3`는 Phase 1 전 4개 시퀀스에서 `EXP-096`/`875c6b8`과 **정확히 일치** (`01: 127.57`, `04: 41.84`, `06: 4.60`, `07: 2.85 cm`; `01` `max|X_c3 - X_c3_96| = 2.82e-11 m`). `01` `DT(rfixed)`는 `2.82e-11 m` 입력 차이 및 `diff_step=1e-4` 유한차분으로 `122.70 → 123.60 cm` (`nfev=[24,23,9]→[24,23,28]`), `06` `DT`는 `1.75 → 1.80 cm`로 미세 차이가 있었습니다.

---

## 1. Phase 1 결과 (`01, 04, 06, 07` × `D0–D4`)

### Table 1. Surface C3 Translation Error (cm)

| Seq | HE | GndPre | `D0` | `D1` | `D2` | `D3` | `D4` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **01** | 24.50 | 17.93 | 127.57 (`deg`) | **17.29** (`deg`) | 15.51 (`deg`) | 17.93 (`deg, fb`) | 13.17 (`deg`) |
| **04** | 24.41 | 24.32 | 41.84 | 41.84 | 41.84 | 41.84 | 41.84 |
| **06** | 82.58 | 63.99 | 4.60 | 4.60 | 4.60 | 4.60 | 4.60 |
| **07** | 35.67 | 22.21 | 2.85 | 2.85 | 2.85 | 2.85 | 2.85 |

### Table 2. Final DT Translation Error (cm) — Auto Mode

| Seq | `D0` | `D1` | `D2` | `D3` | `D4` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **01** (`rfixed`) | 123.60 | **17.10** | 30.01 | 17.93 | 13.17 |
| **04** (`6dof`) | 18.76 | 18.78 | 18.78 | 18.78 | 19.08 |
| **06** (`6dof`) | 1.80 | 1.74 | 1.74 | 1.74 | 1.73 |
| **07** (`6dof`) | 3.01 | 3.02 | 3.02 | 3.02 | 3.02 |

### Table 3. Final DT Rotation Error (deg) — Auto Mode

| Seq | `D0` | `D1` | `D2` | `D3` | `D4` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **01** (`rfixed`) | 0.230 | 0.230 | 0.230 | 0.230 | 0.230 |
| **04** (`6dof`) | 0.384 | 0.379 | 0.379 | 0.379 | 0.462 |
| **06** (`6dof`) | 0.186 | 0.185 | 0.185 | 0.185 | 0.186 |
| **07** (`6dof`) | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 |

### Seq 01 `Coarse_it0` 비교 (`D0–D4`)

| Metric | `D0` | `D1` | `D2` | `D3` | `D4` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `basis` | `H_tt` | `H_tt` | `H_tt` | `H_tt` | `H_t_marg` |
| `lambda_min` (`H_tt`) | 1.1346 | **0.5552** | 0.5552 | 0.5552 | 0.5552 |
| `lambda_min` (`H_t_marg`) | 0.3922 | 0.2507 | 0.2507 | 0.2507 | 0.2507 |
| `obs_dim` | 3 | **2** | 2 | 2 | 2 |
| `weak eigenvector` | `[0.9999, 0.0162, -0.0067]` | `[0.9999, 0.0042, -0.0104]` | `[0.9999, 0.0042, -0.0104]` | `[0.9999, 0.0042, -0.0104]` | `[0.9576, -0.0099, 0.2880]` |
| `proposed dtx` (cm) | +95.46 | **-0.18** | -0.18 | -0.18 | +5.52 |
| `accepted dtx` (cm) | +95.46 | **-0.18** | -0.18 | -0.18 | +5.52 |
| `accepted weak projection` (cm) | +95.55 | **0.00** | 0.00 | 0.00 | 0.00 |
| `translation error L2` (cm) | 84.23 | **16.23** | 16.23 | 16.23 | 12.95 |

### Seq 01·04 동일 DT 모드 강제 보조 비교 (`degguard_forced_dt_mode_01_04.csv`)

- **`Seq 01`:** `D1`은 `C3=17.29 cm`로 이미 DT 수렴 반경 안으로 들어와, `6dof` DT 강제 시 **`7.86 cm / 0.293°` (`1.45 px`, `nfev=43`, `opt_ok=True`)**까지 수렴했습니다(`D4` `6dof`: `7.40 cm / 0.255°`, `D0` `6dof`: `127.57 cm`, `opt_ok=False`). 반면 기본 `rfixed`(`deg=True`)는 `max_nfev=45` 미수렴으로 `17.10 cm`에 정체되었습니다.
- **`Seq 04`:** 전 조건에서 `rfixed`는 `~38.97 cm` 정체, `6dof`는 `18.76~19.08 cm` (`D4` 회전 `0.462°`로 소폭 악화).

### Phase 2 선정 근거
- `D2`: `01 DT=30.01 cm`로 `D1(17.10 cm)` 대비 악화 → 제외.
- `D4`: `01 C3=13.17 cm`이나, `Fine_it3`에서 `eig0(H_tt)=1.385 ≥ 1.0`이 되며 **`obs_dim=3`이 재개방되어 `+14.44 cm` X 점프**가 발생하고, `04 DT` 회전도 `0.379°→0.462°`로 악화 + 복잡도 증가 → 제외.
- **`D3`** (`D1` + Fine 최초 퇴화 시 `GndPre` 복원): 가장 단순한 안전장치로서 **`D0, D1, D3`** 3조건을 Phase 2 전체 11개 시퀀스에서 검증했습니다.

---

## 2. Phase 2 결과 — KITTI `00–10` (`D0, D1, D3`)

### Table 4. KITTI All 11 Summary (Final DT & C3)

| Method | Subset | Mean C3 | Mean T (DT) | Median T (DT) | Mean R (DT) | Median R (DT) | `<5cm` | `<10cm` | `01 T` | `04 T` | `Normal9 T` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`D0`** | All 11 | 21.30 | 15.27 | 2.68 | 0.180° | 0.185° | 8/11 | 9/11 | 123.60 | 18.76 | 2.85 |
| **`D1`** | All 11 | **11.27** | **5.59** | **2.69** | **0.180°** | **0.185°** | **8/11** | **9/11** | **17.10** | **18.78** | **2.85** |
| **`D3`** | All 11 | 11.33 | 5.67 | 2.69 | 0.180° | 0.185° | 8/11 | 9/11 | 17.93 | 18.78 | 2.85 |

- **`Non-Highway 10` (`00,02-10`):** `D0 == D1 == D3` (`C3: 10.67/6.25 cm`, `DT: 4.44/2.52 cm, 0.175°`, `0 imp / 0 deg / 10 same` on C3; `1 imp / 0 deg / 9 same` on DT)
- **`Normal 9`:** `D0 == D1 == D3` (`C3: 7.21/5.08 cm`, `DT: 2.85/2.36 cm, 0.152–0.153°`, `<5cm: 8/9`, `<10cm: 9/9`)
- **`Phase 1 (4 seqs)`:** `D0→D1` `C3: 44.21→16.64 cm` (`-27.57`), `DT: 36.79→10.16 cm` (`-26.63`, `2 imp / 0 deg / 2 same`)
- **`Remaining 7 seqs`:** `D0→D1` `C3: 8.20→8.20 cm` (`0 imp / 0 deg / 7 same`), `DT: 2.97→2.98 cm` (`0 imp / 0 deg / 7 same`)
- *(주의: 전체 11개는 개발·진단에 사용된 데이터이므로 독립적인 미공개 검증셋은 아닙니다.)*

---

## 3. 9개 핵심 질문 답변

1. **Robust scale 불일치 제거만으로 Seq 01의 약 139 cm X축 이동을 방지할 수 있는가?**
   - `[실험에서 확인된 결과]` **예.** `D1`(`c_scale = f_scale = 0.10` 단 한 줄 변경)만으로 전 6회 iteration에서 `obs_dim=2`, `weak_proj=0.00 cm`가 유지되며 `tx_err`가 `-12.13 cm`, `C3 L2`가 **`127.57 → 17.29 cm`(-86.4%)**, `DT(rfixed)`가 **`123.60 → 17.10 cm`(-86.2%)**로 떨어졌습니다.
2. **D1 적용 이후에도 잘못된 이동이 발생한다면 어느 iteration에서 어떤 원인으로 발생하는가?**
   - `[실험에서 확인된 결과]` `D1`에서는 **추가 X축 발산이 발생하지 않았습니다.** 다만 `Coarse_it0..2`(`16.23→15.51 cm`) 이후 `Fine_it3..5`에서 `has_n=False` `Wall_Y` 유입 등으로 `L2`가 `15.51 → 17.29 cm`(+1.78 cm, `tz` 중심) 미세 상승했습니다.
3. **Fine 단계의 퇴화 업데이트를 거절하는 것(`D2`)이 실제 최종 DT 정확도를 개선하는가?**
   - `[실험에서 확인된 결과]` **아니오.** `01`에서 `C3`는 `17.29 → 15.51 cm`로 소폭 낮아졌으나, `DT(rfixed)`가 `17.10 → 30.01 cm`로 크게 악화되었습니다.
4. **GroundPre fallback(`D3`)이 observable subspace 최적화(`D1`)보다 안정적인가?**
   - `[실험에서 확인된 결과]` **동등하거나 근소하게 열세**입니다. `00, 02–10`은 `D1 == D3`이고, `01`에서만 `D1`(`C3 17.29 / DT 17.10 cm`)이 `D3`(`C3 17.93 / DT 17.93 cm`)보다 소폭 우수했습니다.
5. **Coarse 단계에서 Schur 기반 projection(`D4`)이 `H_tt` 기반 projection(`D1`)보다 실질적으로 우수한가?**
   - `[실험에서 확인된 결과]` **아니오(불안정).** `01` 최종 수치는 `13.17 cm`로 낮았으나, `Fine_it3`에서 `eig0(H_tt)=1.385 ≥ 1.0`으로 `obs_dim=3`이 재개방되며 **`+14.44 cm` X 점프**가 발생했고, `04` DT 회전도 `0.379°→0.462°`로 악화되었습니다.
6. **Seq 04의 오차도 동일한 변경으로 개선되는가?**
   - `[실험에서 확인된 결과]` **아니오.** `D0~D3` 모두 `C3 = 41.84 cm / 0.227°`, `DT = 18.76~18.78 cm`로 동일합니다. `04`는 DegGuard가 아니라 공통모드 기하 편향(`WX -0.356 m / WY +0.170 m`) 문제입니다.
7. **기존 정상 시퀀스의 정확도와 수렴성이 유지되는가?**
   - `[실험에서 확인된 결과]` **100% 유지됩니다.** `Remaining 7` 및 `Normal 9`에서 `C3`는 **`0.00 cm` 변화(완전 일치)**, `DT`는 `2.97→2.98 cm` / `2.85→2.85 cm` (`<5cm: 8/9`, `<10cm: 9/9`).
8. **최종적으로 가장 단순하면서 안정적인 방법은 무엇인가?**
   - **`D1` (`c_scale = f_scale`)을 기본 수정으로 채택하는 것을 권고합니다.** 단 한 줄 변경으로 `All 11 DT` 평균이 `15.27 → 5.59 cm`(-63.4%)로 감소하고, 나머지 10개 시퀀스에 회귀가 없습니다. *(현재 기본 solver는 요청대로 검토 전까지 미변경 상태 유지.)*
9. **해당 변경이 코드 일관성 수정인지, 추가적인 알고리즘적 기여인지 구분할 수 있는가?**
   - `[코드에서 확인된 사실]` + `[수학적 성질]` **`D1`은 명확한 코드/수학 일관성 수정(bugfix)**이지 새로운 논문 기여(novelty)가 아닙니다. 정보행렬 가중치 `c_scale`을 실제 solver의 Cauchy `f_scale`과 일치시켰을 뿐입니다. *(단, `01`의 `D1 + 6dof DT = 7.86 cm` 보조 결과는 퇴화 판정과 DT 모드 선택 정책의 분리 가능성을 시사하는 미검증 가설입니다.)*

---

## 4. 생성 파일
- [degguard_ablation_phase1.csv](degguard_ablation_phase1.csv), [degguard_iteration_trace_phase1.csv](degguard_iteration_trace_phase1.csv), [degguard_forced_dt_mode_01_04.csv](degguard_forced_dt_mode_01_04.csv)
- [degguard_ablation_per_seq.csv](degguard_ablation_per_seq.csv), [degguard_iteration_trace.csv](degguard_iteration_trace.csv), [degguard_paired_comparison.csv](degguard_paired_comparison.csv), [degguard_summary.json](degguard_summary.json)
- [fig1_seq01_x_error_and_eigmin.png](figures/fig1_seq01_x_error_and_eigmin.png), [fig2_per_seq_surface_and_dt_comparison.png](figures/fig2_per_seq_surface_and_dt_comparison.png)
