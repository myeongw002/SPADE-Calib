# SPADE-Calib — Surface C3 Failure Diagnosis (Stage 1 Report)

- **기준 환경:** `feat/cmsc-multiscale-07` (`base commit: 875c6b8`), `N3_METRIC_RELATIVE`, `GLIM64 batch64_times` (`times.txt + 1s`), KITTI Camera2
- **분석 대상:** 실패 사례(`01`, `04`), 정상 대조군(`06`, `07`)
- **회귀 검증:** 기존 `estimate_ground_offset_prealign` 및 `solve_p2plane_twostage_degguard` 대비 최대 오차 **`0.0e+00`** (전 4개 시퀀스 비트 단위 완전 일치), Agent A vs B `n_total` 교차검증 **`24/24` 일치 (불일치 0)**

---

## 1. 핵심 수치 요약 (`stage_iteration_trace.csv`)

| Seq | HE | GndPre (`shift`) | `C0` (`it=0`) | `C1` (`it=1`) | `C2` (`it=2`) | `F3` (`it=3`) | `F4` (`it=4`) | `Final C3` (`r`, `deg`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **01** | `24.50` | **`17.93`** (`-10.75`) | **`84.23`** | **`119.51`** | `119.32` | `126.15` | `126.77` | **`127.57 cm`** (`0.230°`, `True`) |
| **04** | `24.41` | **`24.32`** (`+1.05`) | **`42.69`** | `42.77` | `42.72` | `41.31` | `41.89` | **`41.84 cm`** (`0.227°`, `False`) |
| **06** | `82.58` | **`63.99`** (`-48.67`) | **`5.75`** | `6.06` | `5.64` | `5.52` | `5.07` | **`4.60 cm`** (`0.229°`, `False`) |
| **07** | `35.67` | **`22.21`** (`+31.44`) | **`7.57`** | `8.79` | `8.38` | `2.92` | `2.90` | **`2.85 cm`** (`0.282°`, `False`) |

- `[실험에서 확인된 사실]` `GndPre`는 **4/4 시퀀스 모두** 오차를 개선했으며(`01: -6.57 cm`, `04: -0.09 cm`, `06: -18.59 cm`, `07: -13.46 cm`), 실패 시퀀스 `01`·`04`의 발산은 모두 **`Coarse_it0` (`100% has_n=True`, M3 비활성)**에서 시작되었습니다.

---

## 2. 9개 핵심 질문 답변 (근거 유형 명시)

### Q1. Seq 01에서 약 139 cm의 Camera X 이동은 정확히 어느 단계·iteration에서 발생했는가?
- `[실험에서 확인된 사실]` `HE → Final C3` 전체 `Δtx = +139.06 cm` (`-11.93 → +127.13 cm`)의 분해 결과:
  - `GndPre`: `-0.12 cm` (`L2: 24.50 → 17.93 cm`)
  - **`Coarse_it0`: `+95.46 cm` (68.6%)** (`L2: 17.93 → 84.23 cm`)
  - **`Coarse_it1`: `+35.77 cm` (25.7%)** (`L2: 84.23 → 119.51 cm`)
  - `Coarse_it2`: `-0.26 cm` (`L2: 119.51 → 119.32 cm`)
  - `Fine_it3..5` (`status=GEOMETRIC_DEGENERACY`임에도 채택): `+6.75 + 0.63 + 0.82 = +8.20 cm` (`5.9%`, `L2: 119.32 → 127.57 cm`)
- **`Coarse_it0 + Coarse_it1`이 전체 X 발산의 `94.4% (+131.23 cm)`**를 차지합니다.

### Q2. Ground Pre-alignment, Coarse C3, Fine C3 중 어떤 단계가 가장 큰 영향을 미쳤는가?
- `[실험에서 확인된 사실]` **`Coarse C3` (`it=0, 1`)가 지배적**입니다.
  - `01`: `GndPre` 개선(`-6.57 cm`) → `Coarse_it0..1` 발산(`+131.23 cm` X) → `Fine_it3..5` 추가 드리프트(`+8.20 cm` X)
  - `04`: `GndPre` 미세 개선(`-0.09 cm`) → `Coarse_it0` 발산(`dtz=-56.43 cm`, `L2: 24.32 → 42.69 cm`) → `Fine_it3..5` 회전만 개선(`1.242° → 0.227°`, Z는 `-38.60 cm` 고착)

### Q3. 어떤 plane group과 실제 correspondence가 잘못된 update를 주도했는가?
- `[실험에서 확인된 사실]`
  - **`01 Coarse_it0/it1`:** `wall_y=0` 상태에서 **`ground`**(`n=290`, 가중치 비중 `97.36%`, `r_gt_med=+0.177 m`, `p90=+0.834 m`, `|r_gt|>0.50m` 비율 `24.5%`)가 선형 예측 **`dtx = +43.61 cm` (`it0`, 실제 비선형 `+95.46 cm`)**, **`+17.79 cm` (`it1`, 실제 `+35.77 cm`)**를 주도했습니다. `wall_x` (`n=15`, `2.64%`)는 `dtz = -15.07 cm`를 당겼습니다.
  - **`01 Fine_it3..5`:** `legacy_c3_fine_match=True`로 `has_n=False`가 **`92.3%` (`193/209`)** 유입되었으며, `wall_y` (`n=6, 4, 4`)는 **전부 `has_n=False`로만 유입되어 차량 후방(`X≈-13 m, Y≈+8.4 m`) 단일 평면(`[-12.77, +8.43, -0.84]`)에 집중 매칭**되었습니다(`r_gt_med=+1.287 m` vs `X_gt` 재매칭 `-0.096 m`, **`Δ=+1.191 m` 명확한 오매칭**). 이 소수의 `wall_y`가 `dtx = +5.62, +2.21, +1.86 cm`를 추가 견인했습니다.
  - **`04 Coarse_it0`:** 가중치 비중이 **`0.34%`**에 불과한 **`wall_x`** (`n=122`, `r_bef_med=-0.561 m`, `r_gt_med=-0.356 m`)가 선형 예측 **`dtz = -44.82 cm` (실제 비선형 `-56.43 cm`)**를 단독 주도했습니다.

### Q4. Seq 01은 기하학적 관측성 부족인가, 잘못된 대응으로 인한 biased constraint인가, 아니면 둘 다인가?
- **둘 다 동시에 존재합니다.**
  - `[수학적으로 성립하는 성질]` + `[실험에서 확인된 사실]` **약한 관측성:** Camera X는 전 6회 iteration에서 가장 약한 고유벡터(`|v0_x| >= 0.999`)이며, 실제 solver 가중치(`f=0.10`) 기준 Schur `eig0(H_t_marg)`는 **전 6회 iteration 모두 `< 1.0`** (`0.251, 0.507, 0.248, 0.451, 0.349, 0.342`)입니다.
  - `[실험에서 확인된 사실]` **편향된 제약/오매칭:** `Coarse_it0`에서는 `X_gt`에서도 큰 양의 꼬리(`r_gt_med=+0.177 m, p90=+0.834 m`)를 가진 `Ground`가 약한 X 방향으로 `+95.46 cm` 밀어냈고, `Fine_it3..5`에서는 `has_n=False` 기반 `Wall_Y` 오매칭(`r_gt=+1.287 m`)이 X를 `+8.20 cm` 더 밀어냈습니다.
  - `[원인에 대한 추론]` 약한 `eig0` 때문에 작은 바이어스/잔차가 거대한 X 스텝(`Δt ≈ -g_x / λ_0`)으로 증폭되었습니다.

### Q5. DegGuard가 활성화되었는데도 왜 발산을 막지 못했는가?
- `[코드에서 확인된 사실]` + `[실험에서 확인된 사실]` **3가지 복합 원인:**
  1. **`c_scale_info` vs `f_scale=0.10` 불일치 (`eval_c3_degguard_all11.py:260` vs `317/332`):** Coarse에서 정보행렬은 `c_scale = 0.75, 0.50, 0.20`을 쓰고 실제 solver는 `f_scale = 0.10`을 사용합니다. 이로 인해 `01 Coarse_it0`의 `eig0(H_tt)`가 **`0.555 → 1.135` (`2.04×`)**, `Coarse_it2`가 **`0.837 → 1.101` (`1.32×`)**로 부풀어 **`obs_dim`이 `2`→`3`으로 뒤집혔습니다**.
  2. **`V_obs`를 Schur `H_t_marg`가 아닌 `H_tt`에서 추출 (`L262-268, 306`) + Coarse에서 `schur_deg` 무시 (`L272`):** 전 6회 iteration에서 `eig0(H_t_marg) < 1.0`이었지만 `obs_dim=3`이 유지되어 Camera X가 단 한 번도 제거되지 않았습니다.
  3. **퇴화 판정 후 업데이트 미폐기 (`L338-345`):** `Fine_it3..5`에서 `is_degenerate=True` (`GEOMETRIC_DEGENERACY`)가 발생했음에도 `if opt_ok: X = X_new`로 결과를 그대로 채택해 `+8.20 cm` 추가 X 드리프트가 허용되었습니다.

### Q6. Seq 04에서 회전은 개선되는데 이동이 악화되는 이유는 무엇인가?
- `[실험에서 확인된 사실]` **단계 분리 + 계통적 기하 편향에 의한 false basin 고착:**
  1. `Coarse_it0` (회전 `1.2425°` 고정)에서 `wall_x` (`n=122`, `w%=0.34%`)가 `dtz=-56.43 cm`로 Z를 이동시키며 `L2`가 `24.32 → 42.69 cm`로 악화되고, `wall_x` 가중치가 **`3.8 → 91.9` (`24×`)**로 폭증하며 `-38.60 cm` Z 위치에 잠겼습니다.
  2. `Fine_it3..5` (6-DoF 활성)에서는 `ground`가 회전을 `1.2425° → 0.2266°`로 정상 보정(`L2`도 `42.72 → 41.84 cm` 소폭 개선)했으나, `wall_x`가 `X_gt`에서도 **`-0.356 m`**, `wall_y`가 **`+0.170 m`**의 부호 반대 계통 편향을 가지므로(`X_gt` 재매칭과 **`0.002–0.016 m`** 이내 일치), 오매칭이 아닌 **공통모드 기하 편향**으로 인해 `-38.60 cm`가 잔차 최소점이 됩니다.
- `[미검증 가설]` 해당 `-0.356 m / +0.170 m` 편향의 정확한 기원이 SfM 삼각측량 깊이 편향, 국소 스케일 드리프트, SfM 포즈 오차, BALM2 평면 오차 중 어디에 있는지(또는 복합적인지)는 이번 Stage 1만으로는 분리되지 않았습니다.

### Q7. Seq 06은 초기 오차가 더 큰데도 성공적으로 수렴할 수 있었던 이유는 무엇인가?
- `[실험에서 확인된 사실]` `Coarse_it0`에서 `n=10,162` (`G=7,935, WX=327, WY=1,900`), `eig0(H_tt_f) = 56.9` (`01`의 **`102×`**)의 풍부하고 균형 잡힌 3-축 평면 구조가 존재했고, 세 그룹이 동시에 GT 방향으로(`wall_y: dtx=-36.48 cm`, `ground: dtx=-11.58 cm`, `wall_x: dtz=-14.00 cm`) 일관되게 끌어당겼습니다. `06`에도 `WX` 소규모 편향(`-0.070 m`) 및 `has_n=False`의 2.9배 큰 `|r_gt|` (`0.104 vs 0.036 m`)가 존재하지만 강한 다중 평면 관측성이 이를 압도했습니다.

### Q8. 현재 구현에서 명확한 코드 오류나 수학적 불일치가 존재하는가?
- `[코드에서 확인된 사실]`
  1. `c_scale_info` (`0.75/0.50/0.20`) ≠ solver `f_scale` (`0.10`) (`eval_c3_degguard_all11.py:260` vs `317/332`). *(참고: 과거 `eval_normal_c2f_calib.py:242`는 `f_it=0.30/0.20/0.10`, `coarse_wall_gate_m=1.50` 사용)*
  2. `V_obs`가 Schur `H_t_marg` 대신 `H_tt` 기반이며, Coarse는 `schur_deg` 무시 (`L262-268, 272, 306`).
  3. `GEOMETRIC_DEGENERACY` 발생 시 fallback/거부 로직 없이 업데이트 채택 (`L338-345`).
  4. `legacy_c3_fine_match=True`에서 `has_n=False`에 normal check 미적용, `has_n=True`에 ray check 미적용 (`L178-179`).
  5. `BALM2Planes`가 실제 patch hull/bounds를 미보관하며, 교차 윈도우 SfM 중복 제거·평면당 매칭 상한 부재 (`06 it=3` 단일 평면 최대 `450`개 매칭).
  6. `compute_6dof_information`은 IRLS/GN 가중치 `1/(1+(r/c)^2)` 사용 (SciPy Cauchy의 실제 2차 곡률과 차이; `|r|>0.10 m` 비율 `01 C0 45%`, `04 C0 31%`).
  - **정상 확인:** `J_R` 부호 규약은 중앙 차분 검증 통과 (`rel_err_R ≤ 6.68e-10`, `rel_err_t ≤ 2.29e-8`).

### Q9. 실험적 근거가 가장 강한 개선 방향 (후속 실험 2개 제안, 구현 보류)
1. **후속 실험 1 (최우선) — DegGuard·정보행렬 일관성 복원 및 퇴화 Fallback 검증:**
   - `c_scale == f_scale` 일치, `V_obs`를 Schur `H_t_marg` 기반으로 구성, Coarse에도 `schur_deg` 적용, `GEOMETRIC_DEGENERACY` 시 `HE`/`GndPre` 유지(업데이트 거부)를 독립 A/B로 검증.
   - 예상 직접 효과: `Seq 01`이 `127.57 cm`로 발산하지 않고 **`GndPre (17.93 cm)` / `HE (24.50 cm)`** 수준에 보존되는지 확인.
2. **후속 실험 2 — Fine `has_n=False` 제거 A/B 및 `Seq 04` 계통 편향(`WX -0.356m / WY +0.170m`) 기원 분리:**
   - `legacy_c3_fine_match`의 `has_n=False` 유입 차단 효과(`01 Wall_Y` 오매칭 제거 및 `06/07` 2~3배 큰 잔차 제거) 검증.
   - `Seq 04`의 `WX/WY` 잔차를 카메라 깊이, 삼각측량 각도, 프레임 번호, 윈도우별로 분해하여 SfM 삼각측량 깊이 편향 vs 국소 포즈/BALM2 오차를 분리.

*(근거 약함/시기상조: Plane patch support 제약 단독으로는 `04`의 `-0.356 m` 공통모드 편향이나 `01 C0` `Ground` 편향을 해결하지 못하므로 후순위.)*

---

## 3. 생성 파일
- [stage_iteration_trace.csv](stage_iteration_trace.csv) (`36 rows`)
- [hessian_analysis.csv](hessian_analysis.csv) (`183 rows`)
- [plane_group_contribution.csv](plane_group_contribution.csv) (`240 rows`)
- [correspondence_quality.csv](correspondence_quality.csv) (`231 rows`)
- [correspondence_stability.csv](correspondence_stability.csv) (`78 rows`)
- [gt_correspondence_diag.csv](gt_correspondence_diag.csv) (`93 rows`)
- [diagnosis_summary.json](diagnosis_summary.json)
- [fig1_stage_iteration_trace.png](figures/fig1_stage_iteration_trace.png)
- [fig2_group_contrib_and_hessian.png](figures/fig2_group_contrib_and_hessian.png)
- [fig3_seq01_vs_seq06_correspondences.png](figures/fig3_seq01_vs_seq06_correspondences.png)
