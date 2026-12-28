# SPADE-EXP-107 Report: Overlapping Window Information Redundancy and Its Impact on Extrinsic Calibration

## 1. Executive Summary & Recommendation

**최종 권고안: `F` (Correspondence 개선 — 특히 Coarse 단계의 이상치 `Wall_X` 매칭 차단 및 basin shift 방지)**

- Overlapping Window(`E2_PGO_WIN`)는 **맵 수준**에서 raw LiDAR 포인트의 **`24.33%`**(`1.2439×`, 11개 시퀀스 범위 `19.23%–28.69%`)를 재사용하지만, **실제 최적화 residual 수준**에서는 `dedup_by_closest_anchor=True`가 window 간 SfM 중복을 제거하므로 **SfM PID 중복률은 `D_pid = 1.00023` (`0.023%`, `Fine_it5`) ~ `1.00422` (`0.422%`, `Coarse_it0`)**에 불과하다.
- Residual 쌍 기준 **`Case B (cross-window shared raw LiDAR)` 비중은 `0.0018%` (`it0`) / `0.0021%` (`it5`)**로 극히 작다. 반면 `E2_PGO_WIN` (`3.1182 cm / 0.1825°`)과 `E3_PGO_SEG` (`6.0955 cm / 0.1732°`)의 차이를 만든 유일한 대형 실패 사례인 **`Seq 04` (`1.52 cm` vs `33.91 cm`)**는 정보 중복 때문이 아니라, **Coarse `it0`에서 깨끗한 신규 `Wall_X` 16개 PID가 추가되며 Cauchy basin이 이동하고, `it1`에서 저-Hessian/고-Gradient 이상치 클러스터(`cid=7`: `H_zz = 13.8%`, `g_z = 46.4%`)가 최적화를 납치(`acc_dtz = -36.21 cm`)**했기 때문이다.
- 보조 진단으로, 물리적 클러스터링의 전이적 연결(transitive chaining)이 **원시 포인트 비공유 패치 쌍(`A4_NONSHARED`)의 중앙값 midpoint offset을 `44.59 cm` (p90 `320.66 cm`)**까지 벌려 놓는 구조적 느슨함도 확인되었다(이 역시 `B` Landmark Ownership이 아니라 향후 클러스터 기하 일관성 점검 대상).

### 6대 의사결정 근거 (`Option F` 선정 사유)
1. **중복 크기(Redundancy Magnitude)**: 맵 수준 원시 포인트 재사용은 `24.33%` (`1.2439×`)로 유의미하지만, 활성 residual 수준 SfM PID 중복은 `0.023%–0.422%`, `Case B cross-win shared` 쌍 비중은 `0.0018%–0.0021%`에 불과하여 **`B` (Landmark Ownership)는 불필요**하다.
2. **최적화 영향(Optimization Influence)**: `Seq 04`의 단일 윈도우(`n_wins=1`) `Wall_X` 클러스터(`cid=85`, `max LOO = 40.56 cm`)는 raw 포인트 공유가 전혀 없으며(`non_shared`), `E2` 내 `shared_raw_pts` 상위-10 클러스터의 최대 LOO(`16.33 cm`)보다 크다.
3. **실패 메커니즘(Failure Mechanism)**: `Seq 04`에서 `E3`가 `33.91 cm`로 무너진 원인은 `E3`의 16개 신규 `Wall_X` PID가 나빠서가 아니라(**오히려 `|r_GT| med = 2.27 cm`로 공유 180개 `33.09 cm`보다 훨씬 정확**), 기존 편향된 `Wall_X` 클러스터들과 같은 부호로 정렬되며 `it0` 점프를 2배(`-10.53 → -20.85 cm`)로 키웠고, `it1`에서 이상치 `cid=7`의 gradient가 정상 `cid=63`의 gradient를 압도했기 때문이다.
4. **기하적 일관성(Geometric Consistency)**: 원시 포인트 공유 쌍(`A4_SHARED`, `n=295,167`)은 정합성이 매우 높으나(`ang med 1.645°`, `midpoint offset med 0.81 cm`, `p90 3.46 cm`), 비공유 전이 연결 쌍(`A4_NONSHARED`, `n=2,337,641`)은 크게 벌어진다(`offset med 44.59 cm`, `p90 320.66 cm`).
5. **안정성 및 일반화(Stability & Generalization)**: 11개 시퀀스 전반에서 `shared_raw_pt_ratio`와 `E2 DT` 오차 사이의 상관은 사실상 0(`Pearson = -0.1491`, `Spearman = 0.0182`)이며, `dom_cluster`와는 오히려 음의 상관(`Pearson = -0.5396` at `it0`)을 보였다. 즉, 중복이 많은 긴 시퀀스일수록 다양성이 높아지고 실패와 무관하다.
6. **차기 실험 효율성(Next-Step Leverage)**: `1.0002×` 수준의 중복 제거(`B`)나 `0.002%` 쌍의 재가중(`C`)은 `Seq 04`/`Seq 01` 실패의 핵심 원인을 건드리지 못한다. **Coarse 단계의 저-Hessian/고-Gradient 이상치 `Wall_X` correspondence를 줄이는 `F`**가 가장 직접적이고 높은 기대효과를 가진다.

---

## 2. Quantitative Tables (Tables 1–6)

### Table 1. Per-Sequence Map-Level Raw LiDAR Reuse & End-to-End Parity (All 11)
| Seq | Segs | Wins | Shared Raw Pt (%) | Mult (`×`) | Shared Plane Pairs | E2 C3 (cm) | E2 DT (cm) | E2 DT R (°) | E3 C3 (cm) | E3 DT (cm) | E3 DT R (°) | E2 `dom_cl` (`it0`/`it5`) | E2 `λ_min` (`it0`/`it5`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | 27 | 78 | 22.81 | 1.230 | 71,130 | 9.36 | 2.56 | 0.061 | 9.51 | 2.55 | 0.059 | 0.194 / 0.069 | 1628.5 / 5173.2 |
| 01 | 2 | 18 | 21.60 | 1.216 | 32,145 | 20.05 | 7.11 | 0.284 | 31.65 | 7.37 | 0.255 | 0.526 / 0.406 | 2.7 / 20.4 |
| 02 | 23 | 79 | 24.86 | 1.249 | 81,910 | 8.21 | 6.06 | 0.201 | 9.28 | 6.02 | 0.199 | 0.050 / 0.103 | 1504.0 / 4887.2 |
| 03 | 3 | 14 | 28.69 | 1.288 | 24,565 | 16.96 | 2.04 | 0.117 | 19.77 | 2.03 | 0.115 | 0.423 / 0.465 | 63.8 / 274.8 |
| 04 | 1 | 4 | 19.23 | 1.192 | 4,620 | 15.68 | 1.52 | 0.359 | 48.05 | 33.91 | 0.271 | 0.920 / 0.581 | 59.4 / 42.5 |
| 05 | 15 | 47 | 24.60 | 1.247 | 54,170 | 4.78 | 2.32 | 0.146 | 7.89 | 2.35 | 0.149 | 0.115 / 0.094 | 670.6 / 3120.5 |
| 06 | 4 | 18 | 21.30 | 1.213 | 38,497 | 5.65 | 1.75 | 0.187 | 4.15 | 1.73 | 0.189 | 0.456 / 0.958 | 113.9 / 776.3 |
| 07 | 7 | 20 | 26.12 | 1.262 | 18,387 | 7.23 | 3.02 | 0.124 | 4.65 | 3.02 | 0.122 | 0.214 / 0.264 | 244.8 / 1244.9 |
| 08 | 20 | 70 | 25.17 | 1.252 | 79,663 | 3.51 | 2.63 | 0.256 | 3.23 | 2.62 | 0.257 | 0.218 / 0.077 | 384.9 / 2596.3 |
| 09 | 10 | 27 | 27.57 | 1.277 | 28,676 | 6.98 | 1.61 | 0.034 | 4.09 | 1.75 | 0.049 | 0.147 / 0.093 | 164.2 / 550.3 |
| 10 | 5 | 20 | 21.99 | 1.221 | 18,784 | 8.31 | 3.68 | 0.238 | 10.25 | 3.70 | 0.240 | 0.109 / 0.204 | 178.0 / 1552.0 |
| **All-11 Mean / Med** | **117** | **395** | **24.33%** (pooled) | **1.244×** | **452,547** | — | **3.12 / 2.56** | **0.1825°** | — | **6.10 / 2.62** | **0.1732°** | **0.214 / 0.204** (med) | **2.7 / 20.4** (min) |

*Map totals (`E2_PGO_WIN`)*: `426,029` filtered planes (`339,166` G+W); `714,358,159` total inlier pts; `574,270,118` unique raw pts (`reuse_1 = 434,569,600`, `reuse_2 = 139,312,995`, `reuse_3+ = 387,523`).

### Table 2. Active Residual Redundancy & Case A/B/C/D Pair Breakdown (All-11 Pooled)
| Condition | Stage | `N_res` | `N_pid` | `D_pid` | `query_plane_reuse` | Case A (%) | Case B same-plane (%) | Case B cross-win shared (%) | Case C same-win (%) | Case C cross-win nonshared (%) | Case D (%) | Obs in multi-win cl (%) | Obs in shared-raw cl (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E2_PGO_WIN` | `Coarse_it0` | 791,463 | 788,139 | 1.00422 | 1.0000 | 0.0000 (3,131) | 0.0275 | **0.0018** | 1.4236 | 34.8783 | 63.6688 | 88.65 | 85.17 |
| `E2_PGO_WIN` | `Fine_it5` | 347,237 | 347,158 | **1.00023** | 1.0000 | 0.0000 (70) | 0.0695 | **0.0021** | 1.0280 | 17.2802 | 81.6202 | 70.13 | 52.95 |
| `E3_PGO_SEG` | `Coarse_it0` | 792,212 | 788,881 | 1.00422 | 1.0234 | 0.0000 (3,091) | 0.0277 | **0.0007** | 1.4113 | 35.3886 | 63.1718 | 87.82 | — |
| `E3_PGO_SEG` | `Fine_it5` | 342,274 | 342,231 | **1.00013** | 1.0163 | 0.0000 (32) | 0.0714 | **0.0013** | 0.9790 | 17.7955 | 81.1528 | 69.04 | — |

*Plane support overlap (A4 geometric consistency, world frame)*:
- `A4_SHARED` (`n=295,167`): ang med `1.645°` (p90 `5.839°`), midpoint offset med **`0.81 cm`** (p90 `3.46 cm`), c2p med `1.50 cm`.
- `A4_NONSHARED` (`n=2,337,641`): ang med `3.701°` (p90 `9.519°`), midpoint offset med **`44.59 cm`** (p90 **`320.66 cm`**), c2p med `72.21 cm`.
- By group (overlapping pairs `n_shared_pts > 0`): `Ground` (`n=245,424`, `OvCoeff med=0.167, OvFrame=0.650`), `Wall_X` (`n=16,487`, `OvCoeff=0.257, OvFrame=0.800`), `Wall_Y` (`n=33,880`, `OvCoeff=0.223, OvFrame=0.667`).
- By window gap: `gap==1` (`n=445,923`, `J_point med=0.032, OvCoeff=0.173`), `gap>=2` (`n=6,624`, `J_point med=0.006, OvCoeff=0.072`).

### Table 3. Directional Information Concentration Along Weakest Axis `v0` (`N_eff` = Concentration Proxy)
| Condition | Stage | `dom_voxel` med | `N_eff_vox` med | `dom_cluster` med (max) | `N_eff_cl` med | `dom_window` med | `N_eff_win` med | `dom_seg` med | `N_eff_seg` med | `min λ_min` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E2_PGO_WIN` | `Coarse_it0` | 0.0874 | 43.64 | 0.2141 (0.9199) | 15.51 | 0.1783 | 11.43 | 0.4025 | 3.48 | 2.749 |
| `E2_PGO_WIN` | `Fine_it5` | 0.0695 | 47.15 | 0.2036 (0.9575) | 12.79 | 0.1896 | 10.20 | 0.4390 | 3.26 | 20.353 |
| `E3_PGO_SEG` | `Coarse_it0` | 0.0957 | 35.55 | 0.1688 (0.8073) | 18.44 | 0.2038 | 10.79 | 0.3447 | 4.96 | 2.911 |
| `E3_PGO_SEG` | `Fine_it5` | 0.0633 | 36.12 | 0.1481 (0.9094) | 21.60 | 0.1763 | 11.11 | 0.3776 | 4.50 | 6.803 |

*Note*: All 132 configs across `E2`/`E3` and `it0..it5` are full-rank (`obs_dim = 3`, `hrr_rank = 3`). `N_eff` is **strictly a contribution concentration proxy**, not an independent sample count.

### Table 4. Gradient Cancellation & Low-Hessian / High-Gradient Events (`grad_cz >= 25%` & `hess_cz <= 15%`)
- `E2_PGO_WIN` `Coarse_it0`: med cancellation ratio along `v0` = **`0.5915`**, med `max_abs_grad_share_v0` = `0.1257`.
- `E2_PGO_WIN` `Fine_it5`: med cancellation ratio along `v0` = **`0.0327`**, med `max_abs_grad_share_v0` = `0.1403`.
- **14 low-Hessian / high-gradient events** detected across All 11. Key examples:
  - `Seq 04 E2 Coarse_it1 Wall_X cid=29`: `grad_cz = 43.8%` vs `hess_cz = 8.3%` (**`5.28×`**)
  - `Seq 04 E3 Coarse_it1 Wall_X cid=7`: `grad_cz = 46.4%` vs `hess_cz = 13.8%` (**`3.36×`**)
  - `Seq 01 E3 Fine_it5 Wall_X cid=29`: `grad_cz = 44.9%` vs `hess_cz = 5.1%` (**`8.85×`**)
  - `Seq 04 E2 Fine_it5 Wall_Y cid=68`: `grad_cz = 35.6%` vs `hess_cz = 0.6%` (**`64.35×`**)
  - `Seq 04 E3 Fine_it5 Wall_Y cid=1`: `grad_cz = 39.5%` vs `hess_cz = 0.7%` (**`54.70×`**)

### Table 5. Leave-One-Cluster-Out (LOO) & 1-Step Nonlinear Verification (`16,522` clusters, 66 configs)
- **Rank/DegGuard flips**: **Only `1 / 16,522` cluster** changed rank — `Seq 04 E2 Fine_it5 cid=4` (`Ground`, `480` res, `hess_v0_share = 0.28%`), dropping `eig_tm[0]: 42.461 → 0.848 (< 1.0)` (`rank: 3 → 2`, recomputed LOO `0.062 cm` vs NL `0.094 cm`; fixed-subspace artifact explodes to `20.18 cm`).
- **46 cross-window 1-step nonlinear verifications (`Seq 01, 04, 06, 07`)**:
  - `recomputed LOO vs NL`: Pearson **`0.8695`**, Spearman **`0.8165`**, med `|diff| = 1.42 cm`, max `|diff| = 49.96 cm` (`Seq 01 E3 Coarse_it0 cid=0`: lin `18.33 cm` vs NL `68.29 cm`).
  - `fixed LOO vs NL`: Pearson `0.7192`, Spearman `0.6888`, med `|diff| = 1.58 cm`.
- **Cross-agent provenance split (`E2_PGO_WIN` top-10 rows)**:
  - `shared_raw_pts` (`n=78`): `infl_recomp` med `0.72 cm`, p90 `4.23 cm`, max `16.33 cm`.
  - `non_shared_raw_pts` (`n=251`): `infl_recomp` med `0.37 cm`, p90 `1.85 cm`, max **`40.56 cm`** (`Seq 04 Wall_X cid=85`, `n_wins=1`).
- **Within-`E2` multi-window top-10 correlations (`n=125`, non-independent pooled caveat)**:
  - `max_overlap_coeff` vs `infl_recomp`: Pearson `0.1140`, Spearman `0.2601`.
  - `offset_spread_cm` vs `infl_recomp`: Pearson **`0.3862`**, Spearman `0.2113`.
  - `normal_spread_deg` vs `infl_recomp`: Pearson **`0.3072`**, Spearman `0.2356`.

### Table 6. `Seq 04` Root-Cause Comparison (`E2_PGO_WIN` `1.52 cm` vs `E3_PGO_SEG` `33.91 cm`)
| Stage | Cond | `n_wx` | `wx_dom` `cid` (`H_z` / `g_z`) | `acc_dtz` (cm) | `lin_dtz` (cm) | Shared PIDs | Unique PIDs (`|r_GT| med / p90`, cm) |
|---|---|---:|---|---:|---:|---:|---|
| `Coarse_it0` | `E2` | 180 | `cid=85` (90.5% / 37.6%) | `-10.53` | `-6.33` | 180 | 0 (—) |
| `Coarse_it0` | `E3` | 196 | `cid=63` (79.2% / 44.1%) | **`-20.85`** | `-10.55` | 180 | **16 (`2.27 / 11.06`)** |
| `Coarse_it1` | `E2` | 163 | `cid=29` (8.3% / 43.8%) | `-2.82` | `-0.71` | 163 | 0 (—) |
| `Coarse_it1` | `E3` | 179 | **`cid=7` (13.8% / 46.4%)** | **`-36.21`** | `-0.63` | 163 | 16 (`7.93 / 25.59`) |
| `Fine_it5` | `E2` | 52 | `cid=85` (57.9% / 21.6%) | `-0.60` | `-0.44` | **0** | 52 (`11.21 / 19.28`) |
| `Fine_it5` | `E3` | 57 | `cid=7` (90.6% / 16.5%) | `+0.14` | `+0.10` | **0** | 57 (`41.27 / 52.43`) |

---

## 3. Hypotheses `H1–H6` Verdicts
- **H1 (Window overlap creates significant raw LiDAR reuse in the map)**: **지원됨 (Supported)** — `24.33%` pooled (`1.2439×`), `452,547` overlapping plane pairs.
- **H2 (Active optimization residuals duplicate the same SfM PIDs across windows)**: **기각됨 (Refuted)** — `dedup_by_closest_anchor=True` removes cross-window duplicates; `D_pid = 1.00023–1.00422`.
- **H3 (Cross-window shared raw-LiDAR plane pairs dominate active residual pairs)**: **기각됨 (Refuted)** — `Case B cross-win shared` is only `0.0018%` (`it0`) / `0.0021%` (`it5`) of active residual pairs (though `85.17%` / `52.95%` of residuals reside in clusters that contain ≥1 raw-overlapping pair elsewhere).
- **H4 (Higher map-level overlap correlates with worse calibration error or dominance)**: **기각됨 (Refuted)** — `n=11` Pearson with `E2 DT` = `-0.1491` (`Spearman = 0.0182`); with `it0 dom_cluster` = `-0.5396`.
- **H5 (Single physical clusters dominate weak-axis Hessian/Gradient or trigger low-H/high-G hijacks)**: **지원됨 (Supported)** — `dom_cluster` reaches `0.9199` (`Seq 04 it0`) and `0.9575` (`Seq 06 it5`); 14 low-Hessian/high-gradient events detected (`3.4×–64.3×`).
- **H6 (`Seq 04` `E2` vs `E3` divergence is caused by window redundancy)**: **기각됨 (Refuted)** — driven by Coarse `it0` basin shift (`+16` clean `Wall_X` PIDs aligned with biased cluster) followed by `it1` Cauchy hijacking by outlier `cid=7` (`acc_dtz = -36.21 cm`).

## 4. Key Sequence Deep Dives (`Seq 01 / 04 / 06 / 07`)
- **`Seq 01`** (`E2`: `C3 20.05 → DT 7.11 cm`, `E3`: `C3 31.65 → DT 7.37 cm`): Weakest `λ_min` in entire dataset (`2.749` at `it0`, `20.353` at `it5`), `dom_cluster = 0.526`. Largest nonlinear LOO discrepancy (`E3 it0 cid=0` Ground: lin `18.33` vs NL `68.29 cm`). `E3 Fine_it5` shows `Wall_X cid=29` `8.85×` grad/Hess ratio.
- **`Seq 04`** (`E2`: `1.52 cm` vs `E3`: `33.91 cm`): Map has `19.23%` reuse (`4,620` shared pairs), yet `0` active cross-window `Wall_X` pairs at `Coarse_it0`. Single-window `cid=85` dominates `E2` (`91.99%` `H_v0`), while `E3` suffers basin shift from 16 clean new PIDs (`2.27 cm` med `|r_GT|`) + `it1` `cid=7` hijacking (`-36.21 cm`). Also hosts the sole rank flip (`E2 Fine_it5 cid=4`, `0.28%` `H_v0` → `eig_tm[0]: 42.46 → 0.85`).
- **`Seq 06`** (`E2`: `1.75 cm`, `E3`: `1.73 cm`): Highest `Fine_it5` cluster dominance (`0.9575`), yet `λ_min = 776.3` is huge and benign — demonstrating high dominance alone does NOT cause failure when correspondence bias is low.
- **`Seq 07`** (`E2`: `3.02 cm`, `E3`: `3.02 cm`): Balanced multi-cluster urban geometry (`dom_cluster = 0.214 / 0.264`, `λ_min = 244.8 / 1244.9`, max LOO `5.4 cm`).

## 5. Epistemic Classification of the 13 Core Questions
1. **맵 수준 원시 LiDAR 재사용량?** — `24.33%` (`1.2439×`, max 3 windows/scan). `[실험에서 측정된 결과]`
2. **실제 solver residual에서 동일 SfM PID가 중복되는가?** — 거의 중복되지 않음(`D_pid = 1.00023–1.00422`). `[코드에서 확인된 사실 + 실험에서 측정된 결과]`
3. **`dedup_by_closest_anchor` 이후에도 cross-segment 중복이 남는가?** — `it0` `0.422%`, `it5` `0.023%` 잔존. `[실험에서 측정된 결과]`
4. **`E3_PGO_SEG`는 완전 비중복 대조군인가?** — 아니오, `query_plane_reuse = 1.0234×` (`it0`) / `1.0163×` (`it5`). `[코드에서 확인된 사실 + 실험에서 측정된 결과]`
5. **Cross-window shared raw LiDAR가 residual pair를 지배하는가?** — 아니오, `0.0018%–0.0021%`. `[실험에서 측정된 결과]`
6. **Raw 포인트 공유 평면 쌍의 기하 일관성은?** — 매우 높음(`ang med 1.645°`, `offset med 0.81 cm`). `[실험에서 측정된 결과]`
7. **비공유 전이 연결 클러스터 쌍의 기하 일관성은?** — 크게 벌어짐(`offset med 44.59 cm`, `p90 320.66 cm`). `[실험에서 측정된 결과]`
8. **`N_eff`가 독립 표본 수인가?** — 아니오, 방향별 기여 집중도 프록시에 불과함. `[수학적으로 확인된 성질]`
9. **Fine-stage 그룹별 Schur 보수를 합산할 수 있는가?** — 불가능하며 전체 시스템 Schur만 사용함(additivity err `2.41e-15`). `[수학적으로 확인된 성질]`
10. **단일 클러스터 제거로 DegGuard 랭크가 뒤집힐 수 있는가?** — `1/16,522` (`Seq 04 E2 Fine_it5 cid=4`)에서 실제로 발생. `[실험에서 측정된 결과]`
11. **선형 LOO가 1-step 비선형 영향을 예측하는가?** — 강한 순위 상관(`Pearson 0.8695`, `Spearman 0.8165`)이나, `Seq 01` 같은 강비선형 구간에서 최대 `49.96 cm` 괴리 발생. `[실험에서 측정된 결과]`
12. **`Seq 04` `E2 vs E3` 차이는 중복 때문인가?** — 아니오, `it0` 신규 clean PID 추가에 따른 basin shift와 `it1` `cid=7` Cauchy hijacking 때문으로 판단됨. `[원인에 대한 추론]`
13. **Coarse 단계 이상치 `Wall_X` correspondence를 개선하면 `Seq 04`/`Seq 01`이 안정화되는가?** — 본 진단에서는 미구현; `EXP-108`에서 별도 검증 필요. `[추가 검증이 필요한 가설]`

## 6. Figures
- `figures/fig1_shared_lidar_observation.{png,pdf}` — Active `Seq 04` `Wall_Y cid=5` cross-window provenance (`owner 3 shared = 0`, fallback: `0` active `Wall_X` pairs) vs All-11 map-level raw-point reuse (`24.33%`).
- `figures/fig2_info_grad_loo_influence.{png,pdf}` — Per-cluster Hessian share vs Gradient |share| along `v0` across `Seq 01, 04, 06, 07` (`Coarse_it0` & `Fine_it5`), marker size = LOO recomputed `|Δt|`, rank-flip `c4` circled.
- `figures/fig3_seq04_e2_e3_mechanism.{png,pdf}` — `Seq 04` `E2` vs `E3` signed `t_z` trajectory, `Wall_X` `|r_GT|` split (`16` new clean PIDs `2.27 cm`), low-Hessian/high-gradient `cid=7`/`cid=29` hijacking, and BEV landmark locations.
