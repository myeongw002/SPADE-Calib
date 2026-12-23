# SPADE-EXP-099: Structural Bias Diagnosis via Landmark Re-triangulation and Plane Correspondence Audit

- **Date**: 2026-12-23
- **Base commit**: `4a43a99` (branch `feat/cmsc-multiscale-07`)
- **Dataset**: KITTI Odometry Camera2 (`Seq 04` primary failure, `Seq 06` normal control), `GLIM64 batch64_times`, `times.txt + 1s`, `N3_METRIC_RELATIVE`, default D1 DegGuard (`c_scale = f_scale = 0.10 m`).
- **Camera model**: Both Seq 04 and Seq 06 use rectified `PINHOLE` (`model_id=1`, zero distortion, `1226x370`, `fx=fy=707.0912, cx=601.8873, cy=183.1104`).
- **Scope**: Strictly read-only root-cause diagnosis. No solver, threshold, DegGuard, DT, BIC, or scale segmentation code was modified.
- **Normal orientation convention**: Every `Wall_X` plane normal is oriented so `(R_GT @ N_p)[2] >= 0` (`n_normal_flipped`: Seq 04 `0/122`, Seq 06 `93/327`). Residual is `r_i = N_p^T (R_X^T (P_c - t_X) - C_p)`. Thus `r < 0` means the SfM point is closer in Camera Z (more negative `Z_c` behind anchor) than the LiDAR plane, and `J_tz = -(R_X @ N_p)[2] < 0`, driving `dt_z < 0`.

---

## Verification & Sanity Checks

- **Seq 04 `Coarse_it0` reproduction** `[실험 결과]`: `s_ref=31.440926`, `K=1`, `n_win=2`, `Total=1,752` (`Ground=890`, `Wall_X=122`, `Wall_Y=740`), `GndPre tz=+17.10 cm`, `C0 dtz=-56.43 cm -> tz=-39.33 cm`, `C3=41.84 cm (tz=-38.60 cm, deg=False)`.
- **`P_c` round-trip check** `[코드에서 확인된 사실]`: `max |s_ref * alpha_k * (R_cw_raw @ X_raw + t_cw_raw) - P_c| = 3.73e-14 m` (04), `6.04e-14 m` (06).
- **2D track completeness** `[실험 결과]`: `track_len_mismatch = 0`, `obs_has_gt = 1521/1521` (04) and `3355/3355` (06), 0 dropped observations.
- **Agent A vs Agent B cross-validation** `[실험 결과]`: `449/449` rows match identically (`max |r_GT - r_P0| = 4.998e-7 m`, CSV rounding precision).
- **GT Camera2 frame-index alignment** (frame-shift test, median reproj px on 60 tracks) `[실험 결과]`:
  - Seq 04: `-2=1.572`, `-1=0.948`, **`0=0.339`**, `+1=0.923`, `+2=1.590`
  - Seq 06: `-2=1.556`, `-1=1.148`, **`0=0.603`**, `+1=1.101`, `+2=1.868`
- **Algebraic decomposition identity** `[수학적 성질]`: `max |r_P0 + delta_r_retri + delta_r_pose - r_P2| = 1.39e-17 m` (04), `1.11e-16 m` (06).
- **Unit tests** (`tests/test_exp099_retriangulation.py`): `4/4 PASS`.

---

## Table 1 — Correspondence Inventory & Full GT Residuals

| Metric | Seq 04 (Failure) | Seq 06 (Control) |
|---|---:|---:|
| `Coarse_it0` Total / G / `Wall_X` / `Wall_Y` | 1,752 / 890 / **122** / 740 | 10,162 / 7,935 / **327** / 1,900 |
| Unique `Wall_X` `point3D_id` / `(win, pid)` | 122 / 122 | 327 / 327 |
| Unique `Wall_X` `(win, plane)` / `voxel_id` | **6 / 6** | 22 / 22 |
| Physical plane clusters (within-win / cross-win) | **2 / 2** | 17 / 17 |
| Windows containing `Wall_X` | **1 / 2** (`w0_af65`: 122, `w1_af195`: 0) | 7 / 7 |
| Dominant cluster share | **Cluster 0: 120/122 (98.4%), `g_tz` 98.9%** | Distributed across 17 clusters |
| Observation frames vs anchor | **`obs_fid ∈ [0, 35]`, anchor=`65` (100% behind)** | Mostly behind (`282/327`), 17 ahead |
| `r_GndPre` med / mean / MAD / RMSE (cm) | `-56.11` / `-57.08` / `7.59` / `57.63` (100% neg) | `-27.86` / `-18.90` / `16.02` / `48.34` (88.7% neg) |
| `r_[R_GT, t_GndPre]` med / mean / MAD (cm) | `-52.58` / `-53.27` / `8.54` (100% neg) | `-28.60` / `-20.04` / `16.64` (89.0% neg) |
| **`r_GT` (full `X_GT`) med / mean / MAD / RMSE (cm)** | **`-35.57` / `-36.24` / `8.36` / `37.13` (100% neg)** | **`-2.00` / `+5.78` / `15.36` / `43.93` (60.9% neg)** |
| `r_GT` cluster medians (cm) | `-50.46` (n=2 clusters: Cl0 `-35.45`, Cl1 `-65.48`) | `-0.15` (n=17 clusters) |
| `inside_hull` (`r <= 2.0 m`) count & med `r_GT` | **120/122 (`-35.45 cm`, abs `35.45 cm`)** | 257/327 (`-3.11 cm`, abs `6.98 cm`) |
| `outside_hull` (`r <= 2.0 m`) count & med `r_GT` | 2/122 (`-65.48 cm`, `w0_p452`) | 70/327 (`+12.88 cm`, abs `28.55 cm`, RMSE `89.92 cm`) |
| Context: `Ground` / `Wall_Y` `r_GT` med (cm) | `-0.38` / **`+16.97` (96.1% pos)** | `+3.48` / `-2.21` |

*Plane support provenance*: BALM2 CLI does not export per-voxel inlier point IDs; support was reconstructed read-only from each window's BALM2-posed raw `.bin` scans within `|n·(p-c)| <= max(3*th, 0.12 m)` and Euclidean radius `<= 2.0 m` (sensitivity `<= 2.5 m` gave identical Seq 04 results).

---

## Table 2 — Multi-view Re-triangulation (`P0 / P1 / P2`) & Algebraic Decomposition

All landmarks passed cheirality and conditioning (`122/122 OK` on Seq 04, `327/327 OK` on Seq 06; 0 failures). Identical results under `soft_l1` (`f_scale=2.0 px`).

| Metric | Seq 04 (`n=122`, med / mean / MAD / RMSE) | Seq 06 (`n=327`, med / mean / MAD / RMSE) |
|---|---|---|
| `r_P0` (original metric SfM) | `-35.57` / `-36.24` / `5.64` / `37.13` cm | `-2.00` / `+5.78` / `10.36` / `43.93` cm |
| `r_P1` (PyCOLMAP re-tri) | `-35.57` / `-36.24` / `5.64` / `37.13` cm | `-2.00` / `+5.78` / `10.36` / `43.93` cm |
| **`r_P2` (GT Camera2 re-tri)** | **`-24.55`** / `-23.54` / `5.64` / `25.24` cm (`98.4% < 0`) | `-7.24` / `-0.02` / `8.98` / `58.98` cm (`73.1% < 0`) |
| `delta_r_retri = r_P1 - r_P0` | **`0.00`** / `0.00` / `0.00` / `0.00` cm | `0.00` / `0.00` / `0.00` / `0.00` cm |
| `delta_r_pose = r_P2 - r_P1` | **`+11.15`** / `+12.70` / `3.67` / `13.86` cm (`0% < 0`) | `-7.44` / `-5.80` / `4.61` / `47.20` cm |
| `||P1 - P0||` / `||P2 - P1||` (med) | `0.0000 m` / **`0.4156 m`** | `0.0000 m` / `0.2201 m` |
| `reproj_med_px` (`P1` / `P2`) | `0.131 px` / `0.372 px` | `0.241 px` / `0.805 px` |
| `max_parallax_deg` (`P1` / `P2`) | `14.30°` / `14.31°` | `16.78°` / `16.78°` |

### Additional Raw-Scan & Zero-Lever-Arm Check (Seq 04 Cluster 0, `n=120`)

Because `obs_fid ∈ [0, 35]` and `anchor_frame = 65` (42–90 m lever arm), we directly compared raw LiDAR scan `000027.bin` transformed into `L_65` via GT vs GLIM64, AND compared `P2` vs `scan27` directly in `L_27` (**zero lever arm**):

- **In `L_65` (`Cluster 0` medians)**:
  - `P0 orig SfM`: `X_L = -25.478 m`
  - `P2 GT Cam2 re-tri`: `X_L = -25.371 m` (**`+10.7 cm`** PyCOLMAP pose/scale drift over 42–90 m lever arm)
  - `scan27 → L_65 via GT`: `X_L = -25.175 m` (`p10/p90 = [-25.279, -25.145] m`; **`+19.5 cm`** remaining `P2` vs GT LiDAR offset)
  - `BALM2 plane`: `X_L = -25.108 m` (**`+6.7 cm`** GLIM64/BALM2 drift vs GT; raw `scan27 → L_65 via GLIM` is `-25.080 m`, `+9.5 cm`!)
  - Local GLIM64 vs GT LiDAR relative pose drift `f=27→65`: `dt_L = [+11.16, -33.83, -35.73] cm`, `|dt| = 50.46 cm`, `dR = 0.386°`.
- **Directly in `L_27` (zero lever arm)**:
  - `scan27 wall X_L27 med = +28.208 m` (`p10/p90 = [+28.169, +28.244] m`).
  - `P2 Cluster 0 X_L27 med = +28.016 m` (**`-19.2 cm`** — persists even with zero lever arm!).
  - **Height profile (`Z_L27`)**: `[-1.8, -1.0)` `-22.8 cm` (n=33), `[-1.0, -0.3)` `-20.0 cm` (n=48), `[-0.3, +0.5)` `-15.3 cm` (n=25), `[+0.5, +1.5)` `-16.4 cm` (n=12).
  - **Lateral profile (`Y_L` in `L_65`)**: `[15.5, 16.5)` **`-17.3 cm`** (n=44), `[16.5, 17.5)` `-19.9 cm` (n=39), `[17.5, 18.5)` `-23.8 cm` (n=18), `[18.5, 20.0)` **`-26.3 cm`** (n=19) — a **`~9 cm` lateral tilt across `4.5 m` (`~1.1°`)**.

---

## Table 3 — Diagnostic Multi-view Ray–Plane Verification (Held-Out / LOO)

| Metric | Seq 04 (`n=122`) | Seq 06 (`n=327`) |
|---|---:|---:|
| Ray–plane intersection OK | `122/122` (`ref_is_anchor=0`) | `327/327` (`ref_is_anchor=20`) |
| `e_SfM_P2_other` / `e_SfM_P2_loo_med` (px) | `0.371` / `0.453` | `0.718` / `0.894` |
| `e_Plane_XGT_other` (px) | `1.366` | `2.160` |
| Oracle `delta_e` (`e_Plane_XGT - e_SfM_P2_loo`) vs `|r_P2|` | `ρ=+0.519`, `AUC(>0.25)=0.787`, `AUC(>0.35)=0.657` | `ρ=+0.689`, `AUC(>0.25)=0.860`, `AUC(>0.35)=0.857` |
| `e_SfM_P0_col_other` (px, GT-free) | `0.127` | `0.243` |
| `e_Plane_XGndPre_other` (px, GT-free) | `3.056` | **`3.958`** *(worse on control!)* |
| GT-free `delta_e_gtfree` med (`>2 px` / `>5 px`) | `+2.968 px` (`77.0%` / `0.0%`) | **`+3.538 px`** (`69.1%` / **`35.5%`**) |
| GT-free `delta_e_gtfree` vs `|r_P0|` | `ρ=+0.130 (p=0.153)`, `AUC(>0.35)=0.532` | `ρ=+0.026 (p=0.638)`, `AUC(>0.35)=0.553` |

---

## Table 4 — `Coarse_it0` Translation Update Impact (Replacing ONLY `Wall_X`)

| Seq | Start | Condition | `n_WX` | `obs_dim` | `eig0_htt` | `dt_z (cm)` | `final_tz_err (cm)` | `final_t_err (cm)` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **04** | `from_X_GT` | `P0_full` / `P0_common` | 122 | 3 | 10.28 | `-36.10` | `-36.10` | `39.74` |
| **04** | `from_X_GT` | `P1_common` | 122 | 3 | 10.28 | `-36.10` | `-36.10` | `39.74` |
| **04** | `from_X_GT` | **`P2_common`** | 122 | 3 | 25.96 | **`-24.02`** | **`-24.02`** | **`29.24`** |
| **04** | `from_X_GT` | `NO_WallX` | 0 | **2** | 0.45 | `+0.01` | `+0.01` | `16.80` |
| **04** | `from_X_GndPre` (`+17.10`) | `P0_full` / `P0_common` | 122 | 3 | 4.69 | `-56.43` | `-39.33` | `42.69` |
| **04** | `from_X_GndPre` (`+17.10`) | `P1_common` | 122 | 3 | 4.69 | `-56.43` | `-39.33` | `42.69` |
| **04** | `from_X_GndPre` (`+17.10`) | **`P2_common`** | 122 | 3 | 7.51 | **`-44.52`** | **`-27.42`** | **`32.11`** |
| **04** | `from_X_GndPre` (`+17.10`) | `NO_WallX` | 0 | **2** | 0.88 | `-0.10` | `+17.00` | `24.15` |
| **06** | `from_X_GT` | `P0_full` / `P1_common` | 327 | 3 | 171.77 | `-3.08` | `-3.08` | `5.33` |
| **06** | `from_X_GT` | `P2_common` | 327 | 3 | 154.55 | `-7.09` | `-7.09` | `8.28` |
| **06** | `from_X_GT` | `NO_WallX` | 0 | 3 | 9.82 | `-1.19` | `-1.19` | `4.57` |
| **06** | `from_X_GndPre` (`+27.58`) | `P0_full` / `P1_common` | 327 | 3 | 56.87 | `-29.19` | `-1.61` | `5.75` |
| **06** | `from_X_GndPre` (`+27.58`) | `P2_common` | 327 | 3 | 45.62 | `-33.07` | `-5.50` | `7.76` |
| **06** | `from_X_GndPre` (`+27.58`) | `NO_WallX` | 0 | 3 | 5.82 | `-21.21` | `+6.36` | `8.54` |

---

## Answers to All 11 Questions (Section 9)

1. **Seq 04 `Wall_X` 122개 대응은 실제로 몇 개의 독립적인 Landmark 및 물리적 구조물로 구성되는가?**
   - `[실험 결과]` Unique `point3D_id`는 **122개**로 모두 고유하지만, LiDAR 평면은 **6개 voxel(`w0_p104, p256, p307, p308, p375, p452`)**, 물리적 평면 클러스터는 **단 2개**(`w0_p104..p375` 묶음 = Cluster 0, `w0_p452` = Cluster 1)이며 **Window 0 (`anchor=65`)에만 100% 집중**되어 있다(`w1_af195`는 0개). 그중 **Cluster 0 하나가 120/122(98.4%), Z-gradient의 98.9%**를 점유하므로 독립적인 기하 구조물 수는 사실상 **1개**이다.

2. **해당 대응은 실제 이미지와 LiDAR에서 어떤 물체인가?**
   - `[실험 결과]` (`fig1` Camera2 `f=27`, `f=31` RGB 오버레이 육안 확인) 도로 좌측(`u≈80–240 px` @ `f=27`, `u≈0–130 px` @ `f=31`)에 위치한 **단일 주택의 정면/측면 흰색 박공벽(gable facade)**과 그 **앞쪽을 가리는 낮은 관목/생울타리/담장(hedge & reddish-brown fence)** 및 나무 그림자 영역이다. 동적 차량(중앙 차선의 흰색 승합차, `u≈600`)과는 완전히 무관하다. Cluster 1(`w0_p452`, 마젠타)은 같은 주택의 상부 박공·지붕선 가장자리이다.

3. **완전한 GT Extrinsic에서 실제 `Wall_X` signed bias는 정확히 얼마인가?**
   - `[실험 결과]` Seq 04 `Wall_X` (`n=122`, `(R_GT @ N_p)_z >= 0` 기준): **`med = -35.57 cm`**, `mean = -36.24 cm`, `MAD = 8.36 cm`, `RMSE = 37.13 cm`, **`122/122 (100%)` 음수**. (Cluster 0 단독: `-35.45 cm`, Cluster 1: `-65.48 cm`; 대조군 Seq 06: `med = -2.00 cm`, Cluster med `-0.15 cm`.) 초기 회전 오차(`1.242°`) 제거 기여는 `-56.11 → -52.58 cm`로 ~3.5 cm에 불과하다.

4. **깊이, triangulation angle, track length, epipole 근접도 중 어떤 요소가 오차와 관련되는가?**
   - `[실험 결과]` Seq 04에서는 120/122가 좁은 구간(`Z_c ≈ -25.83 m`, `[-25.92, -25.77]`)에 밀집한 **유사-반복(pseudo-replication)** 구조이므로 `Z_c`(`ρ=+0.764`), `epipole_angle`(`ρ=+0.708`), `grazing`(`ρ=+0.584`)의 상관은 **2개 클러스터(특히 2점짜리 Outlier `p452` at `Z_c=-12.1 m`) 및 단일 벽면 내 시야각 기울기**에 강하게 지배된다. `max_triang_deg`, `track_len`, `eff_baseline_m`, `sfm_n_plane_angle`은 무상관(`|ρ| < 0.09`).
   - 반면 17개 클러스터를 가진 대조군 **Seq 06**에서는 `dist_to_hull_2d`(`|r_GT|` `ρ=+0.509`, `r=+0.577`)가 압도적 1위이며, `range_m`(`ρ=+0.458`), `Z_c`(`ρ=-0.412`), `max_triang_deg`(`ρ=-0.271`) 순이다.

5. **동일한 PyCOLMAP Pose로 다시 삼각측량하면 기존 Landmark와 얼마나 달라지는가?**
   - `[실험 결과]` **`0.0000 m`** (`||P1 - P0|| = 0.0000`, `delta_r_retri = 0.0000 cm`, Seq 04/06 동일). PyCOLMAP에 저장된 3D Landmark는 고정 포즈 하의 다중시점 삼각측량 최적해와 이미 완전히 일치한다.

6. **GT Camera Pose로 삼각측량하면 약 35~39 cm의 구조적 편향이 감소하는가?**
   - `[실험 결과]` **부분적으로만 감소한다.** `r_P0 = -35.57 cm` → **`r_P2 = -24.55 cm`** (`delta_r_pose = +11.15 cm`, **`31.3%` 감소**, **`68.7%` 잔존**, `120/122 = 98.4%` 여전히 음수). `soft_l1` 로버스트 재삼각측량에서도 동일(`-24.56 cm`). 이는 `obs_fid=[0,35]`와 `anchor_frame=65` 사이의 **42–90 m lever arm**을 타고 증폭된 PyCOLMAP 상대 포즈/국소 스케일 드리프트(`lag_10` `+0.58%`, `|dt|=0.22–0.56 m`)가 약 11 cm를 기여했음을 뜻한다.

7. **`P2`에서도 남는 오차는 얼마이며 Plane support 외부 대응이나 특정 구조물에 집중되는가?**
   - `[실험 결과]` **`r_P2 = -24.55 cm`** (Cluster 0 전 평면에서 `-19.2` ~ `-36.0 cm`로 균일하게 음수). **Plane support 외부 확장이 원인이 아니다** — Cluster 0 `120/120` 전부가 2D convex hull **내부**(`dist_to_hull_2d = 0.0`, 면적 `8.2–10.2 m²`)에 있다.
   - 추가 raw LiDAR 대조(`[실험 결과]`)에서 **`r_P2`의 잔차(-24.55 cm)가 추가로 두 성분으로 분해된다**:
     1. **GLIM64/BALM2 누적 오도메트리 드리프트(`f=27→65`)**: `scan27→L_65`를 GT로 옮기면 `-25.175 m`, GLIM으로 옮기면 `-25.080 m` (`+9.5 cm`), BALM2 평면은 **`-25.108 m`** (**`+6.7 cm`** 오프셋; `f=27→65` `GLIM-GT dt_L = [+11.16, -33.83, -35.73] cm`).
     2. **Zero lever arm(`L_27`)에서도 남는 `P2` vs raw `scan27` 오프셋**: `L_27` 직접 비교 시에도 `P2 = +28.016 m` vs `scan27 = +28.208 m` (**`-19.2 cm`**), 측면 `Y_L`에 따라 `-17.3 cm → -26.3 cm`로 기울어져 있다(`~1.1°` / `4.5 m`).

8. **Multi-view 재투영을 사용하여 잘못된 Plane 대응을 GT 없이 식별할 가능성이 있는가?**
   - `[실험 결과]` **Oracle 포즈에서는 유망하나, `Coarse_it0` 시점의 단순 GT-free 적용은 실패한다.** Oracle `delta_e = e_Plane_XGT - e_SfM_P2_loo`는 `|r_P2|`와 강한 상관(`AUC(>0.25) = 0.787` [04], `0.860` [06])을 보이지만, `X_GndPre`를 사용한 GT-free `delta_e_gtfree`는 `X_GndPre` 자체 오차(`64 cm` [06] vs `24 cm` [04])에 압도되어 정상 대조군 Seq 06(`med=+3.54 px, 35.5% > 5 px`)이 실패 사례 Seq 04(`med=+2.97 px, 0% > 5 px`)보다 더 나쁘게 나온다(`AUC(>0.35) = 0.532 / 0.553`).

9. **`Wall_X` Landmark 교체가 실제 최초 Coarse의 잘못된 Camera Z 업데이트를 감소시키는가?**
   - `[실험 결과]` **그렇지만 일부에 그친다.** `P0 → P2` 교체만으로 `Coarse_it0 dt_z`는 `from_X_GT`에서 **`-36.10 → -24.02 cm`** (`+12.08 cm` 개선), `from_X_GndPre`에서 **`-56.43 → -44.52 cm`** (`+11.91 cm` 개선, 최종 `tz_err -39.33 → -27.42 cm`)로 줄어든다. 반면 `Wall_X` 자체를 제거(`NO_WallX`)하면 Seq 04는 `obs_dim=2` (`eig0_htt=0.45 / 0.88`, `dt_z ≈ 0 cm`)로 **즉시 퇴화 판정**되며(Seq 06은 `obs_dim=3`, `eig0_htt=9.82 / 5.82` 유지), **`Wall_X` 단일 클러스터가 Z 업데이트 전체를 독점적으로 끌어내렸음**이 입증되었다.

10. **현재 가장 유력한 원인은 무엇인가? (복합 원인 분해)**
    - **단일 원인이 아니라 3가지 성분의 동방향 중첩 + 극단적 단일 구조물 집중(관측 다양성 붕괴)**이다:
      1. `[실험 결과]` **PyCOLMAP 상대 포즈/국소 스케일 드리프트 × 42–90 m lever arm**: **`~11 cm` (~31%)** (`P1→P2`).
      2. `[실험 결과]` **GLIM64/BALM2 윈도우 내부 오도메트리 드리프트(`f=27→65`)**: **`~7 cm` (~19%)** (BALM2 `-25.108` vs GT `scan27→L_65` `-25.175 m`).
      3. `[실험 결과]` **Zero lever arm(`L_27`)에서도 잔존하는 `P2` vs raw `scan27` 오프셋**: **`~19 cm` (~50%)** (`+28.016` vs `+28.208 m`, `Y_L` 방향 `~1.1°` 기울기, 하단부 `-22.8 cm` vs 중단부 `-15.3 cm`).
      - `[원인에 대한 추론]` / `[미검증 가설]` 이 마지막 ~19 cm 성분은 (a) 흰색 주택 벽면 앞쪽의 관목·울타리·창틀/처마 등 카메라 특징점이 LiDAR 평면보다 카메라 쪽에 위치할 가능성, (b) 약 `0.5–1°` 수준의 잔여 KITTI GT(`04.txt`/OXTS) 포즈·캘리브레이션·내부파라미터 오차(측면 `Y_L` 기울기 `1.1°`와 부합), 또는 두 요인의 결합일 가능성이 있다. **현 데이터만으로는 (a)와 (b)를 완전히 분리 식별할 수 없다.**
      - `[실험 결과]` **결정적 증폭 구조**: 위 3가지 오차가 합쳐진 `~-36 cm` 편향이 Seq 06처럼 17개 클러스터·7개 윈도우에서 상쇄되지 않고, **Seq 04에서는 100% 단일 주택 벽면(Cluster 0, 120/122)과 단일 윈도우(`anchor=65` 뒤쪽 `Z_c=-25.8 m`)**에 집중되면서 `H_tt` eigenvalue `4.69 > 1.0`을 통과해 전체 Z축을 `-39.3 cm`로 끌고 갔다. (Plane support 외부 확장은 원인이 **아님**: 120/122 내부.)

11. **다음 단계에서 가장 먼저 구현할 가치가 있는 GT-free 개선 방법 한 가지는 무엇인가?**
    - **권고 (1건, 구현은 보류)**: **물리적 클러스터/윈도우 다양성 기반의 축별 관측성 게이트(Cluster-Aware / Diversity-Weighted Surface Observability Guard)**.
    - **근거**: `[실험 결과]` Seq 04에서 `eigvals_htt[0] = 4.69`는 **120개 중복 표본이 모두 단 1개의 물리적 주택 벽면(`w0`, `anchor=65`에서 30–65프레임 뒤쪽)에 쏠린 결과**였고, 어떤 단일 구조물이나 단일 윈도우가 한 방향 정보량의 ~99%를 독점하면 수십 cm의 구조적 편향(포즈/GLIM/전경 식생/GT 오차 중 무엇이든)이 그대로 외삽 오차로 전이된다.
    - `[수학적 성질]` 개별 Correspondence 개수 기반 `H_tt`가 아니라 **물리적 평면 클러스터 단위(또는 윈도우 단위) 대표 제약의 수·분산**으로 해당 축(예: Camera Z / `Wall_X`)의 업데이트 허용 여부를 판단(예: `n_physical_clusters < 2` 또는 최대 클러스터 정보 기여율 과다 시 해당 축 업데이트 보류 → DT 6-DoF에 위임)하면, GT 없이도 단일 편향 구조물의 과신을 원천 차단할 수 있다. *(단, 이번 작업에서는 threshold 탐색 및 구현을 수행하지 않고 제안만 기록함.)*
    - *보조 참고*: `[실험 결과]` `obs_fid=[0,35]` vs `anchor=65`의 42–90 m lever arm이 PyCOLMAP(`+11 cm`) 및 GLIM64(`+7 cm`) 드리프트를 동시에 키웠으므로, 향후 **관측 시점에 가까운 앵커(per-local-anchor) 매칭**은 별도 후속 실험으로 분리 검증할 가치가 있다.

---

## Figures

- [fig1_seq04_wallx_correspondences.png](file:///home/myungw00/PROJECT/SPADE-Calib/results/wallx_structural_bias_20261223/figures/fig1_seq04_wallx_correspondences.png) ([PDF](file:///home/myungw00/PROJECT/SPADE-Calib/results/wallx_structural_bias_20261223/figures/fig1_seq04_wallx_correspondences.pdf))
- [fig2_depth_triang_vs_gt_residual.png](file:///home/myungw00/PROJECT/SPADE-Calib/results/wallx_structural_bias_20261223/figures/fig2_depth_triang_vs_gt_residual.png) ([PDF](file:///home/myungw00/PROJECT/SPADE-Calib/results/wallx_structural_bias_20261223/figures/fig2_depth_triang_vs_gt_residual.pdf))
- [fig3_retriangulation_p0_p1_p2.png](file:///home/myungw00/PROJECT/SPADE-Calib/results/wallx_structural_bias_20261223/figures/fig3_retriangulation_p0_p1_p2.png) ([PDF](file:///home/myungw00/PROJECT/SPADE-Calib/results/wallx_structural_bias_20261223/figures/fig3_retriangulation_p0_p1_p2.pdf))
