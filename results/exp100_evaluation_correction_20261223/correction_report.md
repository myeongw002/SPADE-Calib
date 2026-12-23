# SPADE-EXP-100 Evaluation Audit & Correction Report (Part A)

- **Date**: 2026-12-23
- **Scope**: Read-only evaluation audit of EXP-100 camera-pose RPE and held-out reprojection metrics. Zero triangulation or calibration re-runs; original files in `results/lidar_guided_sfm_reconstruction_20261223/` were **not** modified.
- **Script**: [correct_exp100_eval.py](file:///home/myungw00/PROJECT/SPADE-Calib/scripts/experiments/correct_exp100_eval.py)
- **Outputs**:
  - [corrected_camera_pose_quality.csv](file:///home/myungw00/PROJECT/SPADE-Calib/results/exp100_evaluation_correction_20261223/corrected_camera_pose_quality.csv) (`56` rows: 2 seq × 4 lags × 7 conditions)
  - [corrected_heldout_reprojection.csv](file:///home/myungw00/PROJECT/SPADE-Calib/results/exp100_evaluation_correction_20261223/corrected_heldout_reprojection.csv) (`14` rows: 2 seq × 7 conditions)

---

## 1. Code Path Audit (A-1)

### 1.1 `P0` / `P0R` Single Global Scale Bug in RPE
In [analyze_exp100_pose_and_tri.py](file:///home/myungw00/PROJECT/SPADE-Calib/scripts/experiments/analyze_exp100_pose_and_tri.py):
- **Line 363**: `s_ref = float(meta["s_ref"])` (`31.440926` on Seq 04; `41.616077` on Seq 06).
- **Line 389**: `R_p0_global, t_p0_global = build_camera_trajectory_p0(col_R_raw, col_t_raw, s_ref)` — scales the entire sequence by a **single global `s_ref`**, ignoring per-segment multipliers `alpha_k_per_seg` (`[1.000146]` on Seq 04; `[1.549664, 1.018883, 0.988517, 0.801972]` on Seq 06, corresponding to per-segment scales `[64.4909, 42.4019, 41.1382, 33.3749]`).
- **Lines 427–428**: `traj_map` assigns `(R_p0_global, t_p0_global)` to both `"P0"` and `"P0R"`.
- **Lines 445–446**: `rpe = compute_rpe_metrics(R_est, t_est, gt_R, gt_t, col_reg, lags=(1, 10, 30, 60))` evaluates that single-scale `P0_Global` trajectory across all frame pairs, including cross-segment pairs.
- **What was NOT affected by the `s_ref` bug**: Lines 407–411 construct per-window `R_p0_win_list, t_p0_win_list` using `win_{wi}_scale_used` (verified to equal `s_ref * alpha_k[seg[anchor]]` to `< 1e-9` for every window on both sequences). Anchor-relative error (lines 454–455), held-out reprojection (lines 475–476), and full-window `P0R` re-triangulation (lines 560–593) all used `R_p0_win_list, t_p0_win_list`.
- **Trajectory cache check**: Both `seq_04_recon.npz` and `seq_06_recon.npz` already store `R_cw_P1..P5` and `t_cw_P1..P5` with shapes `(N, 3, 3)` and `(N, 3)`.

### 1.2 Exact Reproduction Check of Original `P0_Global`
Running `compute_rpe_metrics` on `(R_p0_global, t_p0_global)` over all registered pairs reproduces [camera_pose_quality.csv](file:///home/myungw00/PROJECT/SPADE-Calib/results/lidar_guided_sfm_reconstruction_20261223/camera_pose_quality.csv) to **`0.00e+00`** across all sequences and lags:
- **Seq 04**: `lag1 = 0.011123 m`, `lag10 = 0.103936 m`, `lag30 = 0.295101 m`, `lag60 = 0.443842 m` (exact match).
- **Seq 06**: `lag1 = 0.246339 m`, `lag10 = 2.456157 m`, `lag30 = 7.288617 m`, `lag60 = 14.450761 m` (exact match).

### 1.3 Held-out Reprojection Audit (`P0` Leakage & Pairing)
In [analyze_exp100_pose_and_tri.py](file:///home/myungw00/PROJECT/SPADE-Calib/scripts/experiments/analyze_exp100_pose_and_tri.py):
- **Deterministic & identical pairing**: `select_held_out_landmarks` (lines 204–292) is called once per sequence (line 437) and returns exactly `held_n_eval = 500` unique landmarks (`n_obs >= 5`, sorted via `mergesort`, holding out `mid = len(fids) // 2`):
  - **Seq 04**: `500` unique pids (`110` `Wall_X` + `390` uniform window fill; `per_win = [305, 195]`).
  - **Seq 06**: `500` unique pids (`per_win = [71, 71, 71, 71, 71, 71, 74]`).
  - Line 477 passes the exact same `held_items` `(pid, held_fid, held_uv, rem_fids, rem_uv)` to `eval_held_out_reproj` across `P0, P0R, P1..P5`.
- **Direct 3D point leakage in `P0`**: Line 477 sets `is_p0_orig=(cond == "P0")`. When `True` (lines 311–315), `eval_held_out_reproj` projects the original PyCOLMAP BA 3D point `win_{wi}_sfm_c[pt_local_idx]`, which was optimized using **all** 2D observations including `(held_fid, held_uv)`. When `False` (`P0R, P1..P5`, lines 316–327), it re-triangulates strictly from `rem_fids, rem_uv`.
- **Indirect BA pose exposure note**: `P0R` and `P1` remove direct 3D point leakage, though their camera rotations/directions still come from the PyCOLMAP BA solution that included the held-out 2D observation in the track graph (negligible per-point leverage). `P2..P5` use LiDAR/GT camera poses with zero BA exposure on either pose or 3D point.

### 1.4 Additional Outlier Observation (RMSE vs Median)
- **Seq 04** contains one catastrophic PyCOLMAP registered pose outlier at frame `102`: `101→102` has `t_err = 294.64 m`, `r_err = 121.97°`; `102→103` has `t_err = 292.29 m`, `r_err = 121.96°` (while `p99` at `lag=1` is `0.0492 m` and median is `0.0111 m`). This drives the huge `t_rpe_rmse_m` and `r_rpe_rmse_deg` values for `P0_Global`, `P0_Multi`, and `P1` in `corrected_camera_pose_quality.csv` while leaving medians completely unaffected.
- **Seq 06** has a mild residual cluster around frames `701–708` (segment 3, max `lag=1` error `0.72 m / 2.17°`), explaining why `P0_Multi`/`P1` `r_rpe_rmse_deg` is `0.11°–0.68°` while `r_rpe_med_deg` is `0.0185°–0.0892°`.

---

## 2. Corrected Within-Segment Paired RPE (A-2)

Segment convention matches `ScalePartition.groups()` in [scale_segmentation.py](file:///home/myungw00/PROJECT/SPADE-Calib/src/spade_calib/selection/scale_segmentation.py#L58-L65): `boundaries[k] <= f < boundaries[k+1]`. For `P0_Multi`, relative translation uses the single segment scale `t_B = (s_ref * alpha_k) * (t_raw[j] - R_B @ t_raw[i])` for `k = seg[i] == seg[j]`.

### 2.1 Seq 04 (`boundaries = [0, 261]`, `alpha_0 = 1.000146`, `0` crossing pairs)

| Lag | Pairs (within / excl / total) | `P0_Global` T med (m) | `P0_Multi` T med (m) | `P1` T med (m) | `P1 − P0_Multi` T (m) | `P2` T med (m) | `P3` T med (m) | `P4` T med (m) | `P0_Multi` R med (°) | `P1` R med (°) | `P3` R med (°) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 260 / 0 / 260 | 0.0111 | 0.0111 | 0.0204 | **+0.0093** | 0.0228 | 0.0228 | 0.0227 | 0.0178 | 0.0178 | 0.0321 |
| 10 | 251 / 0 / 251 | 0.1039 | 0.1028 | 0.0920 | **−0.0108** | 0.0839 | 0.0850 | 0.0961 | 0.0359 | 0.0359 | 0.1064 |
| 30 | 231 / 0 / 231 | 0.2951 | 0.2913 | 0.2585 | **−0.0328** | 0.2225 | 0.2210 | 0.2751 | 0.0625 | 0.0625 | 0.2907 |
| 60 | 201 / 0 / 201 | 0.4438 | 0.4452 | 0.6258 | **+0.1806** | 0.3879 | 0.3891 | 0.5711 | 0.1227 | 0.1227 | 0.5677 |

*(Exact `P1` RMSE vs `P0_Multi` RMSE is also recorded in the CSV; `P5` is `0.0000` across all metrics.)*

### 2.2 Seq 06 (`boundaries = [0, 300, 500, 700, 1091]`, `alpha_k = [1.5497, 1.0189, 0.9885, 0.8020]`)

| Lag | Pairs (within / excl / total) | `P0_Global` T med (m) | `P0_Multi` T med (m) | `P1` T med (m) | `P1 − P0_Multi` T (m) | `P2` T med (m) | `P3` T med (m) | `P4` T med (m) | `P0_Multi` R med (°) | `P1` R med (°) | `P3` R med (°) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1087 / 3 / 1090 | 0.2466 | 0.0110 | 0.0129 | **+0.0019** | 0.0162 | 0.0167 | 0.0163 | 0.0185 | 0.0185 | 0.0266 |
| 10 | 1051 / 30 / 1081 | 2.5061 | **0.1070** | **0.0687** | **−0.0383** | 0.0620 | 0.0641 | 0.0678 | 0.0361 | 0.0361 | 0.0817 |
| 30 | 971 / 90 / 1061 | 8.0926 | 0.2919 | 0.2015 | **−0.0904** | 0.1599 | 0.1650 | 0.2136 | 0.0638 | 0.0638 | 0.2247 |
| 60 | 851 / 180 / 1031 | 17.1617 | 0.5470 | 0.4169 | **−0.1301** | 0.3165 | 0.3360 | 0.4903 | 0.0892 | 0.0892 | 0.4391 |

**Seq 06 `lag=10` per-segment breakdown (`P0_Global` vs `P0_Multi` vs `P1`):**
- `seg 0 [0, 300)` (`n=290`, `α=1.5497`): `P0_G = 4.1613 m` → `P0_M = 0.0787 m` → `P1 = 0.0601 m`
- `seg 1 [300, 500)` (`n=190`, `α=1.0189`): `P0_G = 0.2247 m` → `P0_M = 0.0852 m` → `P1 = 0.0600 m`
- `seg 2 [500, 700)` (`n=190`, `α=0.9885`): `P0_G = 0.1742 m` → `P0_M = 0.1560 m` → `P1 = 0.0675 m`
- `seg 3 [700, 1091)` (`n=381`, `α=0.8020`): `P0_G = 3.1502 m` → `P0_M = 0.1171 m` → `P1 = 0.0809 m`

---

## 3. `P0R`-Anchored Held-out Reprojection (A-3)

All rows use `held_n_eval = 500`, `held_ok_rate = 1.0`.

| Seq | Cond | Eval Role | Med (px) | P90 (px) | Δ Med vs `P0R` (px) | Ratio vs `P0R` | Δ P90 vs `P0R` (px) |
|---|---|---|---:|---:|---:|---:|---:|
| 04 | `P0` | `reference_only_saw_BA` | 0.2165 | 0.6062 | −0.0374 | 0.853× | −0.0748 |
| 04 | **`P0R`** | **`strict_heldout_baseline`** | **0.2539** | **0.6810** | **0.0000** | **1.000×** | **0.0000** |
| 04 | `P1` | `strict_heldout` | 0.3029 | 0.9190 | +0.0489 | 1.193× | +0.2380 |
| 04 | `P2` | `strict_heldout` | 0.4149 | 1.0603 | +0.1609 | 1.634× | +0.3793 |
| 04 | `P3` | `strict_heldout` | 0.4171 | 1.0649 | +0.1631 | 1.642× | +0.3838 |
| 04 | `P4` *(Oracle)* | `strict_heldout` | 0.3955 | 0.9750 | +0.1416 | 1.557× | +0.2940 |
| 04 | `P5` *(Oracle)* | `strict_heldout` | 0.4181 | 0.9336 | +0.1642 | 1.647× | +0.2526 |
| 06 | `P0` | `reference_only_saw_BA` | 0.2129 | 0.6790 | −0.0320 | 0.869× | −0.1183 |
| 06 | **`P0R`** | **`strict_heldout_baseline`** | **0.2448** | **0.7973** | **0.0000** | **1.000×** | **0.0000** |
| 06 | `P1` | `strict_heldout` | 0.3120 | 0.8913 | +0.0672 | 1.274× | +0.0940 |
| 06 | `P2` | `strict_heldout` | 0.4756 | 1.2064 | +0.2308 | 1.943× | +0.4091 |
| 06 | `P3` | `strict_heldout` | 0.4751 | 1.1443 | +0.2303 | 1.941× | +0.3469 |
| 06 | `P4` *(Oracle)* | `strict_heldout` | 0.5041 | 1.1969 | +0.2593 | 2.059× | +0.3995 |
| 06 | `P5` *(Oracle)* | `strict_heldout` | 0.3940 | 1.0169 | +0.1492 | 1.609× | +0.2196 |

---

## 4. Answers to All 5 Part A-4 Questions

1. **What is Seq 06's actual `P0_Multi` `RPE10`?**
   - On the `1,051` strictly within-segment pairs (`30` boundary-crossing pairs excluded from `1,081` registered pairs), Seq 06's actual `P0_Multi` `RPE10` is **`0.1070 m` (median)** / `0.2889 m` (RMSE) for translation and **`0.0361°` (median)** / `0.6176°` (RMSE) for rotation (`mag_err_med = 0.0759 m`, `dir_err_med = 0.3007°`).
   - Across all lags: `RPE1 = 0.0110 m`, `RPE10 = 0.1070 m`, `RPE30 = 0.2919 m`, `RPE60 = 0.5470 m` (vs the erroneous single-`s_ref` `P0_Global` unfiltered values `0.2463 / 2.4562 / 7.2886 / 14.4508 m`, and within-segment `P0_Global` values `0.2466 / 2.5061 / 8.0926 / 17.1617 m`). The original `2.4562 m` figure was **23.0× inflated** purely because `s_ref` was applied instead of `s_ref * alpha_k` (`alpha_k = [1.5497, 1.0189, 0.9885, 0.8020]`).

2. **Is `P1` still better than `P0_Multi` under fair paired comparison?**
   - **Mixed on Seq 04; consistently better at medium/long lags on Seq 06 (though far smaller than previously claimed):**
     - **Seq 04** (`0` crossing pairs): `P1` is **better** at `lag=10` (`0.1028 → 0.0920 m`, `−10.5%`, `mag_err 0.0455 → 0.0284 m`) and `lag=30` (`0.2913 → 0.2585 m`, `−11.3%`, `mag_err 0.1176 → 0.0864 m`), but **worse** at `lag=1` (`0.0111 → 0.0204 m`, `+84%`, `mag_err 0.0052 → 0.0159 m`) and **worse** at `lag=60` (`0.4452 → 0.6258 m`, `+40.6%`). Rotation RPE is unchanged across all lags.
     - **Seq 06** (within-segment pairs): `P1` is **slightly worse** at `lag=1` (`0.0110 → 0.0129 m`, `+17.3%`, `mag_err 0.0081 → 0.0108 m`), and **better** at `lag=10` (`0.1070 → 0.0687 m`, **`−35.8%`**, NOT `−97.2%`), `lag=30` (`0.2919 → 0.2015 m`, `−31.0%`), and `lag=60` (`0.5470 → 0.4169 m`, `−23.8%`), driven by lower step-length error (`mag_err` reduced by `~64–67%`) in **every one of the 4 segments**. Rotation RPE is unchanged.

3. **What does the `P0R`-anchored held-out reprojection comparison show?**
   - Removing `P0`'s direct 3D-point BA leakage shifts the baseline upward by `+0.0374 px` (Seq 04: `0.2165 → 0.2539 px`) and `+0.0320 px` (Seq 06: `0.2129 → 0.2448 px`). Thus `P0` was optimistically biased by `13–15%` (`0.853×` on 04, `0.869×` on 06).
   - Against the strict `P0R` baseline, **all non-BA trajectories (`P1..P5`) still exhibit higher held-out reprojection error**, with `P1` incurring the smallest penalty (`+0.0489 px / 1.193×` on 04; `+0.0672 px / 1.274×` on 06) and `P2..P5` incurring `+0.1416 to +0.2593 px` (`1.557× to 2.059×`). Notably, even Oracle GT poses (`P5`) are `1.647×` (04) and `1.609×` (06) worse than `P0R`, confirming the 2D observations themselves remain tightly self-consistent with PyCOLMAP's BA solution (note that `P0R`/`P1` still share mild indirect pose exposure from BA).

4. **Do EXP-100's existing research conclusions hold?**
   - **Yes, all core conclusions hold unchanged**, because every downstream EXP-100 metric (anchor-relative error, held-out `P0R`, full-window `P0R` re-triangulation, PCA/Normal transitions, `Wall_X`, `C3`, and `DT6`) already used per-window `scale_used = s_ref * alpha_k`. Only the **magnitude** of `P1`'s `RPE` gain on Seq 06 was overstated by the `P0_Global` single-scale bug (`2.456 → 0.069 m` was actually `0.1070 → 0.0687 m`), and `P0`'s held-out reprojection lacked a consistent strict-baseline label on Seq 06.
   - Specifically: (a) `P1` improves medium-lag translation magnitude without disturbing rotation, yet fails to fix Seq 04 calibration (`C3: 41.84 → 40.59 cm`, `DT6: 18.75 → 18.32 cm`); (b) `P2/P3` still worsen anchor-relative `t_x`, planarity flips, and Seq 04 `DT6`; (c) even `P5` leaves `C3 = 36.18 cm / DT6 = 12.85 cm`; so the **CONDITIONAL GO** verdict (no standalone open-loop pose replacement) stands.

5. **Which exact sentences / table rows in [exp100_report.md](file:///home/myungw00/PROJECT/SPADE-Calib/results/lidar_guided_sfm_reconstruction_20261223/exp100_report.md) need correction?** *(Original file NOT edited.)*
   - **Line 13** (Executive summary bullet 1):
     > `1. **GT-free P1 (SfM R + LiDAR step distance)** genuinely improves Seq 04's longitudinal camera trajectory (f=0..35 -> 65 t_z error 0.336 -> 0.114 m, norm 0.419 -> 0.273 m) and holds Seq 06 (RPE10 2.456 -> 0.069 m; DT6 = 1.89 cm), **yet fails to fix Seq 04 Calibration** (C3: 41.84 -> 40.59 cm, DT6: 18.75 -> 18.32 cm).`
     - **Correction**: Replace `RPE10 2.456 -> 0.069 m` with fair within-segment `P0_Multi → P1`: **`RPE10 0.107 -> 0.069 m` (`−35.8%`, `n=1,051` within-segment pairs)**.
   - **Lines 24–25** (Table 1 — Seq 04 `P0` / `P0R` rows):
     > `| P0 | 0.0111 | 0.1039 | 0.2951 | 0.4438 | 0.0359 | 0.5268 | [+0.237, -0.072, +0.336] (0.419) | 0.216 *(saw BA)* |`
     > `| P0R | 0.0111 | 0.1039 | 0.2951 | 0.4438 | 0.0359 | 0.5268 | [+0.237, -0.072, +0.336] (0.419) | 0.254 |`
     - **Correction**: Note that `P0/P0R` RPE used `s_ref` (`31.4409`) instead of `s_ref * alpha_0` (`31.4455`); under `P0_Multi`, Seq 04 values are `0.0111 / 0.1028 / 0.2913 / 0.4452 m` (minor `≤ 4 mm` shift). Also note `P0R` is the strict held-out baseline (mild indirect BA pose exposure).
   - **Lines 35–36** (Table 1 — Seq 06 `P0 / P0R` and `P1` rows):
     > `| P0 / P0R | 0.2463 | 2.4562 | 7.2886 | 14.4508 | 0.0371 | 0.7100 | 0.213 / 0.245 |`
     > `| P1 | 0.0129 | 0.0691 | 0.2007 | 0.4110 | 0.0371 | 0.5272 | 0.312 |`
     - **Correction**: Separate `P0_Global` (single `s_ref`, unfiltered: `0.2463 / 2.4562 / 7.2886 / 14.4508 m`) from **`P0_Multi` (within-segment `s_ref * alpha_k`)**: **`0.0110 / 0.1070 / 0.2919 / 0.5470 m` (`RPE10 R = 0.0361°`)**. Update `P1` on the matching within-segment pair set to **`0.0129 / 0.0687 / 0.2015 / 0.4169 m` (`RPE10 R = 0.0361°`)** (and align `P2..P5` rows in lines 37–40 to the same within-segment pair set: `P2 0.0162/0.0620/0.1599/0.3165`, `P3 0.0167/0.0641/0.1650/0.3360`, `P4 0.0163/0.0678/0.2136/0.4903`). Also tag `0.213` as **`0.213 *(saw BA)*`**, mirroring Seq 04 line 24, and anchor comparisons to `0.245` (`P0R`).
   - **Line 117** (Section 10, Q1 answer):
     > `- [실험 결과] **부분적으로만 가능하다.** P1은 Seq 04의 f=0..35→65 종방향 t_z 오차를 +33.6 → +11.4 cm로 줄이고(RPE10: 0.104 → 0.092 m), Seq 06 RPE10도 2.456 → 0.069 m로 크게 줄였다. 그러나 GLIM64 포즈를 직접 옮긴 P2/P3는 GLIM64 자체의 횡/회전 드리프트(0.386°)와 R_HE(1.242°) 오차가 t_x로 투영되어 Anc-Rel Med가 Seq 04에서 오히려 악화(0.527 → 0.570–0.576 m)되었다.`
     - **Correction**: Replace `RPE10: 0.104 → 0.092 m` with `RPE10: 0.103 → 0.092 m` (`P0_Multi` on Seq 04, noting `lag=1` and `lag=60` worsened) and replace `Seq 06 RPE10도 2.456 → 0.069 m로 크게 줄였다` with **`Seq 06 within-segment RPE10도 P0_Multi 0.107 → P1 0.069 m (−35.8%)로 줄였다`** (the `2.456 m` figure was a single-`s_ref` evaluation artifact).
