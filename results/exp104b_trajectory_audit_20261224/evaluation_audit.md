# SPADE-EXP-104B Evaluation & Coordinate Audit (`Phase 0`)

- **Date**: 2026-12-24
- **Branch / Base Commit**: `feat/cmsc-multiscale-07` / `26745c1` (`4049fcc`, `26745c1`)
- **Dataset**: KITTI Odometry `00–10` (All 11), `117` scale segments, `395` overlapping `W2` windows (`win_size=81`, `nom_step=60`, `scan_stride=2`).
- **Cache Reuse**: `100%` cache hit across all `395` `W2` BALM2 windows (`exp104_cache/balm2_windows/seq_{00..10}/W2/*.npz`); **0 BALM2 CLI executions**, **0 plane extractions**, **0 calibration/DT re-runs**.

---

## 1. 10-Item Coordinate, Timestamp & Frame Mapping Audit

| # | Audit Item | Verified Implementation / Finding | Status |
|---|---|---|---|
| 1 | **KITTI GT Camera0 → LiDAR conversion** | `L = G @ T_c0_l`, where `G = T_world_cam0` from `poses/{seq}.txt` and `T_c0_l = kitti_gt_camera_lidar(calib.txt, 0)` (`Tr:` maps Velodyne → rectified Camera 0). `project_so3` applied to ensure exact SO(3). | PASS |
| 2 | **GLIM `odom_lidar.txt` quaternion order** | `run_balm2_p2plane_calib.py::load_glim_se3` loads columns `[t, tx, ty, tz, qx, qy, qz, qw]`, passing `a[:, 4:8]` to `scipy.spatial.transform.Rotation.from_quat` (which expects `xyzw`). | PASS |
| 3 | **GLIM timestamp vs KITTI `times.txt + 1s`** | Across **all 11 sequences**, for the first `n_glim` frames (`n_glim == n_kitti - 10`), **`direct_idx_dt_max = 0.000 ms`**. The `nearest_dt_all_max = 1034.5–1041.4 ms` arises strictly from the 10 omitted trailing frames at the end of every sequence. | PASS |
| 4 | **KITTI frame ID vs trajectory index** | Because `direct_idx_dt_max == 0.000 ms` on `[0, n_glim)` and `boundaries[-1] <= n_glim` for all 11 sequences, direct array index matching `T_glim[fid]` matches `times.txt[fid] + 1.0` with **zero offset error**. | PASS |
| 5 | **BALM2 local pose reference frame** | `balm2_cli` re-anchors `x_stats[0]` to `es0 = T_glim[frame_ids[0]]`, returning `T_world_lidar` matching GLIM world convention. | PASS |
| 6 | **PGO segment pose reference frame** | `solve_segment_pgo` fixes node 0 to `T_glim[seg_grid[0]]` (`max_gauge_err = 0.0`) and outputs unified `T_world_lidar` poses across all `117/117` converged single-CC segments. | PASS |
| 7 | **Segment boundary handling** | `boundaries` are strictly contiguous `[b_k, b_{k+1})` with `b_{k+1} <= n_glim` on all 11 sequences. Windows never cross segment boundaries. | PASS |
| 8 | **`stride=2` parity** | `bad_parity = 0` across all `395` windows and `117` segments. | PASS |
| 9 | **Rotation orthonormality & determinant** | `GLIM`: `max |R^T R - I| <= 1.1e-15`; `GT`: `<= 2.7e-15`; `BALM2`: `<= 1.3e-11`. All proper SO(3) (`det = +1`). | PASS |
| 10 | **Missing, duplicate & non-finite poses** | `glim_nonfinite = 0`, `balm_nonfinite = 0`, `bad_dup = 0`, `bad_oob = 0`. | PASS |

---

## 2. GLIM vs KITTI Timestamp Table (`00–10`)

| Seq | `n_kitti` / `n_gt` | `n_glim` | Missing Tail | `bound <= n_glim` | Direct Index `max Δt` | Nearest `med / p90 / max Δt` | `GLIM` / `GT` / `BALM2` ortho err |
|---|---:|---:|---:|:---:|---:|---:|---:|
| 00 | 4541 | 4531 | 10 | True | 0.000 ms | 0.000 / 0.000 / 1036.5 ms | `1.1e-15` / `2.7e-15` / `1.1e-11` |
| 01 | 1101 | 1091 | 10 | True | 0.000 ms | 0.000 / 0.000 / 1036.4 ms | `1.1e-15` / `2.6e-15` / `1.3e-11` |
| 02 | 4661 | 4651 | 10 | True | 0.000 ms | 0.000 / 0.000 / 1038.4 ms | `1.1e-15` / `2.6e-15` / `1.2e-11` |
| 03 | 801 | 791 | 10 | True | 0.000 ms | 0.000 / 0.000 / 1034.5 ms | `1.0e-15` / `2.7e-15` / `1.1e-11` |
| 04 | 271 | 261 | 10 | True | 0.000 ms | 0.000 / 0.000 / 1041.1 ms | `8.9e-16` / `2.0e-15` / `9.4e-12` |
| 05 | 2761 | 2751 | 10 | True | 0.000 ms | 0.000 / 0.000 / 1041.4 ms | `1.1e-15` / `2.7e-15` / `1.2e-11` |
| 06 | 1101 | 1091 | 10 | True | 0.000 ms | 0.000 / 0.000 / 1039.7 ms | `8.9e-16` / `2.4e-15` / `9.0e-12` |
| 07 | 1101 | 1091 | 10 | True | 0.000 ms | 0.000 / 0.000 / 1039.9 ms | `1.1e-15` / `2.2e-15` / `9.8e-12` |
| 08 | 4071 | 4061 | 10 | True | 0.000 ms | 0.000 / 0.000 / 1037.8 ms | `1.0e-15` / `2.7e-15` / `1.1e-11` |
| 09 | 1591 | 1581 | 10 | True | 0.000 ms | 0.000 / 0.000 / 1037.5 ms | `8.9e-16` / `2.2e-15` / `1.0e-11` |
| 10 | 1201 | 1191 | 10 | True | 0.000 ms | 0.000 / 0.000 / 1037.0 ms | `1.1e-15` / `2.4e-15` / `1.1e-11` |

---

## 3. Why `EXP-104` Anchor/Endpoint Numbers Were Not Apples-to-Apples

In `EXP-104` (`lidar_pose_quality.csv`), `W2_BALM2_local` reported `anc_T = 21.36 cm, end_T = 63.85 cm`, whereas `W5_GLIM64` and `W4_PGO_opt` reported `anc_T = 37.45 / 39.92 cm` and `end_T = 144.59 / 162.18 cm`.
- **Root cause (evaluation scope mismatch, NOT a bug in calibration)**: `W2_BALM2_local` was evaluated **within 81-frame individual windows** (re-anchored per window), while `W4/W5` were evaluated over **entire scale segments** (median length ~150–200 frames, up to 940 frames on `Seq 01 seg 0`).
- **Corrected apples-to-apples comparison (`EXP-104B`)**:
  - **Window level (`395` identical windows)**: Anchor `T` median = `L0_GLIM 20.84 cm`, `L1_BALM_LOCAL 21.12 cm`, `L2_BALM_PGO 20.93 cm` (virtually identical; `mean`: `27.12 / 31.62 / 29.65 cm` inflated by `Seq 01 w7/w8` slip!).
  - **Segment level (`117` identical segments)**: Anchor `T` median = `L0_GLIM 37.45 cm`, `L2_BALM_PGO 39.92 cm` (`L0` slightly better on `10/11` seqs, `p=0.0322`).

## 4. Straight-Line Umeyama Degeneracy Audit

- **`264 / 395` windows (`66.8%`)** fail the `s2 / s1 >= 0.05` planarity check (`is_degenerate = True`).
- Consequently, **position-only SE(3) Umeyama `ATE_R`** (`2.425°–2.831°` on windows; **`119.18°`** on straight `Seq 04` full sequence!) is **physically meaningless for rotation evaluation** on straight driving segments. Rotation accuracy MUST be judged by **Anchor-relative Rotation** and **RPE Rotation**.
- `evo` is not installed in this Python environment; our closed-form SVD rigid aligner was verified by **12 unit tests (`12/12 PASS`)**, including exact SE(3) invariance, fixed `scale=1` preservation, `det(R)=+1` reflection guard, rank-deficiency detection, and exact regression against `EXP-104` `W5_GLIM64` RPE@10 (`Seq 04 seg 0`).
