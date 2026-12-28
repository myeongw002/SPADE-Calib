# SPADE-EXP-106 — Implementation & Regression Audit

- **Experiment**: `SPADE-EXP-106` (*Window-level vs Segment-level LiDAR Plane Extraction*)
- **Repository / Branch**: `myeongw002/SPADE-Calib` @ `feat/cmsc-multiscale-07` (base HEAD: `001c5d4`)
- **Fixed Constraints**: Zero edits to `src/`, prior committed `results/*`, `exp104_plane_extract_cli.cpp`, or `EXP-105B` files. Zero GLIM/PyCOLMAP/BALM2 re-runs. Zero hyperparameter tuning. Zero GT leakage into solvers, queries, or plane extractors.

## 1. Phase 0 Audit (`phase0_audit.csv`, 11/11 PASS)

| Metric | Verified Value |
|---|---|
| Scale Segments (`S0_GLIM` `boundaries`) | **117** |
| Overlapping `W2` Windows (`win_size=81, nom_step=60, scan_stride=2`) | **395** |
| Unique Scans (`union` across windows per segment) | **11,542** |
| Total Window Scan Slots | **16,024** (`1.388×` scan insertion duplication) |
| Missing PGO Poses | **0** (all 11 sequences 100% covered) |
| Segment Boundary Violations | **0** (`test_07` PASS) |
| Held-out Scans (`idx % 5 == 2`) | `HO_seg = 2,306`, `HO_win_all = 1,950`, **`HO_common = 1,690`** |
| SfM Dedup Policy (`build_sfm_points_for_windows`) | `dedup_by_closest_anchor=True` (already deduplicated within each segment; `cf_pid_dup_ratio = 1.000` across `E0–E3`) |

## 2. Plane Extractor Parity & Difference vs `EXP-104 W4/W5`

- `scripts/experiments/exp106_plane_extract_cli.cpp` clones `exp104_plane_extract_cli.cpp` with **identical** 3-layer adaptive octree (`voxel_size=2.0`, `layer_limit=2`, `min_ps=15`, `eigen_ratio=1/16`, `min_range=0.5`, `max_range=65.0`, `es0 = poses[0]`, `n_scans>=2` export, downstream filter `n_scans>=4, n_points>=60, thickness<=0.08, l1>=0.04`).
- **Bit-exact parity verified on Seq `04` W0**: `4,589` planes — exact `np.array_equal` on `voxel_id`, `centroids`, `normals`, `thickness_m`, `n_points`, `n_scans`; exact `ho_n = 550,380`, `ho_med = 0.012060883 m`.
- **Added non-invasive telemetry**: `first_scan_idx`, `last_scan_idx`, `extent_m`, `patch_radius_m`, per-plane `ho_n/med/rmse/p90/in2/in5/in10`, extended held-out JSON (`total_ho_pts`, `matched_raw_pts`, `inlier_{2,5,10}cm_cnt`, `heldout_rmse_m`), and `--eval-heldout-manifest` for strictly paired `HO_common` scoring.
- **Query difference vs `EXP-104 W4/W5`**: `EXP-106` uses `||c_a|| - patch_radius_m <= 65.0 m` (`include_patch_radius=True`) to avoid clipping large patches near the 65 m boundary. Across all 11 sequences this rescued `3,414` (`E1_GLIM_SEG`) / `3,376` (`E3_PGO_SEG`) plane-window queries. On `Seq 04`, `C3` remained identical to `EXP-104 W4/W5` (`48.05` / `49.46 cm`).
- **Voxel-grid origin sensitivity (`test_13`)**: Because the octree originates at `es0 = poses[0]`, shifting the reference frame changes exact voxel splits; on Seq `04` frames `0..38`, median thickness differed by `< 0.5 cm` (test PASS).

## 3. Baseline Regression vs `EXP-105B` (`22/22` BIT-EXACT)

| Condition | Target (`EXP-105B`) | Checks | Pass (`C3<=0.02, DT<=0.10`) | `max \|d_C3\|` (cm) | `max \|d_DT\|` (cm) | `max \|d_R\|` (°) |
|---|---|---:|---:|---:|---:|---:|
| `E0_GLIM_WIN` | `M0_GLIM_FIXED` | 11 | **11/11** | **0.0000** | **0.0000** | **0.00000** |
| `E2_PGO_WIN` | `M2_BALM_PGO` | 11 | **11/11** | **0.0000** | **0.0000** | **0.00000** |

## 4. Unit & Regression Tests (`tests/test_exp106_plane_scope.py`)

- `pytest tests/test_exp106_plane_scope.py -q` → **`14 passed in 1.09s`**.
- Covers identity/centroid/normal/residual/round-trip SE(3) checks, duplicate-frame rejection, segment-boundary guard (11/11), held-out exclusion, synthetic `Window == Segment` bit-exactness, GT-free AST audit, `E0`/`E2` regression (22/22), voxel-frame shift sensitivity, and SfM/anchor preservation across `E0–E3`.
