# SPADE-Calib

**Sparse Point-cloud Accumulation and Depth-Enhanced LiDAR–Camera Calibration**

Targetless LiDAR–Camera calibration research code using accumulated sparse LiDAR Geometry, camera metric depth and plane correspondences.

> **Status:** Installable Python package, config-driven D1 legacy readers and **numerically reproduced historical D1 Matching / plane-only 6/8-DoF Calibration**. Selected D1 Joint 6-DoF / Point-to-Plane PGO solvers are ported and numerically checked; Camera/Calibration solver modules remain unported.

## Installation

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest -q
~~~

For numeric/vision dependencies also install with pip install -e '.[research,dev]'.

## Inspect D1 inputs

Extract private data **outside** the repository. Copy configs/examples/legacy_dataset.yaml and set dataset.root to the extracted inputs directory.

~~~bash
spade-calib inspect --config path/to/local-d1.yaml \
  --output outputs/d1_manifest.json
~~~

This inspects point clouds, SfM/DA2, camera plane files and Hand–Eye inputs. It does not estimate Calibration.

## Reproduce original D1 plane-only Calibration

With an authorized **trusted original** 2026-11-07 experiment ZIP:

~~~bash
python scripts/reproduce_legacy_calibration.py \
  --archive /private/COMPA_D1_RefinedPCD_CameraGuided_Calibration_20261107.zip \
  --output outputs/d1_reproduction_report.json
~~~

Original legacy scripts are executed in a temporary private directory and all Matching, support indices, results CSV, and 4-fold Extrinsic matrices are compared to their saved archival references. This tool **executes included Python source: do not use untrusted archives**.

Local results: **Joint 6 matches / 44 Calibration rows; PGO 5 matches / 40 Calibration rows. All numeric differences 0.0.** The private ZIP is not included in GitHub; public CI uses synthetic comparison tests. See docs/legacy_calibration_reproduction.md.


## D1 LiDAR Refinement (phase 4 — selected methods only)

**Joint 6-DoF** and **Point-to-Plane PGO** optimize from raw D1 LiDAR scans and GLIM trajectory without loading a refined reference PCD. The algorithms were ported from the recovered COMPA_D1_Refinement_Methods_B_Fixed_20261106 source, retaining only two selected methods, with a shared GLIM per-return deskew.

~~~bash
pip install -e '.[research,dev]'
python scripts/prepare_legacy_lidar_refinement.py --raw-archive /private/d1_distance.zip --method Joint --output outputs/d1_joint
python scripts/prepare_legacy_lidar_refinement.py --raw-archive /private/d1_distance.zip --method PGO --output outputs/d1_pgo
~~~

Add `--reference-archive /private/d1_calibration.zip` for numerical regression only: reference point clouds are compared **after** optimization and are never passed into either solver.

Local D1 (10 scans, 215,504 returns) maximum same-return deviations against archived calibration XYZ: **Joint 0.713 mm, PGO 0.557 mm**. Both optimize over 22 scan pairs. Free-space ghost filtering is optional and OFF by default. No C1, sequential, or iterative GICP+PGO method is exposed.

The D1 preset includes a historical ROI exclusion and anchor scan 5. PGO uses a regularized **small-angle relative pose graph**, not a nonlinear Lie-group optimizer. This numerical reproduction does not independently demonstrate physical calibration accuracy. See [LiDAR refinement](docs/lidar_refinement.md) for limitations.

## Whole-recording data loader and indexer

This new `schema_version: 2` interface indexes **all** RGB images, raw timestamped LiDAR scans, GLIM trajectory and pycolmap/COLMAP registered camera poses from recording paths, before selecting D1/D2/etc. It does **not** run DA2, GLIM, Calibration or scene observability analysis. The existing legacy D1 `spade-calib inspect` (`schema_version: 1`) remains intact.

~~~bash
cp configs/examples/recording.yaml configs/local-recording.yaml
# Edit dataset.root and the four source paths in local-recording.yaml.
spade-calib index --config configs/local-recording.yaml --output outputs/recording_index.json
~~~

It supports timestamp-nanosecond filenames or explicit CSV timestamp maps, explicit camera-LiDAR clock offset, nearest-scan pairing with tolerance, raw PCD lazy loading, and COLMAP `images.bin`/`images.txt` or `camera_poses.csv`. **SfM scale and camera–LiDAR clock offset are never inferred.** Only metadata is indexed; unregistered images and unmatched frames are reported rather than silently discarded. See [Whole-recording input contract](docs/recording_index.md).

## Whole-recording Trajectory Observability and Scene Selection (phase 5)

The `spade-calib select-scenes` CLI takes the existing **schema_version 2 full-recording config**, synchronizes registered pycolmap camera poses with GLIM timestamps using the explicit recorded clock offset, proposes fixed-duration candidate scenes, calculates a documented **motion observability proxy** for Hand–Eye plus unknown SfM scale, and greedily selects **non-overlapping** complementary windows. It preserves the `inspect` and `index` commands.

~~~bash
pip install -e '.[research,dev]'
spade-calib select-scenes --config configs/local-recording.yaml \
  --window-s 30 --window-stride-s 15 --pair-baseline-s 2 \
  --max-scenes 4 --output outputs/selected_scenes.json
~~~

For legacy trajectories without all original RGB/PCD files, run **trajectory-only** mode. It explicitly marks selected windows as **not validated runnable scenes**:

~~~bash
spade-calib select-scenes --glim /private/traj_lidar.txt \
  --sfm /private/camera_poses.csv --output outputs/trajectory_only.json
~~~

For complete recordings, a candidate needs continuous raw LiDAR scan timestamp coverage (default >=10 scans, max 1.5s gap including boundaries); RGB/SfM registration and raw PCD paths are indexed. This stage does NOT compute final extrinsic, plane correspondences, or a statistically calibrated 6/8-DoF FIM. Observability metrics depend on normalization and regularization and must be checked against final geometry/calibration. See [trajectory Scene selection](docs/scene_selection.md).

## Full-recording 7-DoF Hand–Eye and uncertainty analysis

`spade-calib handeye` fits a **single** `T_camera_lidar` + SfM metric scale from the entire synchronized GLIM/COLMAP trajectory, then reports full-coupling Jacobian observability, an **assumed-noise model-based** 7×7 joint covariance and its 6×6 marginalized Extrinsic covariance, per-DOF tangent standard deviations and coupled weak directions. Optional temporal block bootstrap estimates **recording subset stability**, not true sensor covariance. It does not run calibration on camera/LiDAR planes or turn the estimated covariance into a Prior automatically.

~~~bash
pip install -e '.[research,dev]'
spade-calib handeye --config configs/local-recording.yaml --output outputs/handeye.json --bootstrap-resamples 96
# Historical trajectory-only data (raw PCD and RGB unavailable):
spade-calib handeye --glim /private/traj_lidar.txt --sfm /private/camera_poses.csv --output outputs/handeye.json --bootstrap-resamples 96
~~~

See [Full-recording Hand–Eye and uncertainty analysis](docs/handeye_uncertainty.md).

## KITTI vs custom timestamps (shared solver)

Dataset-specific filename/time rules are handled in input adapters. Hand–Eye,
observability, scene selection and future geometry stages use a shared pose
representation and **do not branch on dataset names**.

- **Custom recordings:** use nanosecond image/PCD filenames, or declare
  `image_timestamps.csv` / `lidar_timestamps.csv` in `recording.yaml`.
  The full-recording Hand–Eye command now respects these explicit mappings.
- **KITTI Odometry:** keep `000000.png` and `times.txt`. An explicit frame-index
  adapter matches GLIM *odom rows* and registered COLMAP frames without treating
  old synthetic 0.1-second GLIM timestamps as actual KITTI times.

~~~bash
spade-calib handeye --glim /data/kitti07/odom_lidar.txt \\
  --sfm /data/kitti07/colmap/sparse/0 \\
  --kitti-times /data/kitti07/times.txt \\
  --output outputs/kitti07_handeye.json

# Pose-only historical exports are also supported when every frame is present:
spade-calib handeye --glim /data/kitti07/odom_lidar.txt \\
  --sfm /data/kitti07/camera_trajectory_tum.txt \\
  --kitti-times /data/kitti07/times.txt \\
  --output outputs/kitti07_tum_handeye.json
~~~

The public, projection-ready Extrinsic is **`T_camera_lidar`**
(LiDAR → Camera). The 7-DoF Hand–Eye solver directly optimizes `T_camera_lidar` using a
Camera-frame left-rotation perturbation and additive Camera-frame translation.
Uncertainty modes and covariance are defined in the same Camera coordinates;
`T_lidar_camera` is exported only as the inverse for compatibility.

This phase covers trajectory inputs and timestamp matching. KITTI raw `.bin` clouds are now supported in rigid scan mode, without
per-return deskew. See
[dataset adapter and timestamp contract](docs/dataset_adapters.md).

## Evaluation-only KITTI 07 Extrinsic comparison

GT is **never passed to Hand–Eye**. Fit using GLIM Odom + COLMAP and one
global SfM metric scale. Compare the saved `T_camera_lidar` separately:

~~~bash
spade-calib handeye --glim /data/07/odom_lidar.txt \
  --sfm /data/07/camera_trajectory_tum.txt \
  --kitti-times /data/07/times.txt --output outputs/handeye07.json

spade-calib evaluate-kitti-handeye --result outputs/handeye07.json \
  --calib /data/07/calib.txt --camera-index 2 \
  --output outputs/handeye07_gt_eval.json
~~~

The evaluator reports left Camera-axis rotation-vector error
`Log(R_est R_GT.T)` and Camera-axis translation error `t_est - t_GT`.
The current Hand–Eye result also contains GT-free rotation-angle consistency,
a full seven-variable Jacobian observability analysis and conditional covariance.
Changing the coordinate chart or Motion Pair selection can change numerical
results; prior KITTI experiments using different frame intervals are **not**
expected to reproduce identical estimates.

## KITTI raw Velodyne .bin: non-deskewed point cloud accumulation

KITTI Odometry `.bin` stores little-endian float32 `[x, y, z, reflectance]`.
It does **not** store per-return timestamps or ring IDs. The new reader
preserves measured reflectance and original source-return indices; absent
point-time/ring metadata is `None`, not silently filled with zeros.

The common `RecordingIndex` can lazily read `.bin` files when their scan
timestamps are provided in a `lidar_timestamps.csv` (or genuine nanosecond
filenames). For legacy KITTI Odometry 07 GLIM exports with synthetic 0.1s
timestamps, use the **frame-index** rigid accumulation below; the GLIM rows,
not those synthetic timestamps, identify scan poses.

~~~bash
spade-calib accumulate-kitti \
    --lidar-dir /data/kitti07/velodyne \
    --glim /data/kitti07/odom_lidar.txt \
    --kitti-times /data/kitti07/times.txt \
    --start-frame 100 --stop-frame 110 --target-frame 105 \
    --output outputs/kitti07_rigid.npz
~~~

The `.npz` contains target-frame `xyz`, unmodified `intensity` (reflectance),
`scan_id`, `source_return_index`, selected `frame_ids` and
`scan_timestamps_ns`. No per-return `time_offset_s` or `ring` arrays are
fabricated. The `motion_model=rigid` / `deskew_applied=false` metadata
explicitly records the limitation: within-scan motion distortion remains.

Existing GLIM accumulation with per-point timestamps still supports
`mode='deskew'`. Attempting that mode with KITTI `.bin` raises a clear error.
See [KITTI raw scans](docs/dataset_adapters.md#kitti-raw-velodyne-bin-and-rigid-accumulation).

## KITTI 07 Fixed-Frame vs Fixed-Distance Accumulation Pilot

This experiment uses the existing `accumulate_glim(mode="rigid")` and
`solve_joint()` to compare scan selection strategies in the same target LiDAR
frame, then records provisional ground/non-ground plane quality diagnostics.

~~~bash
python -m pip install -e '.[research,dev]'
python scripts/experiments/run_accumulation_experiment.py \
  --times /data/kitti07/times.txt \
  --odom /data/kitti07/odom_lidar.txt \
  --window 005 --target-frame 384 \
  --half-frames 5 --radii-m 5 \
  --out outputs/kitti07_accumulation --dry-run
~~~

Remove `--dry-run` and supply `--velodyne /data/kitti07/velodyne`
to run the actual accumulation and pose refinement. Explicitly verify
the GLIM-to-KITTI pose row index association before using a different log.

See [experiment guide](docs/experiments/kitti07_accumulation.md). The provided
KITTI 07 data are **64-beam**, and detected planes are candidates rather than
verified camera-LiDAR correspondences.

## Legacy experiment naming migration

Legacy reproduction/refinement code identifiers now use format-oriented names.
The original D1 data schema, fixed ROI, numeric comparisons and archive labels
remain unchanged. The new names do not support arbitrary PCD or ZIP formats.

- `scripts/reproduce_legacy_calibration.py` replaces `scripts/reproduce_d1.py`.
- `scripts/prepare_legacy_lidar_refinement.py` replaces `scripts/prepare_d1_refinement.py`.
- `spade_calib.lidar.load_legacy_scan_archive` replaces `load_d1_scan_zip`.
- `JointSettings.legacy_roi` replaces `JointSettings.d1_roi`.
  It still defaults to `True` to preserve historical reference results;
  disable it explicitly for different scenes. The refiner flag is
  `--disable-legacy-roi` (formerly `--disable-d1-roi`).
- Refiner outputs: `{method}_refined.npz`, `{method}_solved_poses.npz`,
  `{method}_report.json`; report key: `legacy_roi_enabled`.

Old script paths and Python symbols were removed without compatibility aliases.
Update external callers. Dataset labels and archival names intentionally retain
D1 when required for scientific provenance.

## Hand-Eye + Ground Plane refinement (3-DoF and 6-DoF)

The new `spade-calib refine-ground` command **compares** two fixed-SfM-scale
Ground-augmented Hand-Eye models on the **same** inputs: fixed Rotation with
translation-only optimization (3-DoF), and joint Rotation+Translation
optimization (6-DoF). The Hand-Eye motion residual remains active in both.

~~~bash
spade-calib refine-ground \
  --handeye outputs/handeye.json \
  --glim /data/kitti07/odom_lidar.txt \
  --sfm /data/kitti07/camera_trajectory_tum.txt \
  --kitti-times /data/kitti07/times.txt \
  --ground-matches /data/kitti07/verified_ground_pairs.json \
  --calib /data/kitti07/calib.txt --camera-index 2 \
  --output outputs/ground_refinement.json
~~~

**Required:** independently measured metric Camera/LiDAR ground-plane
correspondences, in a strict JSON format. Camera metric ground extraction
and automatic correspondence generation are **not implemented**. KITTI
`calib.txt` is for GT evaluation only and never passed into the optimizer.
A single ground plane does not constrain its tangent-plane translation.
See [Ground refinement](docs/ground_refinement.md) for the input schema,
parameterization, observability limits and scientific caveats.

## DA2 Inference and SfM Metric Depth (venv; no Docker)

SPADE-Calib now offers two separate commands:
- `spade-calib infer-depth` loads an explicit official Depth Anything V2
  relative checkpoint, runs CPU/CUDA inference, and saves the **raw relative
  inverse-depth proxy** as float32 NPY with checkpoint SHA256 provenance.
- `spade-calib align-depth` derives metric Camera-Z SfM anchors from the
  actual COLMAP sparse images/points3D reconstruction (or uses an audited
  anchor NPZ), applies Hand-Eye's SfM-to-metric scale and robustly fits
  `1/Z = a*q + b` with **spatial heldout SfM validation**.

The resulting metric optical-Z NPY is used by existing
`spade-calib prepare-ground --metric-depth`. Standard relative DA2
is **not metric** without this fitting. Source+checkpoints remain local
and are not committed. See
[DA2 + SfM Metric Depth Guide](docs/da2_metric_depth.md) for venv
installation, full CLI examples and research limitations.

## Metric Ground extraction and Camera-guided correspondence

The `spade-calib prepare-ground` command ports archived ROI-free image Plane
Extraction and guided LiDAR matching into reusable, KITTI frame-checked modules.
It takes **Camera-aligned metric optical-Z depth** (not raw DA2),
`accumulate-kitti` NPZ, independent Camera intrinsics, and the initial
`handeye.json`. It outputs **provisional**, diagnostic-rich
`ground_matches.json`, not automatically verified ground truth.

Add `--run-refinement --allow-provisional --glim ... --sfm ...` to
run both fixed-R Translation 3-DoF and joint 6-DoF Ground+Hand-Eye
optimization on the same automatically detected ground candidate.
`--calib` enables evaluation only, never matching or optimization.

The current pipeline **does not calculate metric depth from raw DA2** and
requires an externally generated, validated metric-depth array in the
target Camera frame. See [Metric Ground extraction & matching](docs/ground_extraction_pipeline.md).

## Intended Pipeline

    SfM + GLIM -> Hand–Eye Initialization
    LiDAR scans -> Deskew -> Pose Refinement -> Accumulated PCD
    Camera + DA2 + SfM -> Metric Depth -> ROI-free Camera Plane Extraction
    Camera and LiDAR Geometry -> Normal Diversity + Guided Correspondences
    Initial Extrinsic + observations -> Calibration -> Evaluation

The archived 2026-11-07 baseline is **plane-only**. The newer scene-wide + plane + SfM Joint Optimizer remains unrecovered.

## Documentation

- docs/legacy_calibration_reproduction.md — Verified local reproduction and limitations
- docs/lidar_refinement.md — Selected LiDAR refinement solvers, reproduction and limits
- docs/recording_index.md — Whole-recording dataset metadata and timestamp mapping
- docs/scene_selection.md — Trajectory observability proxy, selection and failure gates
- docs/handeye_uncertainty.md — Full-trajectory Hand–Eye, joint covariance and bootstrap assumptions
- docs/legacy_adapters.md — Implemented D1 input readers
- docs/coordinate_systems.md — Frames, depth and plane conventions
- docs/data_formats.md — Provisional data schema
- docs/legacy_inventory.md — Experiment script inventory
- docs/migration_plan.md — Future development gates

## Paper Validation & Core Ablation Audit (KITTI 00–10)

Lightweight reproducibility summaries and diagnostic scripts for the 12-condition
core ablation, `J5_LatentTriD` observability/Schur diagnostic, controlled `EXP-B`
low-rotation vs high-rotation analysis, and Multi-scale `Uniform` vs `Adaptive DP`
/ `Effective-N BIC` unit-invariance audit (base solver commit: `1b82b72`, no
hyperparameter tuning, all 11 KITTI sequences `00–10` preserved including failed
sequences `01` and `04`).

### Reproducible Commands

```bash
# 1. Full 12-condition Core Ablation & 12 paired comparisons (reuses existing summary.json)
python3 scripts/experiments/analyze_core_ablation_12cond.py
# Input : outputs/eval_core_ablation_af_all11_20261221/summary.json
# Output: results/paper_audit_20261221/ablation_12cond_per_seq.csv
#         results/paper_audit_20261221/ablation_12cond_subsets.csv
#         results/paper_audit_20261221/task1_2_ablation_and_paired.json

# 2. J5 Latent Tri-Depth diagnostic (Schur complement, H1-H5) & controlled EXP-B
python3 scripts/experiments/diagnose_j5_and_expb_all11.py
# Input : KITTI 00-10 GLIM + PyCOLMAP + BALM2 caches (same as eval_core_ablation_af_all11.py)
# Output: results/paper_audit_20261221/task3_4_j5_and_expb_diag.json

# 3. Multi-scale Uniform (K=1,2,4,8,K_dp) vs Adaptive DP + Effective-N BIC unit-invariance check
python3 scripts/experiments/eval_multiscale_uniform_vs_dp.py
# Input : KITTI 00-10 GLIM + PyCOLMAP motion pairs
# Output: results/paper_audit_20261221/task5_multiscale_dp_and_bic.json
#         results/paper_audit_20261221/task5_multiscale_dp_per_seq.csv
```

- **Environment / reproducibility audit**: `results/paper_audit_20261221/task6_reproducibility_audit.json`
  (documents GLIM paths, `KITTI 00` legacy `batch64` 0.1s clock vs `01–10` `batch64_times` `times.txt+1s`, PyCOLMAP `PINHOLE` cameras, and GT isolation to evaluation/oracle diagnostics only).
- **Strongest & simplest baseline**: `D_MultiHE_Surf_DT` (All 11: `31.37 cm` mean / `2.97 cm` median / `0.138°`; Non-Highway 10: `4.34 cm` / `2.64 cm` / `0.128°`; `<5 cm: 8/11`).

## Complementary Scene Selection Study (KITTI 00–10)

End-to-end audit and evaluation isolating DT frame selection on frozen `D_MultiHE_Surf_DT` inputs (`base commit: a17f88b`, zero changes to baseline solvers/GLIM clocks/BIC, J1/J5 excluded). All outputs are stored under `results/complementary_scene_selection_20261221/`.

### Reproducible Commands

```bash
# Run full pipeline (tests -> EXP-1..7 -> stats -> Figures 1-11)
bash scripts/experiments/run_complementary_experiments.sh

# Or run unit tests only (12/12: Analytic vs FD Jacobians A/B, SE(3), PSD, unit scaling, GT-free)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_complementary_selection.py -v
```

Key scripts and output directories:
- `scripts/experiments/audit_scene_coverage.py` → `results/complementary_scene_selection_20261221/coverage/`
- `scripts/experiments/audit_he_pair_information.py` → `results/complementary_scene_selection_20261221/he_observability/`
- `scripts/experiments/eval_dt_sampling_ablation.py` (`dt_ablation_common.py`) → `results/complementary_scene_selection_20261221/dt_sampling/`
- `scripts/experiments/diagnose_dt_convergence.py` → `results/complementary_scene_selection_20261221/dt_convergence/`
- `src/spade_calib/selection/complementary_selection.py` + `compute_dt_information.py` + `select_complementary_frames.py` + `eval_complementary_selection.py` → `geometry_selection/`, `complementary_selection/`, `robustness/`
- `scripts/experiments/analyze_complementary_results.py` → `tables/`, `reports/statistical_summary.json`
- `scripts/experiments/plot_complementary_results.py` → `figures/fig01..fig11.{png,pdf}`
- Related work & novelty audit (30 verified papers) → `tables/related_work.csv`, `reports/related_work_and_novelty.md`

Key conclusions:
- `F_unused` = **71.37%** (`16,559/23,201`), `F_unregistered = 0`, `D0_LEGACY` truncated 111 trailing frames due to trailing GLIM shortfall.
- At fixed budget=24, no geometry-aware or complementary Schur selector beats `D1_UNIFORM_RAW` significantly after 10k paired bootstrap (all CIs cross zero; raw additive Fisher selection exhibits 52–87% temporal burst clustering, mitigated by `*_NMS`).
- Scaling to all raw frames (`D9_ALL`) significantly improves over `D1_UNIFORM_RAW` (`All 11: -2.31 cm`, `p=0.0098`; `Normal 9: 2.01 cm / 0.105°`, `00: 0.86 cm`, `02: 0.46 cm`), yet neither pool selection nor `D9_ALL` resolves `01` (`301.67 cm`) or `04` (`17.40 cm`).
- `Seq 01` zero DT update is caused by `max_nfev=45` (`status=0`) hard-discarding steps when `X_C3` sits `~30×` outside the `10–20 cm` DT basin; raising `max_nfev=45→100` resolves pure Case D stalls on `02` (`5.73→1.94 cm`) and `08` (`2.97→2.66 cm`).

## Scale Oracle & LiDAR Odometry Robustness Benchmarks (KITTI 00–10, 2026-12-22)

Unified `GLIM64 (batch64_times)` scale accuracy/oracle evaluation plus two independent robustness benchmarks (`KISS-ICP 1.3.0` backend independence and physical `16ch` downsampled `GLIM16` degradation). All runs use the exact same pipeline and hyperparameters without tuning (`base commit: 144230c`).

*(Note: PyCOLMAP `sparse/0` models for `01` and `04` were regenerated on `2026-12-21` evening before these runs; all 3 benchmarks below share the exact same updated `sparse/0` models.)*

### Reproducible Commands

```bash
# 1. EXP-1/2: Scale consistency vs accuracy & Oracle Scale Surface (GLIM64 batch64_times unified)
.venv/bin/python scripts/experiments/eval_scale_consistency_vs_accuracy.py
.venv/bin/python scripts/experiments/eval_oracle_scale_surface.py
# Output: results/scale_oracle_and_refinement_20261222/

# 2. KISS-ICP 1.3.0 LiDAR-frame trajectory generation & SPADE-Calib benchmark
/home/myungw00/PROJECT/kiss_slam/kiss_slam/bin/python scripts/experiments/run_kiss_icp_kitti.py --workers 4
.venv/bin/python scripts/experiments/eval_scale_consistency_vs_accuracy.py \
  --g64-pattern ~/PROJECT/kiss_slam/kitti_trajectories/result_kitti{seq}_kiss/odom_lidar.txt \
  --out results/kiss_icp_benchmark_20261222
.venv/bin/python scripts/experiments/eval_oracle_scale_surface.py \
  --g64-pattern ~/PROJECT/kiss_slam/kitti_trajectories/result_kitti{seq}_kiss/odom_lidar.txt \
  --out results/kiss_icp_benchmark_20261222

# 3. Physical 16ch GLIM16 batch & end-to-end 16ch robustness benchmark (BALM2/M3/DT on 16ch scans)
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 scripts/experiments/run_glim16_batch.py --seq all
.venv/bin/python scripts/experiments/eval_scale_consistency_vs_accuracy.py \
  --g64-pattern ~/PROJECT/glim/batch16_times/result_kitti{seq}_16/odom_lidar.txt \
  --out results/glim16_robustness_20261222
.venv/bin/python scripts/experiments/eval_16ch_robustness_all11.py
```

### Summary (KITTI 00–10, `S0` = GT-free `D_MultiHE_Surf_DT`, `S1` = GT Oracle Scale)

| Backend / Scans | Scale `E_med` (`HC+LA`) | All 11 `DT` (`<5cm`) | Non-Hwy 10 `DT` | Normal 9 `C3` (`S0→S1`) | Normal 9 `DT` (`r`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GLIM64 (`batch64_times`)** | `0.175%` (`0/96`) | `15.24 / 2.97 cm` (`8/11`) | `4.47 cm` | `6.73 → 6.74 cm` | `2.89 cm` (`0.129°`) |
| **KISS-ICP 1.3.0 (64ch)** | `0.171%` (`0/96`) | `15.04 / 3.12 cm` (`8/11`) | `4.21 cm` | `7.69 → 8.21 cm` | `3.13 cm` (`0.176°`) |
| **GLIM16 (physical 16ch)** | `0.188%` (`2/95`) | `26.04 / 3.71 cm` (`8/11`) | `8.82 cm` | `8.66 → 7.97 cm` | `3.69 cm` (`0.247°`) |

## SfM Metric Normalization & Gauge Invariance (KITTI 00–10, 2026-12-22)

Removes arbitrary monocular SfM scale-gauge dependence from `min_sfm_baseline` / `[min_scale, max_scale]` motion-pair gates by normalizing SfM trajectories and 3D landmarks into approximate meter units **before** Adaptive DP & Multi-scale Hand-Eye (`s_ref = median(||t_Ai|| / ||t_Bi||)` over `||t_Ai|| >= 0.5 m`, 100% GT-free). Existing DP, `Effective-N BIC`, robust loss, Surface correspondence, and DT optimizer (`max_nfev=45`) are kept unchanged.

### Units & Backward-Compatible Scale Metadata
- **Inputs:** GLIM/KISS-ICP trajectories, LiDAR scans, and BALM2 planes are in `meter (m)`; PyCOLMAP trajectories and 3D landmarks are in `raw_sfm` units.
- **After normalization:** `t_B_metric = s_ref * t_B_raw`, `p_SfM_metric = s_ref * p_SfM_raw` (`approx_metric`). Segment factors `alpha_k` are dimensionless drift corrections satisfying `s_k_raw = s_ref * alpha_k`.
- **Saved metadata (`pack_scale_metadata`):** preserves `scales = s_ref * alpha_k` (raw-SfM-to-meter) and adds `sfm_reference_scale`, `segment_scale_corrections`, `segment_scales_raw_to_metric`, `scale_normalization_enabled`, `normalization_version`.

### Reproducible Commands

```bash
# 1. Unit tests (9/9: s_ref, double-scaling guard, N0==N1, gauge invariance beta in [0.01..100])
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_metric_normalization.py -v

# 2. Real KITTI s_ref baseline sensitivity (0.2/0.5/1.0m) + Scale Gauge Invariance audit
.venv/bin/python scripts/experiments/audit_scale_gauge_invariance.py

# 3. Full KITTI 00-10 HE (N0-N4) & end-to-end BALM2/C3/DT (N0, N2, N3, N4) evaluation
.venv/bin/python scripts/experiments/eval_metric_normalization.py --seqs 00 01 02 03 04 05 06 07 08 09 10
# Output: results/sfm_metric_normalization_20261222/
```

### Summary (`GLIM64 batch64_times`, KITTI 00–10, `base commit: 0f19641`)

| Mode | HE Gauge Inv (`0.01..100×`) | All 11 `HE` (mean / med, r) | All 11 `C3` | All 11 `DT` (`<5cm`) | Normal 9 `DT` (r) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`N0_LEGACY`** | FAIL (`01`: `1.90 m`, `08`: `37.2 cm`) | `50.21 / 33.63 cm` (`0.323°`) | `20.92 cm` | `15.24 / 2.97 cm` (`8/11`) | `2.89 cm` (`0.129°`) |
| **`N1_EQUIVALENT`** | ≡ `N0_LEGACY` (`dt≤5.65e-6 m`) | `50.21 / 33.63 cm` (`0.323°`) | — | — | — |
| **`N2_METRIC`** | PASS (`dt≤9.97e-6 m`) | **`32.11 / 25.12 cm` (`0.308°`)** | `21.30 cm` | **`15.18 / 2.68 cm` (`8/11`)** | `2.83 cm` (`0.153°`) |
| **`N3_METRIC_RELATIVE`** | PASS (`dt≤9.97e-6 m`) | `32.11 / 25.12 cm` (`0.308°`) | `21.30 cm` | `15.18 / 2.68 cm` (`8/11`) | `2.83 cm` (`0.153°`) |
| **`N4_LIDAR_BASELINE`** | PASS (`dt≤9.97e-6 m`) | `32.09 / 25.12 cm` (`0.308°`) | `21.30 cm` | `15.19 / 2.69 cm` (`8/11`) | `2.85 cm` (`0.153°`) |

Key findings:
- **`N0_LEGACY` reproduces `0f19641` exactly** across all 11 sequences; `s_ref` varies `< 0.04%` across `lidar_min_baseline_m ∈ {0.2, 0.5, 1.0} m`.
- **Zero extreme outliers** (`alpha ∉ [0.1, 10.0]` or `[0.2, 5.0]`): `0` pairs across all 11 sequences, making `N2_METRIC == N3_METRIC_RELATIVE` bit-for-bit on KITTI 00–10.
- **`Seq 01` HE drops `-86.2%` (`177.55 → 24.50 cm`, `0.369° → 0.230°`)** because legacy `max_scale = 200` clipped 122 valid pairs near `s_ref = 197.90`; however, **Two-Stage C3 still diverges to `127.57 cm` (`deg=True`)**, showing the remaining highway bottleneck has shifted from HE initialization to Surface correspondence/degeneracy handling.

## Limitations and permissions

Output reproducibility does not prove Extrinsic accuracy or correct physical plane correspondences. Camera masks are not independent of the original SfM depth alignment.

The raw ZIP, point clouds, imagery and private outputs are not tracked. The repository currently has no software license; public visibility alone is not permission to reuse private source or data.
