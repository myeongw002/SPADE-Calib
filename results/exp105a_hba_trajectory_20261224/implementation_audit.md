# SPADE-EXP-105A Phase 0 Code Audit — Official `hku-mars/HBA`

- **Date**: 2026-12-24
- **Upstream repo**: `/home/myungw00/PROJECT/HBA` (`https://github.com/hku-mars/HBA`)
- **Commit SHA**: `a0cdd474996fd9bb76888c8d1839b49b70aa0818`
- **License**: GPLv2
- **Scope**: Read-only audit of official HBA (`include/{ba.hpp,hba.hpp,mypcl.hpp,tools.hpp}`, `source/hba.cpp`, `launch/hba.launch`, `README.md`, `Supplementary.pdf`) prior to building the ROS-free standalone CLI `hba_cli`. No official math or tracked files in `/home/myungw00/PROJECT/HBA` are modified.

---

## 1. 20-Item Official HBA Code Audit

| # | Audit Item | Exact Code Behavior (Verified Source) | Location |
|---|---|---|---|
| 1 | **Window size (`WIN_SIZE`)** | Compile-time macro `WIN_SIZE = 10` scans per local BA window. | `include/ba.hpp:15` |
| 2 | **Window stride (`GAP`)** | Compile-time macro `GAP = 5` scans between consecutive window starts (50% overlap between adjacent windows). | `include/ba.hpp:16` |
| 3 | **Layer count (`total_layer_num`)** | Default `total_layer_num = 3` in `hba.launch` (`layers[0]` = local BA on raw scans, `layers[1]` = local BA on L1 keyframes, `layers[2]` = `global_ba` on L2 keyframes). | `launch/hba.launch:4`, `source/hba.cpp:508-516` |
| 4 | **Local BA pose updates** | `parallel_comp` and `parallel_tail` optimize a local copy `x_buf` of `WIN_SIZE` (or `last_win_size`) poses. **`x_buf` is NOT written back to `layer.pose_vec`!** It is used solely to transform points when constructing `next_layer.pcds[i]` and to compute `hess_vec` at the converged `x_buf`. | `source/hba.cpp:88-163`, `187-290`, `301-378` |
| 5 | **Keyframe generation** | Each window constructs a single keyframe in its own frame-0 coordinates (`T_buf[0]^{-1} * T_buf[j]`), appending **all** `src_pc[j]` points (NOT filtered to plane points — `#define ENABLE_FILTER` is commented out) and downsampling at leaf size `0.05 m`. | `source/hba.cpp:149-162`, `269-289`, `364-378`; `include/ba.hpp:20` |
| 6 | **Voxel & scan downsampling** | Per-scan voxel-centroid downsampling `downsample_voxel(*src_pc[j], 0.1)` in all layers (including inside every outer iteration of `global_ba`, mutating `src_pc[i]` in place). Initial octree voxel size `voxel_size = 4.0 m`, `layer_limit = 2` (recursive split depths `0→1→2`, corresponding to `4.0 / 2.0 / 1.0 m`), `MIN_PT = 15`. Keyframe downsampling is hardcoded to `0.05 m`. | `include/hba.hpp:43-44`, `include/ba.hpp:24-25`, `include/tools.hpp:245-296`, `source/hba.cpp:118,161,416` |
| 7 | **Global BA variables** | `global_ba(layers[total_layer_num-1])` optimizes **all** `window_size = layers[2].pose_vec.size()` poses simultaneously (`jac_leng = 6 * window_size`), using all `layers[2].pcds` keyframes. Converged `x_buf` **IS** written back to `layer.pose_vec` (`layers[2].pose_vec`). | `source/hba.cpp:388-473` |
| 8 | **Eigenvalue ratios (local vs global)** | Plane test is `lmbd[0] / lmbd[2] <= eigen_thr` plus child-octant planarity consistency `prop >= 0.5` (`covMats[i].N > 10`, `child_eva0 in (eva0/9, 4*eva0)`). Default `layer.eigen_ratio = 0.1` for local BA (`layers[0], layers[1]`); `global_ba` explicitly passes `layer.eigen_ratio * 2 = 0.2`. | `include/ba.hpp:323-374`, `include/hba.hpp:45`, `source/hba.cpp:120,420` |
| 9 | **Hessian PGO factors** | `#define FULL_HESS` is enabled by default. At convergence of `damping_iter()`, HBA extracts the **6-vector diagonal of each upper-triangular off-diagonal `6×6` block** `Hess.block<6,6>(6*j, 6*k).diagonal()` for all pairs `0 <= j < k < win_size` (`WIN_SIZE*(WIN_SIZE-1)/2 = 45` pairs per full window; `N*(N-1)/2` pairs for `global_ba`). **CRITICAL**: In `pose_graph_optimization()`, `layers[1].hessians` (middle layer) is **computed & allocated but completely ignored** — only `layers[0]` and `layers[total_layer_num-1]` are added to GTSAM! Each diagonal entry is converted to GTSAM **diagonal variance** via `fabs(1.0 / cov(d))`. Note that HBA uses tangent ordering `[rx, ry, rz, tx, ty, tz]`, matching GTSAM `Pose3`. | `include/ba.hpp:18,730-732`; `include/hba.hpp:178-183,215-217,239-241` |
| 10 | **`layers[0]` vs upper layer relative measurements** | **`layers[0]` PGO factors** compute relative measurements `T_{i+j}^{-1} T_{i+k}` from **unmodified `init_pose` (`layers[0].pose_vec`)** weighted by `layers[0].hessians` (from local BA). **Upper-layer PGO factors** compute relative measurements `T_i^{-1} T_j` from **`global_ba`-updated `upper_pose` (`layers[2].pose_vec`)** weighted by `layers[2].hessians` and attached to original node indices `i * GAP^(total_layer_num-1)` (`25*i`, `25*j`). | `include/hba.hpp:178-245` |
| 11 | **Gauge prior** | Adds a single `gtsam::PriorFactor<gtsam::Pose3>` on node `0` at `init_pose[0]` with diagonal variances `[1e-6, 1e-6, 1e-6, 1e-8, 1e-8, 1e-8]` (`std = 1e-3 rad`, `1e-4 m`). | `include/hba.hpp:188-193` |
| 12 | **Frame propagation & PGO solver** | Uses GTSAM `ISAM2` with `relinearizeThreshold = 0.01`, `relinearizeSkip = 1`, running `isam.update(graph, initial); isam.update();` once (NOT iterated to full nonlinear convergence). Every node `0..N-1` is inserted into `initial` from `init_pose`. | `include/hba.hpp:195-197,247-262` |
| 13 | **`pose.json` overwrite & frame-0 transform** | `mypcl::write_pose(init_pose, data_path)` **overwrites** `data_path/pose.json` in place, transforms **every** pose into frame 0's coordinate system (`t = q0^{-1}(t - t0)`, `q = q0^{-1} q`), and writes `tx ty tz qw qx qy qz` (`wxyz`) with no trailing newline. (By contrast, GLIM64 `odom_lidar.txt` and `mypcl::writeEVOPose()` use `t tx ty tz qx qy qz qw` (`xyzw`).) Also note `mypcl::read_pose` has a classic `while(!file.eof())` trailing-newline duplicate-pose bug. | `include/mypcl.hpp:51-68,140-179` |
| 14 | **Tail window handling** | `tail = (pose_size - WIN_SIZE) % GAP`, `gap_num = (pose_size - WIN_SIZE) / GAP`, `last_win_size = pose_size - GAP*(gap_num+1)`. When `tail > 0`, `parallel_tail` runs an extra window of length `last_win_size` (which is `GAP + tail`, i.e., `6..9`). When `tail == 0` (e.g., `Seq 02 L2` with `N=930`, `Seq 05 L2` with `N=550`), no tail window is added. | `include/hba.hpp:86-112`, `source/hba.cpp:293-378` |
| 15 | **`thread_num > n_win` behavior** | `init_parameter()` computes `part_length = ceil((gap_num+1)/double(thread_num))`, switches to `floor` if `gap_num - (thread_num-1)*part_length < 0`, and loops decrementing `thread_num` while `part_length == 0 || (gap_num - (thread_num-1)*part_length + 1)/double(part_length) > 2`. For KITTI `Seq 04` (`N=261`), `L1: thd=16`, `L2: thd=9`, `L3: global_size=10` (safe). Note: `L2` `thread_num` can drop below input `thread_num` (`Seq 01/06/07: 14`, `Seq 03: 15`, `Seq 04: 9`). | `include/hba.hpp:89-99` |
| 16 | **`1.0 / init_cov[k]` near-zero risk** | The only guard before computing `fabs(1.0 / cov(d))` is `if (cov.norm() < 1e-20) continue;`. If a single component `cov(d)` is `0.0` or tiny (e.g., `1e-30`) while another component makes `norm() >= 1e-20`, `1.0 / cov(d)` produces **`+Inf` or astronomically large variance**, distorting or breaking GTSAM factor weighting. | `include/hba.hpp:206,215-216,230,239-240` |
| 17 | **NaN / Inf numerical risks** | (a) `acc_evaluate2()` divides by `lmbd[0] - lmbd[i]` without zero guard (repeated eigenvalues → `Inf`/`NaN`). (b) `damping_iter()` divides `(residual1 - residual2) / residual1` without guard on `residual1 == 0`. (c) `remove_outlier()` indexes `residuals[floor((1-ratio)*size) - 1]` — UB/segfault if `voxhess` is empty. (d) `SimplicialLDLT` factorization `info()` is never checked, and the exact second-order plane Hessian is not guaranteed positive definite. (e) `judge_eigen()` divides `lmbd[0] / lmbd[2]` and `num_qua / num_all` without zero guards (`num_all == 0` possible if no octant has `>10` pts). | `include/ba.hpp:120,335,370,615,672-676,727` |
| 18 | **Convergence criterion** | Inner LM (`damping_iter`, max 10 iters): stops on `fabs(residual1 - residual2) / residual1 < 0.05 || i == 9`. Outer re-voxelization loop (max 10 iters): stops on `loop > 0 && abs(residual_pre - residual_cur) / abs(residual_cur) < 0.05 || loop == max_iter - 1`. (Note: 5% relative residual tolerance is much looser than BALM2's `1e-6`!) | `include/ba.hpp:648,727`; `source/hba.cpp:100,137,203,256,315,352,406,447` |
| 19 | **Iterative reuse** | README §3.4 states `hba` executes only **1 pass** and recommends re-running `hba` on the overwritten `pose.json` if not satisfied. In `SPADE-EXP-105A`, we execute strictly **1 official pass** (no multi-pass tuning). | `README.md:61` |
| 20 | **Paper / Supplementary vs Code differences** | (1) `Supplementary.pdf` §B claims only plane feature points are kept to build upper-layer keyframes; actual code has `#ENABLE_FILTER` commented out and passes **all** 0.1 m-downsampled points. (2) `Supplementary.pdf` §A writes factor graph using correlation matrices `Ω_{ij,j+1}` obtained by *inverting the Hessian* for every layer `i ∈ L`; actual code uses `fabs(1.0 / diag(H_{jk}))` (off-diagonal `6×6` block diagonal, NOT block inverse of full `H`) and **omits middle layer `layers[1]`** entirely in PGO. (3) `Supplementary.pdf` §A writes relative measurements from each layer's BA; actual code keeps `layers[0]` relative measurements equal to unmodified initial poses. (4) Code does not use `layers[0..1]` local BA pose updates in PGO; only `global_ba` (`layers[2]`) updates poses before PGO. | `Supplementary.pdf`, `include/ba.hpp:20,730-732`, `include/hba.hpp:178-245`, `source/hba.cpp:149-162` |

---

## 2. Exact Mathematical & Code Comparison: Official HBA vs `EXP-104` BALM2+PGO

| Dimension | `EXP-104` Overlapping BALM2 + Sparse PGO | Official `hku-mars/HBA` (`SPADE-EXP-105A`) |
|---|---|---|
| **Scope of optimization** | Per-segment (split by Scale Segmentation) | **Full matched sequence** (all `N_glim` frames, `scan_stride = 1`) |
| **Scan stride** | `scan_stride = 2` (~5 Hz) | `scan_stride = 1` (full 10 Hz KITTI) |
| **Point preprocessing** | Range filter `0.5 ≤ r ≤ 65.0 m`, `downsample_leaf = 0.0` | No range filter (only non-finite filter on `.bin` read), `downsample_voxel = 0.1 m` (`0.05 m` for keyframes) |
| **Point type** | `pcl::PointXYZI` | `pcl::PointXYZ` (`include/mypcl.hpp:16`) |
| **Windowing** | `W2`: `win_size = 81` frames (`~41` scans at stride 2), `nom_step = 60` frames | `WIN_SIZE = 10` scans, `GAP = 5` scans, 3-layer pyramid (`10 -> 50 -> full global`) |
| **Octree parameters** | `voxel_size = 2.0 m`, `layer_limit = 2` (`2.0/1.0/0.5 m`), `eigen_ratio = [1/16, 1/16, 1/9]`, `min_ps = 15` | `voxel_size = 4.0 m`, `layer_limit = 2` (`4.0/2.0/1.0 m`), `eigen_ratio = 0.1` (local) / `0.2` (global), `MIN_PT = 15`, child consistency `prop >= 0.5` |
| **Outlier voxel rejection** | None | `reject_ratio = 0.05` (drops top 5% highest-residual voxels each outer iter) |
| **BA optimizer** | BALM2 `damping_iter` (`outer_iters = 2`, inner LM max 10, rel tol `1e-6`), **exact** `x_stats[0]` re-anchor | HBA `VOX_OPTIMIZER::damping_iter` (outer max 10, inner LM max 10, **rel tol `0.05`**), `SimplicialLDLT` sparse solve |
| **Local BA → PGO measurements** | Uses **BALM2-updated** window poses `T_balm` (`Z_ij = T_i^{-1} T_j`) | `layers[0]` uses **unmodified GLIM `init_pose`**; `layers[2]` uses **`global_ba`-updated** poses (1 every 25 scans) |
| **PGO weights / information** | Heuristic sigmas (`step 1: 0.02 m / 0.002 rad`, `step 5: 0.05 m / 0.004 rad`, `step 15: 0.10 m / 0.008 rad`), Cauchy `c = 3.0`, multiplicity de-weighting `1/sqrt(mult)` | `fabs(1.0 / H_{jk}.diagonal())` as diagonal **variances** (`layers[0]` pairs + `layers[2]` all-pairs; `layers[1]` ignored); no robust kernel |
| **PGO solver** | Custom Gauss-Newton IRSL (`scipy.sparse.linalg.spsolve`) to convergence | GTSAM `ISAM2` (`relinearizeThreshold=0.01, relinearizeSkip=1`), single `update()` + empty `update()` |
| **Global loop closure / global BA** | None (only adjacent window overlap edges inside each segment) | `global_ba` directly couples **all** `N/25` keyframes simultaneously (including long-range loop closures such as `Seq 00, 02, 05, 06, 07, 08, 09`) |
| **Output frame convention** | Original GLIM64 world frame (`T_world_lidar`) | Official `pose.json` transforms into frame 0 (`T_0^{-1} T_i`); standalone `hba_cli` additionally restores `T_world_init0 * T_hba_local` for exact GLIM64 frame-0 parity |

---

## 3. KITTI 00–10 Pyramid Dimensions (`total_layer_num = 3`, `thread_num = 16`)

Simulated directly from `LAYER::init_parameter()` (`include/hba.hpp:80-121`) using verified `n_glim` counts:

| Seq | `N` (`n_glim`) | `L1` (`thd`, `tail`, `last_w`, `next`) | `L2` (`thd`, `tail`, `last_w`, `next`) | `L3` `global_size` | `L3` `upper_hess` pairs |
|---|---:|---|---|---|---|
| `00` | 4531 | 16, 1, 6, 906 | 16, 1, 6, 181 | 181 | 16,290 |
| `01` | 1091 | 16, 1, 6, 218 | 14, 3, 8, 43 | 43 | 903 |
| `02` | 4651 | 16, 1, 6, 930 | 16, 0, 5, 185 | 185 | 17,020 |
| `03` | 791 | 16, 1, 6, 158 | 15, 3, 8, 31 | 31 | 465 |
| `04` | 261 | 16, 1, 6, 52 | 9, 2, 7, 10 | 10 | 45 |
| `05` | 2751 | 16, 1, 6, 550 | 16, 0, 5, 109 | 109 | 5,886 |
| `06` | 1091 | 16, 1, 6, 218 | 14, 3, 8, 43 | 43 | 903 |
| `07` | 1091 | 16, 1, 6, 218 | 14, 3, 8, 43 | 43 | 903 |
| `08` | 4061 | 16, 1, 6, 812 | 16, 2, 7, 162 | 162 | 13,041 |
| `09` | 1581 | 16, 1, 6, 316 | 16, 1, 6, 63 | 63 | 1,953 |
| `10` | 1191 | 16, 1, 6, 238 | 16, 3, 8, 47 | 47 | 1,081 |

All upper-layer factor indices `j * 25` remain strictly `< N` (`Seq 00: 180*25=4500<4531`, `Seq 02: 184*25=4600<4651`, `Seq 04: 9*25=225<261`). `Seq 00/02/08` have `181/185/162` keyframes in `global_ba` (dense Hessian size `1086×1086` / `1110×1110` / `972×972`) and hold `906/930/812` downsampled keyframes in `layers[1].pcds`, so they will be executed sequentially with RSS monitoring.

---

## 4. Runtime Findings & Standalone Compatibility Notes (Verified on `Seq 07`)

- **`.bin` vs `.pcd` parity**: Verified bit-exact on `Seq 07` scans `000000.bin` (`122,626` pts, `ds=50,336`) and `000500.bin` (`116,195` pts, `ds=50,690`), `max_abs_diff = 0.0`, `nonfinite = 0`.
- **`judge_eigen()` `num_all == 0` guard**: On `Seq 07`, `num_all == 0` triggered `82,144` times in `L1`, `28,003` times in `L2`, and `5,056` times in `global_ba`. In official HBA, `0.0 / 0.0` evaluates to `NaN`, and `if (NaN < 0.5) return 0;` evaluates to `false`, causing it to return `1` (accepting the voxel as a plane with zero qualifying child octants). Our `[COMPAT]` guard returns `0` instead (strictly safer, preventing NaN-driven false plane acceptance; healthy voxel counts remain `676 / 1,509 / 16,342`).
- **Zero-math-change memory optimization**: Official `tools.hpp::downsample_voxel()` calls `pc.clear(); pc.resize(smaller);`, retaining dead pre-downsample vector capacity, and `hba.cpp` keeps `layers[1].pcds` alive during `global_ba` while deep-copying `layers[2].pcds` into `src_pc`. Adding `shrink_to_fit()` on keyframes, refcounted per-frame release of `layers[i].pcds[j]`, moving ownership of `layers[last].pcds` into `global_ba`, and `malloc_trim(0)` reduced `Seq 07` peak RSS from **`8,078.8 MiB` → `4,270.9 MiB`** (`1.89×`) with **bit-exact trajectory parity** (`max_dt = 0.000e+00 m`, `max_dq = 0.000e+00`).
