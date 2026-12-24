# Standalone ROS-free CLI for Official `hku-mars/HBA`

Builds `hba_cli` (C++17, zero ROS dependencies) directly against the unmodified
official headers `../include/mypcl.hpp` and `../include/tools.hpp`, with
official HBA math (`VOX_HESS`, `OCTO_TREE_NODE`, `VOX_OPTIMIZER`, `LAYER`,
`HBA`, `parallel_comp`, `parallel_tail`, `global_ba`, `pose_graph_optimization`)
preserved verbatim.

## Build
```bash
./build.sh
```
Links consistently against `/usr/local/lib/cmake/GTSAM` (GTSAM 4.3.0), system
Eigen 3.4.0, and PCL 1.14.0.

## Official Defaults (Unmodified)
- `total_layer_num = 3`
- `WIN_SIZE = 10`, `GAP = 5`
- `downsample_size = 0.1`, `voxel_size = 4.0`, `layer_limit = 2`, `MIN_PT = 15`
- `local eigen_ratio = 0.1`, `global eigen_ratio = 0.2`
- `reject_ratio = 0.05`, `max_iter = 10`, `keyframe downsample = 0.05`
- `FULL_HESS` enabled, `ENABLE_FILTER` disabled, `ISAM2` PGO (`0.01`, skip `1`)

## Intentional Non-Math Differences vs Official `source/hba.cpp`
1. **ROS-free timing**: `ros_compat.hpp` replaces `ros::Time::now().toSec()` with `std::chrono::steady_clock`.
2. **Direct KITTI `.bin` reading**: Reads `float x,y,z,intensity`, filters non-finite points, stores `pcl::PointXYZ` identical to official `mypcl.hpp`. Also supports `--mode pcd` and `--parity-check`.
3. **Safe pose reading & no in-place overwrite**: Uses `while (ifs >> ...)` instead of `while (!ifs.eof())`. Writes raw HBA frame-0 local `pose.json` (`wxyz`) to `--raw-out-dir` and frame-0 world-restored `poses_world.txt` (`xyzw`) to `--out-dir`.
4. **Non-intrusive diagnostics**: Emits `diag.json` (`--out-meta`) with layer/window sizes, iteration counts, plane voxel counts, PGO factor counts, Hessian/NaN/Inf checks, stage runtimes, and peak RSS.
5. **Defensive crash guards (counters emitted)**: Guards empty `voxhess`, `num_all == 0` (returns `0` instead of `NaN < 0.5 == false -> 1`), and `thread_num >= 1` in `init_parameter()` without altering normal math.
6. **Zero-math-change memory release**: Calls `shrink_to_fit()` after `downsample_voxel(*pc_keyframe, 0.05)` (official `tools.hpp` calls `clear(); resize(smaller);` leaving excess vector capacity), releases `layers[i].pcds[j]` as soon as all overlapping windows in layer `i+1` have copied it (refcount + `std::mutex`), moves `layers[last].pcds` into `global_ba`, and invokes `malloc_trim(0)`. Produces mathematically identical results while cutting peak RSS ~3–4× so KITTI `00/02/08` fit in RAM.
