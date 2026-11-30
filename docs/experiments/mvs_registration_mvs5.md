# MVS5: dense registration pilot (implementation, not real-data results)

Use MVS1 metric anchor-camera cloud with original MVS normals; never fit
scale, SfM/GLIM poses, explicit plane correspondences, or motion residuals.
Source is always anchor LiDAR frame. HE and B4c_w0.1 from existing outputs,
not the initial global HE. GT-start is separate diagnostic.

Sources:
- gt64: original raw64 scans with KITTI GT camera0 poses converted to LiDAR
  relative poses via X0^-1 pose_anchor^-1 pose_frame X0. Oracle only.
- A0: original saved GLIM-rigid voxel PLY (original source channel count).
- glim64: optional raw64 using archived GLIM and same frame list as gt64.
  Source scans and pose input must have verified row/frame association.
No deskew. A0 and gt64 differ in scan count, density and pose source; do not
attribute differences to a single factor. A0 has prior voxel sampling.

Coarse-to-fine voxel/gate pairs 0.50/1.50, 0.20/0.60, 0.10/0.25 m.
Both sources and target start at 0.10m voxel resolution (first representative).
Huber delta=max(0.05,gate/3), 50 iterations/stage. Robust point-to-plane
default; optional robust point-to-point comparison. Left perturbation,
rotation lever 10m, per-step cap 2deg and .30m, fixed-pair backtracking.
NN recomputation changes associations; fixed-pair descent does not imply
global descent. One fixed HE overlap ROI (within 3m of target) per source
before all starts. No GT-based selection, no dynamic masks or visibility
correction; this is an intentionally simple baseline, not a robust final solver.

Run in existing research venv, from repo root:

    export PYTHONPATH="$PWD/src:$PYTHONPATH"
    KITTI=/media/myungw00/256GB_SSD/kitti
    OPENBLAS_NUM_THREADS=1 python scripts/experiments/run_mvs_registration.py --run outputs/segment07_trial1 --mvs outputs/mvs07_pycolmap_seg00/segment_00 --b4 outputs/ground07_B4c --calib "$KITTI/data_odometry_calib/sequences/07/calib.txt" --gt-poses "$KITTI/data_odometry_poses/poses/07.txt" --raw64-dir "$KITTI/data_odometry_velodyne/sequences/07/velodyne" --sources gt64 A0 --methods plane --out outputs/mvs07_MVS5_seg00

If B4 saved elsewhere, point --b4 at actual summary.json or directory.
Add --sources glim64 to isolate GLIM-vs-GT at the same raw64 scan indices.
Add --methods plane point for point-to-point comparison.
--no-oracle disables GT-start, not GT evaluation or gt64 source.

Output summary: initial/final X and GT errors, iteration traces, fixed
evaluation resolution/threshold, point-to-plane and NN RMSE, source
inlier fraction, clipped NN and reverse NN stats, robust-weighted normalized
Jacobian singular values. Reverse NN is not true completeness; no visibility
correction. Overlays orange MVS, cyan transformed LiDAR before/after.
GT_reference_no_fit is R0; gt64/GT_oracle_plane R1; gt64/HE_plane R2;
gt64/B4c_plane R3. A0/HE_plane is practical-start baseline. All gt64 and
GT-start results oracle. Inlier RMSE alone is insufficient; check support
fraction and signed axis errors, GT-start drift, local spectrum and overlays.
No independent holdout yet. Do not tune on test GT. First run one segment.
