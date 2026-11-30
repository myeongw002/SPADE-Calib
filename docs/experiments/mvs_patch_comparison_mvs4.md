# MVS4 — plane extraction comparison (proposed pilot, not yet run)

Goal: distinguish scarcity of forward-facing geometry from failure of global triplet RANSAC. Fixed archived SfM scales and MVS2 sample/G1; no LiDAR or GT during extraction.

- P1: replay saved MVS2 result.
- P2: independent triplet RANSAC on dominant |normal| axis bins, same gates. Up to 12 candidates per bin; not compute-budget matched to P1.
- P3: connected 12-NN graph with normal, mutual tangent residual and spatial-distance gates, then TLS and trimming. Curved chains can be rejected by final fitting.
- P4: overlapping 64 px image patches, half-patch stride, pixel step 4, every fifth reference image plus anchor and final view. One-point normal hypotheses, TLS and trimming, at least 60% valid local support and 24 pixels. Map candidates to the fixed fused sample within 0.20 m and plane/normal gates. Merge overlapping compatible finite support; at least two proposing views. Views share MVS inputs; view count is before final trimming and not independent confidence. P4 does NOT recover geometry absent from fused sample or implement 2D region growing.
- P2–P4 final selection: common disjoint support, count ranking, baseline maximum 12 planes. All pre-cap candidate indices/normals are retained for diagnosis. No axis quotas.

Run from repo root with existing research environment. P4 reads undistorted sparse camera model and geometric depth/normal maps; PINHOLE/SIMPLE_PINHOLE only. Uses COLMAP fusion integer row/col convention and fixed metric anchor transform. Optional full-cloud audit counts voxel representatives before random sampling.

    export PYTHONPATH="$PWD/src:$PYTHONPATH"
    OPENBLAS_NUM_THREADS=1 python scripts/experiments/run_mvs_patch_comparison.py --baseline outputs/mvs07_MVS2_seg00 --segment outputs/mvs07_pycolmap_seg00/segment_00 --full-cloud outputs/mvs07_pycolmap_seg00/segment_00/pycolmap/cloud_anchor_camera_m.ply --arms P1 P2 P3 P4 --out outputs/mvs07_MVS4_seg00

Each arm is a separate MVS3-compatible folder; internal P1 key is adapter only, method recorded in summary. Run existing MVS3 validate on each arm separately if candidate diversity improves. Do not infer physical correspondence from rank alone. Compare candidate and final normal rank, support, fitting RMSE, runtime, and held-out LiDAR validation. All new thresholds are pilot heuristics, not optimized settings. No measured real-data results yet.
