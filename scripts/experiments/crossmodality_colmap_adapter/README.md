# COLMAP + GLIM cross-modality Global Calibration adapter

Build from the existing successful `crossmodality-calib:jammy-restore` image.
`prepare.py` exports the archived Camera2 COLMAP binary reconstruction, including
all observed 2D features, 3D points and verified point tracks, and GLIM16 pose
rows. Original scans are KITTI RAW64, not GLIM's 16-channel scans. The C++
adapter uses shared track counts (>=15, or best fallback) for covisibility and
preserves the author objective and NOMAD configuration except the documented
vertical-intrinsic typo fix, degenerate-candidate guards and serial diagnostics.
Camera/point coordinates are jointly rescaled to make the original +/-1 scale
search interval comparable in relative terms. HARD_T extrinsic remains fixed as
initialization, not a constraint. No GT is used by prepare or fitting; evaluate
reads Tr. The diagnostic GT placeholder equals initialization.

Python preparation requires NumPy and SciPy; uses the repository COLMAP path
resolver only if necessary. Supports standard COLMAP binary pinhole models,
including radial/OpenCV models only if distortion coefficients are zero.
It rejects mixed intrinsics rather than applying an inconsistent projection.
C++ compilation and actual KITTI optimization were not run in the authoring
environment. `python test_prepare.py` is a synthetic preparation regression test.
