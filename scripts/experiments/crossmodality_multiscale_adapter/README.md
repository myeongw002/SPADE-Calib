# KITTI 07 multi-scale CMSC

Use the original native G2 export from crossmodality_colmap_adapter and the
local crossmodality-calib:jammy-colmap image. Requires Python 3.10+, NumPy,
SciPy, Docker and the original paths in manifest.json including the HARD_T
summary, segmentation archive, scans and (for oracle/evaluation) calib.txt.
Run at the repository root. Use a fresh output directory for each invocation.

```bash
D=scripts/experiments/crossmodality_multiscale_adapter
python3 "$D/test_adapter.py"
docker build -t crossmodality-calib:jammy-multiscale "$D"
python3 "$D/run.py" --mode audit --arms M2 M3 --starts gt --out outputs/ms07_probe
python3 "$D/run.py" --mode fit --out outputs/ms07_fit
```

The runner searches outputs/ for exactly one matching G2 directory.
Pass --base /path/to/G2 if needed. --mode prepare exports settings only.
--starts he avoids GT initialization. The fit evaluator reads GT after fitting.
All runs mount the same COLMAP map, frame list, GLIM16 poses and RAW64 scans
read-only. The C++ patch expects the existing SPADE jammy-colmap source layout.

| Arm | Scale | Dimensions | Objective |
| --- | --- | --- | --- |
| M1 | one free | 7 | CBA + CA |
| M2 | one fixed | 6 | CBA + CA |
| M3 | fixed by segment | 6 | CBA + CA |
| M4 | fixed by segment | 6 | CA |
| M5 | fixed by segment | 6 | CBA |

M1/M2 start at least squares scale over active within-segment pairs separated
by 10 registered rows, using the HE initializer even for oracle diagnostics.
M1 is a matched control, not an exact replay of the full G2 frame set.
M2 vs M3 changes only the scale values. All arms retain HE on adjacent
registered rows inside active segments. M4 disables the CBA validity constraint.
Correspondences and the HE support set can change with the candidate. Means
are pooled by valid observations per loss, not evenly weighted by segment.
Shared COLMAP landmarks may still carry errors from other segments.

segments.txt stores raw ID, segment (-1 inactive), exported-coordinate scale
(native HARD_T scale divided by gauge). Both Tcw translation and world point
are scaled in CA, relative translations in HE/CBA. M3-M5 use 1 as a placeholder
in the last column of the legacy Sim3 files. See manifest.json for actual scales.

audit.csv reports feasibility, loss and support at the initializer and 12
camera-axis perturbations (5 cm or 0.1 degrees, holding the other component
constant). Compare only feasible points within an arm. Inspect support loss
and HE counts before attributing a lower loss to better alignment. These probes
cannot certify a local minimum. Fit outputs are results.json, individual
evaluation.json and logs/run.log. Exit status is nonzero if any fit fails.
