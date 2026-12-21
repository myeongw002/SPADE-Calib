# Mandatory Final Table — SPADE-Calib Complementary Scene Selection (KITTI 00–10)

| Method | Frames | All11 Mean T | Median T | Mean R | <5cm | 01 T | 04 T | Normal9 T | Total Runtime |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `D0_LEGACY` | 24.0 | 31.36 cm | 2.97 cm | 0.140° | 8/11 | 301.67 cm | 17.88 cm | 2.83 cm | 9.23s |
| `D1_UNIFORM_RAW` | 24.0 | 32.96 cm | 3.00 cm | 0.180° | 9/11 | 301.67 cm | 33.91 cm | 3.00 cm | 3.70s* |
| `D2_SURFACE_USED` | 24.0 | 33.43 cm | 3.78 cm | 0.220° | 7/11 | 301.67 cm | 32.45 cm | 3.74 cm | 4.33s* |
| `D3_SURFACE_UNUSED` | 24.0 | 31.85 cm | 3.13 cm | 0.186° | 8/11 | 301.67 cm | 19.56 cm | 3.24 cm | 3.63s* |
| `D4_MIXED` | 24.0 | 32.99 cm | 2.99 cm | 0.181° | 9/11 | 301.67 cm | 33.91 cm | 3.03 cm | 3.96s* |
| `D5_BOUNDARY` | 24.0 | 33.85 cm | 2.51 cm | 0.211° | 8/11 | 301.67 cm | 46.79 cm | 2.66 cm | 3.54s* |
| `D6_RANDOM` | 24.0 | 34.02 cm | 3.09 cm | 0.215° | 9/11 | 312.97 cm | 33.26 cm | 3.10 cm | 3.53s* |
| `D7_UNIFORM_48` | 48.0 | 31.55 cm | 3.00 cm | 0.167° | 9/11 | 301.67 cm | 21.57 cm | 2.65 cm | 7.25s* |
| `D8_UNIFORM_96` | 96.0 | 32.39 cm | 2.85 cm | 0.153° | 9/11 | 301.67 cm | 33.91 cm | 2.31 cm | 15.31s* |
| `D9_ALL` | 2109.2 | 30.65 cm | 2.16 cm | 0.123° | 9/11 | 301.67 cm | 17.40 cm | 2.01 cm | 529.68s |
| `D10_UNUSED_RANDOM` | 24.0 | 33.09 cm | 3.17 cm | 0.201° | 9/11 | 310.61 cm | 25.47 cm | 3.10 cm | 3.81s* |
| `D11_USED_RANDOM` | 24.0 | 32.43 cm | 3.41 cm | 0.205° | 9/11 | 303.82 cm | 24.93 cm | 3.11 cm | 3.67s* |
| `G0_EDGE_COUNT` | 24.0 | 35.90 cm | 4.94 cm | 0.248° | 6/11 | 301.67 cm | 33.91 cm | 6.59 cm | 607.83s |
| `G1_GEOMETRY_DIVERSITY` | 24.0 | 33.73 cm | 3.27 cm | 0.183° | 8/11 | 301.67 cm | 30.32 cm | 4.33 cm | 606.28s |
| `G2_DT_DOPT` | 24.0 | 32.52 cm | 3.28 cm | 0.261° | 9/11 | 301.67 cm | 30.09 cm | 2.88 cm | 607.98s |
| `G3_DT_EOPT` | 24.0 | 34.78 cm | 3.77 cm | 0.178° | 7/11 | 301.67 cm | 33.91 cm | 5.23 cm | 608.10s |
| `G0_EDGE_COUNT_NMS` | 24.0 | 32.64 cm | 2.74 cm | 0.163° | 9/11 | 301.67 cm | 33.91 cm | 2.61 cm | 606.39s |
| `G2_DT_DOPT_NMS` | 24.0 | 32.01 cm | 2.80 cm | 0.195° | 9/11 | 301.67 cm | 26.40 cm | 2.68 cm | 606.73s |
| `G3_DT_EOPT_NMS` | 24.0 | 31.75 cm | 2.58 cm | 0.184° | 8/11 | 301.67 cm | 22.64 cm | 2.77 cm | 606.55s |
| `SEL_C0_COMP_EOPT` | 24.0 | 33.01 cm | 3.37 cm | 0.288° | 9/11 | 301.67 cm | 32.99 cm | 3.16 cm | 607.82s |
| `SEL_C1_COMP_DOPT` | 24.0 | 32.68 cm | 3.49 cm | 0.275° | 8/11 | 301.67 cm | 27.07 cm | 3.41 cm | 608.30s |
| `SEL_C2_WEAK_DIRECTION` | 24.0 | 32.85 cm | 3.35 cm | 0.179° | 9/11 | 301.67 cm | 33.91 cm | 2.86 cm | 608.07s |
| `SEL_C3_COMP_UNUSED` | 24.0 | 33.00 cm | 3.81 cm | 0.205° | 8/11 | 301.67 cm | 25.22 cm | 4.01 cm | 608.28s |
| `SEL_C4_COMP_ALL` | 24.0 | 33.01 cm | 3.37 cm | 0.288° | 9/11 | 301.67 cm | 32.99 cm | 3.16 cm | 607.89s |
| `SEL_C5_COMP_MIXED` | 24.0 | 33.20 cm | 3.64 cm | 0.195° | 9/11 | 301.67 cm | 33.91 cm | 3.29 cm | 607.43s |
| `SEL_C0_COMP_EOPT_NMS` | 24.0 | 34.32 cm | 2.94 cm | 0.229° | 8/11 | 301.67 cm | 44.34 cm | 3.50 cm | 606.84s |
| `SEL_C1_COMP_DOPT_NMS` | 24.0 | 32.69 cm | 3.39 cm | 0.180° | 8/11 | 301.67 cm | 25.41 cm | 3.61 cm | 607.04s |
| `SEL_C2_WEAK_DIR_NMS` | 24.0 | 34.29 cm | 2.91 cm | 0.219° | 8/11 | 301.67 cm | 45.60 cm | 3.32 cm | 606.59s |
| `SEL_C3_COMP_UNUSED_NMS` | 24.0 | 31.97 cm | 2.61 cm | 0.215° | 9/11 | 301.67 cm | 26.30 cm | 2.63 cm | 606.92s |
| `SEL_C0_COMP_EOPT_JACB` | 24.0 | 34.46 cm | 4.94 cm | 0.266° | 6/11 | 301.67 cm | 29.64 cm | 5.31 cm | 608.40s |
| `R0_SINGLE` | 24.0 | 33.01 cm | 3.37 cm | 0.288° | 9/11 | 301.67 cm | 32.99 cm | 3.16 cm | 607.79s |
| `R1_GEOMETRY_ONLY` | 24.0 | 32.62 cm | 4.22 cm | 0.258° | 7/11 | 301.67 cm | 15.05 cm | 4.67 cm | 608.19s |
| `R2_MULTIHYPOTHESIS` | 24.0 | 33.07 cm | 3.66 cm | 0.236° | 9/11 | 301.67 cm | 33.91 cm | 3.13 cm | 616.50s |
| `R3_CONFIDENCE` | 24.0 | 33.10 cm | 3.22 cm | 0.301° | 8/11 | 301.67 cm | 34.04 cm | 3.16 cm | 607.68s |

### Notes
- `Total Runtime` is the **All-11 sum** of full `preprocess + selection + refinement` time per method.
- `*` denotes `dt_sampling` rows executed on a shared warm frame pool where CSV `preprocess_s = 0.0` (so only refinement time is in the sum; cold `D0_LEGACY` preprocessing is `4.62s` summed across KITTI 00–10).
- For `G*`, `SEL_*`, and `R*`, `Total Runtime` honestly includes the full-sequence cold Surface + DT feature/`H_i` cache preprocessing (`602.48s` summed across KITTI 00–10), selection time, and Stage-2 DT refinement.
- Random baselines (`D6_RANDOM`, `D10_UNUSED_RANDOM`, `D11_USED_RANDOM`) aggregate 10 seeds **per sequence first** before computing cross-sequence statistics.
- Method alias: CSV uses `SEL_C2_WEAK_DIR_NMS` for `SEL_C2_WEAK_DIRECTION_NMS`.
- `D0_LEGACY` uses `dt_sampling_per_seq.csv` (matching frozen baseline to `0.00 cm` on seq `02`/`08`); `eval_complementary_selection.py`'s `D0_LEGACY` differs on `02` (`+0.33 cm`) and `08` (`-0.31 cm`) due to documented `1e-6 m` optimizer termination jitter.
- `R0_SINGLE` uses the exact same selected frame sets as `SEL_C0_COMP_EOPT`.
