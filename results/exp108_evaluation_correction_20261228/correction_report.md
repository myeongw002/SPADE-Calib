# SPADE-EXP-108 Evaluation Correction Report

## 1. Purpose & Non-Mutation Guarantee
This report corrects two reporting ambiguities and one evaluation-support asymmetry identified in `SPADE-EXP-108` (`cd3973a`), **without deleting or modifying** `results/exp108_sfm_reliability_20261228/`. All numbers were reproduced bit-for-bit on the exact same `strat_idx` and `seed = 42 + int(seq)` (`K = 16` fixed-neighborhood covariance perturbation trials per landmark).

## 2. Table 1. Corrected Normal Stability (`R_any` vs `R_trial` & `RMS` vs `STD`)
- **`EXP-108`'s reported `p_to_np_pct` (`70.03%–96.02%`) was `R_any`** — the fraction of initially planar landmarks that flipped **at least once in 16 trials**, NOT the per-trial transition probability (`R_trial`).
- **`EXP-108`'s reported `norm_std_cov_fix` (`9.635°–16.395°`) was `RMS` angular deviation** (`sqrt(mean(angle^2))`), NOT the standard deviation around the mean angle (`STD`, `ddof=1`).

| Seq | `n_p0` | `P→NP R_any` (%) | `EXP-108` Ref (%) | **`P→NP R_trial`** (%) | `p_i` Med / p90 | `p_i=0` / `>0.5` (%) | `NP→P R_trial` (%) | **`RMS`** Med (deg) | **`STD (ddof=1)`** Med (deg) | Mean / Med (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | 332 | 77.11 | 77.11 | **37.33** | 0.3125 / 0.9375 | 22.89 / 31.63 | 4.31 | 11.21 | **4.13** | 10.19 / 9.70 |
| 01 | 139 | 92.81 | 92.81 | **65.78** | 0.7500 / 1.0000 | 7.19 / 67.63 | 0.46 | 10.24 | **4.17** | 9.04 / 7.99 |
| 02 | 399 | 76.19 | 76.19 | **36.78** | 0.2500 / 0.9375 | 23.81 / 31.83 | 2.81 | 10.05 | **3.80** | 9.24 / 8.79 |
| 03 | 361 | 75.35 | 75.35 | **33.60** | 0.1875 / 0.9375 | 24.65 / 28.25 | 2.54 | 13.40 | **4.40** | 12.14 / 11.43 |
| **04** | 226 | **96.02** | **96.02** | **63.41** | 0.7188 / 1.0000 | 3.98 / **61.06** | 1.23 | **16.40** | **5.25** | 15.06 / 14.24 |
| 05 | 313 | 75.40 | 75.40 | **37.70** | 0.2500 / 0.9375 | 24.60 / 35.46 | 2.93 | 12.44 | **4.81** | 10.97 / 10.24 |
| 06 | 254 | 86.61 | 86.61 | **48.70** | 0.4688 / 1.0000 | 13.39 / 43.31 | 1.30 | 12.77 | **4.97** | 11.24 / 10.23 |
| 07 | 308 | 77.60 | 77.60 | **38.21** | 0.3125 / 0.9375 | 22.40 / 33.44 | 3.73 | 12.93 | **4.77** | 11.49 / 10.97 |
| 08 | 347 | 70.03 | 70.03 | **30.94** | 0.1875 / 0.8750 | 29.97 / 24.78 | 2.87 | 11.19 | **4.28** | 10.04 / 9.39 |
| 09 | 344 | 77.91 | 77.91 | **38.52** | 0.3125 / 0.9375 | 22.09 / 33.14 | 1.74 | 9.64 | **4.04** | 8.63 / 7.83 |
| 10 | 359 | 72.14 | 72.14 | **30.81** | 0.1875 / 0.9375 | 27.86 / 25.35 | 4.18 | 9.87 | **4.06** | 8.99 / 8.55 |

- **Interpretation**: `R_any` (`70.0%–96.0%`) is **1.4×–2.3× higher** than the true per-trial flip rate `R_trial` (**`30.8%–65.8%`**). Even on `Seq 04`, the per-trial flip probability is `63.41%` (not `96.02%`), though **`61.06%`** of planar landmarks flip in more than half of trials (`p_i > 0.50`) — confirming genuine severe instability, especially on `Seq 01` (`65.78%`) and `Seq 04` (`63.41%`).
- **`RMS` vs `STD`**: `RMS` (`9.6°–16.4°`) is dominated by the systematic angular bias away from the unperturbed normal (`mean = 8.6°–15.1°`), whereas true trial-to-trial dispersion `STD (ddof=1)` is **`3.80°–5.25°`**.

## 3. Table 2. Common-Support Reliability Prediction (`n_common = 7,023`, `uniq_pid = 3,550`)
Sequence-balanced macro average (`B = 10,000` paired bootstrap, `seed = 0`, pre-specified risk directions NEVER flipped):

| Metric | Spearman | AUROC `>10 cm` | AUROC `>25 cm` [95% CI] | AUPRC `>25 cm` |
|---|---:|---:|---:|---:|
| **`pca_normal_std_true`** | +0.2141 | 0.6266 | **0.6728** [0.6119, 0.7297] | **0.2108** |
| **`pca_normal_rms`** | +0.2020 | 0.6181 | **0.6659** [0.6072, 0.7235] | 0.1996 |
| **`existing_sfm_dist_risk` (`1/sfm_w`)** | **+0.2193** | **0.6311** | **0.6604** [0.6169, 0.7102] | 0.1925 |
| `pca_native_ratio` (`l3/l2`) | +0.2192 | 0.6234 | 0.6432 [0.6052, 0.6810] | 0.1355 |
| `sigma_plane` | +0.1510 | 0.5910 | 0.6260 [0.5679, 0.6812] | 0.2085 |
| `sigma_depth` | +0.0200 | 0.5138 | 0.5291 [0.4972, 0.5587] | 0.1377 |
| `tri_angle_neg` | -0.0278 | 0.4845 | 0.4965 [0.4606, 0.5328] | 0.1191 |
| `reproj_err` | +0.0130 | 0.5002 | 0.4844 [0.4436, 0.5314] | 0.1145 |
| `track_len_neg` | -0.0547 | 0.4699 | 0.4618 [0.4316, 0.4923] | 0.1107 |

*(Full `orig_available_support`, `common_support_pooled`, and `common_support_unique_pid` tables are in `common_support_prediction.csv`.)*
- On the exact same common support, **`pca_normal_std_true` (`0.6728`) and `pca_normal_rms` (`0.6659`)** remain top predictors, closely followed by **`existing_sfm_dist_risk` (`0.6604`)** and **`pca_native_ratio` (`0.6432`)**. Notably, `sigma_plane` rises substantially from `0.5527` to **`0.6260`** (`AP25 = 0.2085`) once evaluated on the common stratified sample.

## 4. Distance vs PCA (`l3/l2`) Complementarity (`1,903,095` Active `E2` Rows)
- **Overall correlation**: `Spearman = 0.0498`, `Pearson = 0.0315` → **nearly orthogonal** signals!
- **Within distance bins (`PCA l3/l2` AUROC25)**:
  - `2–10 m` (`n=614k`): **`0.7395`** (`dist = 0.5670`)
  - `10–20 m` (`n=720k`): **`0.7010`** (`dist = 0.5494`)
  - `20–35 m` (`n=569k`): `0.5531` (`dist = 0.5711`)
- **Within PCA bins (`Distance` AUROC25)**:
  - `q ∈ [0, 0.03)` (`n=1.30M`): **`0.7465`**
  - `q ∈ [0.03, 0.06)` (`n=316k`): `0.6324`
  - `q ∈ [0.06, 0.10)` (`n=204k`): `0.5972`
  - `q > 0.10` (`n=79k`): `0.6538`
- **Critical group asymmetry (`by_group`)**:
  - `Ground`: `pca = 0.5960`, `dist = 0.7085`
  - **`Wall_X` (`n=67,757`, `prev=20.58%`)**: **`pca = 0.3993` (`Spearman = -0.0949`, INVERTED!)**, `dist = 0.6631`
  - `Wall_Y`: `pca = 0.5644`, `dist = 0.5883`
- **Stage asymmetry (`by_stage`)**: `Fine_it5` shows **dramatic PCA predictive power (`0.8314`, `Spearman = +0.4052`)** where `has_n=False` points enter, vs `Coarse_it0` (`0.6656`).
