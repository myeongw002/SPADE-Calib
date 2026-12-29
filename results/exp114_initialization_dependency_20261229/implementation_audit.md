# SPADE-EXP-114 — Implementation Audit

- **Experiment**: `SPADE-EXP-114` (*Initialization Dependency, DT Convergence Basin & Core Pipeline Contribution Audit*)
- **Repository / Branch / Base Commit**: `SPADE-Calib` / `feat/cmsc-multiscale-07` / `e0bf094`
- **Config Version / Hash**: `exp114_v1` / `ae80d13f93f492a2`
- **Output Directory**: `results/exp114_initialization_dependency_20261229/`

---

## 1. Read-Only & Scope Compliance Audit

- `src/`: **0 files modified**
- Prior `results/*` (`exp104..113`): **0 files modified**
- Prior `scripts/experiments/exp104..113*`: **0 files modified**
- Figures / PNG / PDF / NPZ / plots in `OUT_DIR`: **0 files**
- Active DT solver hyperparameters: **frozen** (`outer_iters=2`, `f_scale_px=3.0`, `dt_gate_px=15.0`, `min_active=50`, `z_active_min=2.0`, `border_px=2.0`, `oob_penalty=True`, `jac_mode="2-point"`, `diff_step=1e-4`, `max_nfev=45`, `ftol=1e-7`, `xtol=1e-7`). No Analytic Jacobian swap was performed.
- Nominal mounting `N1`: explicitly recorded as `unavailable_no_independent_mechanical_spec` (never fabricated by rounding GT).

---

## 2. Dual-Interpreter Parity Discovery

During integration testing, we discovered a library-version sensitivity between system Python and the project `.venv`:

| Stage | Interpreter | NumPy / SciPy / OpenCV | Reference | Max Abs Pose Diff (All-11) |
|---|---|---|---|---|
| HE & Surface (`exp114_motion_surface.py`) | `/usr/bin/python3` | `1.26.4` / `1.11.4` / `4.6.0` | `all11_cache` & `EXP-111` | **`0.00e+00`** (under `.venv`: `3.628e-06` drift on `Seq 04` `X_he_multi`) |
| DT Refinement (`exp114_dt_runner.py`) | `.venv/bin/python` | `2.5.5` / `1.18.1` / `5.0.0` | `EXP-113C F384 I1/I2` | **`0.00e+00`** (under system Python: `~4e-7` cost drift / `6.71e-4 px` `dt_map` diff) |

`scripts/experiments/run_exp114_all.sh` explicitly pins `PY_SYS=/usr/bin/python3` for Step 1 (`exp114_motion_surface.py`) and `PY=$ROOT/.venv/bin/python` for Steps 0, 1b, and 2–8, preserving exact bitwise `0.0` parity against both upstream baselines.

---

## 3. New Scripts & Infrastructure Adjustments

| File | Role | Notes |
|---|---|---|
| `scripts/experiments/exp114_common.py` | Frozen constants, paths, SE(3) math, failure taxonomy, I/O | Single-thread BLAS env vars set prior to NumPy/SciPy imports |
| `scripts/experiments/exp114_motion_surface.py` | Builds 11 core conditions (`A0..A7`) across All-11 | All 11/11 seqs: `HE_diff=0.00e+00`, `A5_diff=0.00e+00` |
| `scripts/experiments/exp114_perturbations.py` | Deterministic axis (72/seq), joint (200/seq), ray (15/seq) generator | SVD projection (`project_se3_so3`) handles KITTI `calib.txt` ~`1e-8` rounding; `seed=114` |
| `scripts/experiments/prepare_exp114_dt_inits.py` | Glue script converting `seq_{seq}_inits.json` → 5 per-group JSONs | Added because `exp114_dt_runner.py` resolves `seq_{seq}_{group}.json` |
| `scripts/experiments/exp114_dt_runner.py` | Bit-exact in-memory / memmap vectorized DT runner | Contiguous float32 `dt_flat` buffer + Fortran-contiguous `J_transposed.T` layout |
| `scripts/experiments/exp114_basin_analysis.py` | Aggregates `solution_equivalence.csv`, basin CSVs, `failure_analysis.csv` | Schema-aligned to runner checkpoints (see Section 4) |
| `scripts/experiments/exp114_stats_and_tables.py` | Aggregates baseline regression, core/factorial/paired/budget/runtime | Emits 9 CSV/JSON deliverables |
| `scripts/experiments/analyze_exp114_core.py` | Analysis Agent A (`analysis_core.json`) | Tables 1–5, 9–12, Q1–2, Q5–17 |
| `scripts/experiments/analyze_exp114_basin.py` | Analysis Agent B (`analysis_basin.json`) | Tables 6–8, Q3–4, H1–H6, 1,446/1,446 cross-checks |
| `scripts/experiments/analyze_exp114.py` | Integration verifier & `exp114_summary.json` builder | Enforces file presence, 0 forbidden files, 0 NaN/Inf, exact parity |
| `scripts/experiments/run_exp114_all.sh` | Executable end-to-end reproducible runner | Uses `--seq all`, `PY_SYS` for Step 1, `PY` for Steps 0/1b/2–8 |

---

## 4. Schema Alignment Fix (`exp114_basin_analysis.py`)

Initial execution of `exp114_basin_analysis.py` produced empty numeric columns because of key mismatches against `exp114_dt_runner.py` checkpoints:

1. Runner stores `X_after_4x4`, `cost_after`, `eval_after`, top-level `eval_init`, and `alias_of` (e.g., `Seq 04` `A5` shares exact pose with `A4a/A4b/A5b` since `n_segs=1`).
2. Runner stores `114A` common-support metrics under `common_support_cost_vs_{gt_dt,full_dt}` and `active_jaccard_vs_{gt_dt,full_dt}`.
3. Perturbation metadata (`req_t_cm`, `req_r_deg`, `dir_id`, `axis_label`, `alpha`, `source_init`) lives under `run["meta"]`, and cond-IDs use `005cm_pX`, `1p0deg_pRx`, `0p1deg_D00`, `a025`.
4. `seq_{seq}_inits.json` does not repeat top-level `X_gt_4x4` (resolved from `conditions.A0_GT_DT.X_init_4x4` with `load_seq_base_meta(seq)["X_gt"]` fallback).

After patching, `tests/test_exp114_basin_analysis.py` passed **5/5** and all 4 primary CSVs (`572`, `792`, `792`, `4,400` rows) showed **0 empty required cells**.

---

## 5. `114f_FALL` Read-Only `np.memmap` Vectorization

Running `114f_FALL` with two concurrent streaming processes (`Seq 00`: `7.9 GiB`, `Seq 02`: `8.1 GiB`) caused page-cache thrashing (`34–35%` CPU), and even single-process disk streaming (`P=1`) exceeded 10 min on `Seq 00` due to Python `seek`/`read` syscall overhead.

Fix: for uniform-shape sequences where `dt_bin_bytes == n_valid * H * W * 4`, `run_seq_batch` wraps `tmp_fall_dt/seq_{seq}/dt_maps.bin` in a read-only `np.memmap(dtype=np.float32, mode="r")` and passes it to the vectorized `solve_dt_refine_inmem` solver (zero extra RAM copy; `tmp_fall_dt/` cleaned automatically after each sequence).

- **Parity verification (`Seq 01` same `dt_maps.bin`)**: `stream vs loop vs vec vs EXP-113C FALL` all achieved **`dx = 0.000e+00`** on both `A3_MULTI_HE_DT` and `A5_MULTI_HE_SURFACE_DT` (`I1` & `I2`). `Seq 04` also achieved **`dx = 0.0`**.
- **Runtime improvement**: `Seq 01` total dropped from `148.80 s` (streaming) to `32.27 s` (memmap vectorized), allowing `114f_FALL` (`01..10`) to finish in `12m21s` with peak RSS `6,947.5 MiB` and `tmp_fall_dt/` completely emptied.
- *Note on `Seq 01` old `workers=1` streaming run*: the canceled `task-4122` `seq_01_114f_FALL.json` differed from `workers=4` on `A3 I1` (`st=2, nfev=43` vs `st=0, nfev=45` cliff); it was deleted and regenerated with `workers=4` memmap vectorized so all 11 sequences share one consistent, `EXP-113C`-identical path.

---

## 6. Upstream Cache Reuse & Verification Summary

- Reused `EXP-113C` LiDAR edge points (`exp113_cache/dt_frames/seq_{seq}/{meta.json,pts_data.npy}`) and `EXP-113C` `A5` checkpoints (`part_c/seq_{seq}.json`) strictly read-only.
- **Unit test suites**: 57/57 total (`test_exp114_motion_surface.py`: 3/3 under `/usr/bin/python3`; remaining 4 suites: 54/54 under `.venv/bin/python`).
- **Baseline parity (`baseline_regression.csv`)**: `a5_f384_vs_exp113c_i1` (**11/11, `0.0`**), `a5_f384_vs_exp113c_i2` (**11/11, `0.0`**), `x_he_multi_vs_all11_cache` (**11/11, `0.0`**), `a5_xc3_vs_exp111_xc3` (**11/11, `0.0`**), `a5_f384_i2_all11_mean_t_vs_ref` (**`2.38672` vs `2.3867`, `tol_pass=1`**).
- **Integration audit (`analyze_exp114.py --require-docs`)**: `data=17/17`, `docs=2/2`, `forbidden=0`, `nan_inf=0`, `parity_all_ok=True`.
