#!/usr/bin/env python3
"""EXP-107 Phase 3 integration: merge Agent A provenance into Agent B LOO table and compute cross-agent summary."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

REPO = Path("/home/myungw00/PROJECT/SPADE-Calib")
OUT_DIR = REPO / "results/exp107_overlap_redundancy_20261228"
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp107_cache"
)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _safe_float(v: str) -> float | None:
    if v is None or v == "":
        return None
    x = float(v)
    return x if math.isfinite(x) else None


def _corr_pair(xs: list[float], ys: list[float]) -> dict[str, float | int | None]:
    if len(xs) < 3 or np.std(xs) == 0.0 or np.std(ys) == 0.0:
        return {"n": len(xs), "pearson": None, "spearman": None}
    pr = float(pearsonr(xs, ys).statistic)
    sr = float(spearmanr(xs, ys).statistic)
    return {"n": len(xs), "pearson": round(pr, 4), "spearman": round(sr, 4)}


def main() -> None:
    agent_a = json.loads((CACHE_DIR / "agent_a_summary.json").read_text())
    agent_b = json.loads((CACHE_DIR / "agent_b_summary.json").read_text())

    # 1. Load per-seq regression parity from diag_seq_*_done.json
    regression_rows = []
    for p in sorted(CACHE_DIR.glob("diag_seq_*_done.json")):
        d = json.loads(p.read_text())
        regression_rows.append(d)

    # 2. Load CSVs & validate
    inv_fields, inv_rows = _read_csv(OUT_DIR / "physical_cluster_inventory.csv")
    loo_fields, loo_rows = _read_csv(OUT_DIR / "loo_update_influence.csv")
    pso_fields, pso_rows = _read_csv(OUT_DIR / "plane_support_overlap.csv")
    obs_fields, obs_rows = _read_csv(OUT_DIR / "observation_redundancy.csv")
    info_fields, info_rows = _read_csv(OUT_DIR / "information_contribution.csv")
    grad_fields, grad_rows = _read_csv(OUT_DIR / "gradient_contribution.csv")
    s04_fields, s04_rows = _read_csv(OUT_DIR / "seq04_e2_e3_comparison.csv")

    # Verify blank cells in loo_rows are strictly nl_* cols when nl_verified == '0'
    nl_cols = {
        "nl_orig_dt_cm",
        "nl_loo_dt_cm",
        "nl_infl_t_cm",
        "nl_dtz_orig_cm",
        "nl_dtz_loo_cm",
        "nl_loo_rank",
        "nl_loo_allow_rot",
        "nl_opt_ok",
    }
    unexpected_blanks = 0
    bad_nonfinite = 0
    n_nl_unverified = 0
    for r in loo_rows:
        is_nl = r.get("nl_verified") == "1"
        if not is_nl:
            n_nl_unverified += 1
        for k, v in r.items():
            if v == "":
                if is_nl or k not in nl_cols:
                    unexpected_blanks += 1
            elif v.lower() in ("nan", "inf", "-inf"):
                bad_nonfinite += 1

    # 3. Merge provenance from physical_cluster_inventory.csv into loo_update_influence.csv
    inv_idx: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in inv_rows:
        inv_idx[(r["seq"], r["cond"], r["cluster_id"])] = r

    merge_cols = [
        "has_shared_raw_pts",
        "overlap_source",
        "max_overlap_coeff",
        "mean_overlap_coeff",
        "normal_spread_deg",
        "offset_spread_cm",
    ]
    out_loo_fields = [c for c in loo_fields]
    for c in merge_cols:
        if c not in out_loo_fields:
            out_loo_fields.append(c)

    matched = 0
    unmatched = 0
    for r in loo_rows:
        inv = inv_idx.get((r["seq"], r["cond"], r["cid"]))
        if inv is None:
            unmatched += 1
            for c in merge_cols:
                r[c] = ""
        else:
            matched += 1
            for c in merge_cols:
                r[c] = inv[c]

    _write_csv(OUT_DIR / "loo_update_influence.csv", out_loo_fields, loo_rows)

    # 4. Cross-agent analysis: shared vs non-shared clusters in LOO table
    shared_vs_nonshared: dict[str, dict] = {}
    for cond in ("E2_PGO_WIN", "E3_PGO_SEG"):
        sh_infl, nsh_infl = [], []
        sh_hess, nsh_hess = [], []
        sh_grad, nsh_grad = [], []
        mw_infl, sw_infl = [], []
        for r in loo_rows:
            if r["cond"] != cond or r["has_shared_raw_pts"] == "":
                continue
            infl = float(r["infl_recomp_t_cm"])
            hv0 = float(r["hess_v0_share"])
            gv0 = float(r["grad_v0_abs_share"])
            if int(r["has_shared_raw_pts"]) == 1:
                sh_infl.append(infl)
                sh_hess.append(hv0)
                sh_grad.append(gv0)
            else:
                nsh_infl.append(infl)
                nsh_hess.append(hv0)
                nsh_grad.append(gv0)
            if int(r["n_wins"]) >= 2:
                mw_infl.append(infl)
            else:
                sw_infl.append(infl)

        def _stats(arr: list[float]) -> dict[str, float | int]:
            if not arr:
                return {"n": 0, "med": 0.0, "p90": 0.0, "mean": 0.0, "max": 0.0}
            a = np.asarray(arr, dtype=float)
            return {
                "n": int(len(a)),
                "med": round(float(np.median(a)), 4),
                "p90": round(float(np.percentile(a, 90)), 4),
                "mean": round(float(np.mean(a)), 4),
                "max": round(float(np.max(a)), 4),
            }

        shared_vs_nonshared[cond] = {
            "shared_raw_pts": {
                "infl_recomp_t_cm": _stats(sh_infl),
                "hess_v0_share": _stats(sh_hess),
                "grad_v0_abs_share": _stats(sh_grad),
            },
            "non_shared_raw_pts": {
                "infl_recomp_t_cm": _stats(nsh_infl),
                "hess_v0_share": _stats(nsh_hess),
                "grad_v0_abs_share": _stats(nsh_grad),
            },
            "multi_win_ge2": {"infl_recomp_t_cm": _stats(mw_infl)},
            "single_win_1": {"infl_recomp_t_cm": _stats(sw_infl)},
        }

    # 5. Per-seq raw-point reuse vs E2 errors & obs metrics (ALL seqs)
    # Build per-seq map from plane_support_overlap subset==ALL
    seq_reuse: dict[str, dict[str, float | int]] = {}
    for r in pso_rows:
        if r["subset"] == "ALL" and r["seq"] != "ALL":
            seq_reuse[r["seq"]] = {
                "n_segs": int(r["n_segs"]),
                "n_windows": int(r["n_windows"]),
                "n_filtered_planes": int(r["n_filtered_planes"]),
                "total_plane_inlier_pts": int(r["total_plane_inlier_pts"]),
                "unique_inlier_raw_pts": int(r["unique_inlier_raw_pts"]),
                "shared_raw_pt_ratio": float(r["shared_raw_pt_ratio"]),
                "raw_pt_mult_ratio": float(r["raw_pt_mult_ratio"]),
                "n_shared_pairs": int(r["n_pairs"]),
            }

    # Extract per-seq E2/E3 C3 and DT errors from diag_seq_*_done.json
    per_seq_errors: dict[str, dict] = {}
    for seq_i in range(11):
        s = f"{seq_i:02d}"
        done = json.loads((CACHE_DIR / f"diag_seq_{s}_done.json").read_text())
        per_seq_errors[s] = done["reg"]

    # Correlations between map-level shared_raw_pt_ratio and E2 calibration / info metrics (n=11 seqs)
    seqs = [f"{i:02d}" for i in range(11)]
    reuse_vec = [float(seq_reuse[s]["shared_raw_pt_ratio"]) for s in seqs]
    e2_c3_t = [float(per_seq_errors[s]["E2_PGO_WIN"]["c3_t_cm"]) for s in seqs]
    e2_dt_t = [float(per_seq_errors[s]["E2_PGO_WIN"]["dt_t_cm"]) for s in seqs]

    info_e2_c0 = {r["seq"]: r for r in info_rows if r["cond"] == "E2_PGO_WIN" and r["stage"] == "Coarse_it0"}
    info_e2_c5 = {r["seq"]: r for r in info_rows if r["cond"] == "E2_PGO_WIN" and r["stage"] == "Fine_it5"}
    lam_c0 = [float(info_e2_c0[s]["lambda_min_active"]) for s in seqs]
    lam_c5 = [float(info_e2_c5[s]["lambda_min_active"]) for s in seqs]
    dom_c0 = [float(info_e2_c0[s]["dom_cluster"]) for s in seqs]
    dom_c5 = [float(info_e2_c5[s]["dom_cluster"]) for s in seqs]

    seq_correlations = {
        "caveat": "n=11 sequences; descriptive correlations only (no causal claim).",
        "shared_raw_pt_ratio_vs_e2_c3_t_cm": _corr_pair(reuse_vec, e2_c3_t),
        "shared_raw_pt_ratio_vs_e2_dt_t_cm": _corr_pair(reuse_vec, e2_dt_t),
        "shared_raw_pt_ratio_vs_e2_it0_lambda_min": _corr_pair(reuse_vec, lam_c0),
        "shared_raw_pt_ratio_vs_e2_it5_lambda_min": _corr_pair(reuse_vec, lam_c5),
        "shared_raw_pt_ratio_vs_e2_it0_dom_cluster": _corr_pair(reuse_vec, dom_c0),
        "shared_raw_pt_ratio_vs_e2_it5_dom_cluster": _corr_pair(reuse_vec, dom_c5),
    }

    # Within-Loo correlations (spread / overlap vs LOO influence) on multi-window clusters
    spread_corrs: dict[str, dict] = {}
    for cond in ("E2_PGO_WIN", "E3_PGO_SEG"):
        ang_s, off_s, ov_s, infl_s, hv0_s, gv0_s = [], [], [], [], [], []
        for r in loo_rows:
            if r["cond"] != cond or int(r["n_wins"]) < 2:
                continue
            a = _safe_float(r["normal_spread_deg"])
            o = _safe_float(r["offset_spread_cm"])
            ov = _safe_float(r["max_overlap_coeff"])
            if a is not None and o is not None and ov is not None:
                ang_s.append(a)
                off_s.append(o)
                ov_s.append(ov)
                infl_s.append(float(r["infl_recomp_t_cm"]))
                hv0_s.append(float(r["hess_v0_share"]))
                gv0_s.append(float(r["grad_v0_abs_share"]))
        spread_corrs[cond] = {
            "caveat": "Pooled top-10 LOO cluster rows across seqs/iters; non-independent observations.",
            "normal_spread_deg_vs_infl_recomp_t_cm": _corr_pair(ang_s, infl_s),
            "offset_spread_cm_vs_infl_recomp_t_cm": _corr_pair(off_s, infl_s),
            "max_overlap_coeff_vs_infl_recomp_t_cm": _corr_pair(ov_s, infl_s),
            "hess_v0_share_vs_infl_recomp_t_cm": _corr_pair(hv0_s, infl_s),
            "grad_v0_abs_share_vs_infl_recomp_t_cm": _corr_pair(gv0_s, infl_s),
        }

    # Per-seq summary table for Table 1 / Table 2
    per_seq_table = []
    obs_idx = {
        (r["seq"], r["cond"], r["stage"]): r
        for r in obs_rows
        if r["scope"] == "SEQ"
    }
    for s in seqs:
        e2 = per_seq_errors[s]["E2_PGO_WIN"]
        e3 = per_seq_errors[s]["E3_PGO_SEG"]
        o_e2_0 = obs_idx.get((s, "E2_PGO_WIN", "Coarse_it0"), {})
        o_e2_5 = obs_idx.get((s, "E2_PGO_WIN", "Fine_it5"), {})
        o_e3_5 = obs_idx.get((s, "E3_PGO_SEG", "Fine_it5"), {})
        per_seq_table.append({
            "seq": s,
            "n_segs": seq_reuse[s]["n_segs"],
            "n_windows": seq_reuse[s]["n_windows"],
            "shared_raw_pt_ratio": round(seq_reuse[s]["shared_raw_pt_ratio"], 6),
            "raw_pt_mult_ratio": round(seq_reuse[s]["raw_pt_mult_ratio"], 6),
            "n_shared_pairs": seq_reuse[s]["n_shared_pairs"],
            "e2_it0_D_pid": float(o_e2_0["D_pid"]) if o_e2_0 else None,
            "e2_it5_D_pid": float(o_e2_5["D_pid"]) if o_e2_5 else None,
            "e3_it5_D_pid": float(o_e3_5["D_pid"]) if o_e3_5 else None,
            "e3_it5_qreuse": float(o_e3_5["query_plane_reuse"]) if o_e3_5 else None,
            "e2_c3_t_cm": round(float(e2["c3_t_cm"]), 4),
            "e2_dt_t_cm": round(float(e2["dt_t_cm"]), 4),
            "e2_dt_r_deg": round(float(e2["dt_r_deg"]), 4),
            "e3_c3_t_cm": round(float(e3["c3_t_cm"]), 4),
            "e3_dt_t_cm": round(float(e3["dt_t_cm"]), 4),
            "e3_dt_r_deg": round(float(e3["dt_r_deg"]), 4),
            "e2_it0_dom_cl": round(float(info_e2_c0[s]["dom_cluster"]), 4),
            "e2_it5_dom_cl": round(float(info_e2_c5[s]["dom_cluster"]), 4),
            "e2_it0_lam_min": round(float(info_e2_c0[s]["lambda_min_active"]), 3),
            "e2_it5_lam_min": round(float(info_e2_c5[s]["lambda_min_active"]), 3),
        })

    # Key E2 vs E3 aggregate metrics (sanity cross-check vs EXP-106)
    e2_dt_ts = [float(per_seq_errors[s]["E2_PGO_WIN"]["dt_t_cm"]) for s in seqs]
    e3_dt_ts = [float(per_seq_errors[s]["E3_PGO_SEG"]["dt_t_cm"]) for s in seqs]
    e2_dt_rs = [float(per_seq_errors[s]["E2_PGO_WIN"]["dt_r_deg"]) for s in seqs]
    e3_dt_rs = [float(per_seq_errors[s]["E3_PGO_SEG"]["dt_r_deg"]) for s in seqs]

    summary = {
        "experiment": "SPADE-EXP-107",
        "validation": {
            "loo_merge_matched": matched,
            "loo_merge_unmatched": unmatched,
            "loo_nl_unverified_rows": n_nl_unverified,
            "loo_unexpected_blanks": unexpected_blanks,
            "loo_nonfinite_values": bad_nonfinite,
            "row_counts": {
                "observation_redundancy.csv": len(obs_rows),
                "plane_support_overlap.csv": len(pso_rows),
                "physical_cluster_inventory.csv": len(inv_rows),
                "information_contribution.csv": len(info_rows),
                "gradient_contribution.csv": len(grad_rows),
                "loo_update_influence.csv": len(loo_rows),
                "seq04_e2_e3_comparison.csv": len(s04_rows),
            },
            "regression_parity_count": len(regression_rows) * 2,
            "regression_all_pass": all(
                bool(v.get("pass", False))
                for r in regression_rows
                for v in r.get("reg", {}).values()
            ),
        },
        "end_to_end_reproduction": {
            "E2_PGO_WIN": {
                "mean_dt_t_cm": round(float(np.mean(e2_dt_ts)), 4),
                "median_dt_t_cm": round(float(np.median(e2_dt_ts)), 4),
                "mean_dt_r_deg": round(float(np.mean(e2_dt_rs)), 4),
            },
            "E3_PGO_SEG": {
                "mean_dt_t_cm": round(float(np.mean(e3_dt_ts)), 4),
                "median_dt_t_cm": round(float(np.median(e3_dt_ts)), 4),
                "mean_dt_r_deg": round(float(np.mean(e3_dt_rs)), 4),
            },
        },
        "per_seq_table": per_seq_table,
        "shared_vs_nonshared_loo": shared_vs_nonshared,
        "seq_level_correlations": seq_correlations,
        "within_loo_multiwin_correlations": spread_corrs,
        "agent_a_highlights": {
            "totals": agent_a["plane_support_overlap"]["totals"],
            "shared_raw_pt_ratio": agent_a["plane_support_overlap"]["shared_raw_pt_ratio"],
            "raw_pt_mult_ratio": agent_a["plane_support_overlap"]["raw_pt_mult_ratio"],
            "observation_redundancy": agent_a["observation_redundancy"],
            "physical_cluster_inventory": agent_a["physical_cluster_inventory"],
            "fig1_seq04_wall_pair": agent_a["fig1_seq04_wall_pair"],
        },
        "agent_b_highlights": {
            "fd_gradient_check_summary": {
                k: v for k, v in agent_b["fd_gradient_check"].items() if k != "per_seq"
            },
            "additivity_checks_summary": {
                k: v for k, v in agent_b["additivity_checks"].items() if k != "abs_ge_1e9_examples"
            },
            "table3_info_concentration": agent_b["table3_info_concentration"],
            "table4_gradient_summary": agent_b["table4_gradient_summary"],
            "table5_loo_summary": agent_b["table5_loo_summary"],
            "seq04_e2_vs_e3_wall_x_pid_diff": agent_b["seq04_e2_vs_e3_wall_x_pid_diff"],
        },
    }

    (OUT_DIR / "exp107_summary.json").write_text(json.dumps(summary, indent=2))
    print("INTEGRATION OK")
    print("Validation:", json.dumps(summary["validation"], indent=2))
    print("End-to-end:", json.dumps(summary["end_to_end_reproduction"], indent=2))
    print("Shared vs non-shared (E2):", json.dumps(shared_vs_nonshared["E2_PGO_WIN"], indent=2))
    print("Seq correlations:", json.dumps(seq_correlations, indent=2))
    print("Multi-win LOO correlations (E2):", json.dumps(spread_corrs["E2_PGO_WIN"], indent=2))


if __name__ == "__main__":
    main()
