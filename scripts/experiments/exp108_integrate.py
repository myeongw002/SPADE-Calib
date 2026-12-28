#!/usr/bin/env python3
"""SPADE-EXP-108 Integration & cross-CSV integrity validation."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

OUT_DIR = Path("/home/myungw00/PROJECT/SPADE-Calib/results/exp108_sfm_reliability_20261228")
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp108_cache"
)


def _check_csv(path: Path) -> tuple[list[dict[str, str]], dict]:
    with path.open(newline="") as fh:
        r = csv.DictReader(fh)
        rows = list(r)
        cols = list(r.fieldnames or [])
    nan_inf = 0
    blanks = 0
    for row in rows:
        for v in row.values():
            if v == "":
                blanks += 1
            elif v.lower() in ("nan", "inf", "-inf"):
                nan_inf += 1
    return rows, {"rows": len(rows), "cols": len(cols), "blanks": blanks, "nan_inf": nan_inf}


def main() -> None:
    aa = json.loads((CACHE_DIR / "agent_a_summary.json").read_text())
    ab = json.loads((CACHE_DIR / "agent_b_summary.json").read_text())

    csv_names = [
        "sfm_quality_per_seq.csv",
        "landmark_uncertainty_summary.csv",
        "empirical_stability.csv",
        "normal_reliability.csv",
        "correspondence_quality.csv",
        "reliability_prediction.csv",
        "seq04_failure_groups.csv",
        "optimization_contribution.csv",
    ]
    tables = {}
    checks = {}
    for nm in csv_names:
        rows, st = _check_csv(OUT_DIR / nm)
        tables[nm] = rows
        checks[nm] = st

    # Parity check across all 11 sfm_cache_seq_*.json
    parity_rows = []
    for i in range(11):
        s = f"{i:02d}"
        m = json.loads((CACHE_DIR / f"sfm_cache_seq_{s}.json").read_text())
        parity_rows.append({
            "seq": s,
            "n_lm": m["n_lm_total"],
            "n_uniq_pid": m["n_unique_active_pids"],
            "max_d_pc_m": m["max_pc_diff_all_m"],
            "max_d_r0_m": m["max_r0_diff_all_m"],
            "max_d_w_eff": m["max_w_diff_all"],
            "pass": m["pass"],
            "seq04_f102_active_hits": m["seq04_f102_active_hits"],
        })

    # Key correspondence_quality summary for E2 & E3 (it0 / it1 / it5)
    cq_agg = {}
    for cond in ("E2_PGO_WIN", "E3_PGO_SEG"):
        for st in ("Coarse_it0", "Coarse_it1", "Fine_it5"):
            sub = [r for r in tables["correspondence_quality.csv"] if r["cond"] == cond and r["stage"] == st]
            cq_agg[f"{cond}_{st}"] = {
                "n_res_tot": sum(int(r["n_res"]) for r in sub),
                "fixed_rgt_med_cm_seq_mean": round(float(np.mean([float(r["fixed_rgt_med_cm"]) for r in sub])), 3),
                "fixed_gt25cm_pct_seq_mean": round(float(np.mean([float(r["fixed_gt25cm_pct"]) for r in sub])), 2),
                "gt_rematch_kept_pct_seq_mean": round(float(np.mean([float(r["gt_rematch_kept_pct"]) for r in sub])), 2),
                "gt_rematch_plane_chg_pct_seq_mean": round(float(np.mean([float(r["gt_rematch_plane_chg_pct"]) for r in sub])), 2),
            }

    # Seq 01, 02, 04, 06, 07 E2 Fine_it5 & Coarse_it0 snapshot
    focus_seqs = {}
    for s in ("01", "02", "04", "06", "07"):
        q = next(r for r in tables["sfm_quality_per_seq.csv"] if r["seq"] == s)
        n = next(r for r in tables["normal_reliability.csv"] if r["seq"] == s)
        st = next(r for r in tables["empirical_stability.csv"] if r["seq"] == s)
        c0 = next(r for r in tables["correspondence_quality.csv"] if r["seq"] == s and r["cond"] == "E2_PGO_WIN" and r["stage"] == "Coarse_it0")
        c5 = next(r for r in tables["correspondence_quality.csv"] if r["seq"] == s and r["cond"] == "E2_PGO_WIN" and r["stage"] == "Fine_it5")
        focus_seqs[s] = {
            "depth_med_m": float(q["depth_med_m"]),
            "s_depth_med_cm": float(q["sigma_depth_med_cm"]),
            "tri_med_deg": float(q["tri_max_med_deg"]),
            "reproj_med_px": float(q["reproj_med_px"]),
            "norm_std_fix_deg": float(n["norm_std_cov_fix_med_deg"]),
            "p2np_pct": float(n["p_to_np_pct"]),
            "r_pred_emp_depth": float(st["spearman_pred_vs_emp_depth"]),
            "e2_it0_rgt_med_cm": float(c0["fixed_rgt_med_cm"]),
            "e2_it0_gt25_pct": float(c0["fixed_gt25cm_pct"]),
            "e2_it5_rgt_med_cm": float(c5["fixed_rgt_med_cm"]),
            "e2_it5_gt25_pct": float(c5["fixed_gt25cm_pct"]),
        }

    # Pool-level AUROC 25cm for comparison vs macro
    pooled_pred = [
        r for r in tables["reliability_prediction.csv"]
        if r["scope"] == "pooled_E2"
    ]
    uniq_pred = [
        r for r in tables["reliability_prediction.csv"]
        if r["scope"] == "unique_pid_E2"
    ]

    summary = {
        "experiment": "SPADE-EXP-108",
        "csv_checks": checks,
        "parity_all_11": parity_rows,
        "parity_all_pass": all(r["pass"] for r in parity_rows),
        "max_pc_diff_all11_m": max(r["max_d_pc_m"] for r in parity_rows),
        "max_r0_diff_all11_m": max(r["max_d_r0_m"] for r in parity_rows),
        "agent_a_elapsed_s": aa["elapsed_s"],
        "agent_a_max_scale_err": aa["max_scale_identity_rel_err"],
        "agent_a_jump_detection": aa["per_seq_jump_info"],
        "agent_b_elapsed_s": ab["elapsed_s"],
        "n_e2_eval_rows": ab["n_e2_eval_rows"],
        "correspondence_quality_summary": cq_agg,
        "focus_seqs": focus_seqs,
        "macro_prediction": ab["macro_prediction"],
        "pooled_prediction": pooled_pred,
        "unique_pid_prediction": uniq_pred,
        "optimization_contribution": ab["optimization_contribution"],
        "quadrants": ab["quadrants"],
        "seq04_failure_groups": ab["seq04_failure_groups"],
    }
    (OUT_DIR / "exp108_summary.json").write_text(json.dumps(summary, indent=2))
    print("EXP-108 INTEGRATION OK")
    print("CSV Checks:", json.dumps(checks, indent=2))
    print("Correspondence Quality Summary:", json.dumps(cq_agg, indent=2))
    print("Focus Seqs:", json.dumps(focus_seqs, indent=2))


if __name__ == "__main__":
    main()
