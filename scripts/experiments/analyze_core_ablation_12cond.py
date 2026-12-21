#!/usr/bin/env python3
"""Tasks 1 & 2: Complete 12-Condition Core Ablation & 12 Paired Stage-Contribution Analysis
using the existing saved `outputs/eval_core_ablation_af_all11_20261221/summary.json` (no re-run).

Outputs lightweight JSON + CSV summaries to `results/paper_audit_20261221/`.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC_JSON = ROOT / "outputs" / "eval_core_ablation_af_all11_20261221" / "summary.json"
OUT_DIR = ROOT / "results" / "paper_audit_20261221"

SEQS = ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]
SUBSETS = {
    "All_11": SEQS,
    "NonHwy_10": [s for s in SEQS if s != "01"],
    "Normal_9": [s for s in SEQS if s not in ("01", "04")],
    "Urban_8": [s for s in SEQS if s not in ("01", "03", "04")],
}

CONDS_12 = [
    "HE_Global",
    "HE_Multi",
    "C3_Global",
    "C3_Multi",
    "A_GlobHE_DT",
    "B_MultiHE_DT",
    "C_GlobHE_Surf_DT",
    "D_MultiHE_Surf_DT",
    "E1_Multi_Surf_J1",
    "E2_Multi_Surf_J5",
    "F1_Full_J1_DT",
    "F2_Full_J5_DT",
]

PAIRED_COMPS = [
    ("HE_Global", "HE_Multi", "Multi-scale HE effect"),
    ("HE_Global", "C3_Global", "Surface effect under Global scale"),
    ("HE_Multi", "C3_Multi", "Surface effect under Multi-scale"),
    ("C3_Global", "C3_Multi", "Multi-scale effect on Surface"),
    ("C3_Multi", "E1_Multi_Surf_J1", "Legacy J1 Joint standalone contribution"),
    ("C3_Multi", "E2_Multi_Surf_J5", "Proposed J5 Joint standalone contribution"),
    ("E1_Multi_Surf_J1", "E2_Multi_Surf_J5", "Legacy J1 vs Proposed J5"),
    ("C3_Multi", "D_MultiHE_Surf_DT", "DT standalone contribution after C3"),
    ("E1_Multi_Surf_J1", "F1_Full_J1_DT", "DT contribution after J1"),
    ("E2_Multi_Surf_J5", "F2_Full_J5_DT", "DT contribution after J5"),
    ("D_MultiHE_Surf_DT", "F1_Full_J1_DT", "Necessity of J1 in final output"),
    ("D_MultiHE_Surf_DT", "F2_Full_J5_DT", "Necessity of J5 in final output"),
]


def compute_subset_metrics(res: dict, cond: str, seqs: list[str]) -> dict:
    ts = np.array([res[s][cond]["t_cm"] for s in seqs], dtype=np.float64)
    rs = np.array([res[s][cond]["r_deg"] for s in seqs], dtype=np.float64)
    return {
        "n": len(seqs),
        "t_mean_cm": round(float(np.mean(ts)), 2),
        "t_med_cm": round(float(np.median(ts)), 2),
        "t_rmse_cm": round(float(np.sqrt(np.mean(ts ** 2))), 2),
        "r_mean_deg": round(float(np.mean(rs)), 3),
        "r_med_deg": round(float(np.median(rs)), 3),
        "t_lt_5cm": f"{int(np.sum(ts < 5.0))}/{len(seqs)}",
        "t_lt_10cm": f"{int(np.sum(ts < 10.0))}/{len(seqs)}",
        "r_lt_01deg": f"{int(np.sum(rs < 0.1))}/{len(seqs)}",
        "r_lt_02deg": f"{int(np.sum(rs < 0.2))}/{len(seqs)}",
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(SRC_JSON.read_text())
    res = data["results"]

    # 1. Per-sequence CSV & Subset Summary JSON/CSV
    subset_summary = {sub: {} for sub in SUBSETS}
    for sub, seqs in SUBSETS.items():
        for c in CONDS_12:
            subset_summary[sub][c] = compute_subset_metrics(res, c, seqs)

    with (OUT_DIR / "ablation_12cond_per_seq.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "condition", "t_cm", "tx_cm", "ty_cm", "tz_cm", "r_deg", "deg_multi", "j5_skipped"])
        for s in SEQS:
            meta = res[s]["meta"]
            j5_sk = bool(meta.get("j5_diag", {}).get("skipped", False))
            for c in CONDS_12:
                m = res[s][c]
                tx, ty, tz = m["xyz_cm"]
                w.writerow([s, c, m["t_cm"], tx, ty, tz, m["r_deg"], meta["deg_multi"], j5_sk])

    with (OUT_DIR / "ablation_12cond_subsets.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subset", "condition", "t_mean_cm", "t_med_cm", "t_rmse_cm", "r_mean_deg", "r_med_deg", "t<5cm", "t<10cm", "r<0.1d", "r<0.2d"])
        for sub in SUBSETS:
            for c in CONDS_12:
                m = subset_summary[sub][c]
                w.writerow([sub, c, m["t_mean_cm"], m["t_med_cm"], m["t_rmse_cm"], m["r_mean_deg"], m["r_med_deg"], m["t_lt_5cm"], m["t_lt_10cm"], m["r_lt_01deg"], m["r_lt_02deg"]])

    # 2. Paired Comparisons (12 required pairs)
    paired_out = []
    for base_c, tgt_c, desc in PAIRED_COMPS:
        per_seq = {}
        dt_list, dr_list, dtx_list, dty_list, dtz_list = [], [], [], [], []
        n_imp = n_deg = n_same = 0
        n_exec = n_fb = 0
        for s in SEQS:
            b = res[s][base_c]
            t = res[s][tgt_c]
            dt = round(t["t_cm"] - b["t_cm"], 2)
            dr = round(t["r_deg"] - b["r_deg"], 3)
            dax = [round(abs(t["xyz_cm"][i]) - abs(b["xyz_cm"][i]), 2) for i in range(3)]
            is_identical = (abs(dt) < 1e-6) and (abs(dr) < 1e-6)
            if is_identical:
                n_same += 1
                n_fb += 1
            else:
                n_exec += 1
                if dt < -0.05:
                    n_imp += 1
                elif dt > 0.05:
                    n_deg += 1
                else:
                    n_same += 1
            per_seq[s] = {
                "base_t": b["t_cm"], "tgt_t": t["t_cm"], "dt_cm": dt,
                "base_r": b["r_deg"], "tgt_r": t["r_deg"], "dr_deg": dr,
                "d_abs_xyz_cm": dax, "identical_or_fallback": is_identical,
            }
            dt_list.append(dt); dr_list.append(dr)
            dtx_list.append(dax[0]); dty_list.append(dax[1]); dtz_list.append(dax[2])

        dt_arr = np.array(dt_list)
        dr_arr = np.array(dr_list)
        # Executed-only stats (excluding identical/fallback)
        ex_seqs = [s for s in SEQS if not per_seq[s]["identical_or_fallback"]]
        dt_ex = np.array([per_seq[s]["dt_cm"] for s in ex_seqs]) if ex_seqs else np.array([0.0])
        dr_ex = np.array([per_seq[s]["dr_deg"] for s in ex_seqs]) if ex_seqs else np.array([0.0])

        paired_out.append({
            "base": base_c,
            "target": tgt_c,
            "purpose": desc,
            "all11_dt_mean": round(float(np.mean(dt_arr)), 2),
            "all11_dt_med": round(float(np.median(dt_arr)), 2),
            "all11_dr_mean": round(float(np.mean(dr_arr)), 3),
            "all11_dr_med": round(float(np.median(dr_arr)), 3),
            "all11_d_abs_xyz_med": [round(float(np.median(x)), 2) for x in (dtx_list, dty_list, dtz_list)],
            "executed_seqs": ex_seqs,
            "executed_dt_mean": round(float(np.mean(dt_ex)), 2),
            "executed_dt_med": round(float(np.median(dt_ex)), 2),
            "executed_dr_mean": round(float(np.mean(dr_ex)), 3),
            "counts_imp_deg_same": [n_imp, n_deg, n_same],
            "counts_exec_fb": [n_exec, n_fb],
            "per_seq": per_seq,
        })

    full_report = {
        "source_commit": data.get("git_commit"),
        "source_file": str(SRC_JSON.relative_to(ROOT)),
        "subset_summary": subset_summary,
        "paired_comparisons": paired_out,
    }
    (OUT_DIR / "task1_2_ablation_and_paired.json").write_text(json.dumps(full_report, indent=2))

    # Print concise readable tables
    print("================ TASK 1: ALL 12 CONDITIONS SUMMARY ================")
    for sub in ("All_11", "NonHwy_10", "Normal_9", "Urban_8"):
        print(f"\n--- {sub} ---")
        for c in CONDS_12:
            m = subset_summary[sub][c]
            print(
                f"  {c:18s} | t: mean={m['t_mean_cm']:6.2f} med={m['t_med_cm']:6.2f} rmse={m['t_rmse_cm']:6.2f}cm "
                f"| r: mean={m['r_mean_deg']:.3f} med={m['r_med_deg']:.3f}d "
                f"| t<5:{m['t_lt_5cm']:5s} <10:{m['t_lt_10cm']:5s} r<0.1:{m['r_lt_01deg']:5s} <0.2:{m['r_lt_02deg']:5s}"
            )

    print("\n================ TASK 2: 12 PAIRED COMPARISONS (ALL 11 & EXECUTED-ONLY) ================")
    for p in paired_out:
        imp, deg, same = p["counts_imp_deg_same"]
        ex, fb = p["counts_exec_fb"]
        print(
            f"  {p['base']:17s} -> {p['target']:17s} | imp/deg/same={imp}/{deg}/{same} (exec={ex},fb={fb}) "
            f"| all11 dt={p['all11_dt_mean']:+6.2f}(med {p['all11_dt_med']:+6.2f}) dr={p['all11_dr_mean']:+.3f} "
            f"| exec dt={p['executed_dt_mean']:+6.2f}(med {p['executed_dt_med']:+6.2f}) dr={p['executed_dr_mean']:+.3f}"
        )

    print("\n--- Per-seq Key Pair Diffs: C3->E2(J5), E1->E2, D->F2 ---")
    for idx in (5, 6, 11):
        p = paired_out[idx]
        print(f"\n[{p['base']} -> {p['target']}] ({p['purpose']})")
        for s in SEQS:
            ps = p["per_seq"][s]
            tag = " [FB/SAME]" if ps["identical_or_fallback"] else ""
            print(
                f"  {s}: t {ps['base_t']:6.2f}->{ps['tgt_t']:6.2f} ({ps['dt_cm']:+6.2f}cm) | "
                f"r {ps['base_r']:.3f}->{ps['tgt_r']:.3f} ({ps['dr_deg']:+.3f}d) | "
                f"d|xyz|={ps['d_abs_xyz_cm']}{tag}"
            )


if __name__ == "__main__":
    main()
