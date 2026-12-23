#!/usr/bin/env python3
"""Generate the 4 required publication figures (PNG + PDF) for SPADE-EXP-103.

Output directory: results/exp103_ba_cluster_20261223/figures/
  1. fig1_all11_pose_rpe.{png,pdf}
  2. fig2_stage_coupling.{png,pdf}
  3. fig3_all11_c0_to_c3.{png,pdf}
  4. fig4_factorial_and_runtime.{png,pdf}
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P1_DIR = ROOT / "results/exp100_102_all11_20261223"
E103_DIR = ROOT / "results/exp103_ba_cluster_20261223"
FIG_DIR = E103_DIR / "figures"

SEQS = [f"{i:02d}" for i in range(11)]
COND_NAMES = ("C0_ORIG_D1", "C1_BA_D1", "C2_ORIG_CLUSTER", "C3_BA_CLUSTER")
COND_LABELS = ("C0\nOrig+D1", "C1\nBA+D1", "C2\nOrig+Cluster", "C3\nBA+Cluster")
COND_COLORS = {
    "C0_ORIG_D1": "#64748b",
    "C1_BA_D1": "#d97706",
    "C2_ORIG_CLUSTER": "#0d9488",
    "C3_BA_CLUSTER": "#2563eb",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {FIG_DIR / stem}.{{png,pdf}}")


def plot_fig1() -> None:
    pose_rows = _read_csv(P1_DIR / "camera_pose_quality_all11.csv")
    by_pose: dict[tuple[str, str, str], float] = {}
    for r in pose_rows:
        if r["lag"] == "10" and r["support"] == "all_valid":
            by_pose[(r["seq"], r["family"], r["cond"])] = float(r["t_rpe_med_m"])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), sharey=False)
    x = np.arange(len(SEQS))

    # Left: EXP-100 within-segment RPE@10 median (cm)
    ax = axes[0]
    for cond, col, ls, mk in [
        ("P0_Multi", "#334155", "-", "o"),
        ("P1", "#0d9488", "-", "s"),
        ("P2", "#d97706", "--", "^"),
        ("P3", "#2563eb", "-", "D"),
        ("P4", "#7c3aed", ":", "v"),
    ]:
        ys = [by_pose.get((s, "EXP100", cond), np.nan) * 100.0 for s in SEQS]
        ax.plot(x, ys, label=cond, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6)
    ax.set_xticks(x); ax.set_xticklabels(SEQS)
    ax.set_xlabel("KITTI Sequence")
    ax.set_ylabel("Within-Segment RPE@10 Median (cm)")
    ax.set_title("EXP-100: Pose Replacement (Corrected P0_Multi)")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(ncol=3, fontsize=8, frameon=True)

    # Right: EXP-102 Joint BA within-segment RPE@10 median (cm)
    ax = axes[1]
    for cond, col, ls, mk in [
        ("V0", "#334155", "-", "o"),
        ("V1", "#94a3b8", "--", "^"),
        ("V2", "#d97706", "-", "s"),
        ("V3", "#2563eb", "-", "D"),
    ]:
        ys = [by_pose.get((s, "EXP102", cond), np.nan) * 100.0 for s in SEQS]
        ax.plot(x, ys, label=cond, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=1.7)
    ax.set_xticks(x); ax.set_xticklabels(SEQS)
    ax.set_xlabel("KITTI Sequence")
    ax.set_ylabel("Within-Segment RPE@10 Median (cm)")
    ax.set_title("EXP-102: Sparse Schur Joint BA (V0 -> V3)")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(ncol=4, fontsize=8, frameon=True)

    fig.suptitle("Figure 1. KITTI 00–10 Within-Segment Camera RPE@10 (Corrected Fair Pairs)", fontsize=12, fontweight="bold", y=1.02)
    _save(fig, "fig1_all11_pose_rpe")


def plot_fig2() -> None:
    pose_rows = _read_csv(P1_DIR / "camera_pose_quality_all11.csv")
    cal_rows = _read_csv(P1_DIR / "calibration_all11.csv")
    by_pose = {
        (r["seq"], r["cond"]): float(r["t_rpe_med_m"])
        for r in pose_rows
        if r["family"] == "EXP102" and r["lag"] == "10" and r["support"] == "all_valid"
    }
    by_cal = {
        (r["seq"], r["cond"]): (float(r["c3_t_cm"]), float(r["dt_t_cm"]))
        for r in cal_rows
        if r["family"] == "EXP102"
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    dx_rpe, dy_c3, dy_dt = [], [], []
    for s in SEQS:
        dr = (by_pose[(s, "V3")] - by_pose[(s, "V0")]) * 100.0
        dc3 = by_cal[(s, "V3")][0] - by_cal[(s, "V0")][0]
        ddt = by_cal[(s, "V3")][1] - by_cal[(s, "V0")][1]
        dx_rpe.append(dr); dy_c3.append(dc3); dy_dt.append(ddt)

    # Panel A: ΔRPE10 vs ΔC3
    ax = axes[0]
    ax.axhline(0, color="#94a3b8", linestyle="--", linewidth=1)
    ax.axvline(0, color="#94a3b8", linestyle="--", linewidth=1)
    ax.scatter(dx_rpe, dy_c3, s=65, color="#2563eb", edgecolor="white", linewidth=0.7, zorder=3)
    for i, s in enumerate(SEQS):
        ax.annotate(s, (dx_rpe[i], dy_c3[i]), xytext=(5, 4), textcoords="offset points", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Δ RPE@10 Median (V3 − V0, cm)  [← better pose]")
    ax.set_ylabel("Δ Surface C3 Trans. Error (V3 − V0, cm)  [↓ better]")
    ax.set_title("Pose Improvement vs Surface C3 Change")
    ax.grid(True, alpha=0.25)

    # Panel B: ΔRPE10 vs ΔDT6 (staggered annotations to prevent overlap near y=0)
    ax = axes[1]
    ax.axhline(0, color="#94a3b8", linestyle="--", linewidth=1)
    ax.axvline(0, color="#94a3b8", linestyle="--", linewidth=1)
    ax.scatter(dx_rpe, dy_dt, s=65, color="#0d9488", edgecolor="white", linewidth=0.7, zorder=3)
    dt_offsets = {
        "00": (-16, 9), "01": (6, 4), "02": (5, 9), "03": (5, 7),
        "04": (6, -3), "05": (6, -12), "06": (-14, 9), "07": (-10, -14),
        "08": (6, -10), "09": (-16, -12), "10": (-14, -14),
    }
    for i, s in enumerate(SEQS):
        ax.annotate(s, (dx_rpe[i], dy_dt[i]), xytext=dt_offsets.get(s, (5, 4)), textcoords="offset points", fontsize=8.0, fontweight="bold")
    ax.set_xlabel("Δ RPE@10 Median (V3 − V0, cm)  [← better pose]")
    ax.set_ylabel("Δ Final DT6 Trans. Error (V3 − V0, cm)  [↓ better]")
    ax.set_title("Pose Improvement vs Final DT6 Change")
    ax.grid(True, alpha=0.25)

    fig.suptitle("Figure 2. Stage Coupling: Does Better Camera RPE@10 Yield Better Calibration?", fontsize=12, fontweight="bold", y=1.02)
    _save(fig, "fig2_stage_coupling")


def plot_fig3() -> None:
    cal_rows = _read_csv(E103_DIR / "exp103_calibration_per_seq.csv")
    by = {(r["seq"], r["cond"]): r for r in cal_rows}

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.6), sharex=True)
    x = np.arange(len(SEQS))
    w = 0.20

    # Top: DT6 Translation Error (cm)
    ax = axes[0]
    for ci, cname in enumerate(COND_NAMES):
        vals = [float(by[(s, cname)]["dt_t_cm"]) for s in SEQS]
        ax.bar(x + (ci - 1.5) * w, vals, width=w, color=COND_COLORS[cname], label=cname, edgecolor="white", linewidth=0.5)
    ax.axhline(5.0, color="#16a34a", linestyle="--", linewidth=1.0, label="5 cm target")
    ax.axhline(10.0, color="#dc2626", linestyle=":", linewidth=1.0, label="10 cm target")
    ax.set_ylabel("Final DT6 Translation Error (cm)")
    ax.set_title("Per-Sequence Final Translation Error (C0–C3, Always 6-DoF DT)")
    ax.set_ylim(0, 33.0)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(ncol=6, fontsize=8, frameon=True, loc="upper center")

    # Bottom: DT6 Rotation Error (deg)
    ax = axes[1]
    for ci, cname in enumerate(COND_NAMES):
        vals = [float(by[(s, cname)]["dt_r_deg"]) for s in SEQS]
        ax.bar(x + (ci - 1.5) * w, vals, width=w, color=COND_COLORS[cname], label=cname, edgecolor="white", linewidth=0.5)
    ax.axhline(0.2, color="#dc2626", linestyle="--", linewidth=1.0, label="0.2° target")
    ax.set_xticks(x); ax.set_xticklabels(SEQS)
    ax.set_xlabel("KITTI Sequence")
    ax.set_ylabel("Final DT6 Rotation Error (deg)")
    ax.set_title("Per-Sequence Final Rotation Error (C0–C3, Always 6-DoF DT)")
    ax.set_ylim(0, 0.72)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(ncol=5, fontsize=8, frameon=True, loc="upper center")

    fig.suptitle("Figure 3. SPADE-EXP-103: KITTI 00–10 Comparison Across C0–C3", fontsize=12, fontweight="bold", y=1.01)
    _save(fig, "fig3_all11_c0_to_c3")


def plot_fig4() -> None:
    fact_rows = _read_csv(E103_DIR / "exp103_factorial_effects.csv")
    summary = json.loads((E103_DIR / "exp103_summary.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    # Left: Factorial main/simple/interaction effects with 95% bootstrap CI (All 11 & Non-Hwy 10, DT6)
    ax = axes[0]
    eff_order = ["d_BA_main", "d_G_main", "d_BA_given_D1", "d_BA_given_G", "d_G_given_Orig", "d_G_given_BA", "d_int"]
    eff_labels = ["Δ_BA\n(main)", "Δ_G\n(main)", "Δ_BA|D1\n(C1-C0)", "Δ_BA|G\n(C3-C2)", "Δ_G|Orig\n(C2-C0)", "Δ_G|BA\n(C3-C1)", "Δ_int\n(inter.)"]
    y = np.arange(len(eff_order))

    f_lookup = {(r["subset"], r["stage"], r["effect"]): r for r in fact_rows}
    for offset, sub, col in [(-0.15, "All 11", "#2563eb"), (0.15, "Non-Hwy 10", "#0d9488")]:
        means, lo_e, hi_e = [], [], []
        for ef in eff_order:
            r = f_lookup[(sub, "DT6", ef)]
            m = float(r["mean_t_cm"])
            means.append(m)
            lo_e.append(m - float(r["ci95_lo_t_cm"]))
            hi_e.append(float(r["ci95_hi_t_cm"]) - m)
        ax.errorbar(means, y + offset, xerr=[lo_e, hi_e], fmt="o", color=col, capsize=3.5, markersize=5.5, label=sub)
    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=1.0)
    ax.set_yticks(y); ax.set_yticklabels(eff_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Translation Error Contrast (cm, negative = improved) ± 95% Boot CI")
    ax.set_title("2×2 Factorial Contrasts (DT6)")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(fontsize=8.5, frameon=True)

    # Right: Total runtime & Peak RSS per condition
    ax = axes[1]
    rt = summary["runtime"]
    xs = np.arange(len(COND_NAMES))
    t_ba = [rt[c]["total_with_ba_sum_s"] for c in COND_NAMES]
    t_cal = [rt[c]["calib_only_sum_s"] for c in COND_NAMES]
    ax.bar(xs, t_cal, width=0.55, color="#0d9488", label="Calib (PCA+GndPre+C3+DT)")
    ax.bar(xs, [tot - cal for tot, cal in zip(t_ba, t_cal)], bottom=t_cal, width=0.55, color="#d97706", label="V3 Joint BA (Full, Seq 00–10)")
    for i, c in enumerate(COND_NAMES):
        ax.text(i, t_ba[i] + max(t_ba) * 0.02, f"{t_ba[i]:.0f}s\n({rt[c]['max_peak_rss_mb']:.0f} MB)", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xs); ax.set_xticklabels(COND_LABELS, fontsize=8.5)
    ax.set_ylabel("Total Summed Runtime, All 11 Seqs (s)")
    ax.set_title("Compute Budget (Summed Single-Core Time & Max RSS)")
    ax.set_ylim(0, max(t_ba) * 1.35 if max(t_ba) > 0 else 10)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=True, loc="upper center", ncol=1)

    fig.suptitle("Figure 4. SPADE-EXP-103: Factorial Effect Decomposition & Compute Cost", fontsize=12, fontweight="bold", y=1.02)
    _save(fig, "fig4_factorial_and_runtime")


def main() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "figure.facecolor": "white",
    })
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()


if __name__ == "__main__":
    main()
