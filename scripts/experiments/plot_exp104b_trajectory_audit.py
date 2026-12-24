#!/usr/bin/env python3
"""Generate the 4 required publication figures (PNG + PDF) for SPADE-EXP-104B.

Output directory: results/exp104b_trajectory_audit_20261224/figures/
  1. fig1_window_ate_all11.{png,pdf}
  2. fig2_anchor_distance_error.{png,pdf}
  3. fig3_segment_length_vs_drift.{png,pdf}
  4. fig4_seq01_outlier_diagnosis.{png,pdf}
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
OUT_DIR = ROOT / "results/exp104b_trajectory_audit_20261224"
FIG_DIR = OUT_DIR / "figures"
CACHE = Path("/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp104_cache")

SEQS = [f"{i:02d}" for i in range(11)]
METHODS = ("L0_GLIM", "L1_BALM_LOCAL", "L2_BALM_PGO")
MLABELS = {"L0_GLIM": "L0 GLIM64", "L1_BALM_LOCAL": "L1 BALM2 Local", "L2_BALM_PGO": "L2 BALM2 + PGO"}
MCOLORS = {"L0_GLIM": "#dc2626", "L1_BALM_LOCAL": "#0d9488", "L2_BALM_PGO": "#2563eb"}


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
    """Figure 1: All-11 Window-level SE(3) Umeyama ATE (L0 vs L1 vs L2)."""
    wa = _read_csv(OUT_DIR / "window_ate.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left: Per-sequence window-median ATE_t RMSE (cm)
    ax = axes[0]
    x = np.arange(len(SEQS))
    w = 0.27
    for ci, m in enumerate(METHODS):
        ys = [
            float(np.median([float(r["ate_t_rmse_cm"]) for r in wa if r["seq"] == s and r["method"] == m]))
            for s in SEQS
        ]
        ax.bar(x + (ci - 1) * w, ys, width=w, color=MCOLORS[m], label=MLABELS[m], edgecolor="white", linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(SEQS)
    ax.set_xlabel("KITTI Sequence")
    ax.set_ylabel("Window SE(3) ATE_t RMSE Median (cm)")
    ax.set_title("Per-Sequence Window-Level ATE (Median over 395 Windows)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.legend(fontsize=8.2, frameon=True, loc="upper right")

    # Right: Empirical CDF over all 395 windows
    ax = axes[1]
    for m in METHODS:
        vals = np.sort([float(r["ate_t_rmse_cm"]) for r in wa if r["method"] == m])
        cdf = np.arange(1, len(vals) + 1) / len(vals)
        ax.plot(vals, cdf, color=MCOLORS[m], linewidth=2.0, label=f"{MLABELS[m]} (med={np.median(vals):.2f} cm)")
    ax.set_xlim(0, min(60.0, float(np.percentile([float(r["ate_t_rmse_cm"]) for r in wa], 98))))
    ax.set_xlabel("Window SE(3) ATE_t RMSE (cm)")
    ax.set_ylabel("Cumulative Fraction of Windows")
    ax.set_title("Window ATE Distribution CDF (n = 395)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.0, frameon=True, loc="lower right")

    fig.suptitle("Figure 1. Fair Window-Level SE(3) Umeyama ATE (scale = 1, Exact Common Frame IDs)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "fig1_window_ate_all11")


def plot_fig2() -> None:
    """Figure 2: Anchor distance vs Translation & Rotation Error (frame & GT path distance)."""
    rows = _read_csv(OUT_DIR / "anchor_distance_error.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.6))

    for col_i, (btype, bins, xlabel) in enumerate([
        ("frame_dist", ["1-10", "11-20", "21-30", "31-40"], "Frame Distance from Window Anchor |f − a|"),
        ("gt_path_dist_m", ["0-10m", "10-20m", "20-40m", "40-60m", ">=60m"], "GT Path Distance from Window Anchor (m)"),
    ]):
        xs = np.arange(len(bins))
        # Top: Translation RMSE (cm)
        ax = axes[0, col_i]
        for m, mk, ls in [("L0_GLIM", "o", "--"), ("L1_BALM_LOCAL", "s", "-"), ("L2_BALM_PGO", "D", "-")]:
            ys = [float([r for r in rows if r["bin_type"] == btype and r["bin_label"] == b and r["method"] == m][0]["t_rmse_cm"]) for b in bins]
            ax.plot(xs, ys, marker=mk, linestyle=ls, color=MCOLORS[m], linewidth=1.9, markersize=6, label=MLABELS[m])
        ax.set_xticks(xs); ax.set_xticklabels(bins)
        ax.set_ylabel("Anchor-Relative Trans. RMSE (cm)")
        ax.set_title(f"Translation Error vs {btype}")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.0, frameon=True, loc="upper left")

        # Bottom: Rotation RMSE (deg)
        ax = axes[1, col_i]
        for m, mk, ls in [("L0_GLIM", "o", "--"), ("L1_BALM_LOCAL", "s", "-"), ("L2_BALM_PGO", "D", "-")]:
            ys = [float([r for r in rows if r["bin_type"] == btype and r["bin_label"] == b and r["method"] == m][0]["r_rmse_deg"]) for b in bins]
            ax.plot(xs, ys, marker=mk, linestyle=ls, color=MCOLORS[m], linewidth=1.9, markersize=6, label=MLABELS[m])
        ax.set_xticks(xs); ax.set_xticklabels(bins)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Anchor-Relative Rot. RMSE (deg)")
        ax.set_title(f"Rotation Error vs {btype}")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.0, frameon=True, loc="upper left")

    fig.suptitle("Figure 2. Anchor-Relative Pose Error vs Distance from Window Anchor (395 Windows)", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, "fig2_anchor_distance_error")


def plot_fig3() -> None:
    """Figure 3: Segment length vs SE(3) ATE & Endpoint Drift (117 Segments, L0 vs L2)."""
    rows = _read_csv(OUT_DIR / "segment_ate.csv")
    bins = ["<=100", "101-200", "201-400", ">=401"]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.5))

    # Panel A: Segment ATE RMSE vs Path Length (log-log scatter)
    ax = axes[0]
    for m, mk in [("L0_GLIM", "o"), ("L2_BALM_PGO", "x")]:
        rs = [r for r in rows if r["method"] == m]
        px = np.array([float(r["path_len_m"]) for r in rs])
        py = np.array([float(r["ate_t_rmse_cm"]) / 100.0 for r in rs])
        ax.scatter(px, py, s=28, alpha=0.72, color=MCOLORS[m], marker=mk, label=MLABELS[m])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Segment Path Length (m)")
    ax.set_ylabel("Segment SE(3) ATE_t RMSE (m)")
    ax.set_title("Segment ATE vs Path Length (n = 117)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=8.2, frameon=True)

    # Panel B: Median ATE_t RMSE (cm) by Segment Length Bin
    ax = axes[1]
    x = np.arange(len(bins))
    w = 0.36
    for ci, m in enumerate(("L0_GLIM", "L2_BALM_PGO")):
        ys = [
            float(np.median([float(r["ate_t_rmse_cm"]) for r in rows if r["method"] == m and r["seg_len_bin"] == b]))
            for b in bins
        ]
        ax.bar(x + (ci - 0.5) * w, ys, width=w, color=MCOLORS[m], label=MLABELS[m], edgecolor="white")
    counts = [sum(1 for r in rows if r["method"] == "L0_GLIM" and r["seg_len_bin"] == b) for b in bins]
    ax.set_xticks(x); ax.set_xticklabels([f"{b}\n(n={c})" for b, c in zip(bins, counts)], fontsize=8.5)
    ax.set_ylabel("Median Segment ATE_t RMSE (cm)")
    ax.set_title("ATE by Segment Length (Frames)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, frameon=True)

    # Panel C: Median Endpoint Drift % by Segment Length Bin
    ax = axes[2]
    for ci, m in enumerate(("L0_GLIM", "L2_BALM_PGO")):
        ys = [
            float(np.median([float(r["endpoint_drift_pct"]) for r in rows if r["method"] == m and r["seg_len_bin"] == b]))
            for b in bins
        ]
        ax.bar(x + (ci - 0.5) * w, ys, width=w, color=MCOLORS[m], label=MLABELS[m], edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels([f"{b}\n(n={c})" for b, c in zip(bins, counts)], fontsize=8.5)
    ax.set_ylabel("Median Endpoint Drift / Path Length (%)")
    ax.set_title("Endpoint Drift (%) by Segment Length")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, frameon=True)

    fig.suptitle("Figure 3. Segment-Level Accuracy & Drift vs Length: Raw GLIM64 vs BALM2 + Segment PGO", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "fig3_segment_length_vs_drift")


def plot_fig4() -> None:
    """Figure 4: Seq 01 Segment 0 Outlier Diagnosis (XY, Drift vs Frame, RPE10, PGO Step Diff)."""
    tr = json.loads((CACHE / "seq01_seg0_exp104b_trace.json").read_text())
    fids = np.array(tr["frame_ids"])
    gt_xy = np.array(tr["gt_xy"])
    gl_ff = np.array(tr["glim_ff_xy"])
    pg_ff = np.array(tr["pgo_ff_xy"])
    wb = tr["win_bounds"]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.2))

    # Top-left: First-frame aligned XY trajectory
    ax = axes[0, 0]
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], color="#111827", linewidth=2.2, label="GT LiDAR")
    ax.plot(gl_ff[:, 0], gl_ff[:, 1], color="#dc2626", linestyle="--", linewidth=1.6, label=f"L0 GLIM (end={tr['e_t_glim_ff_m'][-1]:.1f} m)")
    ax.plot(pg_ff[:, 0], pg_ff[:, 1], color="#2563eb", linewidth=1.6, label=f"L2 PGO (end={tr['e_t_pgo_ff_m'][-1]:.1f} m)")
    ax.scatter([gt_xy[0, 0]], [gt_xy[0, 1]], s=55, color="#16a34a", zorder=5, label="Start (f=0)")
    ax.set_xlabel("World X (m)"); ax.set_ylabel("World Y (m)")
    ax.set_title("Seq 01 Seg 0: First-Frame Aligned XY Trajectory")
    ax.axis("equal")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, frameon=True, loc="best")

    # Top-right: Cumulative First-Frame Translation & Rotation Error vs Frame
    ax = axes[0, 1]
    ax.plot(fids, tr["e_t_glim_ff_m"], color="#dc2626", linestyle="--", linewidth=1.7, label="GLIM Trans. Err (m)")
    ax.plot(fids, tr["e_t_pgo_ff_m"], color="#2563eb", linewidth=1.7, label="PGO Trans. Err (m)")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Translation Error (m)")
    ax2 = ax.twinx()
    ax2.plot(fids, tr["e_r_glim_ff_deg"], color="#fca5a5", linestyle=":", linewidth=1.5, label="GLIM Rot. Err (°)")
    ax2.plot(fids, tr["e_r_pgo_ff_deg"], color="#93c5fd", linestyle=":", linewidth=1.5, label="PGO Rot. Err (°)")
    ax2.set_ylabel("Rotation Error (deg)")
    ax.set_title("Cumulative Error vs Frame (First-Frame Aligned)")
    ax.grid(True, alpha=0.25)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, frameon=True, loc="upper left")

    # Bottom-left: RPE10 Translation Error vs Frame with Window Boundaries
    ax = axes[1, 0]
    r10_f = np.array(tr["rpe10_fi"])
    for wid, ws, we, anc in wb:
        ax.axvline(ws, color="#cbd5e1", linestyle=":", linewidth=0.7, zorder=0)
    ax.plot(r10_f, np.array(tr["rpe10_glim_cm"]) / 100.0, color="#dc2626", linestyle="--", alpha=0.85, linewidth=1.3, label=f"GLIM (RMSE={tr['contrib']['glim_rpe10_rmse_cm']/100:.2f} m)")
    ax.plot(r10_f, np.array(tr["rpe10_pgo_cm"]) / 100.0, color="#2563eb", alpha=0.9, linewidth=1.3, label=f"PGO (RMSE={tr['contrib']['pgo_rpe10_rmse_cm']/100:.2f} m)")
    ax.set_xlabel("Frame Index (pair start f_i)")
    ax.set_ylabel("RPE@10 Translation Error (m)")
    ax.set_title(f"RPE@10 vs Frame (Top-5 = {tr['contrib']['top5_sq_pct']:.1f}% of Sq. Err)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, frameon=True, loc="upper left")

    # Bottom-right: GT Relative Motion (m / 10 frames) & PGO Step Correction vs Frame
    ax = axes[1, 1]
    ax.plot(r10_f, tr["rpe10_gt_rel_m"], color="#0d9488", linewidth=1.6, label="GT Motion ||Δt_10|| (m)")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("GT 10-Frame Translation (m)", color="#0d9488")
    ax3 = ax.twinx()
    ax3.plot(fids, np.array(tr["pgo_step_corr_m"]) * 100.0, color="#7c3aed", linewidth=1.0, alpha=0.8, label="PGO vs BALM Step Diff (cm)")
    ax3.set_ylabel("PGO Step Correction (cm)", color="#7c3aed")
    ax.set_title("Motion Speed vs PGO–BALM Step Diff (w7/w8 Slip)")
    ax.grid(True, alpha=0.25)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax3.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.6, frameon=True, loc="upper left")

    fig.suptitle("Figure 4. KITTI Seq 01 Segment 0 (940 Frames, Highway) Drift & Outlier Diagnosis", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, "fig4_seq01_outlier_diagnosis")


def main() -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.0, "axes.labelsize": 9.2, "figure.facecolor": "white"})
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()


if __name__ == "__main__":
    main()
