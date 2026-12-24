#!/usr/bin/env python3
"""Generate the 4 required publication figures (PNG + PDF) for SPADE-EXP-104.

Output directory: results/exp104_overlapping_balm2_20261224/figures/
  1. fig1_window_timeline.{png,pdf}
  2. fig2_lidar_trajectory_error.{png,pdf}
  3. fig3_seq04_local_vs_integrated_map.{png,pdf}
  4. fig4_all11_calibration_and_runtime.{png,pdf}
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp104_window_and_pgo import (
    generate_windows_w0,
    generate_windows_w1,
    generate_windows_w2,
)
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE, load_base_seq

OUT_DIR = ROOT / "results/exp104_overlapping_balm2_20261224"
FIG_DIR = OUT_DIR / "figures"

CONDS = (
    "W0_LEGACY",
    "W1_FULL_NONOVERLAP",
    "W2_FULL_OVERLAP",
    "W3_OVERLAP_PGO_LOCAL",
    "W4_OVERLAP_PGO_GLOBAL",
    "W5_GLIM_GLOBAL",
)
COND_SHORT = ("W0\nLegacy", "W1\nNon-Ov", "W2\nOverlap", "W3\nPGO-Loc", "W4\nPGO-Glb", "W5\nGLIM-Glb")
COND_COLORS = {
    "W0_LEGACY": "#64748b",
    "W1_FULL_NONOVERLAP": "#d97706",
    "W2_FULL_OVERLAP": "#0d9488",
    "W3_OVERLAP_PGO_LOCAL": "#2563eb",
    "W4_OVERLAP_PGO_GLOBAL": "#7c3aed",
    "W5_GLIM_GLOBAL": "#dc2626",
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
    """Figure 1: Existing (W0) vs Full Non-Overlap (W1) vs Overlap (W2) Window timeline on Seq 04 & Seq 01."""
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 5.4), gridspec_kw={"height_ratios": [1.0, 1.05]})
    for ax, seq, title in [
        (axes[0], "04", "KITTI Seq 04 (Segment 0: frames 0–260, L=261)"),
        (axes[1], "01", "KITTI Seq 01 (Segment 0: frames 0–939, L=940)"),
    ]:
        meta = json.loads((DEFAULT_ALL11_CACHE / f"seq_{seq}_base.json").read_text())
        a, b = int(meta["boundaries"][0]), int(meta["boundaries"][1])
        schemes = [
            ("W0_LEGACY\n(Sparse)", generate_windows_w0(0, a, b), "#64748b", 2.0),
            ("W1_FULL_NONOVERLAP\n(Contiguous)", generate_windows_w1(0, a, b), "#d97706", 1.0),
            ("W2_FULL_OVERLAP\n(size=81, step=60)", generate_windows_w2(0, a, b), "#2563eb", 0.0),
        ]
        # Highlight Seq 04 problematic Wall_X observation region [0, 35]
        if seq == "04":
            ax.axvspan(0, 35, color="#fecaca", alpha=0.55, zorder=0, label="Seq 04 Wall_X obs [0–35]")
        for label, specs, col, ybase in schemes:
            for idx, sp in enumerate(specs):
                y_off = (0.18 if (len(specs) > 1 and "OVERLAP" in label and idx % 2 == 1) else -0.18) if "OVERLAP" in label else 0.0
                rect = mpatches.Rectangle(
                    (sp.w_start, ybase + y_off - 0.16), sp.w_stop - sp.w_start, 0.32,
                    facecolor=col, edgecolor="white", linewidth=0.8, alpha=0.85, zorder=2,
                )
                ax.add_patch(rect)
                ax.plot(sp.anchor_frame, ybase + y_off, "o", color="white", markeredgecolor="black", markersize=4.5, zorder=3)
        ax.set_yticks([s[3] for s in schemes])
        ax.set_yticklabels([s[0] for s in schemes], fontsize=8.5)
        ax.set_xlim(a - 5, b + 5)
        ax.set_ylim(-0.55, 2.55)
        ax.set_xlabel("Frame Index")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.25)
        if seq == "04":
            ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle("Figure 1. BALM2 Window Coverage Timeline (Dots = Window Anchors, Stride = 2)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "fig1_window_timeline")


def plot_fig2() -> None:
    """Figure 2: GLIM64 (W5) vs Local BALM2 (W2) vs Integrated PGO (W4) LiDAR trajectory error."""
    rows = _read_csv(OUT_DIR / "lidar_pose_quality.csv")
    lags = [2, 10, 30, 60]
    methods = [
        ("W5_GLIM64", "W5 GLIM64 (Raw)", "#dc2626", "--", "o"),
        ("W2_BALM2_local", "W2 BALM2 Local (Within-Win)", "#0d9488", "-", "s"),
        ("W4_PGO_opt", "W4 BALM2 + Segment PGO", "#2563eb", "-", "D"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    # Left: Mean over All 11 seqs of segment-median RPE T (cm) vs lag
    ax = axes[0]
    for mkey, label, col, ls, mk in methods:
        ys_t = []
        for lg in lags:
            vals = [float(r["t_med_cm"]) for r in rows if r["method"] == mkey and int(r["lag_frames"]) == lg and r["t_med_cm"] not in ("", "nan")]
            ys_t.append(float(np.median(vals)) if vals else np.nan)
        ax.plot(lags, ys_t, label=label, color=col, linestyle=ls, marker=mk, markersize=6, linewidth=1.8)
    ax.set_xticks(lags)
    ax.set_xlabel("Lag (Frames, Stride-2 Optimized Scans)")
    ax.set_ylabel("LiDAR RPE Translation Median (cm)")
    ax.set_title("Multi-Lag Translation RPE (Median Across All Segments)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, frameon=True)

    # Right: Per-sequence RPE@10 median (cm) for W5 vs W4
    ax = axes[1]
    x = np.arange(len(ALL_SEQS))
    w = 0.27
    for ci, (mkey, label, col, _, _) in enumerate(methods):
        ys = []
        for s in ALL_SEQS:
            vals = [float(r["t_med_cm"]) for r in rows if r["seq"] == s and r["method"] == mkey and int(r["lag_frames"]) == 10 and r["t_med_cm"] not in ("", "nan")]
            ys.append(float(np.median(vals)) if vals else np.nan)
        ax.bar(x + (ci - 1) * w, ys, width=w, color=col, label=label, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(ALL_SEQS)
    ax.set_xlabel("KITTI Sequence")
    ax.set_ylabel("LiDAR RPE@10 Translation Median (cm)")
    ax.set_title("Per-Sequence LiDAR RPE@10 (Lag = 10 Frames)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.legend(fontsize=7.8, frameon=True, loc="upper right")

    fig.suptitle("Figure 2. LiDAR Trajectory Accuracy: Raw GLIM64 vs Local BALM2 vs Segment SE(3) PGO", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "fig2_lidar_trajectory_error")


def plot_fig3() -> None:
    """Figure 3: Seq 04 condition comparison of plane diversity, Wall_X GT residual, and Surface/DT error."""
    cal = [r for r in _read_csv(OUT_DIR / "calibration_per_seq.csv") if r["seq"] == "04"]
    cor = [r for r in _read_csv(OUT_DIR / "correspondence_quality.csv") if r["seq"] == "04"]
    pln = [r for r in _read_csv(OUT_DIR / "plane_quality.csv") if r["seq"] == "04"]
    by_cal = {r["cond"]: r for r in cal}
    by_cor = {r["cond"]: r for r in cor}
    by_pln = {r["cond"]: r for r in pln}

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4))
    xs = np.arange(len(CONDS))
    cols = [COND_COLORS[c] for c in CONDS]

    # Panel A: Plane count & Physical cluster count
    ax = axes[0]
    w = 0.38
    n_wx = [int(by_pln[c]["n_wx"]) for c in CONDS]
    n_cl = [int(by_pln[c]["n_phys_clusters"]) for c in CONDS]
    ax.bar(xs - w / 2, n_wx, width=w, color="#ef4444", label="Wall_X Planes", edgecolor="white")
    ax.bar(xs + w / 2, n_cl, width=w, color="#0d9488", label="All Phys. Clusters (B2)", edgecolor="white")
    ax.set_xticks(xs); ax.set_xticklabels(COND_SHORT, fontsize=7.8)
    ax.set_ylabel("Count (Seq 04)")
    ax.set_title("Wall_X Planes & Physical Clusters")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, frameon=True)

    # Panel B: Coarse_it0 GT-fixed Wall_X signed residual (cm)
    ax = axes[1]
    wx_r = [float(by_cor[c]["c0_rgt_wx_med_cm"]) if by_cor[c]["c0_rgt_wx_med_cm"] not in ("", "nan") else 0.0 for c in CONDS]
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.axhline(-35.57, color="#dc2626", linestyle="--", linewidth=1.1, label="EXP-099 ref (−35.6 cm)")
    bars = ax.bar(xs, wx_r, width=0.58, color=cols, edgecolor="white")
    for b, v in zip(bars, wx_r):
        ax.text(b.get_x() + b.get_width() / 2, v + (1.5 if v >= 0 else -4.0), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels(COND_SHORT, fontsize=7.8)
    ax.set_ylabel("Coarse_it0 GT Wall_X Residual Med (cm)")
    ax.set_title("Seq 04 Wall_X Signed Bias (r_GT)")
    ax.set_ylim(min(wx_r + [-45]) - 10, max(wx_r + [5]) + 10)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, frameon=True)

    # Panel C: C3 & DT6 Translation Error on Seq 04 (cm)
    ax = axes[2]
    c3_t = [float(by_cal[c]["c3_t_cm"]) for c in CONDS]
    dt_t = [float(by_cal[c]["dt_t_cm"]) for c in CONDS]
    ax.bar(xs - w / 2, c3_t, width=w, color="#94a3b8", label="Surface C3", edgecolor="white")
    ax.bar(xs + w / 2, dt_t, width=w, color="#2563eb", label="Final DT6", edgecolor="white")
    ax.axhline(5.0, color="#16a34a", linestyle="--", linewidth=0.9, label="5 cm target")
    ax.set_xticks(xs); ax.set_xticklabels(COND_SHORT, fontsize=7.8)
    ax.set_ylabel("Translation Error (cm)")
    ax.set_title("Seq 04 Calibration Error (C3 vs DT6)")
    ax.set_ylim(0, max(c3_t + dt_t) * 1.18)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, frameon=True)

    fig.suptitle("Figure 3. Seq 04 Diagnosis: Local vs Integrated LiDAR Map Structure & Bias", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "fig3_seq04_local_vs_integrated_map")


def plot_fig4() -> None:
    """Figure 4: All-11 Calibration T/R across W0..W5 & Summed Cold Runtime."""
    cal = _read_csv(OUT_DIR / "calibration_per_seq.csv")
    rt = _read_csv(OUT_DIR / "runtime.csv")
    summary = json.loads((OUT_DIR / "exp104_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})
    xs = np.arange(len(CONDS))
    all11 = summary["subsets"]["All 11"]
    nh10 = summary["subsets"]["Non-Hwy 10"]

    # Panel A: All-11 Mean & Median DT6 T (cm) + Non-Hwy 10 Mean
    ax = axes[0]
    w = 0.27
    m_all = [all11[c]["dt_mean_cm"] for c in CONDS]
    med_all = [all11[c]["dt_med_cm"] for c in CONDS]
    m_nh = [nh10[c]["dt_mean_cm"] for c in CONDS]
    ax.bar(xs - w, m_all, width=w, color="#2563eb", label="All 11 Mean", edgecolor="white")
    ax.bar(xs, med_all, width=w, color="#0d9488", label="All 11 Median", edgecolor="white")
    ax.bar(xs + w, m_nh, width=w, color="#64748b", label="Non-Hwy 10 Mean", edgecolor="white")
    ax.axhline(5.0, color="#16a34a", linestyle="--", linewidth=0.9)
    ax.set_xticks(xs); ax.set_xticklabels(COND_SHORT, fontsize=7.8)
    ax.set_ylabel("Final DT6 Translation Error (cm)")
    ax.set_title("All-11 & Non-Hwy 10 DT6 Translation")
    ax.set_ylim(0, max(m_all + m_nh) * 1.24)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.legend(fontsize=7.8, frameon=True, loc="upper right")

    # Panel B: All-11 Mean Rotation Error (deg) & Joint Success (T<5cm & R<0.2deg)
    ax = axes[1]
    r_all = [all11[c]["dt_mean_r_deg"] for c in CONDS]
    j_ok = [all11[c]["joint_ok"] for c in CONDS]
    bars = ax.bar(xs, r_all, width=0.56, color=[COND_COLORS[c] for c in CONDS], edgecolor="white")
    ax.axhline(0.2, color="#dc2626", linestyle="--", linewidth=0.9, label="0.2° target")
    for b, rv, jv in zip(bars, r_all, j_ok):
        ax.text(
            b.get_x() + b.get_width() / 2, rv + 0.010, f"{rv:.3f}°\n({jv}/11)",
            ha="center", va="bottom", fontsize=7.1,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8),
        )
    ax.set_xticks(xs); ax.set_xticklabels(COND_SHORT, fontsize=7.8)
    ax.set_ylabel("Mean Rotation Error (deg)")
    ax.set_title("Mean Rotation & Joint Success (T<5, R<0.2°)")
    ax.set_ylim(0, max(r_all) * 1.32)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.legend(fontsize=7.8, frameon=True, loc="upper right")

    # Panel C: Stacked Cold Runtime (summed over all 11 sequences)
    ax = axes[2]
    b_s = [sum(float(r["balm2_s"]) for r in rt if r["cond"] == c) for c in CONDS]
    p_s = [sum(float(r["pgo_s"]) for r in rt if r["cond"] == c) for c in CONDS]
    e_s = [sum(float(r["plane_extract_s"]) for r in rt if r["cond"] == c) for c in CONDS]
    c_s = [sum(float(r["calib_s"]) for r in rt if r["cond"] == c) for c in CONDS]
    tot_s = [a + b + c + d for a, b, c, d in zip(b_s, p_s, e_s, c_s)]

    ax.bar(xs, b_s, width=0.56, color="#2563eb", label="BALM2")
    ax.bar(xs, p_s, bottom=b_s, width=0.56, color="#d97706", label="SE(3) PGO")
    bot2 = [a + b for a, b in zip(b_s, p_s)]
    ax.bar(xs, e_s, bottom=bot2, width=0.56, color="#0d9488", label="Plane Extract")
    bot3 = [a + b for a, b in zip(bot2, e_s)]
    ax.bar(xs, c_s, bottom=bot3, width=0.56, color="#64748b", label="Surface+DT")
    for i, ts in enumerate(tot_s):
        ax.text(i, ts + max(tot_s) * 0.02, f"{ts:.0f}s", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(xs); ax.set_xticklabels(COND_SHORT, fontsize=7.8)
    ax.set_ylabel("Summed Cold Runtime, All 11 Seqs (s)")
    ax.set_title("Cold Compute Budget Breakdown")
    ax.set_ylim(0, max(tot_s) * 1.25)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, frameon=True, loc="upper left", ncol=2)

    fig.suptitle("Figure 4. SPADE-EXP-104: All-11 Calibration Accuracy & Cold Runtime Breakdown", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "fig4_all11_calibration_and_runtime")


def main() -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.0, "axes.labelsize": 9.2, "figure.facecolor": "white"})
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()


if __name__ == "__main__":
    main()
