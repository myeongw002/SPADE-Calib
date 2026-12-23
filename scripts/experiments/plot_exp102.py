#!/usr/bin/env python3
"""Generate ONLY the 3 required SPADE-EXP-102 figures (PNG + PDF).

Figures:
  1. fig1_seq04_ba_pose_error.{png,pdf}
     - Seq 04 frames 0..65 anchor-relative signed X/Z error & L2 norm for V0/V1/V2/V3
  2. fig2_seq04_wallx_ba_reconstruction.{png,pdf}
     - Seq 04 w0 Cluster 0: V0 vs V1/V2/V3 vs BALM2 plane, PCA flips & normal angle
  3. fig3_ba_calibration_comparison.{png,pdf}
     - V0..V3 (with EXP-100 P1/P3/P5 reference markers) Surface C3 & Final DT6 on Seq 04 & Seq 06
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE_100 = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp100_cache"
)
CACHE_102 = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp102_cache"
)
OUT_DIR = ROOT / "results/motion_constrained_visual_ba_20261223"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "pdf.fonttype": 42,
})


def _load_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def plot_fig1() -> None:
    d = np.load(CACHE_102 / "seq_04_anchor65_ba_err.npz")
    fids = d["frames"]
    conds = [("V0", "#636363", "--"), ("V1", "#ff7f00", ":"), ("V2", "#984ea3", "-."), ("V3", "#1f78b4", "-")]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4))
    for cond, col, ls in conds:
        err = d[f"err_xyz_{cond}"] * 100.0
        norm = d[f"err_norm_{cond}"] * 100.0
        lbl = f"{cond} ({ {'V0':'Orig','V1':'Visual BA','V2':'Dist+Ang','V3':'Full HE'}[cond] })"
        axes[0].plot(fids, err[:, 0], color=col, ls=ls, lw=2.0, label=lbl)
        axes[1].plot(fids, err[:, 2], color=col, ls=ls, lw=2.0, label=lbl)
        axes[2].plot(fids, norm, color=col, ls=ls, lw=2.0, label=lbl)

    for ax, title, ylabel in [
        (axes[0], "(a) Anchor-Relative Signed X Error (t_x)", "Signed Δt_x [cm]"),
        (axes[1], "(b) Anchor-Relative Signed Z Error (t_z)", "Signed Δt_z [cm]"),
        (axes[2], "(c) Anchor-Relative L2 Error (||Δt||)", "Translation Error [cm]"),
    ]:
        ax.axvspan(0, 35, color="#d9edf7", alpha=0.45, label="Wall_X obs (f=0..35)" if ax is axes[0] else None)
        ax.axhline(0.0, color="k", lw=0.7, ls="--")
        ax.axvline(65, color="k", lw=0.7, ls=":")
        ax.set_title(title)
        ax.set_xlabel("Frame Index (Anchor = 65)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 65)
        ax.grid(True, alpha=0.25)

    axes[0].legend(loc="upper right", fontsize=7.0, frameon=True)
    fig.suptitle("SPADE-EXP-102 Fig. 1 — Seq 04 Window 0 Anchor-Relative Camera Pose Error (Joint BA V0–V3)", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(wspace=0.26, top=0.84)
    fig.savefig(FIG_DIR / "fig1_seq04_ba_pose_error.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_seq04_ba_pose_error.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_seq04_ba_pose_error.{png,pdf}")


def plot_fig2(pca_rows: list[dict], wx_rows: list[dict]) -> None:
    d04 = np.load(CACHE_100 / "seq_04_exp100.npz")
    b04 = np.load(CACHE_102 / "seq_04_ba_full.npz")
    p04 = np.load(CACHE_102 / "seq_04_ba_pca_summary.npz")

    fig = plt.figure(figsize=(14.6, 4.9))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.0, 1.0], wspace=0.40)

    # Panel A: Seq 04 w0 Cluster 0 BEV (V0 vs V1 vs V3 vs BALM2 plane)
    ax0 = fig.add_subplot(gs[0, 0])
    X_gt = d04["X_gt"]
    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]
    p0_L = (b04["win_0_sfm_c_V0"] - t_gt[None, :]) @ R_gt
    p1_L = (b04["win_0_sfm_c_V1"] - t_gt[None, :]) @ R_gt
    p3_L = (b04["win_0_sfm_c_V3"] - t_gt[None, :]) @ R_gt

    m0 = (p0_L[:, 0] > -26.2) & (p0_L[:, 0] < -24.8) & (p0_L[:, 1] > 15.2) & (p0_L[:, 1] < 20.3)
    pln_c = d04["win_0_plane_c"]
    pln_g = d04["win_0_plane_grp"]
    mp = (pln_g == 1) & (pln_c[:, 0] < -20.0)
    ax0.scatter(pln_c[mp, 0], pln_c[mp, 1], s=70, c="#d95f02", marker="*", zorder=6, label="BALM2 Wall_X planes")
    ax0.axvline(float(np.median(pln_c[mp, 0])), color="#d95f02", lw=1.6)

    has_v0 = p04["win_0_cond_V0_has_n"]
    has_v3 = p04["win_0_cond_V3_has_n"]
    flip_v3 = has_v0 & (~has_v3) & m0

    ax0.scatter(p0_L[m0, 0], p0_L[m0, 1], s=14, c="#636363", alpha=0.65, label=f"V0 orig (med={np.median(p0_L[m0,0]):.3f})")
    ax0.scatter(p1_L[m0, 0], p1_L[m0, 1], s=14, c="#ff7f00", marker="^", alpha=0.65, label=f"V1 VisBA (med={np.median(p1_L[m0,0]):.3f})")
    ax0.scatter(p3_L[m0, 0], p3_L[m0, 1], s=14, c="#1f78b4", marker="s", alpha=0.65, label=f"V3 FullHE (med={np.median(p3_L[m0,0]):.3f})")
    if np.any(flip_v3):
        ax0.scatter(p3_L[flip_v3, 0], p3_L[flip_v3, 1], s=42, facecolors="none", edgecolors="k", lw=1.1, label="V3 P→NP flip")
    ax0.set_title("(a) Seq 04 Cluster 0: BA Landmarks vs BALM2")
    ax0.set_xlabel("LiDAR X_L [m]")
    ax0.set_ylabel("LiDAR Y_L [m]")
    ax0.set_xlim(-26.15, -24.90)
    ax0.set_ylim(15.2, 20.3)
    ax0.grid(True, alpha=0.25)
    ax0.legend(loc="lower left", fontsize=6.6, frameon=True)

    # Panel B: P->NP % (Joint BA V1–V3 vs EXP-100 open-loop P1/P3 reference)
    ax1 = fig.add_subplot(gs[0, 1])
    conds = ["V1", "V2", "V3"]
    x = np.arange(len(conds))
    w = 0.25
    pnp_04 = [float(next(r for r in pca_rows if r["seq"] == "04" and r["cond"] == c)["p_to_np_pct"]) for c in conds]
    pnp_06 = [float(next(r for r in pca_rows if r["seq"] == "06" and r["cond"] == c)["p_to_np_pct"]) for c in conds]
    ax1.bar(x - w / 2, pnp_04, w, color="#ef8a62", edgecolor="#b2182b", lw=0.6, label="Seq 04 BA P→NP %")
    ax1.bar(x + w / 2, pnp_06, w, color="#67a9cf", edgecolor="#2166ac", lw=0.6, label="Seq 06 BA P→NP %")
    # EXP-100 open-loop P3 reference lines
    ax1.axhline(27.66, color="#b2182b", ls="--", lw=1.2, label="EXP-100 P3 ref (04: 27.7%)")
    ax1.axhline(15.09, color="#2166ac", ls=":", lw=1.2, label="EXP-100 P3 ref (06: 15.1%)")
    for i, (v4, v6) in enumerate(zip(pnp_04, pnp_06)):
        ax1.text(i - w / 2, v4 + 0.6, f"{v4:.1f}%", ha="center", va="bottom", fontsize=6.6, color="#8c1d18", fontweight="bold")
        ax1.text(i + w / 2, v6 + 0.6, f"{v6:.1f}%", ha="center", va="bottom", fontsize=6.6, color="#08519c", fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(["V1\n(VisBA)", "V2\n(Dist+Ang)", "V3\n(FullHE)"])
    ax1.set_ylabel("Planar → Non-Planar Flip [%]")
    ax1.set_title("(b) PCA Planarity Preservation (Joint BA vs EXP-100)")
    ax1.set_ylim(0, 34)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=6.4, frameon=True)

    # Panel C: Fixed Wall_X r_GT & Normal Angle (V0–V3)
    ax2 = fig.add_subplot(gs[0, 2])
    c_all = ["V0", "V1", "V2", "V3"]
    xc = np.arange(len(c_all))
    r_04 = [float(next(r for r in wx_rows if r["seq"] == "04" and r["cond"] == c)["wall_x_med_r_gt_cm"]) for c in c_all]
    ang_04 = [float(next(r for r in wx_rows if r["seq"] == "04" and r["cond"] == c)["wx_reb_vs_lidar_med_deg"]) for c in c_all]
    bars = ax2.bar(xc, r_04, 0.50, color=["#636363", "#ff7f00", "#984ea3", "#1f78b4"], alpha=0.88, edgecolor="k", lw=0.5, label="04 Wall_X med r_GT [cm]")
    for b, rv in zip(bars, r_04):
        ax2.text(b.get_x() + b.get_width() / 2, rv - 1.2, f"{rv:.1f}", ha="center", va="top", fontsize=7.0, fontweight="bold")
    ax2_r = ax2.twinx()
    ax2_r.plot(xc, ang_04, "-o", color="#e41a1c", lw=2.0, ms=6, label="04 SfM-LiDAR ang [deg]")
    ax2.axhline(0.0, color="k", lw=0.7)
    ax2.axhline(-24.55, color="#009e73", ls="--", lw=1.1, label="EXP-100 P5 GT (-24.6)")
    ax2.set_xticks(xc); ax2.set_xticklabels(c_all)
    ax2.set_ylabel("Signed r_GT Median [cm]")
    ax2_r.set_ylabel("Normal Angle vs LiDAR [deg]")
    ax2.set_ylim(-58, 4)
    ax2_r.set_ylim(0, 10)
    ax2.set_title("(c) Seq 04 Fixed Wall_X Residual & Normal")
    ax2.grid(True, axis="y", alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.4, frameon=True)

    fig.suptitle("SPADE-EXP-102 Fig. 2 — Seq 04 Wall_X Joint BA Reconstruction, PCA Preservation & Bias", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(top=0.84)
    fig.savefig(FIG_DIR / "fig2_seq04_wallx_ba_reconstruction.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_seq04_wallx_ba_reconstruction.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_seq04_wallx_ba_reconstruction.{png,pdf}")


def plot_fig3(cal_rows: list[dict]) -> None:
    conds = ["V0", "V1", "V2", "V3"]
    x = np.arange(len(conds))
    w = 0.34
    xlabels = ["V0\n(Orig)", "V1\n(VisBA)", "V2\n(Dist+Ang)", "V3\n(FullHE)"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6))

    # Panel A: Seq 04 C3 & DT6 (+ EXP-100 P1/P3/P5 DT6 ref lines)
    ax0 = axes[0]
    c3_04 = [float(next(r for r in cal_rows if r["seq"] == "04" and r["cond"] == c)["c3_t_cm"]) for c in conds]
    dt_04 = [float(next(r for r in cal_rows if r["seq"] == "04" and r["cond"] == c)["dt_t_cm"]) for c in conds]
    b1 = ax0.bar(x - w / 2, c3_04, w, color="#fb9a99", edgecolor="#b2182b", lw=0.6, label="C3 Surface T [cm]")
    b2 = ax0.bar(x + w / 2, dt_04, w, color="#e41a1c", edgecolor="#67000d", lw=0.6, label="Final DT6 T [cm]")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax0.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax0.axhline(12.85, color="#009e73", ls="--", lw=1.1, label="EXP-100 P5 DT6 (12.9)")
    ax0.axhline(39.88, color="#377eb8", ls=":", lw=1.1, label="EXP-100 P3 DT6 (39.9)")
    ax0.set_xticks(x); ax0.set_xticklabels(xlabels)
    ax0.set_ylabel("Translation Error [cm]")
    ax0.set_title("(a) Seq 04 Calibration Translation Error")
    ax0.set_ylim(0, 62)
    ax0.grid(True, axis="y", alpha=0.25)
    ax0.legend(loc="upper left", fontsize=6.5, frameon=True)

    # Panel B: Seq 06 C3 & DT6
    ax1 = axes[1]
    c3_06 = [float(next(r for r in cal_rows if r["seq"] == "06" and r["cond"] == c)["c3_t_cm"]) for c in conds]
    dt_06 = [float(next(r for r in cal_rows if r["seq"] == "06" and r["cond"] == c)["dt_t_cm"]) for c in conds]
    b1 = ax1.bar(x - w / 2, c3_06, w, color="#a6cee3", edgecolor="#1f78b4", lw=0.6, label="C3 Surface T [cm]")
    b2 = ax1.bar(x + w / 2, dt_06, w, color="#1f78b4", edgecolor="#08306b", lw=0.6, label="Final DT6 T [cm]")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.18, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(xlabels)
    ax1.set_ylabel("Translation Error [cm]")
    ax1.set_title("(b) Seq 06 Control Translation Error")
    ax1.set_ylim(0, 8.2)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=6.8, frameon=True)

    # Panel C: Rotation Error (C3 & DT6)
    ax2 = axes[2]
    for seq, c_c3, c_dt, mk in [("04", "#fb9a99", "#e41a1c", "o"), ("06", "#a6cee3", "#1f78b4", "s")]:
        rc3 = [float(next(r for r in cal_rows if r["seq"] == seq and r["cond"] == c)["c3_r_deg"]) for c in conds]
        rdt = [float(next(r for r in cal_rows if r["seq"] == seq and r["cond"] == c)["dt_r_deg"]) for c in conds]
        ax2.plot(x, rc3, ls="--", marker=mk, color=c_c3, lw=1.7, label=f"Seq {seq} C3 R")
        ax2.plot(x, rdt, ls="-", marker=mk, color=c_dt, lw=2.1, label=f"Seq {seq} DT6 R")
    ax2.set_xticks(x); ax2.set_xticklabels(xlabels)
    ax2.set_ylabel("SO(3) Rotation Error [deg]")
    ax2.set_title("(c) Rotation Error (C3 & DT6)")
    ax2.set_ylim(0, 0.96)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=6.8, frameon=True)

    fig.suptitle("SPADE-EXP-102 Fig. 3 — Joint BA (V0–V3) Surface C3 & Always-6DoF DT Calibration Comparison", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(wspace=0.26, top=0.84)
    fig.savefig(FIG_DIR / "fig3_ba_calibration_comparison.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_ba_calibration_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_ba_calibration_comparison.{png,pdf}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pca_rows = _load_csv(OUT_DIR / "pca_normal_transition.csv")
    wx_rows = _load_csv(OUT_DIR / "wallx_fixed_correspondence.csv")
    cal_rows = _load_csv(OUT_DIR / "calibration_per_condition.csv")

    plot_fig1()
    plot_fig2(pca_rows, wx_rows)
    plot_fig3(cal_rows)


if __name__ == "__main__":
    main()
