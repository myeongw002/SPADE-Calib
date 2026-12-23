#!/usr/bin/env python3
"""Generate ONLY the 3 required SPADE-EXP-100 figures (PNG + PDF).

Figures:
  1. fig1_seq04_camera_pose_error.{png,pdf}
     - Seq 04 Window 0 (anchor=65, frames 0..65) signed X/Z error & norm for P0..P5
  2. fig2_sfm_pca_and_normals.{png,pdf}
     - Seq 04 & Seq 06 PCA planarity transitions (P->NP%, NP->P%, kNN Jaccard, Wall_X normal angle)
     - Seq 04 w0 Cluster 0 BEV showing P0 vs P3/P5 landmarks, planarity flips, and BALM2 planes
  3. fig3_calibration_p0_to_p5.{png,pdf}
     - Seq 04 & Seq 06 C3 and Always 6-DoF DT translation/rotation errors across P0..P5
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
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp100_cache"
)
OUT_DIR = ROOT / "results/lidar_guided_sfm_reconstruction_20261223"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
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
    d = np.load(CACHE_DIR / "seq_04_anchor65_traj_err.npz")
    fids = d["frames"]
    conds = [("P0", "#e41a1c", "-"), ("P1", "#ff7f00", "-"), ("P2", "#984ea3", "--"),
             ("P3", "#377eb8", "-"), ("P4", "#a65628", ":"), ("P5", "#009e73", "-.")]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for cond, col, ls in conds:
        err = d[f"err_xyz_{cond}"] * 100.0
        norm = np.linalg.norm(err, axis=1)
        lbl = f"{cond}{' (Oracle)' if cond in ('P4','P5') else ''}"
        axes[0].plot(fids, err[:, 0], color=col, ls=ls, lw=1.8, label=lbl)
        axes[1].plot(fids, err[:, 2], color=col, ls=ls, lw=1.8, label=lbl)
        axes[2].plot(fids, norm, color=col, ls=ls, lw=1.8, label=lbl)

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

    axes[0].legend(loc="upper right", ncol=2, frameon=True, fontsize=7.0)
    fig.suptitle("SPADE-EXP-100 Fig. 1 — Seq 04 Window 0 Anchor-Relative Camera Pose Error (Frames 0→65)", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(wspace=0.25, top=0.84)
    fig.savefig(FIG_DIR / "fig1_seq04_camera_pose_error.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_seq04_camera_pose_error.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_seq04_camera_pose_error.{png,pdf}")


def plot_fig2(pca_rows: list[dict], wx_rows: list[dict]) -> None:
    d04 = np.load(CACHE_DIR / "seq_04_exp100.npz")
    r04 = np.load(CACHE_DIR / "seq_04_recon.npz")
    p04 = np.load(CACHE_DIR / "seq_04_pca_summary.npz")

    fig = plt.figure(figsize=(14.5, 5.2))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.0, 1.0], wspace=0.46)

    # Panel A: Seq 04 w0 Cluster 0 BEV (P0 vs P3 vs P5, showing P->NP flips!)
    ax0 = fig.add_subplot(gs[0, 0])
    X_gt = d04["X_gt"]
    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]
    # All w0 points in LiDAR anchor=65 frame
    pts_p0_L = (d04["win_0_sfm_c"] - t_gt[None, :]) @ R_gt
    pts_p3_L = (r04["win_0_sfm_c_P3"] - t_gt[None, :]) @ R_gt
    pts_p5_L = (r04["win_0_sfm_c_P5"] - t_gt[None, :]) @ R_gt

    # Focus on Cluster 0 neighborhood [-27.0, -24.5] x [14.5, 20.5]
    m0 = (pts_p0_L[:, 0] > -27.0) & (pts_p0_L[:, 0] < -24.5) & (pts_p0_L[:, 1] > 14.5) & (pts_p0_L[:, 1] < 20.5)
    m3 = (pts_p3_L[:, 0] > -27.0) & (pts_p3_L[:, 0] < -24.5) & (pts_p3_L[:, 1] > 14.5) & (pts_p3_L[:, 1] < 20.5)
    m5 = (pts_p5_L[:, 0] > -27.0) & (pts_p5_L[:, 0] < -24.5) & (pts_p5_L[:, 1] > 14.5) & (pts_p5_L[:, 1] < 20.5)

    pln_c = d04["win_0_plane_c"]
    pln_grp = d04["win_0_plane_grp"]
    mp = (pln_grp == 1) & (pln_c[:, 0] < -20.0)
    ax0.scatter(pln_c[mp, 0], pln_c[mp, 1], s=70, c="#d95f02", marker="*", zorder=6, label="BALM2 Wall_X planes")
    ax0.axvline(float(np.median(pln_c[mp, 0])), color="#d95f02", lw=1.5, ls="-")

    has_p0 = d04["win_0_sfm_has_n"]
    has_p3 = p04["win_0_cond_P3_has_n"]
    flip_p3 = has_p0 & (~has_p3) & m0

    ax0.scatter(pts_p0_L[m0, 0], pts_p0_L[m0, 1], s=14, c="#e41a1c", alpha=0.65, label=f"P0 orig (n={m0.sum()})")
    ax0.scatter(pts_p3_L[m3, 0], pts_p3_L[m3, 1], s=14, c="#377eb8", marker="^", alpha=0.65, label=f"P3 HE+LiDAR")
    ax0.scatter(pts_p5_L[m5, 0], pts_p5_L[m5, 1], s=14, c="#009e73", marker="s", alpha=0.55, label=f"P5 GT Cam2")
    if np.any(flip_p3):
        ax0.scatter(pts_p3_L[flip_p3, 0], pts_p3_L[flip_p3, 1], s=36, facecolors="none", edgecolors="k", lw=1.0, label="P3 P→NP flip")
    ax0.set_title("(a) Seq 04 w0 Cluster 0: Landmark & Planarity Shifts")
    ax0.set_xlabel("LiDAR X_L [m]")
    ax0.set_ylabel("LiDAR Y_L [m]")
    ax0.set_xlim(-26.1, -24.85)
    ax0.set_ylim(15.2, 20.3)
    ax0.grid(True, alpha=0.25)
    ax0.legend(loc="lower left", fontsize=6.8, frameon=True)

    # Panel B: P->NP % and kNN Jaccard across P0R..P5 (Seq 04 vs Seq 06)
    ax1 = fig.add_subplot(gs[0, 1])
    conds = ["P0R", "P1", "P2", "P3", "P4", "P5"]
    x = np.arange(len(conds))
    w = 0.35
    pnp_04 = [float(next(r for r in pca_rows if r["seq"] == "04" and r["cond"] == c)["p_to_np_pct"]) for c in conds]
    pnp_06 = [float(next(r for r in pca_rows if r["seq"] == "06" and r["cond"] == c)["p_to_np_pct"]) for c in conds]
    jac_04 = [float(next(r for r in pca_rows if r["seq"] == "04" and r["cond"] == c)["knn_jaccard_mean"]) for c in conds]
    jac_06 = [float(next(r for r in pca_rows if r["seq"] == "06" and r["cond"] == c)["knn_jaccard_mean"]) for c in conds]

    ax1.bar(x - w / 2, pnp_04, w, color="#ef8a62", edgecolor="#b2182b", lw=0.6, label="Seq 04 P→NP %")
    ax1.bar(x + w / 2, pnp_06, w, color="#67a9cf", edgecolor="#2166ac", lw=0.6, label="Seq 06 P→NP %")
    ax1_r = ax1.twinx()
    ax1_r.plot(x, jac_04, "-o", color="#8c1d18", lw=1.8, ms=5, label="04 kNN Jaccard")
    ax1_r.plot(x, jac_06, "-s", color="#08519c", lw=1.8, ms=5, label="06 kNN Jaccard")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["P0R", "P1", "P2", "P3", "P4\n(GT)", "P5\n(GT)"])
    ax1.set_ylabel("Planar → Non-Planar Flip [%]")
    ax1_r.set_ylabel("15-NN Jaccard Similarity")
    ax1_r.set_ylim(0.70, 1.03)
    ax1.set_ylim(0, 48)
    ax1.set_title("(b) PCA Planarity Flip & kNN Neighborhood Drift")
    ax1.grid(True, axis="y", alpha=0.25)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.6, frameon=True)

    # Panel C: Fixed Wall_X Normal Angle vs LiDAR N_p & Rebuilt vs Fixed kNN
    ax2 = fig.add_subplot(gs[0, 2])
    c_all = ["P0", "P0R", "P1", "P2", "P3", "P4", "P5"]
    xc = np.arange(len(c_all))
    ang_04 = [float(next(r for r in pca_rows if r["seq"] == "04" and r["cond"] == c)["wx_reb_vs_lidar_med_deg"]) for c in c_all]
    ang_06 = [float(next(r for r in pca_rows if r["seq"] == "06" and r["cond"] == c)["wx_reb_vs_lidar_med_deg"]) for c in c_all]
    hasn_04 = [float(next(r for r in pca_rows if r["seq"] == "04" and r["cond"] == c)["wx_reb_has_n_pct"]) for c in c_all]
    hasn_04_fix = [float(next(r for r in pca_rows if r["seq"] == "04" and r["cond"] == c)["wx_fix_has_n_pct"]) for c in c_all]

    ax2.plot(xc, ang_04, "-o", color="#e41a1c", lw=2.0, label="04 SfM-LiDAR ang [deg]")
    ax2.plot(xc, ang_06, "-s", color="#377eb8", lw=2.0, label="06 SfM-LiDAR ang [deg]")
    ax2_r = ax2.twinx()
    ax2_r.plot(xc, hasn_04, "--^", color="#b2182b", lw=1.4, label="04 Wall_X has_n % (rebuilt)")
    ax2_r.plot(xc, hasn_04_fix, ":d", color="#ff7f00", lw=1.6, label="04 Wall_X has_n % (fixed kNN)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(["P0", "P0R", "P1", "P2", "P3", "P4", "P5"])
    ax2.set_ylabel("Median SfM vs LiDAR Normal Angle [deg]")
    ax2_r.set_ylabel("Wall_X Planar Retention [%]")
    ax2.set_ylim(0, 16)
    ax2_r.set_ylim(40, 108)
    ax2.set_title("(c) Wall_X Normal Alignment & kNN Isolation")
    ax2.grid(True, alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.5, frameon=True)

    fig.suptitle("SPADE-EXP-100 Fig. 2 — SfM Reconstruction, PCA Planarity Transitions & Normal Alignment", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(top=0.84)
    fig.savefig(FIG_DIR / "fig2_sfm_pca_and_normals.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_sfm_pca_and_normals.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_sfm_pca_and_normals.{png,pdf}")


def plot_fig3(cal_rows: list[dict], wx_rows: list[dict]) -> None:
    conds = ["P0", "P0R", "P1", "P2", "P3", "P4", "P5"]
    x = np.arange(len(conds))
    xlabels = ["P0\n(Orig)", "P0R\n(Re-tri)", "P1\n(Dist)", "P2\n(HE R)", "P3\n(HE X)", "P4\n(GT X)", "P5\n(GT)"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    w = 0.36

    # Panel A: Seq 04 Translation Error (C3 vs DT6 + Fixed Wall_X |r_GT|)
    ax0 = axes[0]
    c3_04 = [float(next(r for r in cal_rows if r["seq"] == "04" and r["cond"] == c)["c3_t_cm"]) for c in conds]
    dt_04 = [float(next(r for r in cal_rows if r["seq"] == "04" and r["cond"] == c)["dt_t_cm"]) for c in conds]
    r_wx_04 = [abs(float(next(r for r in wx_rows if r["seq"] == "04" and r["cond"] == c)["wall_x_med_r_gt_cm"])) for c in conds]
    ax0.bar(x - w / 2, c3_04, w, color="#fb9a99", edgecolor="#b2182b", lw=0.7, label="C3 Surface T [cm]")
    ax0.bar(x + w / 2, dt_04, w, color="#e41a1c", edgecolor="#67000d", lw=0.7, label="Final Always-6DoF DT T [cm]")
    ax0.plot(x, r_wx_04, "--o", color="#222", lw=1.6, ms=4.5, label="Fixed Wall_X |med r_GT| [cm]")
    for i, (vc, vd) in enumerate(zip(c3_04, dt_04)):
        ax0.text(i - w / 2, vc + 1.0, f"{vc:.1f}", ha="center", va="bottom", fontsize=6.2, color="#8c1d18")
        ax0.text(i + w / 2, vd + 1.0, f"{vd:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ax0.axvspan(4.5, 6.5, color="#f0f0f0", zorder=0)
    ax0.set_xticks(x); ax0.set_xticklabels(xlabels)
    ax0.set_ylabel("Translation Error [cm]")
    ax0.set_title("(a) Seq 04 Calibration Translation Error")
    ax0.set_ylim(0, 62)
    ax0.grid(True, axis="y", alpha=0.25)
    ax0.legend(loc="upper left", fontsize=6.8, frameon=True)

    # Panel B: Seq 06 Translation Error (C3 vs DT6)
    ax1 = axes[1]
    c3_06 = [float(next(r for r in cal_rows if r["seq"] == "06" and r["cond"] == c)["c3_t_cm"]) for c in conds]
    dt_06 = [float(next(r for r in cal_rows if r["seq"] == "06" and r["cond"] == c)["dt_t_cm"]) for c in conds]
    ax1.bar(x - w / 2, c3_06, w, color="#a6cee3", edgecolor="#1f78b4", lw=0.7, label="C3 Surface T [cm]")
    ax1.bar(x + w / 2, dt_06, w, color="#1f78b4", edgecolor="#08306b", lw=0.7, label="Final Always-6DoF DT T [cm]")
    for i, (vc, vd) in enumerate(zip(c3_06, dt_06)):
        ax1.text(i - w / 2, vc + 0.25, f"{vc:.2f}", ha="center", va="bottom", fontsize=6.2, color="#08519c")
        ax1.text(i + w / 2, vd + 0.25, f"{vd:.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ax1.axvspan(4.5, 6.5, color="#f0f0f0", zorder=0)
    ax1.set_xticks(x); ax1.set_xticklabels(xlabels)
    ax1.set_ylabel("Translation Error [cm]")
    ax1.set_title("(b) Seq 06 Control Translation Error")
    ax1.set_ylim(0, 12.5)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=6.8, frameon=True)

    # Panel C: Rotation Error (C3 & DT6 for Seq 04 & Seq 06)
    ax2 = axes[2]
    c3_r04 = [float(next(r for r in cal_rows if r["seq"] == "04" and r["cond"] == c)["c3_r_deg"]) for c in conds]
    dt_r04 = [float(next(r for r in cal_rows if r["seq"] == "04" and r["cond"] == c)["dt_r_deg"]) for c in conds]
    c3_r06 = [float(next(r for r in cal_rows if r["seq"] == "06" and r["cond"] == c)["c3_r_deg"]) for c in conds]
    dt_r06 = [float(next(r for r in cal_rows if r["seq"] == "06" and r["cond"] == c)["dt_r_deg"]) for c in conds]
    ax2.plot(x, c3_r04, "--o", color="#fb9a99", lw=1.6, label="04 C3 R [deg]")
    ax2.plot(x, dt_r04, "-o", color="#e41a1c", lw=2.0, label="04 DT6 R [deg]")
    ax2.plot(x, c3_r06, "--s", color="#a6cee3", lw=1.6, label="06 C3 R [deg]")
    ax2.plot(x, dt_r06, "-s", color="#1f78b4", lw=2.0, label="06 DT6 R [deg]")
    ax2.axvspan(4.5, 6.5, color="#f0f0f0", zorder=0)
    ax2.set_xticks(x); ax2.set_xticklabels(xlabels)
    ax2.set_ylabel("SO(3) Rotation Error [deg]")
    ax2.set_title("(c) Rotation Error (C3 & DT6)")
    ax2.set_ylim(0, 0.72)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", fontsize=6.8, frameon=True)

    fig.suptitle("SPADE-EXP-100 Fig. 3 — Impact of Pose & SfM Reconstruction on Surface C3 and Final Always-6DoF DT Calibration", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(wspace=0.28, top=0.84)
    fig.savefig(FIG_DIR / "fig3_calibration_p0_to_p5.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_calibration_p0_to_p5.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_calibration_p0_to_p5.{png,pdf}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pca_rows = _load_csv(OUT_DIR / "pca_normal_transition.csv")
    wx_rows = _load_csv(OUT_DIR / "wallx_fixed_correspondence.csv")
    cal_rows = _load_csv(OUT_DIR / "calibration_per_condition.csv")

    plot_fig1()
    plot_fig2(pca_rows, wx_rows)
    plot_fig3(cal_rows, wx_rows)


if __name__ == "__main__":
    main()
