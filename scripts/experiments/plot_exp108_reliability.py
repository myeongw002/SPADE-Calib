#!/usr/bin/env python3
"""Generate the 4 publication-quality figures for SPADE-EXP-108 (300 dpi PNG + PDF)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

REPO = Path("/home/myungw00/PROJECT/SPADE-Calib")
OUT_DIR = REPO / "results/exp108_sfm_reliability_20261228"
FIG_DIR = OUT_DIR / "figures"
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp108_cache"
)
KITTI_IMG_ROOT = Path("/media/myungw00/256GB_SSD/kitti/data_odometry_color/sequences")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.3,
    "legend.fontsize": 7.1,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.{{png,pdf}}")


def _load_cam2(seq: str, fid: int) -> np.ndarray:
    p = KITTI_IMG_ROOT / seq / "image_2" / f"{fid:06d}.png"
    return np.asarray(Image.open(p).convert("RGB"))


def _plot_2d_cov_ellipses(ax, K, pcam, cov, uvs, color="#00ffff", max_n=12) -> None:
    """Project 3D covariance matrices onto image plane as 2-sigma ellipses."""
    fx, fy = float(K[0, 0]), float(K[1, 1])
    ok = (pcam[:, 2] > 2.0) & np.all(np.isfinite(cov), axis=(1, 2))
    idx_all = np.flatnonzero(ok)
    if len(idx_all) == 0:
        return
    # Pick well-spread indices sorted by sigma_depth (high uncertainty highlighted)
    order = idx_all[np.argsort(np.trace(cov[idx_all], axis1=1, axis2=2))[::-1]]
    picked = []
    for ii in order:
        if all(np.hypot(uvs[ii, 0] - uvs[jj, 0], uvs[ii, 1] - uvs[jj, 1]) > 75.0 for jj in picked):
            picked.append(int(ii))
        if len(picked) >= max_n:
            break
    for ii in picked:
        X, Y, Z = pcam[ii]
        J = np.array([[fx / Z, 0.0, -fx * X / (Z * Z)], [0.0, fy / Z, -fy * Y / (Z * Z)]])
        S2 = J @ cov[ii] @ J.T
        ev, vec = np.linalg.eigh(0.5 * (S2 + S2.T))
        ev = np.maximum(ev, 0.0)
        # Scale up visually (3x) ONLY if tiny? Better show exact 5-sigma so visible on 1226px image and label clearly!
        ang = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
        w = 2.0 * 5.0 * np.sqrt(ev[1])
        h = 2.0 * 5.0 * np.sqrt(ev[0])
        if w < 3.0:
            continue
        el = Ellipse((uvs[ii, 0], uvs[ii, 1]), width=w, height=h, angle=ang,
                     facecolor="none", edgecolor=color, linewidth=1.2, alpha=0.95, zorder=5)
        ax.add_patch(el)


def plot_fig1(fd) -> None:
    fig = plt.figure(figsize=(12.6, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.85, 1.0], height_ratios=[1.0, 1.0], hspace=0.52, wspace=0.22)

    for row, seq in enumerate(("04", "06")):
        fid = int(fd[f"fig1_s{seq}_fid"])
        uv = fd[f"fig1_s{seq}_uv"]
        sdep_cm = fd[f"fig1_s{seq}_sdep"] * 100.0
        cov = fd[f"fig1_s{seq}_cov"]
        pcam = fd[f"fig1_s{seq}_pcam"]
        K = fd[f"fig1_s{seq}_K"]
        img = _load_cam2(seq, fid)

        ax_im = fig.add_subplot(gs[row, 0])
        ax_im.imshow(img)
        sc = ax_im.scatter(
            uv[:, 0], uv[:, 1], c=np.clip(sdep_cm, 0, 150), cmap="plasma",
            vmin=0, vmax=150, s=11, alpha=0.90, edgecolor="black", linewidths=0.18, zorder=3,
        )
        _plot_2d_cov_ellipses(ax_im, K, pcam, cov, uv, color="#00ffff", max_n=10)
        ax_im.set_xlim(0, img.shape[1])
        ax_im.set_ylim(img.shape[0], 0)
        ax_im.set_title(
            f"Seq {seq} Camera2 Frame {fid:06d} — {len(uv):,} Active SfM Landmarks "
            f"(median σ_depth = {np.median(sdep_cm):.1f} cm, cyan = 5σ projected cov)",
            fontsize=8.8,
        )
        ax_im.set_xlabel("u (px)")
        ax_im.set_ylabel("v (px)")
        cbar = fig.colorbar(sc, ax=ax_im, pad=0.015, shrink=0.90)
        cbar.set_label("σ_depth (cm)")

        # Right panel: 3D covariance principal-axis anisotropy (σ_max vs σ_depth scatter + 2σ BEV ellipse sample)
        ax_3d = fig.add_subplot(gs[row, 1])
        ev = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        smax_cm = np.sqrt(ev[:, 2]) * 100.0
        smin_cm = np.sqrt(ev[:, 0]) * 100.0
        ax_3d.scatter(np.clip(smin_cm, 0.05, 50), np.clip(smax_cm, 0.1, 1000), s=5, alpha=0.35, c=np.clip(sdep_cm, 0, 150), cmap="plasma", vmin=0, vmax=150)
        ax_3d.set_xscale("log")
        ax_3d.set_yscale("log")
        ax_3d.plot([0.1, 50], [0.1, 50], "--", color="#666666", lw=0.8, label="Isotropic (σ_max = σ_min)")
        ax_3d.set_xlabel("σ_min (cm, log)")
        ax_3d.set_ylabel("σ_max (cm, log)")
        ax_3d.set_title(f"Seq {seq} Conditional Cov Anisotropy\n(med σ_max/σ_min = {np.median(smax_cm / np.maximum(smin_cm, 1e-6)):.1f}×)")
        ax_3d.grid(True, which="both", alpha=0.22, linestyle="--")
        ax_3d.legend(loc="upper left", frameon=True, fontsize=6.8)

    fig.suptitle(
        "Fig. 1. Fixed-Pose Conditional SfM Landmark Uncertainty (σ_px = 1.0 px) — Seq 04 vs Seq 06",
        fontsize=10.6, fontweight="bold", y=0.995,
    )
    fig.subplots_adjust(top=0.90)
    _save(fig, "fig1_sfm_uncertainty_vis")


def plot_fig2(fd) -> None:
    rgt_cm = fd["hex_r_gt_abs"] * 100.0
    panels = [
        ("Reprojection Error (px)", fd["hex_reproj"], (0.0, 1.5)),
        ("Max Triangulation Angle (deg)", -fd["hex_neg_tri"], (0.0, 45.0)),
        ("Observation Depth (m)", fd["hex_depth"], (2.0, 50.0)),
        ("Depth Uncertainty σ_depth (cm)", fd["hex_sigma_depth"] * 100.0, (0.0, 150.0)),
        ("Plane-Normal σ_plane (cm)", fd["hex_sigma_plane"] * 100.0, (0.0, 100.0)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.0))
    axes_f = axes.ravel()
    for i, (xlabel, xvals, xlim) in enumerate(panels):
        ax = axes_f[i]
        ok = np.isfinite(xvals) & np.isfinite(rgt_cm) & (xvals >= xlim[0]) & (xvals <= xlim[1])
        x = xvals[ok]
        y = np.clip(rgt_cm[ok], 0.0, 80.0)
        hb = ax.hexbin(x, y, gridsize=32, mincnt=1, cmap="viridis", bins="log", alpha=0.90)
        # Overlay binned median & p90 curve
        edges = np.percentile(x, np.linspace(0, 100, 11))
        edges = np.unique(edges)
        mx, q50, q90 = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (x >= a) & (x < b)
            if np.sum(m) >= 50:
                mx.append(float(np.median(x[m])))
                q50.append(float(np.median(y[m])))
                q90.append(float(np.percentile(y[m], 90)))
        if mx:
            ax.plot(mx, q50, "-o", color="#ff7f0e", lw=1.8, ms=3.8, label="Median |r_GT|")
            ax.plot(mx, q90, "--s", color="#d62728", lw=1.5, ms=3.2, label="p90 |r_GT|")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("|r_GT| (cm)")
        ax.set_ylim(0, 80)
        ax.grid(True, alpha=0.22, linestyle="--")
        if i == 0:
            ax.legend(loc="upper left", frameon=True, fontsize=6.9)
        ax.set_title(f"({chr(97+i)}) {xlabel.split('(')[0].strip()}", fontsize=8.9)
        cb = fig.colorbar(hb, ax=ax, pad=0.02, shrink=0.88)
        cb.set_label("log10(count)", fontsize=7.0)

    # Panel (f): Group-wise sigma_plane vs |r_GT| median summary
    ax_f = axes_f[5]
    gid = fd["hex_gid"]
    sp_cm = fd["hex_sigma_plane"] * 100.0
    for gv, lbl, col in ((0, "Ground", "#4e79a7"), (1, "Wall_X", "#e15759"), (2, "Wall_Y", "#59a14f")):
        ok = (gid == gv) & np.isfinite(sp_cm) & np.isfinite(rgt_cm)
        if np.sum(ok) < 50:
            continue
        x = sp_cm[ok]; y = rgt_cm[ok]
        edges = np.unique(np.percentile(x, np.linspace(0, 100, 11)))
        mx, q50 = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (x >= a) & (x < b)
            if np.sum(m) >= 30:
                mx.append(float(np.median(x[m])))
                q50.append(float(np.median(y[m])))
        ax_f.plot(mx, q50, "-o", color=col, lw=1.8, ms=4.0, label=lbl)
    ax_f.set_xlabel("Plane-Normal σ_plane (cm)")
    ax_f.set_ylabel("Median |r_GT| (cm)")
    ax_f.set_xlim(0, 100)
    ax_f.set_title("(f) σ_plane vs Median |r_GT| by Group", fontsize=8.9)
    ax_f.grid(True, alpha=0.22, linestyle="--")
    ax_f.legend(loc="upper left", frameon=True, fontsize=7.2)

    fig.suptitle(
        "Fig. 2. Geometric Quality & Uncertainty Metrics vs Fixed-Correspondence |r_GT| (All-11 E2_PGO_WIN, 80k Sample)",
        fontsize=10.5, fontweight="bold", y=0.99,
    )
    fig.subplots_adjust(top=0.90, hspace=0.35, wspace=0.30)
    _save(fig, "fig2_quality_vs_residual")


def plot_fig3(fd) -> None:
    fig = plt.figure(figsize=(12.6, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], hspace=0.32, wspace=0.22)

    # Panel (a): Seq 04 E3 it1 best observing frame (cid=7 outlier vs cid=63 main)
    fid1 = int(fd["fig3_it1_fid"])
    img1 = _load_cam2("04", fid1)
    uv1 = fd["fig3_it1_uv"]
    tag1 = fd["fig3_it1_tag"]
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(img1)
    m_o = tag1 == 0
    m_7 = tag1 == 1
    m_63 = tag1 == 2
    if m_o.any():
        ax_a.scatter(uv1[m_o, 0], uv1[m_o, 1], s=14, c="#aaaaaa", alpha=0.75, label=f"Other Wall_X ({int(m_o.sum())})")
    if m_63.any():
        ax_a.scatter(uv1[m_63, 0], uv1[m_63, 1], s=28, c="#1f77b4", marker="o", edgecolor="white", linewidths=0.4, label=f"cid=63 main ({int(m_63.sum())})", zorder=4)
    if m_7.any():
        ax_a.scatter(uv1[m_7, 0], uv1[m_7, 1], s=32, c="#d62728", marker="^", edgecolor="white", linewidths=0.4, label=f"cid=7 outlier ({int(m_7.sum())})", zorder=5)
    # Draw zoom box around cid=7 if present
    zoom_pts = uv1[m_7] if m_7.any() else uv1
    xmin, xmax = max(0, float(np.min(zoom_pts[:, 0])) - 55), min(img1.shape[1], float(np.max(zoom_pts[:, 0])) + 55)
    ymin, ymax = max(0, float(np.min(zoom_pts[:, 1])) - 45), min(img1.shape[0], float(np.max(zoom_pts[:, 1])) + 45)
    ax_a.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, edgecolor="#ffff00", lw=1.6, ls="--", zorder=6))
    ax_a.set_xlim(0, img1.shape[1])
    ax_a.set_ylim(img1.shape[0], 0)
    ax_a.set_title(f"(a) Seq 04 Camera2 Frame {fid1:06d} — E3 Coarse_it1 Wall_X (cid=7 vs cid=63)", fontsize=8.9)
    ax_a.set_xlabel("u (px)"); ax_a.set_ylabel("v (px)")
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.90, fontsize=6.9)

    # Panel (b): Zoom crop on cid=7 & cid=63
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.imshow(img1)
    if m_63.any():
        ax_b.scatter(uv1[m_63, 0], uv1[m_63, 1], s=42, c="#1f77b4", marker="o", edgecolor="white", linewidths=0.5, label="cid=63 main", zorder=4)
    if m_7.any():
        ax_b.scatter(uv1[m_7, 0], uv1[m_7, 1], s=50, c="#d62728", marker="^", edgecolor="white", linewidths=0.5, label="cid=7 outlier", zorder=5)
    ax_b.set_xlim(xmin, xmax)
    ax_b.set_ylim(ymax, ymin)
    ax_b.set_title(f"(b) Zoomed Crop: Frame {fid1:06d} (cid=7 Region)", fontsize=8.9)
    ax_b.set_xlabel("u (px)"); ax_b.set_ylabel("v (px)")
    ax_b.legend(loc="best", frameon=True, framealpha=0.90, fontsize=6.9)

    # Panel (c): E3 it0 shared 180 vs E3-only 16 new PIDs on best observing frame
    fid0 = int(fd["fig3_it0_fid"])
    img0 = _load_cam2("04", fid0)
    uv0 = fd["fig3_it0_uv"]
    tag0 = fd["fig3_it0_tag"]
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.imshow(img0)
    m_sh = tag0 == 0
    m_nw = tag0 == 1
    if m_sh.any():
        ax_c.scatter(uv0[m_sh, 0], uv0[m_sh, 1], s=20, c="#ff7f0e", marker="o", edgecolor="white", linewidths=0.35, label=f"E2∩E3 shared ({int(m_sh.sum())})", zorder=4)
    if m_nw.any():
        ax_c.scatter(uv0[m_nw, 0], uv0[m_nw, 1], s=58, c="#2ca02c", marker="*", edgecolor="white", linewidths=0.45, label=f"E3-only new ({int(m_nw.sum())})", zorder=5)
    ax_c.set_xlim(0, img0.shape[1])
    ax_c.set_ylim(img0.shape[0], 0)
    ax_c.set_title(f"(c) Seq 04 Camera2 Frame {fid0:06d} — E3 Coarse_it0 Shared vs 16 New Wall_X PIDs", fontsize=8.9)
    ax_c.set_xlabel("u (px)"); ax_c.set_ylabel("v (px)")
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.90, fontsize=6.9)

    # Panel (d): Dedicated best frame for E3-only 16 new PIDs
    if "fig3_new16_fid" in fd:
        fid_n = int(fd["fig3_new16_fid"])
        img_n = _load_cam2("04", fid_n)
        uv_n = fd["fig3_new16_uv"]
        ax_d = fig.add_subplot(gs[1, 1])
        ax_d.imshow(img_n)
        ax_d.scatter(uv_n[:, 0], uv_n[:, 1], s=65, c="#2ca02c", marker="*", edgecolor="white", linewidths=0.5, label=f"E3-only new ({len(uv_n)})", zorder=5)
        ax_d.set_xlim(0, img_n.shape[1])
        ax_d.set_ylim(img_n.shape[0], 0)
        ax_d.set_title(f"(d) Best Frame for E3-only New PIDs (Frame {fid_n:06d})", fontsize=8.9)
        ax_d.set_xlabel("u (px)"); ax_d.set_ylabel("v (px)")
        ax_d.legend(loc="best", frameon=True, framealpha=0.90, fontsize=6.9)

    fig.suptitle(
        "Fig. 3. Seq 04 Failure Correspondence Overlays in Actual Observing Camera2 Frames",
        fontsize=10.6, fontweight="bold", y=0.99,
    )
    fig.subplots_adjust(top=0.90)
    _save(fig, "fig3_seq04_failure_corr")


def plot_fig4() -> None:
    summ = json.loads((CACHE_DIR / "agent_b_summary.json").read_text())
    macro = summ["macro_prediction"]
    rc = summ["rc_curves"]

    # Sort metrics by macro AUROC 25cm descending
    macro_ok = [r for r in macro if np.isfinite(r["auroc_25cm"])]
    macro_ok.sort(key=lambda r: r["auroc_25cm"], reverse=True)

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.15, 1.15, 1.15], "wspace": 0.30})

    # (a) Macro AUROC (>25cm) with sequence-level bootstrap 95% CI
    labels = [r["metric"] for r in macro_ok]
    vals = np.array([r["auroc_25cm"] for r in macro_ok])
    lo = vals - np.array([r["auroc_25cm_ci_lo"] for r in macro_ok])
    hi = np.array([r["auroc_25cm_ci_hi"] for r in macro_ok]) - vals
    cols = ["#d62728" if r["category"] == "LiDAR-req" else "#4e79a7" for r in macro_ok]
    y = np.arange(len(labels))
    ax0.barh(y, vals, xerr=[lo, hi], color=cols, alpha=0.88, capsize=2.8, ecolor="#222222", height=0.68)
    ax0.axvline(0.5, color="#666666", linestyle="--", lw=0.9)
    ax0.set_yticks(y)
    ax0.set_yticklabels(labels, fontsize=7.3)
    ax0.invert_yaxis()
    ax0.set_xlim(0.35, 0.90)
    ax0.set_xlabel("Sequence-Balanced Macro AUROC (|r_GT| > 25 cm)")
    ax0.set_title("(a) AUROC >25 cm (95% Seq Bootstrap CI)")
    ax0.grid(True, axis="x", alpha=0.25, linestyle="--")

    # (b) Macro AUPRC (>25cm) with 95% CI
    ap_vals = np.array([r["auprc_25cm"] for r in macro_ok])
    ap_lo = ap_vals - np.array([r["auprc_25cm_ci_lo"] for r in macro_ok])
    ap_hi = np.array([r["auprc_25cm_ci_hi"] for r in macro_ok]) - ap_vals
    ax1.barh(y, ap_vals, xerr=[ap_lo, ap_hi], color=cols, alpha=0.88, capsize=2.8, ecolor="#222222", height=0.68)
    ax1.set_yticks(y)
    ax1.set_yticklabels([""] * len(labels))
    ax1.invert_yaxis()
    ax1.set_xlabel("Sequence-Balanced Macro AUPRC (|r_GT| > 25 cm)")
    ax1.set_title("(b) AUPRC >25 cm (Red = LiDAR-req, Blue = SfM-only)")
    ax1.grid(True, axis="x", alpha=0.25, linestyle="--")

    # (c) Risk-Coverage curves (top key metrics, pooled post-hoc diagnostic)
    curve_specs = [
        ("sigma_plane", "#d62728", "-", "σ_plane (LiDAR-req)"),
        ("sigma_combined", "#ff7f0e", "--", "σ_combined (LiDAR-req)"),
        ("sigma_depth", "#1f77b4", "-", "σ_depth (SfM-only)"),
        ("tri_angle", "#2ca02c", "-.", "tri_angle (SfM-only)"),
        ("cam_depth", "#9467bd", ":", "cam_depth (SfM-only)"),
        ("reproj_err", "#8c564b", ":", "reproj_err (SfM-only)"),
        ("existing_sfm_dist_weight", "#333333", "--", "1/sfm_w (SfM-only)"),
    ]
    for key, col, ls, lbl in curve_specs:
        if key not in rc:
            continue
        ax2.plot(np.array(rc[key]["coverage"]) * 100.0, rc[key]["med_cm"], linestyle=ls, color=col, lw=1.7, label=lbl)
    ax2.set_xlabel("Retained Correspondence Coverage (%)")
    ax2.set_ylabel("Retained Median |r_GT| (cm)")
    ax2.set_title("(c) Post-Hoc Risk–Coverage Curve (Pooled E2)")
    ax2.grid(True, alpha=0.25, linestyle="--")
    ax2.set_ylim(3.85, 5.75)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.5)

    fig.suptitle(
        "Fig. 4. GT-Free Reliability Prediction Performance (Post-Hoc Diagnostic Only — Not Solver Ablation)",
        fontsize=10.5, fontweight="bold", y=1.02,
    )
    _save(fig, "fig4_reliability_prediction")


def main() -> None:
    fd = np.load(CACHE_DIR / "fig_data.npz")
    plot_fig1(fd)
    plot_fig2(fd)
    plot_fig3(fd)
    plot_fig4()


if __name__ == "__main__":
    main()
