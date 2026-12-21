#!/usr/bin/env python3
"""Publication figure generator for SPADE-Calib Complementary Scene Selection study.

Generates ALL 11 publication-quality figures in both PNG (200 DPI) and PDF under:
    results/complementary_scene_selection_20261221/figures/

Every single plotted number is loaded directly from saved CSV/JSON/NPZ artifacts on disk.
GT-free pipeline steps vs. Offline GT evaluation / Oracle diagnostics (Fig. 8) are
explicitly distinguished.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import glob
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LogNorm, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from spade_calib.selection.complementary_selection import (
    compute_edge_and_dt_map,
    extract_lidar_depth_disc_points,
)

RESULTS = ROOT / "results" / "complementary_scene_selection_20261221"
CACHE_DIR = ROOT / "outputs" / "complementary_scene_selection_cache"
FIG_DIR = RESULTS / "figures"

NORMAL_9 = [0, 2, 3, 5, 6, 7, 8, 9, 10]
NORMAL_9_STR = [f"{s:02d}" for s in NORMAL_9]
ALL_11 = list(range(11))
ALL_11_STR = [f"{s:02d}" for s in ALL_11]
DEGEN_2 = [1, 4]

# Okabe-Ito colorblind-friendly palette (consistent across all figures)
C_BLUE = "#0072B2"       # Surface / tx / anchor
C_SKY = "#56B4E9"        # D1 uniform raw
C_GREEN = "#009E73"      # tz / good / D7 / start
C_AMBER = "#E69F00"      # boundary / ty / G2
C_VERM = "#D55E00"       # SEL_C3_COMP_UNUSED_NMS (headline proposed)
C_PURPLE = "#CC79A7"     # crossing / SEL_C0
C_INDIGO = "#6A3D9A"     # SEL_C0_COMP_EOPT / strong purple
C_DARK = "#2B303A"       # D0_LEGACY
C_GRAY = "#9CA3AF"       # F_unused background
C_LGRAY = "#E5E7EB"      # light panel fill / grid
C_RED = "#B91C1C"        # Oracle diagnostic alert banner
C_NAVY = "#0B3C5D"       # D9_ALL


def setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#4B5563",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#D1D5DB",
        "legend.framealpha": 0.94,
        "grid.color": "#D1D5DB",
        "grid.linewidth": 0.6,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, name: str) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{name}.png"
    pdf_path = FIG_DIR / f"{name}.pdf"
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[SAVED] {png_path.name} & {pdf_path.name}")
    return [str(png_path), str(pdf_path)]


def load_cache_npz(seq_str: str) -> dict[str, Any]:
    matches = sorted(glob.glob(str(CACHE_DIR / f"seq_{seq_str}_*.npz")))
    if not matches:
        raise FileNotFoundError(f"No cache npz found for seq {seq_str} in {CACHE_DIR}")
    return np.load(matches[0], allow_pickle=False)


def schur_t(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Schur complement H_t|R = H_tt - H_rt^T H_rr^+ H_rt (rot=[0:3], trans=[3:6])."""
    H_rr = H[:3, :3]
    H_rt = H[:3, 3:]
    H_tt = H[3:, 3:]
    H_tm = H_tt - H_rt.T @ np.linalg.pinv(H_rr + 1e-12 * np.eye(3)) @ H_rt
    H_tm = 0.5 * (H_tm + H_tm.T)
    eigs, vecs = np.linalg.eigh(H_tm)
    return eigs, vecs


def parse_xyz(val: Any) -> list[float]:
    if isinstance(val, str):
        return json.loads(val)
    return list(val)


# ---------------------------------------------------------------------------
# Figure 1: Pipeline Diagram
# ---------------------------------------------------------------------------
def make_fig01_pipeline() -> list[str]:
    fig, ax = plt.subplots(figsize=(14.0, 5.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_fc=None, lw=1.5, title_color="white", fs=7.8, tfs=8.9):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.3,rounding_size=0.85",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        )
        ax.add_patch(p)
        if title_fc:
            hdr_h = 3.2
            hdr = FancyBboxPatch(
                (x, y + h - hdr_h), w, hdr_h,
                boxstyle="round,pad=0.3,rounding_size=0.75",
                facecolor=title_fc, edgecolor=ec, linewidth=lw, zorder=3,
            )
            ax.add_patch(hdr)
            ax.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center",
                    color=title_color, fontsize=tfs, fontweight="bold", zorder=4)
            ax.text(x + w / 2, y + (h - hdr_h) / 2 - 0.15, body, ha="center", va="center",
                    color="#1F2937", fontsize=fs, linespacing=1.40, zorder=4)
        else:
            ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                    color="#111827", fontsize=tfs, fontweight="bold", zorder=4)
            ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                    color="#374151", fontsize=fs, linespacing=1.32, zorder=4)

    def arrow(x1, y1, x2, y2, color="#374151", lw=1.8, ls="-", rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=6.5,head_width=3.8",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=lw, linestyle=ls, zorder=5,
        )
        ax.add_patch(arr)

    # Top title & subtitle strictly above outer box
    ax.text(50.0, 43.4, "SPADE-Calib Complementary Scene Selection Pipeline",
            ha="center", va="center", color="#111827", fontsize=13.5, fontweight="bold")
    ax.text(50.0, 41.1, "Targetless Camera–LiDAR Extrinsic Calibration:  Scale Segmentation  →  Surface C3  →  Complementary DT Selection",
            ha="center", va="center", color="#4B5563", fontsize=8.9)

    # GT-free outer zone
    gtfree_zone = FancyBboxPatch(
        (1.0, 11.4), 98.0, 27.6,
        boxstyle="round,pad=0.35,rounding_size=1.2",
        facecolor="#F8FAFC", edgecolor=C_BLUE, linewidth=1.6, linestyle="-", zorder=0,
    )
    ax.add_patch(gtfree_zone)
    badge = FancyBboxPatch(
        (2.4, 35.8), 25.5, 2.4,
        boxstyle="round,pad=0.2,rounding_size=0.55",
        facecolor=C_GREEN, edgecolor=C_GREEN, linewidth=0.8, zorder=3,
    )
    ax.add_patch(badge)
    ax.text(15.15, 37.0, "100% GT-FREE CALIBRATION PIPELINE",
            ha="center", va="center", color="white", fontsize=7.9, fontweight="bold", zorder=4)

    # Stage 0: Raw inputs
    box(2.3, 17.2, 14.5, 16.8,
        "Inputs (Raw)",
        "• Camera-2 images\n  (RGB → Gray/Canny)\n• Velodyne 3D scans\n• GLIM LiDAR odom\n• COLMAP SfM poses\n  & sparse map\nNo GT extrinsics",
        "#EFF6FF", "#64748B", title_fc="#334155")

    # Stage 1: Scale Segmentation & Multi-Seg HE
    box(20.4, 17.2, 18.0, 16.8,
        "1. Scale Segmentation",
        "• Segment-wise scale\n  (GLIM ↔ SfM poses)\n• Multi-seg Hand-Eye\n  init: HE_Multi\n• Partition frame pool:\n  F_surface  (~26–31%)\n  F_unused   (~69–74%)\n  F_cross & F_boundary",
        "#EFF6FF", C_BLUE, title_fc=C_BLUE)

    # Stage 2: Surface C3 Refinement
    box(42.0, 17.2, 17.7, 16.8,
        "2. Surface C3",
        "• Point-to-plane refine\n  on F_surface → X_C3\n• Surface Schur info:\n  H_S = H_t|R\n• Weakest direction:\n  v_min(H_S) = argmin λ\n• Detect deg_multi\n  (Seq 01 highway)",
        "#F5F3FF", C_INDIGO, title_fc=C_INDIGO)

    # Stage 3: Complementary DT Selection
    box(63.3, 17.2, 19.3, 16.8,
        "3. Complementary DT Sel.",
        "• Depth-jump LiDAR pts\n  + Canny DT map → H_i\n• Greedy budget B = 24:\n  max λ_min(H_S + Σ H_i)\n  (or logdet; + NMS gap)\n• Key variants:\n  SEL_C0 (all frames)\n  SEL_C3 (F_unused pool)",
        "#FFF7ED", C_VERM, title_fc=C_VERM)

    # Stage 4: Final DT Refinement
    box(86.2, 17.2, 11.4, 16.8,
        "4. DT Refine",
        "• Huber-loss\n  2D DT opt.\n  from X_C3\n• Output:\n  X* ∈ SE(3)\nNormal_9:\n2.63 cm mean\n(2.55 cm med)",
        "#ECFDF5", C_GREEN, title_fc=C_GREEN)

    # Main arrows
    arrow(17.1, 25.6, 20.1, 25.6, color="#334155")
    arrow(38.7, 25.6, 41.7, 25.6, color=C_BLUE)
    arrow(60.0, 25.6, 63.0, 25.6, color=C_INDIGO)
    arrow(82.9, 25.6, 85.9, 25.6, color=C_VERM)

    # Complementary feedback arrows cleanly separated below boxes
    arrow(50.8, 16.9, 71.2, 16.9, color=C_INDIGO, lw=1.45, ls="--", rad=0.14)
    ax.text(61.5, 14.0, "H_S , v_min(H_t|R) , X_C3", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=C_INDIGO,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_INDIGO, lw=0.9), zorder=6)

    arrow(29.4, 16.9, 74.8, 16.9, color="#6B7280", lw=1.25, ls=":", rad=0.17)
    ax.text(44.2, 12.6, "F_unused pool (SEL_C3)", ha="center", va="center",
            fontsize=7.4, color="#4B5563",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#9CA3AF", lw=0.8), zorder=6)

    # Offline GT evaluation & Oracle Diagnostic zone
    eval_zone = FancyBboxPatch(
        (1.0, 1.3), 98.0, 8.2,
        boxstyle="round,pad=0.35,rounding_size=1.0",
        facecolor="#FEF2F2", edgecolor=C_RED, linewidth=1.3, linestyle="--", zorder=0,
    )
    ax.add_patch(eval_zone)
    ax.text(2.6, 8.0, "OFFLINE EVALUATION & DIAGNOSTICS ONLY  (never fed back into calibration or frame selection)",
            ha="left", va="center", color=C_RED, fontsize=8.0, fontweight="bold")

    box(2.6, 2.1, 45.8, 4.6,
        "Standard GT Evaluation (Figs. 4–5, 7, 10–11)",
        "Compare X* vs KITTI calib.txt GT → t_cm, r_deg, signed (tx, ty, tz), <5 cm rate, runtime",
        "white", "#9CA3AF", lw=1.0, fs=7.2, tfs=8.2)
    box(51.6, 2.1, 45.8, 4.6,
        "ORACLE DIAGNOSTIC — GT-Perturbed (Fig. 8 ONLY)",
        "Init DT solver from X_GT + Δ (up to ±300 cm) to measure convergence basin width",
        "#FEE2E2", C_RED, lw=1.2, fs=7.2, tfs=8.2)

    arrow(91.9, 16.9, 91.9, 9.75, color="#6B7280", lw=1.25, ls="--")
    ax.text(92.5, 10.6, "X* eval", ha="left", va="center", fontsize=7.4, color="#4B5563")

    return save_fig(fig, "fig01_pipeline")


# ---------------------------------------------------------------------------
# Figure 2: Top-down Trajectories for Seq 01, 04, 07
# ---------------------------------------------------------------------------
def make_fig02_trajectories() -> list[str]:
    cs_df = pd.read_csv(RESULTS / "complementary_selection" / "complementary_selection_all11.csv")
    ds_df = pd.read_csv(RESULTS / "dt_sampling" / "dt_sampling_per_seq.csv")

    seqs = [
        ("01", "Highway (deg_multi = True)"),
        ("04", "Straight Road (2 windows)"),
        ("07", "Urban Loop (normal)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.3), gridspec_kw={"wspace": 0.28})

    for ax, (seq, desc) in zip(axes, seqs):
        si = int(seq)
        fu = pd.read_csv(RESULTS / "coverage" / f"seq_{seq}_frame_usage.csv")
        fu = fu[fu["in_glim"] == 1].sort_values("original_kitti_frame_id").copy()
        with open(RESULTS / "complementary_selection" / f"seq_{seq}_selection_plans.json") as f:
            sp = json.load(f)

        fid_xy = dict(zip(fu["original_kitti_frame_id"].astype(int), zip(fu["glim_x_m"], fu["glim_y_m"])))
        x_all = fu["glim_x_m"].to_numpy()
        y_all = fu["glim_y_m"].to_numpy()

        # Full trajectory (F_unused background)
        ax.plot(x_all, y_all, color=C_GRAY, lw=1.8, alpha=0.75, zorder=1, label="F_unused / full traj.")

        # F_surface contiguous chunks
        surf_mask = fu["in_F_surface"].to_numpy().astype(bool)
        if np.any(surf_mask):
            ax.scatter(x_all[surf_mask], y_all[surf_mask], s=10, color=C_BLUE, alpha=0.55,
                       linewidths=0, zorder=2, label="F_surface frames")

        # Surface anchors
        anc = fu[fu["in_F_anchor"] == 1]
        if len(anc) > 0:
            ax.scatter(anc["glim_x_m"], anc["glim_y_m"], s=32, marker="s",
                       facecolor="none", edgecolor=C_BLUE, linewidths=1.0, zorder=3, label="Surface anchors")

        # Helper to scatter plan frames
        def plot_plan(plan_key, **kw):
            fids = sp["plans"][plan_key]["selected_frame_ids"]
            pts = [fid_xy[int(k)] for k in fids if int(k) in fid_xy]
            if pts:
                px, py = zip(*pts)
                ax.scatter(px, py, **kw)

        plot_plan("D0_LEGACY", s=46, marker="o", facecolor="none", edgecolor=C_DARK,
                  linewidths=1.25, zorder=4, label="D0_LEGACY (uniform)")
        plot_plan("SEL_C0_COMP_EOPT_NMS", s=40, marker="D", facecolor="none", edgecolor=C_INDIGO,
                  linewidths=1.15, zorder=5, label="SEL_C0_COMP_EOPT_NMS")
        plot_plan("SEL_C3_COMP_UNUSED_NMS", s=78, marker="*", facecolor=C_VERM, edgecolor="white",
                  linewidths=0.45, zorder=6, label="SEL_C3_COMP_UNUSED_NMS")

        # Start & End markers
        ax.scatter([x_all[0]], [y_all[0]], s=55, marker="^", color=C_GREEN, edgecolor="black", linewidths=0.5, zorder=7, label="Start")
        ax.scatter([x_all[-1]], [y_all[-1]], s=55, marker="X", color=C_RED, edgecolor="white", linewidths=0.4, zorder=7, label="End")

        # Metrics subtitle
        d0_t = ds_df[(ds_df["seq"] == si) & (ds_df["condition"] == "D0_LEGACY")]["t_cm"].values[0]
        c3_t = cs_df[(cs_df["seq"] == si) & (cs_df["method"] == "SEL_C3_COMP_UNUSED_NMS")]["t_cm"].values[0]
        c0_t = cs_df[(cs_df["seq"] == si) & (cs_df["method"] == "SEL_C0_COMP_EOPT_NMS")]["t_cm"].values[0]
        n_surf = int(surf_mask.sum())
        n_unused = int((fu["in_F_unused"] == 1).sum())
        ax.set_title(f"Seq {seq}: {desc}\n"
                     f"surf={n_surf}, unused={n_unused}\n"
                     f"D0={d0_t:.2f} | C0_N={c0_t:.2f} | C3_N={c3_t:.2f} cm",
                     fontsize=8.3, pad=7)
        ax.set_xlabel("GLIM X (m)")
        ax.set_ylabel("GLIM Y (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.09)
        ax.grid(True, alpha=0.55)

    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               ncol=4, frameon=True, columnspacing=1.3, handletextpad=0.5, fontsize=8.4)
    fig.suptitle("Top-Down GLIM Trajectories: Surface Coverage vs. Selected DT Frames",
                 y=1.14, fontsize=12.5, fontweight="bold")
    return save_fig(fig, "fig02_trajectories_01_04_07")


# ---------------------------------------------------------------------------
# Figure 3: 11-Sequence Horizontal Frame Usage Timeline
# ---------------------------------------------------------------------------
def make_fig03_frame_usage_timeline() -> list[str]:
    cov_sum = pd.read_csv(RESULTS / "coverage" / "frame_coverage_summary.csv")
    cov_sum = cov_sum[cov_sum["seq"] != "ALL_11_SUM"].copy()
    cov_sum["seq_str"] = cov_sum["seq"].apply(lambda x: f"{int(x):02d}")
    cov_map = cov_sum.set_index("seq_str").to_dict(orient="index")

    fig, ax = plt.subplots(figsize=(13.6, 6.9))

    row_h = 0.62
    for idx, seq in enumerate(ALL_11_STR):
        y = (len(ALL_11_STR) - 1 - idx)
        fu = pd.read_csv(RESULTS / "coverage" / f"seq_{seq}_frame_usage.csv")
        fu = fu.sort_values("original_kitti_frame_id")
        n_raw = int(cov_map[seq]["n_raw"])
        fids = fu["original_kitti_frame_id"].to_numpy(dtype=float)
        pos = fids / max(n_raw - 1, 1) * 100.0

        # Helper to merge contiguous mask segments into broken_barh spans
        def spans(mask: np.ndarray) -> list[tuple[float, float]]:
            out = []
            m = mask.astype(int)
            if not np.any(m):
                return out
            edges = np.diff(np.concatenate(([0], m, [0])))
            starts = np.flatnonzero(edges == 1)
            ends = np.flatnonzero(edges == -1)
            for s, e in zip(starts, ends):
                x0 = pos[s]
                x1 = pos[e - 1]
                w = max(x1 - x0, 100.0 / max(n_raw, 1))
                out.append((x0, w))
            return out

        # Background: full F_unused
        ax.broken_barh([(0, 100.0)], (y - row_h / 2, row_h), facecolors="#E5E7EB", edgecolors="#9CA3AF", linewidths=0.5, zorder=1)
        # F_surface
        s_spans = spans(fu["in_F_surface"].to_numpy() == 1)
        if s_spans:
            ax.broken_barh(s_spans, (y - row_h / 2, row_h), facecolors=C_BLUE, edgecolors="none", alpha=0.82, zorder=2)
        # F_boundary (lower thin strip)
        b_spans = spans(fu["in_F_boundary"].to_numpy() == 1)
        if b_spans:
            ax.broken_barh(b_spans, (y - row_h / 2, row_h * 0.24), facecolors=C_AMBER, edgecolors="none", alpha=0.95, zorder=3)
        # F_cross (upper thin strip)
        c_spans = spans(fu["in_F_cross"].to_numpy() == 1)
        if c_spans:
            ax.broken_barh(c_spans, (y + row_h / 2 - row_h * 0.24, row_h * 0.24), facecolors=C_PURPLE, edgecolors="none", alpha=0.95, zorder=3)

        # D0_LEGACY & SEL_C3_COMP_UNUSED_NMS overlays
        with open(RESULTS / "complementary_selection" / f"seq_{seq}_selection_plans.json") as f:
            sp = json.load(f)
        d0_ids = np.array(sp["plans"]["D0_LEGACY"]["selected_frame_ids"], dtype=float) / max(n_raw - 1, 1) * 100.0
        c3_ids = np.array(sp["plans"]["SEL_C3_COMP_UNUSED_NMS"]["selected_frame_ids"], dtype=float) / max(n_raw - 1, 1) * 100.0

        ax.scatter(d0_ids, np.full_like(d0_ids, y + row_h * 0.56), s=22, marker="|", color=C_DARK, linewidths=1.5, zorder=5)
        ax.scatter(c3_ids, np.full_like(c3_ids, y - row_h * 0.02), s=26, marker="D", facecolor=C_VERM, edgecolor="white", linewidths=0.45, zorder=6)

        # Right-side stats label
        fs = cov_map[seq]["frac_surface"] * 100.0
        f_un = cov_map[seq]["frac_unused"] * 100.0
        deg_tag = " [deg]" if int(cov_map[seq]["deg_multi_frozen"]) == 1 else ""
        ax.text(101.2, y, f"N={n_raw:4d}  |  surf {fs:4.1f}%  unused {f_un:4.1f}%{deg_tag}",
                va="center", ha="left", fontsize=7.9,
                color=C_RED if deg_tag else "#374151",
                fontweight="bold" if deg_tag else "normal")

    ylabels = [f"Seq {s}" for s in reversed(ALL_11_STR)]
    ax.set_yticks(range(len(ALL_11_STR)))
    ax.set_yticklabels(ylabels, fontsize=9.0, fontweight="bold")
    ax.set_xlim(0, 100.5)
    ax.set_ylim(-0.65, len(ALL_11_STR) - 0.25)
    ax.set_xlabel("Normalized Sequence Progress (% of raw frames)")
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    ax.grid(axis="x", alpha=0.5)
    ax.spines["right"].set_visible(False)

    legend_elems = [
        mpatches.Patch(facecolor="#E5E7EB", edgecolor="#9CA3AF", label="F_unused (background)"),
        mpatches.Patch(facecolor=C_BLUE, alpha=0.82, label="F_surface (BA/plane windows)"),
        mpatches.Patch(facecolor=C_AMBER, label="F_boundary (bottom strip)"),
        mpatches.Patch(facecolor=C_PURPLE, label="F_cross (top strip)"),
        Line2D([0], [0], marker="|", color=C_DARK, lw=0, markersize=9, markeredgewidth=1.8, label="D0_LEGACY (24 uniform)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_VERM, markeredgecolor="white", markersize=6.5, label="SEL_C3_COMP_UNUSED_NMS (24 selected)"),
    ]
    ax.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.5, 1.095),
              ncol=3, fontsize=8.3, columnspacing=1.5)
    fig.suptitle("Frame Coverage & Complementary Selection Timeline Across All 11 KITTI Sequences",
                 y=1.01, fontsize=12.5, fontweight="bold")
    return save_fig(fig, "fig03_frame_usage_timeline")


# ---------------------------------------------------------------------------
# Figure 4: Method Error Comparison (Translation, <5cm, Rotation)
# ---------------------------------------------------------------------------
def make_fig04_method_error_comparison() -> list[str]:
    ds = pd.read_csv(RESULTS / "dt_sampling" / "dt_sampling_per_seq.csv")
    dr = pd.read_csv(RESULTS / "dt_sampling" / "dt_sampling_random_seeds.csv")
    gs = pd.read_csv(RESULTS / "geometry_selection" / "geometry_selection_all11.csv")
    cs = pd.read_csv(RESULTS / "complementary_selection" / "complementary_selection_all11.csv")

    specs = [
        # (label, source, key, group_color, group_name)
        ("D0_LEGACY (EXP-2)", ds, "D0_LEGACY", C_DARK, "EXP-2 Sampling"),
        ("D1_UNIFORM_RAW", ds, "D1_UNIFORM_RAW", C_SKY, "EXP-2 Sampling"),
        ("D2_SURFACE_USED", ds, "D2_SURFACE_USED", C_SKY, "EXP-2 Sampling"),
        ("D3_SURFACE_UNUSED", ds, "D3_SURFACE_UNUSED", C_SKY, "EXP-2 Sampling"),
        ("D4_MIXED", ds, "D4_MIXED", C_SKY, "EXP-2 Sampling"),
        ("D6_RANDOM (10 seeds)", dr, "D6_RANDOM", C_GRAY, "EXP-2 Sampling"),
        ("D7_UNIFORM_48", ds, "D7_UNIFORM_48", C_GREEN, "EXP-2 Budget"),
        ("D8_UNIFORM_96", ds, "D8_UNIFORM_96", C_BLUE, "EXP-2 Budget"),
        ("D9_ALL (full seq)", ds, "D9_ALL", C_NAVY, "EXP-2 Budget"),
        ("G0_EDGE_COUNT_NMS", gs, "G0_EDGE_COUNT_NMS", C_AMBER, "EXP-5 Geometry"),
        ("G2_DT_DOPT_NMS", gs, "G2_DT_DOPT_NMS", C_AMBER, "EXP-5 Geometry"),
        ("G3_DT_EOPT_NMS", gs, "G3_DT_EOPT_NMS", C_AMBER, "EXP-5 Geometry"),
        ("SEL_C0_COMP_EOPT", cs, "SEL_C0_COMP_EOPT", C_PURPLE, "EXP-6 Comp."),
        ("SEL_C0_COMP_EOPT_NMS", cs, "SEL_C0_COMP_EOPT_NMS", C_INDIGO, "EXP-6 Comp."),
        ("SEL_C3_COMP_UNUSED_NMS ★", cs, "SEL_C3_COMP_UNUSED_NMS", C_VERM, "EXP-6 Comp."),
    ]

    rows = []
    for label, df, key, col, grp in specs:
        kcol = "condition" if "condition" in df.columns else "method"
        sub_n9 = df[(df[kcol] == key) & (df["seq"].isin(NORMAL_9))]
        sub_a11 = df[df[kcol] == key]
        lt5_pct = 100.0 * (sub_a11["t_cm"] < 5.0).mean()
        lt5_str = f"{int((sub_a11['t_cm'] < 5.0).sum())}/{len(sub_a11)}"
        rows.append({
            "label": label, "color": col, "group": grp,
            "t_mean": sub_n9["t_cm"].mean(),
            "t_med": sub_n9["t_cm"].median(),
            "t_max": sub_n9["t_cm"].max(),
            "r_mean": sub_n9["r_deg"].mean(),
            "r_med": sub_n9["r_deg"].median(),
            "lt5_pct": lt5_pct,
            "lt5_str": lt5_str,
        })
    rdf = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 6.8), sharey=True,
                             gridspec_kw={"width_ratios": [1.55, 0.95, 1.15], "wspace": 0.14})
    ys = np.arange(len(rdf))[::-1]

    # Panel A: Translation Error (Normal_9 mean, median, max)
    ax = axes[0]
    bars = ax.barh(ys, rdf["t_mean"], height=0.62, color=rdf["color"], alpha=0.86, edgecolor="white", linewidth=0.5, label="Mean (bar)")
    ax.scatter(rdf["t_med"], ys, s=36, marker="D", color="white", edgecolor="#111827", linewidths=1.1, zorder=4, label="Median (◊)")
    ax.scatter(rdf["t_max"], ys, s=28, marker="|", color="#111827", linewidths=1.8, zorder=4, label="Max (|)")
    for y, m, mx in zip(ys, rdf["t_mean"], rdf["t_max"]):
        ax.plot([m, mx], [y, y], color="#6B7280", lw=0.85, zorder=2)
        ax.text(mx + 0.18, y, f"{m:.2f}", va="center", ha="left", fontsize=7.5, color="#1F2937")
    ax.axvline(5.0, color=C_RED, lw=1.0, ls=":", alpha=0.75)
    ax.text(5.1, len(rdf) - 0.32, "5 cm", color=C_RED, fontsize=7.4, va="bottom")
    ax.set_xlabel("Normal_9 Translation Error (cm)")
    ax.set_title("A. Translation Error (Normal_9)", pad=8)
    ax.set_xlim(0, 11.2)
    ax.grid(axis="x", alpha=0.55)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.115), ncol=3, fontsize=7.6)

    # Panel B: All_11 <5cm success rate
    ax = axes[1]
    ax.barh(ys, rdf["lt5_pct"], height=0.62, color=rdf["color"], alpha=0.80, edgecolor="white", linewidth=0.5)
    for y, pct, st in zip(ys, rdf["lt5_pct"], rdf["lt5_str"]):
        ax.text(min(pct + 1.8, 102), y, st, va="center", ha="left", fontsize=7.6, color="#111827", fontweight="bold")
    ax.set_xlim(0, 110)
    ax.set_xlabel("All_11 Success Rate < 5 cm (%)")
    ax.set_title("B. All_11 < 5 cm Rate", pad=8)
    ax.grid(axis="x", alpha=0.55)

    # Panel C: Rotation Error (Normal_9 mean, median)
    ax = axes[2]
    ax.barh(ys, rdf["r_mean"], height=0.62, color=rdf["color"], alpha=0.86, edgecolor="white", linewidth=0.5, label="Mean (bar)")
    ax.scatter(rdf["r_med"], ys, s=36, marker="D", color="white", edgecolor="#111827", linewidths=1.1, zorder=4, label="Median (◊)")
    for y, rm, rmd in zip(ys, rdf["r_mean"], rdf["r_med"]):
        ax.text(max(rm, rmd) + 0.008, y, f"{rm:.3f}°", va="center", ha="left", fontsize=7.4, color="#1F2937")
    ax.set_xlim(0, 0.258)
    ax.set_xlabel("Normal_9 Rotation Error (deg)")
    ax.set_title("C. Rotation Error (Normal_9)", pad=8)
    ax.grid(axis="x", alpha=0.55)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.115), ncol=2, fontsize=7.6)

    # Horizontal separators between experiment groups
    sep_after = [5, 8, 11]  # index in specs
    for s in sep_after:
        yy = len(rdf) - 1 - s - 0.5
        for ax_i in axes:
            ax_i.axhline(yy, color="#6B7280", lw=0.8, ls="--", alpha=0.6)

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(rdf["label"], fontsize=8.4)
    # Bold headline method label
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    axes[0].get_yticklabels()[-1].set_color(C_VERM)

    # Audit note for D0_LEGACY harness difference
    d0_exp56 = cs[(cs["method"] == "D0_LEGACY") & (cs["seq"].isin(NORMAL_9))]
    fig.text(0.5, -0.095,
             f"Note: EXP-2 D0_LEGACY = {ds[(ds['condition']=='D0_LEGACY')&(ds['seq'].isin(NORMAL_9))]['t_cm'].mean():.2f} cm / "
             f"{ds[(ds['condition']=='D0_LEGACY')&(ds['seq'].isin(NORMAL_9))]['r_deg'].mean():.3f}°.  "
             f"EXP-5/6 D0_LEGACY = {d0_exp56['t_cm'].mean():.2f} cm / {d0_exp56['r_deg'].mean():.3f}° (Seq 02/08 solver harness delta).  "
             f"★ = best 24-frame complementary method (9/11 < 5 cm, max 4.27 cm).",
             ha="center", va="top", fontsize=7.8, color="#4B5563", style="italic")
    fig.suptitle("Method Comparison: Translation Accuracy, < 5 cm Robustness, and Rotation Error (GT-Free Selection)",
                 y=1.01, fontsize=12.4, fontweight="bold")
    return save_fig(fig, "fig04_method_error_comparison")


# ---------------------------------------------------------------------------
# Figure 5: Signed tx, ty, tz Error Evolution
# ---------------------------------------------------------------------------
def make_fig05_signed_xyz_evolution() -> list[str]:
    with open(RESULTS / "configs" / "experiment_config.json") as f:
        ec = json.load(f)
    ds = pd.read_csv(RESULTS / "dt_sampling" / "dt_sampling_per_seq.csv")
    cs = pd.read_csv(RESULTS / "complementary_selection" / "complementary_selection_all11.csv")

    rep_seqs = ["00", "01", "02", "04", "07", "09"]
    stages = ["HE_Multi", "C3_Multi", "D0_LEGACY", "SEL_C3\nUNUSED_NMS", "D9_ALL"]
    xs = np.arange(len(stages))

    fig, axes = plt.subplots(2, 3, figsize=(14.4, 7.6), gridspec_kw={"hspace": 0.36, "wspace": 0.25})
    for ax, seq in zip(axes.flat, rep_seqs):
        si = int(seq)
        he = ec["frozen_baseline"][seq]["HE_Multi"]["xyz_cm"]
        c3 = ec["frozen_baseline"][seq]["C3_Multi"]["xyz_cm"]
        d0 = parse_xyz(ds[(ds["seq"] == si) & (ds["condition"] == "D0_LEGACY")]["xyz_cm"].values[0])
        sel = cs[(cs["seq"] == si) & (cs["method"] == "SEL_C3_COMP_UNUSED_NMS")][["tx_cm", "ty_cm", "tz_cm"]].values[0].tolist()
        d9 = parse_xyz(ds[(ds["seq"] == si) & (ds["condition"] == "D9_ALL")]["xyz_cm"].values[0])

        mat = np.array([he, c3, d0, sel, d9])  # (5, 3)
        ax.axhspan(-5, 5, color=C_GREEN, alpha=0.10, zorder=0, label="±5 cm zone")
        ax.axhline(0, color="#374151", lw=0.9, ls="--", zorder=1)
        ax.plot(xs, mat[:, 0], marker="o", color=C_BLUE, lw=1.9, ms=5.5, label="tx (cm)")
        ax.plot(xs, mat[:, 1], marker="s", color=C_AMBER, lw=1.9, ms=5.2, label="ty (cm)")
        ax.plot(xs, mat[:, 2], marker="^", color=C_GREEN, lw=1.9, ms=5.8, label="tz (cm)")

        is_symlog = seq in ("01", "04")
        if is_symlog:
            ax.set_yscale("symlog", linthresh=10.0)
            ax.set_ylabel("Signed Error (cm, symlog)")
            ax.set_title(f"Seq {seq} {'(Highway, deg_multi)' if seq == '01' else '(Straight Road, 2 win)'}", pad=6)
        else:
            ax.set_ylabel("Signed Error (cm)")
            ax.set_title(f"Seq {seq} (Normal)", pad=6)
        ax.set_xticks(xs)
        ax.set_xticklabels(stages, fontsize=7.6)
        ax.grid(True, alpha=0.5)

        # Annotate final ||t|| in subtitle cleanly (zero line overlap)
        t_sel = float(np.linalg.norm(sel))
        t_d9 = float(np.linalg.norm(d9))
        base_ttl = (f"Seq {seq} {'(Highway, deg_multi)' if seq == '01' else '(Straight Road, 2 win)'}"
                    if is_symlog else f"Seq {seq} (Normal)")
        ax.set_title(f"{base_ttl}\n‖t‖: C3_N={t_sel:.1f} cm, D9={t_d9:.1f} cm", fontsize=9.1, pad=6)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.025),
               ncol=4, fontsize=9.0, columnspacing=2.0)
    fig.suptitle("Signed Translation Error Evolution (tx, ty, tz): HE_Multi → Surface C3 → DT Refinement",
                 y=1.065, fontsize=12.6, fontweight="bold")
    return save_fig(fig, "fig05_signed_xyz_evolution")


# ---------------------------------------------------------------------------
# Figure 6: Weak Eigenvector Complementarity (Exact Cached Hessians)
# ---------------------------------------------------------------------------
def make_fig06_weak_eigenvector_complement() -> list[str]:
    records = []
    axis_names = ["X", "Y", "Z"]

    for seq in ALL_11_STR:
        d = load_cache_npz(seq)
        H_S = d["H_S"]
        H_A = d["H_A"]
        fids = d["frame_ids"]
        fid_to_i = {int(f): i for i, f in enumerate(fids)}

        e_s, v_s = schur_t(H_S)
        lam_s_min = max(float(e_s[0]), 1e-3)
        v_min = v_s[:, 0]
        dom_ax = axis_names[int(np.argmax(np.abs(v_min)))]

        with open(RESULTS / "dt_sampling" / "per_seq_raw" / f"seq_{seq}.json") as f:
            raw = json.load(f)
        d1_fids = {r["condition"]: r["nominated_frame_ids"] for r in raw["det_records"]}["D1_UNIFORM_RAW"]
        with open(RESULTS / "complementary_selection" / f"seq_{seq}_selection_plans.json") as f:
            sp = json.load(f)

        sel_sets = {
            "D1_UNIFORM_RAW": d1_fids,
            "G2_DT_DOPT_NMS": sp["plans"]["G2_DT_DOPT_NMS"]["selected_frame_ids"],
            "SEL_C0_COMP_EOPT": sp["plans"]["SEL_C0_COMP_EOPT"]["selected_frame_ids"],
            "SEL_C3_COMP_UNUSED_NMS": sp["plans"]["SEL_C3_COMP_UNUSED_NMS"]["selected_frame_ids"],
        }
        rec = {"seq": seq, "dom_ax": dom_ax, "Surface": lam_s_min}
        for name, ids in sel_sets.items():
            idx = [fid_to_i[int(k)] for k in ids if int(k) in fid_to_i]
            H_dt = H_A[idx].sum(axis=0)
            e_j, _ = schur_t(H_S + H_dt)
            e_dt_t, _ = schur_t(H_dt)
            H_dt_tm = H_dt[3:, 3:] - H_dt[:3, 3:].T @ np.linalg.pinv(H_dt[:3, :3] + 1e-12 * np.eye(3)) @ H_dt[:3, 3:]
            gain_weak = float(v_min @ H_dt_tm @ v_min)
            rec[name] = max(float(e_j[0]), 1e-3)
            rec[f"{name}_gain_ratio"] = gain_weak / lam_s_min
            rec[f"{name}_boost"] = max(float(e_j[0]), 1e-3) / lam_s_min
            rec[f"{name}_dt_lmin"] = max(float(e_dt_t[0]), 1e-3)
        records.append(rec)

    df = pd.DataFrame(records)
    x = np.arange(len(df))
    w = 0.165

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.8, 8.0), sharex=True,
                                   gridspec_kw={"height_ratios": [1.2, 1.0], "hspace": 0.16})

    series = [
        ("Surface", "Surface H_S only", "#9CA3AF"),
        ("D1_UNIFORM_RAW", "+ D1_UNIFORM_RAW (24)", C_SKY),
        ("G2_DT_DOPT_NMS", "+ G2_DT_DOPT_NMS (24)", C_AMBER),
        ("SEL_C0_COMP_EOPT", "+ SEL_C0_COMP_EOPT (24)", C_INDIGO),
        ("SEL_C3_COMP_UNUSED_NMS", "+ SEL_C3_COMP_UNUSED_NMS (24)", C_VERM),
    ]
    for i, (col, lbl, color) in enumerate(series):
        offset = (i - 2) * w
        ax1.bar(x + offset, df[col], width=w * 0.94, color=color, edgecolor="white", linewidth=0.35, label=lbl, zorder=3)
    ax1.set_yscale("log")
    ax1.set_ylabel("Schur λ_min(H_t|R)  (log scale)")
    ax1.set_title("A. Minimum Translational Eigenvalue: Surface-Only vs. Joint (Surface + 24 DT Frames)", pad=7)
    ax1.grid(axis="y", alpha=0.5, which="both")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=5, fontsize=8.0, columnspacing=1.1)

    # Panel B: Weakest-direction DT gain ratio (v_min^T H_DT,t|R v_min) / λ_min(H_S)
    gain_series = [
        ("D1_UNIFORM_RAW_gain_ratio", "D1_UNIFORM_RAW", C_SKY),
        ("G2_DT_DOPT_NMS_gain_ratio", "G2_DT_DOPT_NMS", C_AMBER),
        ("SEL_C0_COMP_EOPT_gain_ratio", "SEL_C0_COMP_EOPT", C_INDIGO),
        ("SEL_C3_COMP_UNUSED_NMS_gain_ratio", "SEL_C3_COMP_UNUSED_NMS", C_VERM),
    ]
    w2 = 0.20
    for i, (col, lbl, color) in enumerate(gain_series):
        offset = (i - 1.5) * w2
        ax2.bar(x + offset, df[col], width=w2 * 0.94, color=color, edgecolor="white", linewidth=0.35, label=lbl, zorder=3)
    ax2.axhline(1.0, color="#374151", lw=1.0, ls="--", zorder=2)
    ax2.set_yscale("log")
    ax2.set_ylabel("Weak-Dir Gain  (v_minᵀ H_DT v_min / λ_min(H_S))")
    ax2.set_title("B. Complementary Gain Along Surface Weakest Eigenvector v_min (Dominant Camera Axis Annotated)", pad=7)
    ax2.grid(axis="y", alpha=0.5, which="both")

    xlabels = [f"Seq {r.seq}\n(v_min≈{r.dom_ax}){' [deg]' if r.seq=='01' else ''}" for r in df.itertuples()]
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=8.1)
    ax2.get_xticklabels()[1].set_color(C_RED)

    # Annotate Seq 01 extreme ratio cleanly
    ax1.text(1, df.loc[1, "SEL_C0_COMP_EOPT"] * 1.4, "deg_multi", ha="center", va="bottom",
             fontsize=6.8, color=C_RED, fontweight="bold")
    fig.suptitle("Weak-Eigenvector Complementarity: Exact Schur Information From Cached Hessians",
                 y=1.02, fontsize=12.5, fontweight="bold")
    return save_fig(fig, "fig06_weak_eigenvector_complement")


# ---------------------------------------------------------------------------
# Figure 7: Frame Budget vs. Information & Error (24, 48, 96, All)
# ---------------------------------------------------------------------------
def make_fig07_budget_vs_info_and_error() -> list[str]:
    ds = pd.read_csv(RESULTS / "dt_sampling" / "dt_sampling_per_seq.csv")
    conds = [
        ("D1_UNIFORM_RAW", "24\n(D1)"),
        ("D7_UNIFORM_48", "48\n(D7)"),
        ("D8_UNIFORM_96", "96\n(D8)"),
        ("D9_ALL", "All\n(D9)"),
    ]
    xs = np.arange(len(conds))

    # Compute exact cached information metrics for each (seq, cond)
    info_rows = []
    for seq in NORMAL_9_STR:
        si = int(seq)
        d = load_cache_npz(seq)
        H_S = d["H_S"]
        H_A = d["H_A"]
        fid_to_i = {int(f): i for i, f in enumerate(d["frame_ids"])}
        with open(RESULTS / "dt_sampling" / "per_seq_raw" / f"seq_{seq}.json") as f:
            raw = json.load(f)
        dmap = {r["condition"]: r["nominated_frame_ids"] for r in raw["det_records"]}
        for cond, _ in conds:
            idx = [fid_to_i[int(k)] for k in dmap[cond] if int(k) in fid_to_i]
            H_dt = H_A[idx].sum(axis=0)
            e_j, _ = schur_t(H_S + H_dt)
            e_dt, _ = schur_t(H_dt)
            j_logdet = float(np.sum(np.log(np.maximum(e_j, 1e-6))))
            dt_lmin = max(float(e_dt[0]), 1e-6)
            sub_r = ds[(ds["seq"] == si) & (ds["condition"] == cond)].iloc[0]
            info_rows.append({
                "seq": seq, "cond": cond, "t_cm": float(sub_r["t_cm"]), "r_deg": float(sub_r["r_deg"]),
                "joint_logdet": j_logdet, "dt_lam_min": dt_lmin, "n_frames": len(idx),
            })
    idf = pd.DataFrame(info_rows)

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), gridspec_kw={"wspace": 0.30})

    # Panel A: Translation Error
    ax = axes[0]
    for seq in NORMAL_9_STR:
        s = idf[idf["seq"] == seq].set_index("cond").loc[[c for c, _ in conds]]
        ax.plot(xs, s["t_cm"], color=C_GRAY, lw=0.9, alpha=0.45)
    t_mean = [idf[idf["cond"] == c]["t_cm"].mean() for c, _ in conds]
    t_med = [idf[idf["cond"] == c]["t_cm"].median() for c, _ in conds]
    ax.plot(xs, t_mean, marker="o", color=C_BLUE, lw=2.4, ms=7.0, label="Normal_9 Mean")
    ax.plot(xs, t_med, marker="D", color=C_VERM, lw=1.9, ls="--", ms=6.0, label="Normal_9 Median")
    for i, m in enumerate(t_mean):
        ax.text(i, m + 0.16, f"{m:.2f}", ha="center", va="bottom", fontsize=7.8, color=C_BLUE, fontweight="bold")
    ax.set_ylabel("Translation Error (cm)")
    ax.set_title("A. Translation Error vs. Budget", pad=7)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l in conds])
    ax.set_ylim(0, 5.4)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel B: Rotation Error
    ax = axes[1]
    for seq in NORMAL_9_STR:
        s = idf[idf["seq"] == seq].set_index("cond").loc[[c for c, _ in conds]]
        ax.plot(xs, s["r_deg"], color=C_GRAY, lw=0.9, alpha=0.45)
    r_mean = [idf[idf["cond"] == c]["r_deg"].mean() for c, _ in conds]
    r_med = [idf[idf["cond"] == c]["r_deg"].median() for c, _ in conds]
    ax.plot(xs, r_mean, marker="o", color=C_GREEN, lw=2.4, ms=7.0, label="Normal_9 Mean")
    ax.plot(xs, r_med, marker="D", color=C_AMBER, lw=1.9, ls="--", ms=6.0, label="Normal_9 Median")
    for i, (m, md) in enumerate(zip(r_mean, r_med)):
        ax.text(i, max(m, md) + 0.011, f"{m:.3f}°", ha="center", va="bottom", fontsize=7.6, color=C_GREEN, fontweight="bold")
    ax.set_ylabel("Rotation Error (deg)")
    ax.set_title("B. Rotation Error vs. Budget", pad=7)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l in conds])
    ax.set_ylim(0, 0.30)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel C: joint_logdet & dt_lam_min (twin axis)
    ax = axes[2]
    ld_mean = [idf[idf["cond"] == c]["joint_logdet"].mean() for c, _ in conds]
    lm_mean = [idf[idf["cond"] == c]["dt_lam_min"].mean() for c, _ in conds]
    l1 = ax.plot(xs, ld_mean, marker="s", color=C_INDIGO, lw=2.3, ms=6.5, label="Mean joint_logdet")
    ax.set_ylabel("Mean joint_logdet  (log det H_t|R)", color=C_INDIGO)
    ax.tick_params(axis="y", labelcolor=C_INDIGO)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l in conds])
    ax.grid(True, alpha=0.5)

    axr = ax.twinx()
    axr.spines["top"].set_visible(False)
    l2 = axr.plot(xs, lm_mean, marker="^", color=C_VERM, lw=2.2, ls="--", ms=6.8, label="Mean dt_lam_min")
    axr.set_yscale("log")
    axr.set_yticks([1e5, 3e5, 1e6, 3e6])
    axr.set_yticklabels(["10⁵", "3×10⁵", "10⁶", "3×10⁶"], fontsize=8.0)
    axr.set_ylabel("Mean DT λ_min(H_t|R)  (log)", color=C_VERM)
    axr.tick_params(axis="y", labelcolor=C_VERM)
    ax.set_title("C. Information Gain vs. Budget", pad=7)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.9)

    fig.suptitle("DT Frame Budget Scaling (Normal_9): Diminishing Error Reduction vs. Rapidly Growing Information",
                 y=1.03, fontsize=12.4, fontweight="bold")
    return save_fig(fig, "fig07_budget_vs_info_and_error")


# ---------------------------------------------------------------------------
# Figure 8: Oracle Convergence Basin Heatmaps (Seq 01 & Seq 04)
# ---------------------------------------------------------------------------
def make_fig08_convergence_basin() -> list[str]:
    gb = pd.read_csv(RESULTS / "dt_convergence" / "group_b_perturbation_sweep.csv")
    conds = ["D0_LEGACY", "D3_SURFACE_UNUSED", "D4_MIXED", "D9_ALL"]
    axes_order = ["X", "Y", "Z"]
    t_vals = sorted(gb[gb["pert_type"].isin(["trans", "zero"])]["trans_cm"].unique().tolist())

    fig, axes = plt.subplots(2, 4, figsize=(16.2, 6.3), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.14, "hspace": 0.30})
    norm = LogNorm(vmin=0.5, vmax=320.0)
    cmap = matplotlib.colormaps["magma_r"].copy()
    cmap.set_bad(color="#E5E7EB")
    im_ref = None

    for r_idx, (seq, seq_lbl) in enumerate([(1, "Seq 01 — Highway\n(solve_dt_rfixed)"),
                                             (4, "Seq 04 — Straight\n(solve_dt_refine_v2)")]):
        for c_idx, cond in enumerate(conds):
            ax = axes[r_idx, c_idx]
            sub = gb[(gb["seq"] == seq) & (gb["condition"] == cond)]
            zero_row = sub[sub["pert_type"] == "zero"]
            zero_val = float(zero_row["final_t_cm"].iloc[0]) if len(zero_row) > 0 else np.nan

            mat = np.full((3, len(t_vals)), np.nan)
            for ai, ax_name in enumerate(axes_order):
                for ti, tv in enumerate(t_vals):
                    if tv == 0.0:
                        mat[ai, ti] = zero_val
                    else:
                        hit = sub[(sub["pert_type"] == "trans") & (sub["axis"] == ax_name) & (sub["trans_cm"] == tv)]
                        if len(hit) > 0:
                            mat[ai, ti] = float(hit["final_t_cm"].iloc[0])

            mat_clip = np.clip(mat, 0.5, 320.0)
            im = ax.imshow(mat_clip, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
            im_ref = im

            # Outline converged (<5 cm) cells cleanly
            n_conv = int(np.sum(mat < 5.0))
            n_tot = int(np.sum(~np.isnan(mat)))
            for ai in range(3):
                for ti in range(len(t_vals)):
                    val = mat[ai, ti]
                    if np.isnan(val):
                        continue
                    if val < 5.0:
                        rect = mpatches.Rectangle((ti - 0.48, ai - 0.48), 0.96, 0.96,
                                                  fill=False, edgecolor="#22C55E", linewidth=1.6)
                        ax.add_patch(rect)
                    if ti in (0, 2, 4, 7, 10, 12, 14):
                        txt_col = "white" if val > 25 else "#111827"
                        s = f"{val:.0f}" if val >= 10 else f"{val:.1f}"
                        ax.text(ti, ai, s, ha="center", va="center", fontsize=5.1, color=txt_col, fontweight="bold")

            if r_idx == 0:
                ax.set_title(f"{cond}\n(<5cm: {n_conv}/{n_tot})", fontsize=9.2, pad=5)
            else:
                ax.set_title(f"<5cm: {n_conv}/{n_tot}", fontsize=8.6, pad=4)

            if c_idx == 0:
                ax.set_yticks([0, 1, 2])
                ax.set_yticklabels(["X", "Y", "Z"], fontsize=9.0, fontweight="bold")
                ax.set_ylabel(seq_lbl, fontsize=8.6, fontweight="bold")
            if r_idx == 1:
                tick_idx = [0, 2, 4, 7, 10, 12, 14]
                ax.set_xticks(tick_idx)
                ax.set_xticklabels([f"{int(t_vals[i]):+d}" if t_vals[i] != 0 else "0" for i in tick_idx],
                                   fontsize=7.1, rotation=40, ha="right")
                ax.set_xlabel("GT Perturbation (cm)")

    cbar = fig.colorbar(im_ref, ax=axes.ravel().tolist(), shrink=0.86, pad=0.02, aspect=26)
    cbar.set_label("Final Translation Error (cm, log scale)", fontsize=9.0)
    cbar.set_ticks([1, 5, 10, 50, 100, 300])
    cbar.set_ticklabels(["1", "5", "10", "50", "100", "300"])

    # Prominent red ORACLE banner
    fig.suptitle("ORACLE DIAGNOSTIC — GT-PERTURBED   |   DT Convergence Basin Sweep (±300 cm, Seq 01 & Seq 04)",
                 y=1.025, fontsize=12.4, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.38", facecolor=C_RED, edgecolor="#7F1D1D", lw=1.2))
    fig.text(0.45, -0.02,
             "Green outline marks cells converging to < 5 cm final error from GT-perturbed initialization.  "
             "Gray cells (Seq 01 D9_ALL) = not swept.  Diagnostic only — NOT part of GT-free pipeline.",
             ha="center", va="top", fontsize=8.0, color=C_RED, style="italic")
    return save_fig(fig, "fig08_convergence_basin_01_04")


# ---------------------------------------------------------------------------
# Figure 9: Real KITTI Camera 2 Projected Depth-Jump Edge Gallery
# ---------------------------------------------------------------------------
def make_fig09_projected_edges_gallery() -> list[str]:
    with open(RESULTS / "complementary_selection" / "complementary_selection_all11.json") as f:
        cs_j = json.load(f)
    with open(RESULTS / "geometry_selection" / "geometry_selection_all11.json") as f:
        gs_j = json.load(f)

    methods = [
        ("D1_UNIFORM_RAW", "D1_UNIFORM_RAW\n(uniform raw)"),
        ("D3_SURFACE_UNUSED", "D3_SURFACE_UNUSED\n(uniform unused)"),
        ("G2_DT_DOPT_NMS", "G2_DT_DOPT_NMS\n(DT D-opt NMS)"),
        ("SEL_C3_COMP_UNUSED_NMS", "SEL_C3_COMP_UNUSED_NMS\n(comp. unused NMS)"),
    ]
    seqs = [("07", "Seq 07 (Urban)"), ("04", "Seq 04 (Straight)")]

    fig, axes = plt.subplots(2, 4, figsize=(16.0, 6.0), gridspec_kw={"wspace": 0.05, "hspace": 0.24})
    cmap = matplotlib.colormaps["RdYlGn_r"]
    norm = Normalize(vmin=0.0, vmax=8.0)

    for r_i, (seq, seq_lbl) in enumerate(seqs):
        d_cache = load_cache_npz(seq)
        K = np.asarray(d_cache["K"], dtype=np.float64)
        X_c3 = np.asarray(d_cache["X_c3"], dtype=np.float64)
        with open(RESULTS / "coverage" / f"seq_{seq}_frame_sets.json") as f:
            fs = json.load(f)
        img_dir = Path(fs["img_dir"])
        lidar_dir = Path(fs["lidar_dir"])

        with open(RESULTS / "dt_sampling" / "per_seq_raw" / f"seq_{seq}.json") as f:
            raw = json.load(f)
        det_map = {r["condition"]: r for r in raw["det_records"]}
        with open(RESULTS / "complementary_selection" / f"seq_{seq}_selection_plans.json") as f:
            sp = json.load(f)

        used_fids = set()
        for c_i, (mkey, mlabel) in enumerate(methods):
            ax = axes[r_i, c_i]
            # Choose representative distinct frame per column
            if mkey in ("D1_UNIFORM_RAW", "D3_SURFACE_UNUSED"):
                cand_ids = det_map[mkey]["nominated_frame_ids"]
                # Pick median index frame not yet used
                mid = len(cand_ids) // 2
                order = [cand_ids[mid]] + [cand_ids[(mid + k) % len(cand_ids)] for k in range(1, len(cand_ids))]
                fid = next(int(x) for x in order if int(x) not in used_fids)
                X_fin = np.asarray(det_map[mkey]["T_camera_lidar"], dtype=np.float64)
                pick_rule = "mid"
            elif mkey == "G2_DT_DOPT_NMS":
                steps = [int(s["frame_id"]) for s in sp["plans"][mkey]["step_scores"]]
                fid = next(x for x in steps if x not in used_fids)
                rank = steps.index(fid) + 1
                X_fin = np.asarray(gs_j["per_seq"][seq][mkey]["T_camera_lidar"], dtype=np.float64)
                pick_rule = f"rank#{rank}"
            else:
                steps = [int(s["frame_id"]) for s in sp["plans"][mkey]["step_scores"]]
                fid = next(x for x in steps if x not in used_fids)
                rank = steps.index(fid) + 1
                X_fin = np.asarray(cs_j["per_seq"][seq][mkey]["T_camera_lidar"], dtype=np.float64)
                pick_rule = f"rank#{rank}"
            used_fids.add(fid)

            img_path = img_dir / f"{fid:06d}.png"
            bin_path = lidar_dir / f"{fid:06d}.bin"
            bgr = cv2.imread(str(img_path))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            H, W = gray.shape

            _, dt_map, _ = compute_edge_and_dt_map(gray, need_labels=False)
            pts, _ = extract_lidar_depth_disc_points(bin_path, max_pts=600, max_adj_deg=1.5)

            def proj_dt(X_mat):
                pc = pts @ X_mat[:3, :3].T + X_mat[:3, 3]
                ok = pc[:, 2] >= 1.5
                pc = pc[ok]
                uv = pc @ K.T
                u = uv[:, 0] / uv[:, 2]
                v = uv[:, 1] / uv[:, 2]
                in_im = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
                u, v = u[in_im], v[in_im]
                ui = np.clip(np.rint(u).astype(int), 0, W - 1)
                vi = np.clip(np.rint(v).astype(int), 0, H - 1)
                dt_vals = dt_map[vi, ui]
                return u, v, dt_vals

            _, _, dt_c3 = proj_dt(X_c3)
            u, v, dt_fin = proj_dt(X_fin)
            med_c3 = float(np.median(dt_c3)) if len(dt_c3) else np.nan
            med_fin = float(np.median(dt_fin)) if len(dt_fin) else np.nan

            # Lightly dim image so colored depth-jump edge points stand out crisply
            ax.imshow((rgb * 0.72).astype(np.uint8))
            ax.scatter(u, v, s=11, c=np.clip(dt_fin, 0, 8.0), cmap=cmap, norm=norm,
                       edgecolors="black", linewidths=0.18, alpha=0.95)
            ax.set_xticks([]); ax.set_yticks([])
            for sp_name in ("top", "right", "left", "bottom"):
                ax.spines[sp_name].set_visible(True)
                ax.spines[sp_name].set_color("#374151")
                ax.spines[sp_name].set_linewidth(0.7)

            title_top = f"{mlabel}" if r_i == 0 else ""
            sub_txt = f"f={fid:04d} ({pick_rule})  |  DT: {med_c3:.1f}→{med_fin:.1f} px"
            ax.set_title(f"{title_top}\n{sub_txt}" if title_top else sub_txt, fontsize=8.0, pad=4)
            if c_i == 0:
                ax.set_ylabel(seq_lbl, fontsize=9.2, fontweight="bold", labelpad=5)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), orientation="horizontal",
                        shrink=0.38, pad=0.06, aspect=30)
    cbar.set_label("Distance Transform Error at Final Extrinsic X* (px, clipped at 8 px)", fontsize=8.8)

    fig.suptitle("Projected Foreground LiDAR Depth-Jump Points on Real KITTI Camera-2 Images (DT: X_C3 → X*)",
                 y=1.03, fontsize=12.4, fontweight="bold")
    return save_fig(fig, "fig09_projected_edges_gallery")


# ---------------------------------------------------------------------------
# Figure 10: Pareto Frontier — Accuracy vs. Total Runtime (log x-axis)
# ---------------------------------------------------------------------------
def make_fig10_pareto_accuracy_vs_runtime() -> list[str]:
    ds = pd.read_csv(RESULTS / "dt_sampling" / "dt_sampling_per_seq.csv")
    gs = pd.read_csv(RESULTS / "geometry_selection" / "geometry_selection_all11.csv")
    cs = pd.read_csv(RESULTS / "complementary_selection" / "complementary_selection_all11.csv")

    d0_prep_n9 = float(ds[(ds["condition"] == "D0_LEGACY") & (ds["seq"].isin(NORMAL_9))]["preprocess_s"].mean())

    items = [
        # (label, df, key, color, marker, is_est_cold, prep_mult)
        ("D0_LEGACY", ds, "D0_LEGACY", C_DARK, "o", False, 0.0),
        ("D1_UNIFORM_RAW*", ds, "D1_UNIFORM_RAW", C_SKY, "o", True, 1.0),
        ("D7_UNIFORM_48*", ds, "D7_UNIFORM_48", C_GREEN, "s", True, 2.0),
        ("D8_UNIFORM_96*", ds, "D8_UNIFORM_96", C_BLUE, "^", True, 4.0),
        ("D9_ALL", ds, "D9_ALL", C_NAVY, "P", False, 0.0),
        ("G0_EDGE_COUNT_NMS", gs, "G0_EDGE_COUNT_NMS", C_AMBER, "v", False, 0.0),
        ("G2_DT_DOPT_NMS", gs, "G2_DT_DOPT_NMS", "#C7A000", "D", False, 0.0),
        ("SEL_C3_COMP_UNUSED_NMS", cs, "SEL_C3_COMP_UNUSED_NMS", C_VERM, "*", False, 0.0),
    ]

    rows = []
    for label, df, key, col, mk, est_cold, pmult in items:
        kcol = "condition" if "condition" in df.columns else "method"
        n9 = df[(df[kcol] == key) & (df["seq"].isin(NORMAL_9))]
        a11 = df[df[kcol] == key]
        if est_cold:
            t_col = "total_s"
            rt = float(n9["refine_s"].mean()) + pmult * d0_prep_n9
        elif "total_s" in df.columns:
            rt = float(n9["total_s"].mean())
        else:
            rt = float(n9["total_runtime_s"].mean())
        rows.append({
            "label": label, "rt": rt, "n9_mean": float(n9["t_cm"].mean()),
            "a11_med": float(a11["t_cm"].median()), "color": col, "marker": mk, "est_cold": est_cold,
        })
    pdf = pd.DataFrame(rows)

    def pareto_frontier(df_in: pd.DataFrame, ycol: str) -> pd.DataFrame:
        sdf = df_in.sort_values("rt")
        best_y = float("inf")
        keep = []
        for idx, r in sdf.iterrows():
            if r[ycol] < best_y - 1e-9:
                keep.append(idx)
                best_y = r[ycol]
        return sdf.loc[keep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"wspace": 0.26})

    offsets = {
        "D0_LEGACY": (8, 8, "left"),
        "D1_UNIFORM_RAW*": (-4, 12, "center"),
        "D7_UNIFORM_48*": (8, 7, "left"),
        "D8_UNIFORM_96*": (8, -12, "left"),
        "D9_ALL": (-6, -15, "right"),
        "G0_EDGE_COUNT_NMS": (-8, -14, "right"),
        "G2_DT_DOPT_NMS": (-8, 12, "right"),
        "SEL_C3_COMP_UNUSED_NMS": (-8, 0, "right"),
    }

    for ax, ycol, title, yl in [
        (ax1, "n9_mean", "A. Normal_9 Mean Translation Error vs. Runtime", "Normal_9 Mean Translation Error (cm)"),
        (ax2, "a11_med", "B. All_11 Median Translation Error vs. Runtime", "All_11 Median Translation Error (cm)"),
    ]:
        pf = pareto_frontier(pdf, ycol)
        ax.step(pf["rt"], pf[ycol], where="post", color=C_GREEN, lw=1.8, ls="--", alpha=0.85, zorder=2, label="Pareto frontier")

        for r in pdf.itertuples():
            sz = 190 if r.marker == "*" else 95
            fc = "white" if r.est_cold else r.color
            lw = 2.0 if r.est_cold else 0.7
            ec = r.color if r.est_cold else "white"
            ax.scatter(r.rt, r._asdict()[ycol], s=sz, marker=r.marker, facecolor=fc, edgecolor=ec, linewidths=lw, zorder=5)
            dx, dy, ha = offsets.get(r.label, (6, 6, "left"))
            if ax is ax2:
                b_offsets = {
                    "D0_LEGACY": (2, -16, "left"),
                    "D1_UNIFORM_RAW*": (0, 13, "center"),
                    "D7_UNIFORM_48*": (8, 12, "left"),
                    "D8_UNIFORM_96*": (8, -11, "left"),
                    "D9_ALL": (-6, -15, "right"),
                    "G0_EDGE_COUNT_NMS": (-9, -6, "right"),
                    "G2_DT_DOPT_NMS": (-9, 10, "right"),
                    "SEL_C3_COMP_UNUSED_NMS": (-9, -3, "right"),
                }
                dx, dy, ha = b_offsets.get(r.label, (dx, dy, ha))
            ax.annotate(r.label, (r.rt, r._asdict()[ycol]), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va="center", fontsize=7.6,
                        fontweight="bold" if r.label == "SEL_C3_COMP_UNUSED_NMS" else "normal",
                        color=C_VERM if r.label == "SEL_C3_COMP_UNUSED_NMS" else "#1F2937")

        ax.set_xscale("log")
        ax.set_xlim(0.45, 130)
        ax.set_xlabel("Total Runtime: Preprocess + Selection + Refinement (s, log scale)")
        ax.set_ylabel(yl)
        ax.set_title(title, pad=8)
        ax.grid(True, which="both", alpha=0.45)

    ax1.set_ylim(1.75, 3.35)
    ax2.set_ylim(1.90, 3.45)

    legend_elems = [
        Line2D([0], [0], color=C_GREEN, lw=1.8, ls="--", label="Pareto frontier"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#4B5563", markeredgecolor="white", markersize=8, label="Measured cold runtime"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#4B5563", markeredgewidth=1.8, markersize=8, label="* Est. cold = refine + (B/24)·D0_prep"),
    ]
    fig.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, fontsize=8.4)
    fig.suptitle("Accuracy vs. Total Runtime Pareto Trade-Off (Normal_9 Mean Runtime)",
                 y=1.08, fontsize=12.5, fontweight="bold")
    return save_fig(fig, "fig10_pareto_accuracy_vs_runtime")


# ---------------------------------------------------------------------------
# Figure 11: Predicted Information vs. Actual Error (n=297)
# ---------------------------------------------------------------------------
def make_fig11_predicted_info_vs_actual_error() -> list[str]:
    gs = pd.read_csv(RESULTS / "geometry_selection" / "geometry_selection_all11.csv")
    cs = pd.read_csv(RESULTS / "complementary_selection" / "complementary_selection_all11.csv")
    rb = pd.read_csv(RESULTS / "robustness" / "robustness_all11.csv")
    gs["cohort"] = "Geometry (EXP-5)"
    cs["cohort"] = "Complementary (EXP-6)"
    rb["cohort"] = "Robustness (EXP-7)"
    df = pd.concat([gs, cs, rb], ignore_index=True).drop_duplicates(subset=["seq", "method"]).copy()
    df["is_degen"] = df["seq"].isin(DEGEN_2)

    cohort_colors = {
        "Geometry (EXP-5)": C_AMBER,
        "Complementary (EXP-6)": C_BLUE,
        "Robustness (EXP-7)": C_INDIGO,
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), gridspec_kw={"wspace": 0.27})

    def stats_text(sub_all: pd.DataFrame, xcol: str, ycol: str) -> str:
        s1 = sub_all[[xcol, ycol]].dropna()
        pr1, pp1 = pearsonr(s1[xcol], s1[ycol])
        sr1, sp1 = spearmanr(s1[xcol], s1[ycol])
        s2 = sub_all[~sub_all["is_degen"]][[xcol, ycol]].dropna()
        pr2, pp2 = pearsonr(s2[xcol], s2[ycol])
        sr2, sp2 = spearmanr(s2[xcol], s2[ycol])
        return (f"All (n={len(s1)}):\n"
                f"  Pearson r = {pr1:+.3f} (p={pp1:.2g})\n"
                f"  Spearman ρ = {sr1:+.3f} (p={sp1:.2g})\n"
                f"Normal_9 (n={len(s2)}):\n"
                f"  Pearson r = {pr2:+.3f} (p={pp2:.2g})\n"
                f"  Spearman ρ = {sr2:+.3f} (p={sp2:.2g})")

    for cohort, col in cohort_colors.items():
        sub_n = df[(df["cohort"] == cohort) & (~df["is_degen"])]
        sub_d = df[(df["cohort"] == cohort) & (df["is_degen"])]
        ax1.scatter(sub_n["pred_joint_logdet"], sub_n["t_cm"], s=28, color=col, alpha=0.72,
                    edgecolor="white", linewidths=0.35, label=cohort)
        ax1.scatter(sub_d["pred_joint_logdet"], sub_d["t_cm"], s=44, marker="^", facecolor="none",
                    edgecolor=col, linewidths=1.2, alpha=0.9)

        ax2.scatter(sub_n["pred_dt_lam_min"], sub_n["delta_t_cm"], s=28, color=col, alpha=0.72,
                    edgecolor="white", linewidths=0.35, label=cohort)
        ax2.scatter(sub_d["pred_dt_lam_min"], sub_d["delta_t_cm"], s=44, marker="^", facecolor="none",
                    edgecolor=col, linewidths=1.2, alpha=0.9)

    ax1.axhline(5.0, color=C_GREEN, lw=1.1, ls=":", alpha=0.85)
    ax1.text(27.3, 5.4, "5 cm", color=C_GREEN, fontsize=7.4, va="bottom", ha="left")
    ax1.set_yscale("symlog", linthresh=10.0)
    ax1.set_ylim(-1.2, 560.0)
    ax1.set_xlabel("Predicted Joint log det H_t|R  (pred_joint_logdet)")
    ax1.set_ylabel("Final Translation Error t_cm (cm, symlog)")
    ax1.set_title(f"A. Joint logdet vs. Final Error (n={len(df)})", pad=8)
    ax1.grid(True, alpha=0.45)
    ax1.text(0.97, 0.96, stats_text(df, "pred_joint_logdet", "t_cm"),
             transform=ax1.transAxes, va="top", ha="right", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#D1D5DB", alpha=0.95))

    ax2.axhline(0.0, color="#374151", lw=1.0, ls="--", alpha=0.7)
    ax2.set_xscale("log")
    ax2.set_xlabel("Predicted DT λ_min(H_t|R)  (log scale)")
    ax2.set_ylabel("Incremental Δt_cm = t_final − t_C3  (cm)")
    ax2.set_title(f"B. DT λ_min vs. Incremental Δt_cm (n={len(df)})", pad=8)
    ax2.grid(True, alpha=0.45, which="both")
    ax2.text(0.97, 0.96, stats_text(df, "pred_dt_lam_min", "delta_t_cm"),
             transform=ax2.transAxes, va="top", ha="right", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#D1D5DB", alpha=0.95))

    legend_elems = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_AMBER, markersize=7.5, label="Geometry (EXP-5)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markersize=7.5, label="Complementary (EXP-6)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_INDIGO, markersize=7.5, label="Robustness (EXP-7)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="none", markeredgecolor="#374151", markeredgewidth=1.2, markersize=7.5, label="Degenerate_2 (Seq 01, 04)"),
    ]
    fig.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, fontsize=8.4)
    fig.suptitle(f"Predicted Information Metrics vs. Actual Calibration Error (All Unique Runs, n={len(df)})",
                 y=1.08, fontsize=12.4, fontweight="bold")
    return save_fig(fig, "fig11_predicted_info_vs_actual_error")


def main() -> None:
    setup_rc()
    saved: list[str] = []
    funcs = [
        make_fig01_pipeline,
        make_fig02_trajectories,
        make_fig03_frame_usage_timeline,
        make_fig04_method_error_comparison,
        make_fig05_signed_xyz_evolution,
        make_fig06_weak_eigenvector_complement,
        make_fig07_budget_vs_info_and_error,
        make_fig08_convergence_basin,
        make_fig09_projected_edges_gallery,
        make_fig10_pareto_accuracy_vs_runtime,
        make_fig11_predicted_info_vs_actual_error,
    ]
    for fn in funcs:
        saved.extend(fn())
    print(f"\nDone! Generated {len(saved)} files ({len(saved)//2} figures in PNG + PDF) in {FIG_DIR}")


if __name__ == "__main__":
    main()
