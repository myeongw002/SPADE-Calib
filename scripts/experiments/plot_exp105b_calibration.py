#!/usr/bin/env python3
"""SPADE-EXP-105B: Generate 7 publication-quality figures (300 dpi PNG + PDF)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp105b_common import ALL_SEQS, CACHE_DIR, OUT_DIR

FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

PALETTE = {
    "P0_GLIM": "#4E79A7",
    "P1_BALM_LOCAL": "#F28E2B",
    "P2_BALM_PGO": "#59A14F",
    "P3_HBA": "#E15759",
    "S0_GLIM_ADAPTIVE": "#4E79A7",
    "S1_HBA_FIXED_BOUNDARY": "#F28E2B",
    "S2_HBA_ADAPTIVE": "#E15759",
    "M0_GLIM_FIXED": "#4E79A7",
    "M1_BALM_LOCAL_LEGACY": "#BAB0AC",
    "M1_BALM_LOCAL_MATCHED": "#F28E2B",
    "M2_BALM_PGO": "#59A14F",
    "M3_HBA": "#E15759",
    "M2_BALM_PGO_B2": "#2E6F40",
    "M3_HBA_B2": "#9C1F26",
}


def _read_csv(name: str) -> list[dict[str, str]]:
    with (OUT_DIR / name).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {stem}.{{png,pdf}}", flush=True)


def fig1_scale_segmentation() -> None:
    """Pair-wise scale ratio & Adaptive DP boundaries (S0 GLIM vs S2 HBA) on representative seqs."""
    show_seqs = [("02", "Seq 02 (only boundary change: K 23→24)"), ("01", "Seq 01 (highway, K=6)"), ("04", "Seq 04 (short straight, K=1)"), ("06", "Seq 06 (urban loop, K=4)")]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.2))
    for ax, (s, title) in zip(axes.flat, show_seqs):
        d = json.loads((CACHE_DIR / f"seq_{s}_scale_fig1.json").read_text())
        fm = np.asarray(d["f_mid"], dtype=np.float64)
        sg = np.asarray(d["s_glim"], dtype=np.float64)
        sh = np.asarray(d["s_hba"], dtype=np.float64)
        sgt = np.asarray(d["s_gt"], dtype=np.float64)
        vg = np.asarray(d["valid_glim"], dtype=bool)
        vh = np.asarray(d["valid_hba"], dtype=bool)

        ax.plot(fm[vg], sg[vg], ".", ms=2.2, alpha=0.35, color="#4E79A7", label="GLIM pairs")
        ax.plot(fm[vh], sh[vh], ".", ms=2.2, alpha=0.35, color="#E15759", label="HBA pairs")
        valid_gt = np.isfinite(sgt) & (sgt > 0)
        if np.any(valid_gt):
            ax.plot(fm[valid_gt], sgt[valid_gt], "-", lw=0.8, alpha=0.55, color="#222222", label="GT pair ratio")

        b0 = d["bounds_s0"]
        b2 = d["bounds_s2"]
        a0 = d["alpha_s0"]
        a2 = d["alpha_s2_common"]
        for k in range(len(a0)):
            ax.hlines(a0[k], b0[k], b0[k + 1], colors="#4E79A7", lw=1.6, linestyles="-", label="S0 α_k" if k == 0 else None)
        for k in range(len(a2)):
            ax.hlines(a2[k], b2[k], b2[k + 1], colors="#E15759", lw=1.3, linestyles="--", label="S2 α_k (common gauge)" if k == 0 else None)
        for bv in b0[1:-1]:
            ax.axvline(bv, color="#4E79A7", lw=0.55, alpha=0.45)
        s2_lbl_used = False
        for bv in b2[1:-1]:
            if bv not in b0:
                ax.axvline(bv, color="#E15759", lw=1.0, ls=":", alpha=0.9, label="S2-only boundary" if not s2_lbl_used else None)
                s2_lbl_used = True

        ax.set_title(title)
        ax.set_xlabel("Frame midpoint")
        ax.set_ylabel("Metric scale (common S0 gauge)")
        # Robust y limits ignoring wild outliers
        pool = np.concatenate([sg[vg & np.isfinite(sg)], sh[vh & np.isfinite(sh)]])
        if len(pool) >= 5:
            lo, hi = np.percentile(pool, [2, 98])
            pad = max(0.08 * (hi - lo), 0.05)
            ax.set_ylim(lo - pad, hi + pad)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("EXP-105B Fig. 1 — Adaptive Scale Segmentation: S0 GLIM vs S2 HBA (HBA + numerical guard, EXP-105A)", y=1.06, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig1_scale_segmentation")


def fig2_he_comparison() -> None:
    """S0 / S1 / S2 Multi-scale HE comparison across KITTI 00-10: T, R, and signed XYZ."""
    rows = _read_csv("he_calibration_per_seq.csv")
    by = {(r["seq"], r["condition"]): r for r in rows}
    conds = [("S0_GLIM_ADAPTIVE", "S0 GLIM"), ("S1_HBA_FIXED_BOUNDARY", "S1 HBA (S0 bnd)"), ("S2_HBA_ADAPTIVE", "S2 HBA (adapt)")]
    x = np.arange(len(ALL_SEQS))
    w = 0.26

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.6), sharex=True)
    panels = [
        (axes[0, 0], "t_l2_cm", "HE Translation L2 Error (cm)"),
        (axes[0, 1], "r_deg", "HE Rotation Geodesic Error (deg)"),
        (axes[1, 0], "rms_rot_res_deg", "HE RMS Rot Residual (deg) — internal"),
        (axes[1, 1], "tz_cm", "HE Signed tz Error (cm)"),
    ]
    for ax, key, ylabel in panels:
        for i, (ck, lbl) in enumerate(conds):
            vals = [float(by[(s, ck)][key]) for s in ALL_SEQS]
            ax.bar(x + (i - 1) * w, vals, width=w, color=PALETTE[ck], label=lbl, edgecolor="white", linewidth=0.4)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(ALL_SEQS)
        if key == "tz_cm":
            ax.axhline(0, color="#333333", lw=0.7)
    axes[1, 0].set_xlabel("KITTI Sequence")
    axes[1, 1].set_xlabel("KITTI Sequence")
    axes[0, 0].set_title("Translation L2 vs GT (post-hoc)")
    axes[0, 1].set_title("Rotation Error vs GT (ALL 11/11 higher for HBA!)")
    axes[1, 0].set_title("Internal HE Rotation Residual (ALL 11/11 lower for HBA!)")
    axes[1, 1].set_title("Signed Camera2 tz Error (cm)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("EXP-105B Fig. 2 — Multi-Scale Hand-Eye Comparison (S0 GLIM vs S1/S2 HBA + numerical guard, EXP-105A)", y=1.06, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig2_he_comparison")


def fig3_plane_quality() -> None:
    """P0/P1/P2/P3 fixed-pose plane quality across KITTI 00-10."""
    pq_rows = {(r["seq"], r["cond"]): r for r in _read_csv("plane_quality_per_seq.csv")}
    ho_rows = {(r["seq"], r["cond"]): r for r in _read_csv("heldout_scan_residual.csv")}
    conds = [("P0_GLIM", "P0 GLIM"), ("P1_BALM_LOCAL", "P1 BALM Local"), ("P2_BALM_PGO", "P2 BALM+PGO"), ("P3_HBA", "P3 HBA")]
    x = np.arange(len(ALL_SEQS))
    w = 0.20

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.6), sharex=True)
    specs = [
        (axes[0, 0], pq_rows, "th_g_med_cm", "Ground Thickness Median (cm)", "Ground Plane Thickness (lower = tighter)"),
        (axes[0, 1], pq_rows, "th_w_med_cm", "Wall Thickness Median (cm)", "Wall Plane Thickness (lower = tighter)"),
        (axes[1, 0], ho_rows, "pooled_med_cm", "Held-out Residual Median (cm)", "Plane-fitting held-out scan consistency (median)"),
        (axes[1, 1], ho_rows, "coverage_pct", "Matched Coverage (%)", "Held-out Scan Plane Coverage (%)"),
    ]
    for ax, src, key, ylabel, title in specs:
        for i, (ck, lbl) in enumerate(conds):
            vals = [float(src[(s, ck)][key]) for s in ALL_SEQS]
            ax.bar(x + (i - 1.5) * w, vals, width=w, color=PALETTE[ck], label=lbl, edgecolor="white", linewidth=0.35)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(ALL_SEQS)
    axes[1, 0].set_xlabel("KITTI Sequence")
    axes[1, 1].set_xlabel("KITTI Sequence")
    axes[1, 1].set_ylim(0, 100)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("EXP-105B Fig. 3 — Fixed-Pose Plane Quality Across All 395 W2 Windows (P0–P3)", y=1.06, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig3_plane_quality")


def fig4_plane_visualization() -> None:
    """BEV plane slices for Seq 01 s0 w7, Seq 04 s0 w0, Seq 06 s0 w0 across P0..P3."""
    z = np.load(CACHE_DIR / "fig4_plane_slices.npz")
    wins = [
        ("s01_seg0_w7", "Seq 01 s0 w7 (slip window)"),
        ("s04_seg0_w0", "Seq 04 s0 w0 (straight corridor)"),
        ("s06_seg0_w0", "Seq 06 s0 w0 (urban)"),
    ]
    conds = [("P0_GLIM", "P0 GLIM"), ("P1_BALM_LOCAL", "P1 BALM Local"), ("P2_BALM_PGO", "P2 BALM+PGO"), ("P3_HBA", "P3 HBA")]
    grp_style = [(0, "#7F8C8D", "Ground", 4, 0.35), (1, "#D95F02", "Wall_X", 10, 0.85), (2, "#1F78B4", "Wall_Y", 10, 0.85)]

    fig, axes = plt.subplots(len(wins), 4, figsize=(15.0, 10.0), sharex="row", sharey="row")
    for r, (wk, wlabel) in enumerate(wins):
        # Compute shared BEV limits across all 4 conditions for fair visual comparison
        all_xy = np.vstack([z[f"{wk}_{ck}_c"][:, :2] for ck, _ in conds if f"{wk}_{ck}_c" in z.files and len(z[f"{wk}_{ck}_c"]) > 0])
        xlo, xhi = np.percentile(all_xy[:, 0], [1, 99])
        ylo, yhi = np.percentile(all_xy[:, 1], [1, 99])
        pad_x, pad_y = max(0.08 * (xhi - xlo), 2.0), max(0.08 * (yhi - ylo), 2.0)

        for c, (ck, clbl) in enumerate(conds):
            ax = axes[r, c]
            pts = z[f"{wk}_{ck}_c"]
            grp = z[f"{wk}_{ck}_grp"]
            for gv, col, glbl, sz, alp in grp_style:
                m = grp == gv
                if np.any(m):
                    ax.scatter(pts[m, 0], pts[m, 1], s=sz, c=col, alpha=alp, edgecolors="none", label=glbl if (r == 0 and c == 0) else None)
            ng, nx, ny = int(np.sum(grp == 0)), int(np.sum(grp == 1)), int(np.sum(grp == 2))
            ax.set_title(f"{clbl}\nG={ng}, WX={nx}, WY={ny}", fontsize=8.5)
            ax.set_xlim(xlo - pad_x, xhi + pad_x)
            ax.set_ylim(ylo - pad_y, yhi + pad_y)
            ax.set_aspect("equal", adjustable="box")
            if c == 0:
                ax.set_ylabel(f"{wlabel}\ny_anchor (m)")
            if r == len(wins) - 1:
                ax.set_xlabel("x_anchor (m)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("EXP-105B Fig. 4 — Anchor-Frame BEV Plane Slices (Shared Axes Across P0–P3)", y=1.05, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig4_plane_visualization")


def fig5_stage_wise_error() -> None:
    """Stage-wise error propagation HE -> GndPre -> Coarse -> C3 -> DT6 for M0/M1_MAT/M2/M3."""
    rows = {(r["seq"], r["method"]): r for r in _read_csv("calibration_per_seq.csv")}
    methods = [("M0_GLIM_FIXED", "M0 GLIM"), ("M1_BALM_LOCAL_MATCHED", "M1 BALM Local"), ("M2_BALM_PGO", "M2 BALM+PGO"), ("M3_HBA", "M3 HBA")]
    stages_t = [("he_t_cm", "HE"), ("pre_t_cm", "GndPre"), ("coarse_t_cm", "Coarse"), ("c3_t_cm", "C3"), ("dt_t_cm", "DT6")]
    stages_r = [("he_r_deg", "HE"), ("pre_r_deg", "GndPre"), ("coarse_r_deg", "Coarse"), ("c3_r_deg", "C3"), ("dt_r_deg", "DT6")]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.6), sharex=True)
    panels = [
        (axes[0, 0], ALL_SEQS, stages_t, "Mean Translation L2 (cm)", "All 11 — Translation by Stage"),
        (axes[0, 1], ALL_SEQS, stages_r, "Mean Rotation Error (deg)", "All 11 — Rotation by Stage"),
        (axes[1, 0], [s for s in ALL_SEQS if s not in ("01", "04")], stages_t, "Mean Translation L2 (cm)", "Normal 9 (excl. 01, 04) — Translation"),
        (axes[1, 1], [s for s in ALL_SEQS if s not in ("01", "04")], stages_r, "Mean Rotation Error (deg)", "Normal 9 (excl. 01, 04) — Rotation"),
    ]
    xs = np.arange(len(stages_t))
    for ax, seqs, stages, ylabel, title in panels:
        for mk, lbl in methods:
            ys = [float(np.nanmean([float(rows[(s, mk)][sk]) for s in seqs])) for sk, _ in stages]
            ax.plot(xs, ys, "-o", lw=1.9, ms=5.0, color=PALETTE[mk], label=lbl)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(xs)
        ax.set_xticklabels([sl for _, sl in stages])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("EXP-105B Fig. 5 — Stage-Wise Calibration Error Propagation (HE → GndPre → Coarse → C3 → DT6)", y=1.06, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig5_stage_wise_error")


def fig6_final_extrinsic() -> None:
    """Final DT6 extrinsic accuracy across KITTI 00-10 + All 11 / Normal 9 summary panels."""
    rows = {(r["seq"], r["method"]): r for r in _read_csv("calibration_per_seq.csv")}
    srows = {(r["subset"], r["method"]): r for r in _read_csv("calibration_summary.csv")}
    methods = [
        ("M0_GLIM_FIXED", "M0 GLIM"),
        ("M1_BALM_LOCAL_MATCHED", "M1 BALM Loc"),
        ("M2_BALM_PGO", "M2 PGO"),
        ("M3_HBA", "M3 HBA"),
        ("M3_HBA_B2", "M3 HBA+B2"),
    ]
    x = np.arange(len(ALL_SEQS))
    w = 0.165

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.0), gridspec_kw={"width_ratios": [2.2, 1.0]})
    # Top-left: Translation L2 per seq
    ax = axes[0, 0]
    for i, (mk, lbl) in enumerate(methods):
        vals = [float(rows[(s, mk)]["dt_t_cm"]) for s in ALL_SEQS]
        ax.bar(x + (i - 2) * w, vals, width=w, color=PALETTE[mk], label=lbl, edgecolor="white", linewidth=0.3)
    ax.axhline(5.0, color="#333333", ls="--", lw=0.8, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(ALL_SEQS)
    ax.set_ylabel("DT6 Translation L2 (cm)")
    ax.set_title("Per-Sequence Final Translation Error (cm)")
    vmax = max(float(rows[(s, mk)]["dt_t_cm"]) for s in ALL_SEQS for mk, _ in methods)
    if vmax > 25:
        ax.set_yscale("log")
        ax.set_ylim(0.8, vmax * 1.4)
        ax.set_ylabel("DT6 Translation L2 (cm, log scale)")

    # Bottom-left: Rotation error per seq
    ax = axes[1, 0]
    for i, (mk, lbl) in enumerate(methods):
        vals = [float(rows[(s, mk)]["dt_r_deg"]) for s in ALL_SEQS]
        ax.bar(x + (i - 2) * w, vals, width=w, color=PALETTE[mk], label=lbl, edgecolor="white", linewidth=0.3)
    ax.axhline(0.2, color="#333333", ls="--", lw=0.8, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(ALL_SEQS)
    ax.set_xlabel("KITTI Sequence")
    ax.set_ylabel("DT6 Rotation Error (deg)")
    ax.set_title("Per-Sequence Final Rotation Error (deg)")

    # Top-right: Summary Mean/Median T on All 11 & Normal 9
    ax = axes[0, 1]
    sx = np.arange(len(methods))
    bw = 0.27
    all_m = [float(srows[("All_11", mk)]["dt_mean_t_cm"]) for mk, _ in methods]
    all_med = [float(srows[("All_11", mk)]["dt_med_t_cm"]) for mk, _ in methods]
    nor_m = [float(srows[("Normal_9", mk)]["dt_mean_t_cm"]) for mk, _ in methods]
    ax.bar(sx - bw, all_m, width=bw, color="#E15759", label="All 11 mean")
    ax.bar(sx, all_med, width=bw, color="#4E79A7", label="All 11 median")
    ax.bar(sx + bw, nor_m, width=bw, color="#59A14F", label="Normal 9 mean")
    ax.set_xticks(sx); ax.set_xticklabels([lbl for _, lbl in methods], rotation=20, ha="right")
    ax.set_ylabel("Translation Error (cm)")
    ax.set_title("Summary Translation (cm)")
    ax.legend(loc="best", frameon=True)

    # Bottom-right: Joint Success (<5 cm & <0.2 deg) & Mean R
    ax = axes[1, 1]
    j_ok = [int(srows[("All_11", mk)]["joint_ok"]) for mk, _ in methods]
    t5 = [int(srows[("All_11", mk)]["t_lt5"]) for mk, _ in methods]
    ax.bar(sx - 0.18, t5, width=0.34, color="#76B7B2", label="< 5 cm")
    ax.bar(sx + 0.18, j_ok, width=0.34, color="#F28E2B", label="< 5 cm & < 0.2°")
    for i, (a, b) in enumerate(zip(t5, j_ok)):
        ax.text(i - 0.18, a + 0.2, str(a), ha="center", va="bottom", fontsize=7.5)
        ax.text(i + 0.18, b + 0.2, str(b), ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, 12.5)
    ax.set_xticks(sx); ax.set_xticklabels([lbl for _, lbl in methods], rotation=20, ha="right")
    ax.set_ylabel("Count (out of 11)")
    ax.set_title("Success Counts (All 11)")
    ax.legend(loc="lower right", frameon=True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.35, 1.02))
    fig.suptitle("EXP-105B Fig. 6 — Final Extrinsic Accuracy (DT6, Always 6-DoF) Across KITTI 00–10", y=1.06, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig6_final_extrinsic")


def fig7_improvement_propagation() -> None:
    """Scatter plots of HBA-vs-GLIM deltas across stages (n=11, exploratory only)."""
    rows = _read_csv("improvement_propagation.csv")
    if len(rows) < 11:
        print("  [skip] fig7: improvement_propagation.csv has < 11 rows")
        return

    def _col(k: str) -> np.ndarray:
        return np.array([float(r[k]) for r in rows], dtype=np.float64)

    seqs = [r["seq"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3))
    pairs = [
        (axes[0], "d_anc_r_deg", "d_ho_med_cm", "Δ Anchor Rot RMSE (deg, HBA−GLIM)", "Δ Held-out Med (cm, P3−P0)", "ΔAncR vs ΔHO"),
        (axes[1], "d_ho_med_cm", "d_c3_t_vs_m0_cm", "Δ Held-out Med (cm, P3−P0)", "Δ C3 T Error (cm, M3−M0)", "ΔHO vs ΔC3"),
        (axes[2], "d_c3_t_vs_m0_cm", "d_dt_t_vs_m0_cm", "Δ C3 T Error (cm, M3−M0)", "Δ DT6 T Error (cm, M3−M0)", "ΔC3 vs ΔDT6"),
    ]
    for ax, kx, ky, xl, yl, title in pairs:
        xv, yv = _col(kx), _col(ky)
        ax.axhline(0, color="#555555", lw=0.7, ls="--", alpha=0.6)
        ax.axvline(0, color="#555555", lw=0.7, ls="--", alpha=0.6)
        ax.scatter(xv, yv, s=42, color="#E15759", edgecolor="white", linewidth=0.5, zorder=3)
        for s, xx, yy in zip(seqs, xv, yv):
            dx, dy = 4, 4
            if kx == "d_anc_r_deg" and s == "00":
                dx, dy = -16, -2
            elif kx == "d_anc_r_deg" and s == "10":
                dx, dy = 5, 4
            elif kx == "d_c3_t_vs_m0_cm" and s == "01":
                dx, dy = -16, -12
            elif kx == "d_c3_t_vs_m0_cm" and s != "01":
                continue
            elif kx == "d_ho_med_cm" and s == "01":
                dx, dy = -16, -6
            elif kx == "d_ho_med_cm" and s == "05":
                dx, dy = -14, 5
            ax.annotate(s, (xx, yy), textcoords="offset points", xytext=(dx, dy), fontsize=7.5)
        if kx == "d_c3_t_vs_m0_cm":
            # Add zoomed inset for the 10 sequences excluding Seq 01
            ins = ax.inset_axes([0.14, 0.44, 0.56, 0.48])
            ins.axhline(0, color="#555555", lw=0.6, ls="--", alpha=0.6)
            ins.axvline(0, color="#555555", lw=0.6, ls="--", alpha=0.6)
            m = np.array([s != "01" for s in seqs])
            ins.scatter(xv[m], yv[m], s=26, color="#E15759", edgecolor="white", linewidth=0.4, zorder=3)
            offsets = {"00": (-10, 4), "02": (3, 4), "03": (-8, 5), "04": (3, 4), "05": (3, -9), "06": (3, 4), "07": (-10, -9), "08": (-4, -10), "09": (-4, 5), "10": (-8, -9)}
            for s, xx, yy in zip(seqs, xv, yv):
                if s == "01":
                    continue
                odx, ody = offsets.get(s, (3, 3))
                ins.annotate(s, (xx, yy), textcoords="offset points", xytext=(odx, ody), fontsize=6.5)
            ins.set_xlim(-1.0, 5.4)
            ins.set_ylim(-0.15, 0.50)
            ins.set_title("Zoom (excl. 01)", fontsize=7)
            ins.tick_params(labelsize=6.5)
            ins.grid(True, alpha=0.25, linestyle="--")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        # Compute Spearman rho strictly as exploratory descriptor
        if np.std(xv) > 1e-12 and np.std(yv) > 1e-12:
            from scipy.stats import spearmanr
            rho, pval = spearmanr(xv, yv)
            ax.set_title(f"{title}\n(Spearman ρ={rho:.2f}, p={pval:.3f}, n=11)")
        else:
            ax.set_title(title)

    fig.suptitle("EXP-105B Fig. 7 — Stage-to-Stage Delta Propagation: HBA vs GLIM (Exploratory, n=11 — No Causal Claim)", y=1.05, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig7_improvement_propagation")


def main() -> None:
    print(f"[EXP-105B] Rendering 7 figures -> {FIG_DIR}")
    fig1_scale_segmentation()
    fig2_he_comparison()
    fig3_plane_quality()
    fig4_plane_visualization()
    fig5_stage_wise_error()
    fig6_final_extrinsic()
    fig7_improvement_propagation()
    print("[EXP-105B] All 7 figures done.")


if __name__ == "__main__":
    main()
