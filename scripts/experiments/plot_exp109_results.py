#!/usr/bin/env python3
"""Generate the 4 publication-quality figures for SPADE-EXP-108 Corr & EXP-109 (300 dpi PNG + PDF)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path("/home/myungw00/PROJECT/SPADE-Calib")
CORR_DIR = REPO / "results/exp108_evaluation_correction_20261228"
OUT_DIR = REPO / "results/exp109_confidence_weighting_20261228"
FIG_DIR = OUT_DIR / "figures"
EXP108_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp108_cache"
)
KITTI_IMG_ROOT = Path("/media/myungw00/256GB_SSD/kitti/data_odometry_color/sequences")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.2,
    "legend.fontsize": 6.9,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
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


def plot_fig1() -> None:
    corr_rows = list(csv.DictReader((CORR_DIR / "corrected_normal_stability.csv").open()))
    cs = json.loads((CORR_DIR / "exp108_correction_summary.json").read_text())["common_support_macro"]
    seqs = [r["seq"] for r in corr_rows]
    r_any = [float(r["p2np_r_any_pct"]) for r in corr_rows]
    r_trl = [float(r["p2np_r_trial_pct"]) for r in corr_rows]
    rms = [float(r["ang_rms_med_deg"]) for r in corr_rows]
    std = [float(r["ang_std_ddof1_med_deg"]) for r in corr_rows]

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(14.4, 4.4), gridspec_kw={"width_ratios": [1.05, 1.05, 1.2], "wspace": 0.62})
    x = np.arange(len(seqs))
    w = 0.38
    ax0.bar(x - w / 2, r_any, width=w, color="#d62728", alpha=0.88, label="R_any (≥1/16 flip, EXP-108)")
    ax0.bar(x + w / 2, r_trl, width=w, color="#1f77b4", alpha=0.90, label="R_trial (per-trial, corrected)")
    ax0.set_xticks(x); ax0.set_xticklabels(seqs)
    ax0.set_ylim(0, 112)
    ax0.set_xlabel("KITTI Sequence")
    ax0.set_ylabel("P→NP Flip Rate (%)")
    ax0.set_title("(a) Any-Flip vs Per-Trial Flip Rate (P→NP)")
    ax0.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax0.legend(loc="upper right", frameon=True, fontsize=6.6)

    ax1.bar(x - w / 2, rms, width=w, color="#ff7f0e", alpha=0.90, label="RMS angle (EXP-108)")
    ax1.bar(x + w / 2, std, width=w, color="#2ca02c", alpha=0.90, label="STD (ddof=1, corrected)")
    ax1.set_xticks(x); ax1.set_xticklabels(seqs)
    ax1.set_ylim(0, 21.5)
    ax1.set_xlabel("KITTI Sequence")
    ax1.set_ylabel("Angular Deviation (deg)")
    ax1.set_title("(b) Normal RMS vs True STD (ddof=1)")
    ax1.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper right", frameon=True, fontsize=6.4)

    cs_ok = sorted(cs, key=lambda r: float(r["auroc_25cm"]), reverse=True)
    lbs = [r["metric"] for r in cs_ok]
    vals = np.array([float(r["auroc_25cm"]) for r in cs_ok])
    lo = vals - np.array([float(r["auroc_25cm_ci_lo"]) for r in cs_ok])
    hi = np.array([float(r["auroc_25cm_ci_hi"]) for r in cs_ok]) - vals
    yy = np.arange(len(lbs))
    cols = ["#d62728" if r["metric"] in ("pca_normal_std_true", "pca_normal_rms") else "#4e79a7" for r in cs_ok]
    ax2.barh(yy, vals, xerr=[lo, hi], color=cols, alpha=0.88, capsize=2.5, ecolor="#222222", height=0.68)
    ax2.axvline(0.5, color="#666666", linestyle="--", lw=0.9)
    ax2.set_yticks(yy); ax2.set_yticklabels(lbs, fontsize=7.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0.38, 0.80)
    ax2.set_xlabel("Macro AUROC (|r_GT| > 25 cm, 95% CI)")
    ax2.set_title("(c) Common-Support AUROC25 (n=7,023)")
    ax2.grid(True, axis="x", alpha=0.25, linestyle="--")

    fig.suptitle(
        "Fig. 1. EXP-108 Evaluation Correction: Flip Rates, Normal RMS vs STD, and Common-Support Macro AUROC",
        fontsize=10.4, fontweight="bold", y=1.02,
    )
    _save(fig, "fig1_exp108_correction_common_auroc")


def plot_fig2() -> None:
    fd108 = np.load(EXP108_CACHE / "fig_data.npz")
    fig = plt.figure(figsize=(13.2, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.55], hspace=0.40, wspace=0.22)

    # Panel (a): Distance vs PCA confidence (Seq 04 all active landmarks)
    z04 = np.load(EXP108_CACHE / "sfm_cache_seq_04.npz")
    wd04 = z04["lm_sfm_w"]
    ev04 = z04["lm_pca_eig_asc"]
    q04 = np.maximum(ev04[:, 0], 0.0) / np.maximum(ev04[:, 1], 1e-9)
    wp04 = np.clip(1.0 - q04, 0.0, 1.0)
    hn04 = z04["lm_has_n"]

    ax_a = fig.add_subplot(gs[0, 0])
    hb = ax_a.hexbin(wd04, wp04, gridsize=26, mincnt=1, bins="log", cmap="viridis", alpha=0.92)
    ax_a.set_xlabel("Distance Confidence w_dist (1/√(1+(r/20)²))")
    ax_a.set_ylabel("PCA Confidence w_pca (clip(1-λ3/λ2, 0, 1))")
    ax_a.set_title("(a) Seq 04 w_dist vs w_pca (Orthogonal: r_s = 0.050)")
    cb = fig.colorbar(hb, ax=ax_a, pad=0.02, shrink=0.90)
    cb.set_label("log10(count)", fontsize=7.0)
    ax_a.grid(True, alpha=0.22, linestyle="--")

    # Panel (b): Within-distance-bin PCA AUROC25 vs Group AUROC25
    comp = list(csv.DictReader((CORR_DIR / "complementarity_analysis.csv").open()))
    ax_b = fig.add_subplot(gs[1, 0])
    sub = [r for r in comp if r["analysis"] in ("by_group", "by_stage")]
    lbls = [r["slice"] for r in sub]
    pca_v = [float(r["pca_auroc25"]) for r in sub]
    dst_v = [float(r["dist_auroc25"]) for r in sub]
    xx = np.arange(len(lbls))
    ax_b.bar(xx - 0.19, pca_v, width=0.38, color="#e15759", label="PCA ratio (λ3/λ2)")
    ax_b.bar(xx + 0.19, dst_v, width=0.38, color="#4e79a7", label="Distance risk (1/w_dist)")
    ax_b.axhline(0.5, color="#555555", ls="--", lw=0.9)
    ax_b.set_xticks(xx); ax_b.set_xticklabels(lbls, fontsize=7.0, rotation=15)
    ax_b.set_ylim(0.30, 0.92)
    ax_b.set_ylabel("AUROC (|r_GT| > 25 cm)")
    ax_b.set_title("(b) PCA Inverted on Wall_X (0.40) vs Strong on Fine_it5 (0.83)")
    ax_b.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax_b.legend(loc="upper left", frameon=True, fontsize=6.9)

    # Panels (c) & (d): Camera2 image overlays colored by combined A3 confidence (w_dist * w_pca)
    for row, seq in enumerate(("04", "06")):
        z = np.load(EXP108_CACHE / f"sfm_cache_seq_{seq}.npz")
        sap = {}
        for i, p in enumerate(z["lm_pid"]):
            ip = int(p)
            if ip not in sap:
                sap[ip] = i
        fid = int(fd108[f"fig1_s{seq}_fid"])
        uv = fd108[f"fig1_s{seq}_uv"]
        pids = fd108[f"fig1_s{seq}_pid"]
        idxs = np.array([sap[int(p)] for p in pids], dtype=np.int64)
        wd = z["lm_sfm_w"][idxs]
        ev = z["lm_pca_eig_asc"][idxs]
        wp = np.clip(1.0 - np.maximum(ev[:, 0], 0.0) / np.maximum(ev[:, 1], 1e-9), 0.0, 1.0)
        wc = wd * wp
        img = np.asarray(Image.open(KITTI_IMG_ROOT / seq / "image_2" / f"{fid:06d}.png").convert("RGB"))
        ax = fig.add_subplot(gs[row, 1])
        ax.imshow(img)
        sc = ax.scatter(uv[:, 0], uv[:, 1], c=wc, cmap="turbo", vmin=0.1, vmax=0.95, s=11, alpha=0.90, edgecolor="black", linewidths=0.15)
        ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
        ax.set_xlabel("u (px)"); ax.set_ylabel("v (px)")
        ax.set_title(f"({'cd'[row]}) Seq {seq} Frame {fid:06d} — A3 Combined Confidence (med={np.median(wc):.2f})")
        cb2 = fig.colorbar(sc, ax=ax, pad=0.015, shrink=0.88)
        cb2.set_label("w_dist × w_pca")

    fig.suptitle(
        "Fig. 2. Distance & PCA Confidence Distributions, Group Asymmetry, and Camera2 Overlays",
        fontsize=10.4, fontweight="bold", y=0.995,
    )
    fig.subplots_adjust(top=0.90)
    _save(fig, "fig2_confidence_dist_and_cam2")


def plot_fig3() -> None:
    rows = [r for r in csv.DictReader((OUT_DIR / "calibration_per_condition.csv").open()) if r["cond"] == "E2_PGO_WIN"]
    modes = ["A0_BASELINE", "A1_DISTANCE", "A2_PCA", "A3_DISTANCE_PCA"]
    short = {"A0_BASELINE": "A0 Base", "A1_DISTANCE": "A1 Dist", "A2_PCA": "A2 PCA", "A3_DISTANCE_PCA": "A3 Dist×PCA"}
    cols = {"A0_BASELINE": "#333333", "A1_DISTANCE": "#1f77b4", "A2_PCA": "#2ca02c", "A3_DISTANCE_PCA": "#d62728"}
    seqs = [f"{i:02d}" for i in range(11)]
    idx = {(r["seq"], r["mode"]): r for r in rows}

    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(12.6, 8.2), sharex=True, gridspec_kw={"hspace": 0.28})
    x = np.arange(len(seqs))
    w = 0.19
    for mi, m in enumerate(modes):
        off = (mi - 1.5) * w
        c3 = [float(idx[(s, m)]["c3_t_cm"]) for s in seqs]
        dt = [float(idx[(s, m)]["dt_t_cm"]) for s in seqs]
        dr = [float(idx[(s, m)]["dt_r_deg"]) for s in seqs]
        ax0.bar(x + off, c3, width=w, color=cols[m], alpha=0.88, label=short[m])
        ax1.bar(x + off, dt, width=w, color=cols[m], alpha=0.88)
        ax2.bar(x + off, dr, width=w, color=cols[m], alpha=0.88)

    ax0.set_ylabel("Surface C3 T (cm)")
    ax0.set_title("(a) Surface C3 Translation Error (cm) — All 11 Sequences (E2_PGO_WIN)")
    ax0.legend(loc="upper right", ncol=4, frameon=True, fontsize=7.6)
    ax0.grid(True, axis="y", alpha=0.25, linestyle="--")

    ax1.axhline(5.0, color="#666666", ls="--", lw=0.9, label="5 cm")
    ax1.set_ylabel("Final DT6 T (cm)")
    ax1.set_title("(b) Final DT6 Translation Error (cm)")
    ax1.grid(True, axis="y", alpha=0.25, linestyle="--")

    ax2.axhline(0.2, color="#666666", ls="--", lw=0.9)
    ax2.set_ylabel("Final DT6 R (deg)")
    ax2.set_xlabel("KITTI Sequence")
    ax2.set_xticks(x); ax2.set_xticklabels(seqs)
    ax2.set_title("(c) Final DT6 Rotation Error (deg)")
    ax2.grid(True, axis="y", alpha=0.25, linestyle="--")

    fig.suptitle(
        "Fig. 3. All-11 Extrinsic Calibration Comparison: A0 (Baseline) vs A1 (Dist) vs A2 (PCA) vs A3 (Dist×PCA)",
        fontsize=10.5, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(top=0.91)
    _save(fig, "fig3_all11_calibration_comparison")


def plot_fig4() -> None:
    s04 = list(csv.DictReader((OUT_DIR / "seq04_e3_stress_test.csv").open()))
    iters = [r for r in csv.DictReader((OUT_DIR / "iteration_trace.csv").open()) if r["seq"] == "04" and r["cond"] == "E3_PGO_SEG"]
    modes = ["A0_BASELINE", "A1_DISTANCE", "A2_PCA", "A3_DISTANCE_PCA"]
    short = ["A0", "A1", "A2", "A3"]
    cols = {"A0_BASELINE": "#333333", "A1_DISTANCE": "#1f77b4", "A2_PCA": "#2ca02c", "A3_DISTANCE_PCA": "#d62728"}

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2))
    gs_space = {"hspace": 0.36, "wspace": 0.28}
    fig.subplots_adjust(**gs_space)

    xm = np.arange(len(modes))
    w = 0.34
    # (a) cid=7 vs cid=63 weight share (fixed-state Coarse_it1)
    c7w = [float(r["fs_cid7_w_pct"]) for r in s04]
    c63w = [float(r["fs_cid63_w_pct"]) for r in s04]
    axes[0, 0].bar(xm - w / 2, c7w, width=w, color="#d62728", label="cid=7 (foliage outlier)")
    axes[0, 0].bar(xm + w / 2, c63w, width=w, color="#1f77b4", label="cid=63 (main wall)")
    axes[0, 0].set_xticks(xm); axes[0, 0].set_xticklabels(short)
    axes[0, 0].set_ylim(0, 1.72)
    axes[0, 0].set_ylabel("Normalized Eff. Weight Share (%)")
    axes[0, 0].set_title("(a) Seq 04 E3 Coarse_it1 Weight Share (Fixed-State)")
    axes[0, 0].grid(True, axis="y", alpha=0.25, linestyle="--")
    axes[0, 0].legend(loc="upper center", ncol=2, frameon=True, fontsize=6.7)

    # (b) cid=7 vs cid=63 g_z share
    c7g = [float(r["fs_cid7_gz_pct"]) for r in s04]
    c63g = [float(r["fs_cid63_gz_pct"]) for r in s04]
    axes[0, 1].bar(xm - w / 2, c7g, width=w, color="#d62728", label="cid=7 |g_z| share")
    axes[0, 1].bar(xm + w / 2, c63g, width=w, color="#1f77b4", label="cid=63 |g_z| share")
    axes[0, 1].set_xticks(xm); axes[0, 1].set_xticklabels(short)
    axes[0, 1].set_ylim(0, 44.5)
    axes[0, 1].set_ylabel("|g_z| Share (%)")
    axes[0, 1].set_title("(b) Seq 04 E3 Coarse_it1 Gradient Share (Fixed-State)")
    axes[0, 1].grid(True, axis="y", alpha=0.25, linestyle="--")
    axes[0, 1].legend(loc="upper center", ncol=2, frameon=True, fontsize=6.7)

    # (c) Signed t_z trajectory across Coarse it0..2 & Fine it3..5
    ax_c = axes[1, 0]
    ax_c.axhline(0.0, color="#444444", lw=0.8)
    for m in modes:
        sub = sorted([r for r in iters if r["mode"] == m], key=lambda r: int(r["iter"]))
        xs = [int(r["iter"]) for r in sub]
        tzs = [float(r["tz_cm"]) for r in sub]
        ax_c.plot(xs, tzs, "-o", color=cols[m], lw=1.8, ms=4.2, label=m[:2])
    ax_c.set_xticks(range(6)); ax_c.set_xticklabels([f"C{i}" if i < 3 else f"F{i}" for i in range(6)])
    ax_c.set_ylabel("Signed t_z Error (cm)")
    ax_c.set_title("(c) Seq 04 E3 Signed t_z Trajectory (Full Rematching)")
    ax_c.grid(True, alpha=0.25, linestyle="--")
    ax_c.legend(loc="best", ncol=2, frameon=True)

    # (d) Final Surface & DT6 L2 error
    c3s = [float(r["c3_t_cm"]) for r in s04]
    dts = [float(r["dt_t_cm"]) for r in s04]
    axes[1, 1].bar(xm - w / 2, c3s, width=w, color="#ff7f0e", label="Surface C3 T (cm)")
    axes[1, 1].bar(xm + w / 2, dts, width=w, color="#4e79a7", label="Final DT6 T (cm)")
    axes[1, 1].set_xticks(xm); axes[1, 1].set_xticklabels(short)
    axes[1, 1].set_ylim(0, 62)
    axes[1, 1].set_ylabel("Translation Error L2 (cm)")
    axes[1, 1].set_title("(d) Seq 04 E3 Stress Test Final Errors")
    axes[1, 1].grid(True, axis="y", alpha=0.25, linestyle="--")
    axes[1, 1].legend(loc="upper center", ncol=2, frameon=True, fontsize=6.7)

    fig.suptitle(
        "Fig. 4. Seq 04 E3_PGO_SEG Stress Test: Confidence Weights, Gradient Shares & Failure Trajectory",
        fontsize=10.5, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(top=0.90)
    _save(fig, "fig4_seq04_e3_failure_mechanism")


def main() -> None:
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()


if __name__ == "__main__":
    main()
