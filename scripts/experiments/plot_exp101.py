#!/usr/bin/env python3
"""Generate ONLY the 3 required SPADE-EXP-101 figures (PNG + PDF).

Figures:
  1. fig1_cluster_info_distribution.{png,pdf}
     - Seq 04 vs Seq 06 directional cluster information distribution (B2 Coarse_it0 H_tt)
     - Dominant share, N_eff, and lambda_j vs I_loo_j across d0/d1/d2
  2. fig2_seq04_loo_iteration_trace.{png,pdf}
     - Seq 04 B0..B3 across iterations 0..5: Camera Z error, eig_min, weakest I_LOO, obs_dim
  3. fig3_calibration_b0_to_b3.{png,pdf}
     - Phase 1 (01, 04, 06, 07) C3 & DT6 across B0..B3 + All-11 / Non-Hwy 10 / Normal 9 B0 vs B2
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
OUT_DIR = ROOT / "results/cluster_aware_degguard_20261223"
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


def plot_fig1(dir_rows: list[dict], trace_rows: list[dict]) -> None:
    fig = plt.figure(figsize=(14.2, 4.6))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.0, 1.05], wspace=0.32)

    # Panel A: Dominant share vs N_eff across d0/d1/d2 for Seq 01, 04, 06, 07 (B2 Coarse_it0 H_tt)
    ax0 = fig.add_subplot(gs[0, 0])
    seqs = [("04", "#e41a1c", "o"), ("01", "#ff7f00", "D"), ("06", "#377eb8", "s"), ("07", "#009e73", "^")]
    for seq, col, mk in seqs:
        sub = [
            r for r in dir_rows
            if r["seq"] == seq and r["mode"] == "B2" and int(r["iter"]) == 0
            and r["matrix"] == "H_tt" and r["is_active_target"] == "True"
        ]
        sub.sort(key=lambda r: int(r["dir_idx"]))
        doms = [float(r["dominance_htt"]) * 100.0 for r in sub]
        neffs = [float(r["N_eff_htt"]) for r in sub]
        lams = [float(r["lambda_j"]) for r in sub]
        ax0.scatter(doms, neffs, s=75, c=col, marker=mk, edgecolors="k", lw=0.6, label=f"Seq {seq} (d0–d2)")
        for d_i, (dm, nf, lm) in enumerate(zip(doms, neffs, lams)):
            if seq in ("04", "06") or d_i == 0:
                if seq == "04":
                    offs = [(4, 8), (5, -10), (-26, 6)][d_i]
                elif seq == "06":
                    offs = [(5, 4), (5, 4), (-22, 6)][d_i]
                else:
                    offs = (5, 4)
                ax0.annotate(f"{seq}:d{d_i}", (dm, nf), textcoords="offset points", xytext=offs, fontsize=6.4, color=col)
    ax0.axvline(50.0, color="#888", ls="--", lw=0.8)
    ax0.set_xlabel("Dominant Cluster Info Share [%]")
    ax0.set_ylabel("Effective Cluster Count (N_eff)")
    ax0.set_title("(a) B2 Coarse_it0 Directional Concentration")
    ax0.set_xlim(0, 106)
    ax0.set_ylim(0.5, 13.0)
    ax0.grid(True, alpha=0.25)
    ax0.legend(loc="upper right", frameon=True, fontsize=7.0)

    # Panel B: Seq 04 vs Seq 06 d0/d1/d2 lambda_j vs I_LOO (B2 Coarse_it0 H_tt, log scale)
    ax1 = fig.add_subplot(gs[0, 1])
    x = np.arange(3)
    w = 0.20
    s04 = sorted(
        [r for r in dir_rows if r["seq"] == "04" and r["mode"] == "B2" and int(r["iter"]) == 0 and r["matrix"] == "H_tt"],
        key=lambda r: int(r["dir_idx"]),
    )
    s06 = sorted(
        [r for r in dir_rows if r["seq"] == "06" and r["mode"] == "B2" and int(r["iter"]) == 0 and r["matrix"] == "H_tt"],
        key=lambda r: int(r["dir_idx"]),
    )
    lam04 = [float(r["lambda_j"]) for r in s04]
    loo04 = [max(float(r["I_loo_j"]), 0.05) for r in s04]
    lam06 = [float(r["lambda_j"]) for r in s06]
    loo06 = [max(float(r["I_loo_j"]), 0.05) for r in s06]

    ax1.bar(x - 1.5 * w, lam04, w, color="#fb9a99", edgecolor="#b2182b", lw=0.6, label="04 λ_j (D1)")
    ax1.bar(x - 0.5 * w, loo04, w, color="#e41a1c", edgecolor="#67000d", lw=0.6, label="04 I_LOO (B2)")
    ax1.bar(x + 0.5 * w, lam06, w, color="#a6cee3", edgecolor="#1f78b4", lw=0.6, label="06 λ_j (D1)")
    ax1.bar(x + 1.5 * w, loo06, w, color="#1f78b4", edgecolor="#08306b", lw=0.6, label="06 I_LOO (B2)")
    ax1.axhline(1.0, color="k", lw=1.2, ls="--", label="eig_thresh = 1.0")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["d0 (weakest)", "d1", "d2 (strongest)"])
    ax1.set_ylabel("Information [log scale]")
    ax1.set_title("(b) λ_j vs B2 Leave-One-Cluster-Out I_LOO")
    ax1.set_ylim(0.2, 1.5e4)
    ax1.annotate("0.91 < 1.0\nBLOCKED", xy=(-0.1, 0.91), xytext=(-0.45, 0.27),
                 arrowprops=dict(arrowstyle="->", color="#8c1d18", lw=1.0), fontsize=6.5, color="#8c1d18", fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=6.5, frameon=True)

    # Panel C: Seq 04 d0 (Z-axis) Dominant Share & N_eff across B1 (Voxel), B2 (Cluster), B3 (Window)
    ax2 = fig.add_subplot(gs[0, 2])
    modes = ["B1", "B2", "B3"]
    mlbls = ["B1\n(Voxel,\n195 grp)", "B2\n(Cluster,\n7 grp)", "B3\n(Window,\n2 grp)"]
    xm = np.arange(len(modes))
    d0_rows = [
        next(r for r in dir_rows if r["seq"] == "04" and r["mode"] == m and int(r["iter"]) == 0
             and r["matrix"] == "H_tt" and int(r["dir_idx"]) == 0)
        for m in modes
    ]
    dom_m = [float(r["dominance_htt"]) * 100.0 for r in d0_rows]
    loo_m = [float(r["I_loo_j"]) for r in d0_rows]
    ax2.bar(xm - 0.18, dom_m, 0.34, color=["#bdbdbd", "#e41a1c", "#984ea3"], edgecolor="k", lw=0.6, label="Dominant Share [%]")
    ax2_r = ax2.twinx()
    ax2_r.plot(xm + 0.18, loo_m, "o-", color="#08519c", lw=2.0, ms=7, label="I_LOO (Z-dir)")
    ax2_r.axhline(1.0, color="#08519c", ls="--", lw=1.0)
    for i, (dm, lv) in enumerate(zip(dom_m, loo_m)):
        ax2.text(i - 0.18, dm + 2.0, f"{dm:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax2_r.text(i + 0.18, lv + 0.18, f"{lv:.2f}", ha="center", va="bottom", fontsize=7.0, color="#08519c", fontweight="bold")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(mlbls)
    ax2.set_ylabel("Dominant Group Share [%]")
    ax2_r.set_ylabel("I_LOO (Z-dir)")
    ax2.set_ylim(0, 112)
    ax2_r.set_ylim(0, 4.0)
    ax2.set_title("(c) Seq 04 d0: Voxel vs Cluster vs Window")
    ax2.grid(True, axis="y", alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.8, frameon=True)

    fig.suptitle("SPADE-EXP-101 Fig. 1 — Directional Cluster Information Distribution (Seq 04 vs Seq 06 & Grouping Comparison)", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(top=0.84)
    fig.savefig(FIG_DIR / "fig1_cluster_info_distribution.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_cluster_info_distribution.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_cluster_info_distribution.{png,pdf}")


def plot_fig2(trace_rows: list[dict], dir_rows: list[dict]) -> None:
    modes = [("B0", "#636363", "--", "o"), ("B1", "#ff7f00", ":", "^"),
             ("B2", "#e41a1c", "-", "s"), ("B3", "#984ea3", "-.", "D")]
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.0))

    for mode, col, ls, mk in modes:
        tr = sorted([r for r in trace_rows if r["seq"] == "04" and r["mode"] == mode], key=lambda r: int(r["iter"]))
        its = [int(r["iter"]) for r in tr]
        tz = [float(r["tz_err_cm"]) for r in tr]
        lam = [float(r["htt_eig0"]) for r in tr]
        obs = [int(r["obs_dim"]) for r in tr]
        # weakest active dir I_loo
        loos = []
        for r in tr:
            it_i = int(r["iter"])
            mat = r["target_matrix"]
            dr = next(
                x for x in dir_rows
                if x["seq"] == "04" and x["mode"] == mode and int(x["iter"]) == it_i
                and x["matrix"] == mat and int(x["dir_idx"]) == 0
            )
            loos.append(float(dr["I_loo_j"]) if mode != "B0" else float("nan"))

        axes[0].plot(its, tz, color=col, ls=ls, marker=mk, lw=1.8, ms=5, label=mode)
        axes[1].plot(its, lam, color=col, ls=ls, marker=mk, lw=1.8, ms=5, label=mode)
        if mode != "B0":
            axes[2].plot(its, loos, color=col, ls=ls, marker=mk, lw=1.8, ms=5, label=mode)
        axes[3].step(its, obs, where="mid", color=col, ls=ls, marker=mk, lw=1.8, ms=5, label=mode)

    axes[0].axhline(0.0, color="k", lw=0.7, ls="--")
    axes[0].axhline(17.10, color="#aaa", lw=0.8, ls=":", label="GndPre (+17.1)")
    axes[0].set_title("(a) Signed Camera Z Error")
    axes[0].set_ylabel("t_z − t_z,GT [cm]")
    axes[0].set_ylim(-46, 24)

    axes[1].axhline(1.0, color="k", lw=0.9, ls="--")
    axes[1].set_yscale("log")
    axes[1].set_title("(b) λ_min(H_tt) [log]")
    axes[1].set_ylabel("Minimum Eigenvalue")
    axes[1].set_ylim(0.3, 180)

    axes[2].axhline(1.0, color="k", lw=0.9, ls="--", label="eig_thresh = 1.0")
    axes[2].set_yscale("log")
    axes[2].set_title("(c) Weakest-Dir I_LOO [log]")
    axes[2].set_ylabel("I_LOO (active target)")
    axes[2].set_ylim(0.15, 180)

    axes[3].set_title("(d) Retained obs_dim")
    axes[3].set_ylabel("Translation DoF")
    axes[3].set_yticks([0, 1, 2, 3])
    axes[3].set_ylim(0.5, 3.4)

    for ax in axes:
        ax.set_xlabel("Iteration (0–2 Coarse, 3–5 Fine)")
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.axvline(2.5, color="#bbb", ls=":", lw=1.0)
        ax.grid(True, alpha=0.25)
    axes[0].legend(loc="lower left", fontsize=6.8, frameon=True)
    axes[2].legend(loc="upper right", fontsize=6.8, frameon=True)

    fig.suptitle("SPADE-EXP-101 Fig. 2 — Seq 04 B0–B3 Per-Iteration Trace (Z Error, λ_min, I_LOO, obs_dim)", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(wspace=0.30, top=0.83)
    fig.savefig(FIG_DIR / "fig2_seq04_loo_iteration_trace.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_seq04_loo_iteration_trace.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_seq04_loo_iteration_trace.{png,pdf}")


def plot_fig3(cal_rows: list[dict]) -> None:
    fig = plt.figure(figsize=(14.6, 4.6))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.1, 1.1, 1.0], wspace=0.28)

    p1_seqs = ["01", "04", "06", "07"]
    modes = [("B0", "#636363"), ("B1", "#ff7f00"), ("B2", "#e41a1c"), ("B3", "#984ea3")]
    x = np.arange(len(p1_seqs))
    w = 0.19

    # Panel A: Phase 1 Surface C3 Translation Error
    ax0 = fig.add_subplot(gs[0, 0])
    for mi, (m, col) in enumerate(modes):
        vals = [float(next(r for r in cal_rows if r["seq"] == s and r["mode"] == m)["c3_t_cm"]) for s in p1_seqs]
        bars = ax0.bar(x + (mi - 1.5) * w, vals, w, color=col, alpha=0.88, edgecolor="k", lw=0.4, label=m)
        for b, v in zip(bars, vals):
            if m in ("B0", "B2"):
                ax0.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax0.set_xticks(x); ax0.set_xticklabels([f"Seq {s}" for s in p1_seqs])
    ax0.set_ylabel("C3 Translation Error [cm]")
    ax0.set_title("(a) Phase 1 Surface C3 (B0–B3)")
    ax0.set_ylim(0, 49)
    ax0.grid(True, axis="y", alpha=0.25)
    ax0.legend(loc="upper right", fontsize=7.0, frameon=True)

    # Panel B: Phase 1 Final Always 6-DoF DT Translation Error
    ax1 = fig.add_subplot(gs[0, 1])
    for mi, (m, col) in enumerate(modes):
        vals = [float(next(r for r in cal_rows if r["seq"] == s and r["mode"] == m)["dt_t_cm"]) for s in p1_seqs]
        bars = ax1.bar(x + (mi - 1.5) * w, vals, w, color=col, alpha=0.88, edgecolor="k", lw=0.4, label=m)
        for b, v in zip(bars, vals):
            if m in ("B0", "B2"):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels([f"Seq {s}" for s in p1_seqs])
    ax1.set_ylabel("Final DT6 Translation Error [cm]")
    ax1.set_title("(b) Phase 1 Final Always-6DoF DT (B0–B3)")
    ax1.set_ylim(0, 23)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.0, frameon=True)

    # Panel C: Phase 2 All-11 / Non-Hwy 10 / Normal 9 Summary (B0 vs B2)
    ax2 = fig.add_subplot(gs[0, 2])
    def _mean(seqs, mode, col):
        return float(np.mean([float(next(r for r in cal_rows if r["seq"] == s and r["mode"] == mode)[col]) for s in seqs]))
    all11 = [f"{i:02d}" for i in range(11)]
    nh10 = [s for s in all11 if s != "01"]
    nrm9 = [s for s in all11 if s not in ("01", "04")]
    groups = [("All 11\nC3", all11, "c3_t_cm"), ("All 11\nDT6", all11, "dt_t_cm"),
              ("Non-Hwy 10\nDT6", nh10, "dt_t_cm"), ("Normal 9\nDT6", nrm9, "dt_t_cm")]
    xg = np.arange(len(groups))
    b0_v = [_mean(sq, "B0", c) for _, sq, c in groups]
    b2_v = [_mean(sq, "B2", c) for _, sq, c in groups]
    bb0 = ax2.bar(xg - 0.18, b0_v, 0.34, color="#636363", edgecolor="k", lw=0.5, label="B0 (D1)")
    bb2 = ax2.bar(xg + 0.18, b2_v, 0.34, color="#e41a1c", edgecolor="k", lw=0.5, label="B2 (Cluster LOO)")
    for bars in (bb0, bb2):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax2.set_xticks(xg); ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylabel("Mean Translation Error [cm]")
    ax2.set_title("(c) Phase 2 KITTI 00–10 Summary")
    ax2.set_ylim(0, 13.8)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.0, frameon=True)

    fig.suptitle("SPADE-EXP-101 Fig. 3 — Surface C3 & Final Always-6DoF DT Calibration (Phase 1 B0–B3 & Phase 2 All 11)", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(top=0.84)
    fig.savefig(FIG_DIR / "fig3_calibration_b0_to_b3.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_calibration_b0_to_b3.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_calibration_b0_to_b3.{png,pdf}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    dir_rows = _load_csv(OUT_DIR / "directional_information.csv")
    trace_rows = _load_csv(OUT_DIR / "loo_iteration_trace.csv")
    cal_rows = _load_csv(OUT_DIR / "calibration_per_condition.csv")

    plot_fig1(dir_rows, trace_rows)
    plot_fig2(trace_rows, dir_rows)
    plot_fig3(cal_rows)


if __name__ == "__main__":
    main()
