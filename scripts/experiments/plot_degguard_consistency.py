#!/usr/bin/env python3
"""Generate ONLY the 2 required EXP-097 figures:
  1. fig1_seq01_x_error_and_eigmin.png — Seq 01 iteration-wise Camera X error & min eigenvalue (D0..D4)
  2. fig2_per_seq_surface_and_dt_comparison.png — All-11 Surface C3 & Final DT error (D0 vs D1 vs D3),
     separating Phase 1 (01, 04, 06, 07) vs Remaining 7 (00, 02, 03, 05, 08, 09, 10).
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results/degguard_consistency_20261222"
FIG_DIR = OUT_DIR / "figures"


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def plot_fig1() -> None:
    p1_trace = _read_csv(OUT_DIR / "degguard_iteration_trace_phase1.csv")
    p1_ab = _read_csv(OUT_DIR / "degguard_ablation_phase1.csv")
    d0_ab = [r for r in p1_ab if r["seq"] == "01" and r["method"] == "D0"][0]

    colors = {"D0": "#d62728", "D1": "#1f77b4", "D2": "#2ca02c", "D3": "#9467bd", "D4": "#ff7f0e"}
    markers = {"D0": "o", "D1": "s", "D2": "^", "D3": "D", "D4": "v"}
    styles = {"D0": "-", "D1": "-", "D2": "--", "D3": ":", "D4": "-."}
    x_labels = ["Pre", "C0", "C1", "C2", "F3", "F4", "F5"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    # Pre tx_err from D0 trace check (Pre = -12.05 cm)
    pre_tx = -12.05

    for m in ("D0", "D1", "D2", "D3", "D4"):
        rows = sorted([r for r in p1_trace if r["seq"] == "01" and r["mode"] == m], key=lambda r: int(r["iter"]))
        xs = [0] + [int(r["iter"]) + 1 for r in rows]
        txs = [pre_tx] + [float(r["tx_err_cm"]) for r in rows]
        ax1.plot(xs, txs, linestyle=styles[m], marker=markers[m], color=colors[m], lw=2.0, ms=5.5,
                 label=f"{m} (final {txs[-1]:+.1f} cm)")

        it_xs = [int(r["iter"]) + 1 for r in rows]
        e_tt = [float(r["htt_eig0"]) for r in rows]
        ax2.plot(it_xs, e_tt, linestyle=styles[m], marker=markers[m], color=colors[m], lw=2.0, ms=5.5,
                 label=f"{m} eig0(H_tt)")
        if m == "D4":
            e_tm = [float(r["htm_eig0"]) for r in rows]
            ax2.plot(it_xs, e_tm, linestyle=":", marker="x", color="#8c564b", lw=1.6, ms=5.5,
                     label="D4 eig0(H_t_marg)")

    ax1.axvline(3.5, color="#666", ls="--", lw=0.9, alpha=0.6)
    ax1.axhline(0.0, color="#aaa", lw=0.8)
    ax1.set_xticks(range(7))
    ax1.set_xticklabels(x_labels, fontsize=9.5)
    ax1.set_ylabel("Signed Camera X Error tx_err (cm)", fontsize=10.5)
    ax1.set_title("Seq 01: Camera X Error Across Iterations (D0–D4)", fontsize=11, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5, loc="center left")

    ax2.axvline(3.5, color="#666", ls="--", lw=0.9, alpha=0.6)
    ax2.axhline(1.0, color="#111", ls="--", lw=1.3, label="eig_thresh = 1.0")
    ax2.set_xticks(range(1, 7))
    ax2.set_xticklabels(x_labels[1:], fontsize=9.5)
    ax2.set_ylabel("Smallest Eigenvalue λ_min", fontsize=10.5)
    ax2.set_title("Seq 01: DegGuard λ_min (c_scale=0.75 vs f_scale=0.10)", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.0, loc="upper left")

    fig.suptitle("Figure 1 (EXP-097): Consistent Robust Weighting Eliminates Seq 01's +139 cm Camera X Divergence",
                 fontsize=12.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG_DIR / "fig1_seq01_x_error_and_eigmin.png", dpi=180)
    plt.close(fig)


def plot_fig2() -> None:
    rows = _read_csv(OUT_DIR / "degguard_ablation_per_seq.csv")
    modes = list(dict.fromkeys(r["method"] for r in rows))
    by = {(r["method"], r["seq"]): r for r in rows}

    # Group: Phase 1 (4) | Remaining (7)
    seq_order = ["01", "04", "06", "07", "00", "02", "03", "05", "08", "09", "10"]
    labels = [f"{s}*" if s in ("01", "04", "06", "07") else s for s in seq_order]
    colors = {"D0": "#d62728", "D1": "#1f77b4", "D2": "#2ca02c", "D3": "#9467bd", "D4": "#ff7f0e"}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.2, 7.6), sharex=True)
    x = np.arange(len(seq_order))
    w = 0.26 if len(modes) == 3 else 0.35

    for ax, key, title in [
        (ax1, "c3_t_cm", "Surface C3 Translation L2 Error (cm)"),
        (ax2, "dt_t_cm", "Final DT Translation L2 Error (cm)"),
    ]:
        ax.axvline(3.5, color="#444", ls="--", lw=1.2, alpha=0.7)
        for mi, m in enumerate(modes):
            vals = [float(by[(m, s)][key]) for s in seq_order]
            offset = (mi - (len(modes) - 1) / 2.0) * w
            bars = ax.bar(x + offset, vals, width=w, color=colors[m], label=m, alpha=0.88)
            # Annotate Seq 01 & 04 bars clearly
            for bi, (s, v) in enumerate(zip(seq_order, vals)):
                if s in ("01", "04"):
                    ax.text(bi + offset, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
        ax.set_ylabel("Translation Error (cm)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=9, loc="upper right")
        ax.text(1.5, 0.93, "Phase 1 (4 seqs, *)", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9, color="#333", fontweight="bold")
        ax.text(7.0, 0.93, "Remaining 7 seqs", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9, color="#333", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_xlabel("KITTI Odometry Sequence", fontsize=10.5)
    # Increase headroom slightly for rotated labels
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.18)
    ax2.set_ylim(0, ax2.get_ylim()[1] * 1.18)

    fig.suptitle("Figure 2 (EXP-097): Per-Sequence Surface C3 & Final DT Error (KITTI 00–10, N3_METRIC_RELATIVE)",
                 fontsize=12.4, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig2_per_seq_surface_and_dt_comparison.png", dpi=180)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1()
    plot_fig2()
    print("Saved 2 figures to", FIG_DIR)


if __name__ == "__main__":
    main()
