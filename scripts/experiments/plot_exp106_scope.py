#!/usr/bin/env python3
"""SPADE-EXP-106: Generate exactly 4 publication-quality figures (300 dpi PNG + PDF)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp106_common import ALL_SEQS, CACHE_DIR, CONDITIONS, OUT_DIR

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

PAL = {
    "E0_GLIM_WIN": "#4E79A7",
    "E1_GLIM_SEG": "#76B7B2",
    "E2_PGO_WIN": "#59A14F",
    "E3_PGO_SEG": "#E15759",
}
LABELS = {
    "E0_GLIM_WIN": "E0 GLIM+Win",
    "E1_GLIM_SEG": "E1 GLIM+Seg",
    "E2_PGO_WIN": "E2 PGO+Win",
    "E3_PGO_SEG": "E3 PGO+Seg",
}


def _read_csv(name: str) -> list[dict[str, str]]:
    with (OUT_DIR / name).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {stem}.{{png,pdf}}", flush=True)


def fig1_window_vs_segment_map() -> None:
    """Figure 1: Window Map (E2_PGO_WIN) vs Segment Map (E3_PGO_SEG) on Seq 04 s0 and Seq 06 s0."""
    grp_style = [(0, "#95A5A6", "Ground", 3.5, 0.30), (1, "#D95F02", "Wall_X", 10, 0.85), (2, "#1F78B4", "Wall_Y", 10, 0.85)]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), sharex="row", sharey="row")
    targets = [("04", "Seq 04 seg 0 (straight corridor, 4 windows)"), ("06", "Seq 06 seg 0 (urban, 4–5 windows)")]
    for r, (s, slbl) in enumerate(targets):
        z = np.load(CACHE_DIR / f"fig1_slices_seq_{s}.npz")
        win_keys = sorted(k for k in z.files if k.startswith(f"s{s}_E2_PGO_WIN_w") and k.endswith("_c"))
        seg_c = z[f"s{s}_E3_PGO_SEG_c"]
        seg_g = z[f"s{s}_E3_PGO_SEG_grp"]
        win_c_all = np.vstack([z[k] for k in win_keys])
        win_g_all = np.concatenate([z[k[:-2] + "_grp"] for k in win_keys])
        ancs = np.vstack([z[k[:-2] + "_anc"] for k in win_keys])

        both_xy = np.vstack([win_c_all[:, :2], seg_c[:, :2]])
        xlo, xhi = np.percentile(both_xy[:, 0], [1, 99])
        ylo, yhi = np.percentile(both_xy[:, 1], [1, 99])
        px, py = max(0.06 * (xhi - xlo), 3.0), max(0.06 * (yhi - ylo), 3.0)

        for c_idx, (pts, grp, title_sfx) in enumerate([
            (win_c_all, win_g_all, f"E2 PGO+Window (all {len(win_keys)} windows overlaid)"),
            (seg_c, seg_g, "E3 PGO+Segment (single unified map)"),
        ]):
            ax = axes[r, c_idx]
            for gv, col, glbl, sz, alp in grp_style:
                m = grp == gv
                if np.any(m):
                    ax.scatter(pts[m, 0], pts[m, 1], s=sz, c=col, alpha=alp, edgecolors="none", label=glbl if (r == 0 and c_idx == 0) else None)
            # Draw window anchors (and boundary hint circles on Window panel)
            ax.scatter(ancs[:, 0], ancs[:, 1], s=38, marker="x", c="#111111", lw=1.4, zorder=5, label="Window anchor" if (r == 0 and c_idx == 0) else None)
            if c_idx == 0:
                theta = np.linspace(0, 2 * np.pi, 100)
                for ai in range(len(ancs)):
                    ax.plot(ancs[ai, 0] + 65.0 * np.cos(theta), ancs[ai, 1] + 65.0 * np.sin(theta), ls=":", lw=0.65, color="#333333", alpha=0.45)
            ng, nx, ny = int(np.sum(grp == 0)), int(np.sum(grp == 1)), int(np.sum(grp == 2))
            ax.set_title(f"{title_sfx}\nTotal={len(grp)} (G={ng}, WX={nx}, WY={ny})", fontsize=8.8)
            ax.set_xlim(xlo - px, xhi + px)
            ax.set_ylim(ylo - py, yhi + py)
            ax.set_aspect("equal", adjustable="box")
            if c_idx == 0:
                ax.set_ylabel(f"{slbl}\ny_seg (m)")
            if r == 1:
                ax.set_xlabel("x_seg (m)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("EXP-106 Fig. 1 — Window-level vs Segment-level Plane Extraction (Shared Segment Reference Frame)", y=1.05, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig1_window_vs_segment_map")


def fig2_support_distance_vs_plane_quality() -> None:
    """Figure 2: Support travel distance bins vs thickness, held-out residual, and relative pose error."""
    rows = _read_csv("plane_support_analysis.csv")
    bin_order = ["0-10m", "10-20m", "20-40m", "40-80m", ">=80m"]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    conds = [("E1_GLIM_SEG", "E1 GLIM+Seg"), ("E3_PGO_SEG", "E3 PGO+Seg")]
    panels = [
        (axes[0], "th_med_cm", "Plane Thickness Median (cm)", "Thickness vs Support Distance"),
        (axes[1], "ho_med_cm", "Held-out Residual Median (cm)", "Plane-fitting HO Residual vs Distance"),
        (axes[2], "rel_t_err_med_cm", "Support Rel. Trans. Error Median (cm)", "Support-Interval GT Rel. Error vs Distance"),
    ]
    for ax, key, ylabel, title in panels:
        for ck, lbl in conds:
            by_b = {r["dist_bin"]: r for r in rows if r["cond"] == ck}
            xs, ys, ns = [], [], []
            for i, b in enumerate(bin_order):
                if b in by_b and by_b[b][key] not in ("", "nan"):
                    xs.append(i)
                    ys.append(float(by_b[b][key]))
                    ns.append(int(by_b[b]["n_planes"]))
            ax.plot(xs, ys, "-o", lw=2.0, ms=5.5, color=PAL[ck], label=lbl)
            if key == "th_med_cm" and ck == "E3_PGO_SEG":
                for xx, yy, nn in zip(xs, ys, ns):
                    dy = -13 if xx in (0, 1) else 8
                    ax.annotate(f"n={nn}", (xx, yy), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=6.6, color="#555555")
        if key == "th_med_cm":
            ax.set_ylim(2.43, 3.47)
        ax.set_xticks(range(len(bin_order)))
        ax.set_xticklabels(bin_order, rotation=15)
        ax.set_xlabel("Plane support travel distance")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("EXP-106 Fig. 2 — Plane Support Travel Distance vs Quality & Support-Interval Pose Error (All 11)", y=1.08, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig2_support_distance_vs_plane_quality")


def fig3_extrinsic_error_all11() -> None:
    """Figure 3: KITTI 00-10 Surface C3 and Final DT6 Translation & Rotation error for E0..E3."""
    rows = {(r["seq"], r["cond"]): r for r in _read_csv("calibration_per_seq.csv")}
    x = np.arange(len(ALL_SEQS))
    w = 0.20
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 7.8), sharex=True)
    panels = [
        (axes[0, 0], "c3_t_cm", "Surface C3 Translation L2 (cm, log)", "Surface C3 Translation Error", True),
        (axes[0, 1], "dt_t_cm", "Final DT6 Translation L2 (cm, log)", "Final DT6 Translation Error", True),
        (axes[1, 0], "c3_r_deg", "Surface C3 Rotation Error (deg)", "Surface C3 Rotation Error", False),
        (axes[1, 1], "dt_r_deg", "Final DT6 Rotation Error (deg)", "Final DT6 Rotation Error", False),
    ]
    for ax, key, ylabel, title, use_log in panels:
        # Highlight Seq 01 and Seq 04
        for hi_idx in (1, 4):
            ax.axvspan(hi_idx - 0.45, hi_idx + 0.45, color="#FDEBD0", alpha=0.55, zorder=0)
        for i, ck in enumerate(CONDITIONS):
            vals = [float(rows[(s, ck)][key]) for s in ALL_SEQS]
            ax.bar(x + (i - 1.5) * w, vals, width=w, color=PAL[ck], label=LABELS[ck], edgecolor="white", linewidth=0.35, zorder=3)
        if use_log:
            ax.set_yscale("log")
            vmax = max(float(rows[(s, ck)][key]) for s in ALL_SEQS for ck in CONDITIONS)
            ax.set_ylim(0.8, vmax * 1.45)
        if key == "dt_t_cm":
            ax.axhline(5.0, color="#333333", ls="--", lw=0.8, alpha=0.7)
        if key == "dt_r_deg":
            ax.axhline(0.2, color="#333333", ls="--", lw=0.8, alpha=0.7)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(ALL_SEQS)
    axes[1, 0].set_xlabel("KITTI Sequence (shaded: Seq 01, 04)")
    axes[1, 1].set_xlabel("KITTI Sequence (shaded: Seq 01, 04)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("EXP-106 Fig. 3 — KITTI 00–10 Surface C3 & Final DT6 Extrinsic Error (2×2 Factorial: E0–E3)", y=1.06, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig3_extrinsic_error_all11")


def fig4_scope_pose_interaction() -> None:
    """Figure 4: 2x2 interaction plots for Plane Quality and Final Calibration."""
    pq_rows = _read_csv("plane_quality_per_seq.csv")
    sum_rows = {(r["subset"], r["cond"]): r for r in json.loads((OUT_DIR / "exp106_summary.json").read_text())["summary_rows"]}
    pair_rows = {(r["subset"], r["contrast"], r["metric"]): r for r in _read_csv("paired_comparison.csv")}

    def _pq_mean(cond: str, key: str) -> float:
        return float(np.mean([float(r[key]) for r in pq_rows if r["cond"] == cond]))

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8))
    xs = np.array([0, 1])
    x_lbls = ["Window", "Segment"]

    # Panel A: Mean Ground & Wall thickness
    ax = axes[0, 0]
    for ptag, wc, sc, col in [("GLIM", "E0_GLIM_WIN", "E1_GLIM_SEG", "#4E79A7"), ("PGO", "E2_PGO_WIN", "E3_PGO_SEG", "#E15759")]:
        ax.plot(xs, [_pq_mean(wc, "th_g_med_cm"), _pq_mean(sc, "th_g_med_cm")], "-o", lw=2.0, color=col, label=f"{ptag} Ground")
        ax.plot(xs, [_pq_mean(wc, "th_w_med_cm"), _pq_mean(sc, "th_w_med_cm")], "--s", lw=1.7, color=col, label=f"{ptag} Wall")
    ax.set_xticks(xs); ax.set_xticklabels(x_lbls)
    ax.set_ylabel("Seq-mean Median Thickness (cm)")
    ax.set_title("A. Plane Thickness (lower = tighter)")
    ax.legend(loc="best", frameon=True, ncol=2)

    # Panel B: Paired common held-out residual median
    ax = axes[0, 1]
    for ptag, wc, sc, col in [("GLIM", "E0_GLIM_WIN", "E1_GLIM_SEG", "#4E79A7"), ("PGO", "E2_PGO_WIN", "E3_PGO_SEG", "#E15759")]:
        ys = [_pq_mean(wc, "ho_comm_med_cm"), _pq_mean(sc, "ho_comm_med_cm")]
        ax.plot(xs, ys, "-o", lw=2.1, ms=6, color=col, label=ptag)
        for xi, yi in zip(xs, ys):
            ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, 6 if ptag == "GLIM" else -12), ha="center", fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels(x_lbls)
    ax.set_ylabel("Paired HO_common Median (cm)")
    ax.set_title("B. Plane-fitting HO_common Consistency")
    ax.set_ylim(1.342, 1.438)
    ax.legend(loc="center left", frameon=True)

    # Panel C: All 11 DT6 Mean Translation
    ax = axes[1, 0]
    for ptag, wc, sc, col in [("GLIM", "E0_GLIM_WIN", "E1_GLIM_SEG", "#4E79A7"), ("PGO", "E2_PGO_WIN", "E3_PGO_SEG", "#E15759")]:
        ys = [float(sum_rows[("All_11", wc)]["dt_mean_t_cm"]), float(sum_rows[("All_11", sc)]["dt_mean_t_cm"])]
        ax.plot(xs, ys, "-o", lw=2.2, ms=6.5, color=col, label=ptag)
        for xi, yi in zip(xs, ys):
            ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, 8 if ptag == "GLIM" else -13), ha="center", fontsize=7.5)
    inter_all = pair_rows[("All_11", "I=(E3-E2)-(E1-E0)", "dt_t_cm")]["mean_diff"]
    ax.set_xticks(xs); ax.set_xticklabels(x_lbls)
    ax.set_ylabel("All 11 Mean DT6 T Error (cm)")
    ax.set_title(f"C. All 11 DT6 Translation  (I={inter_all} cm)")
    ax.set_ylim(-0.5, 30.0)
    ax.legend(loc="center left", frameon=True)

    # Panel D: Normal 9 DT6 Mean Translation & Rotation
    ax = axes[1, 1]
    for ptag, wc, sc, col in [("GLIM", "E0_GLIM_WIN", "E1_GLIM_SEG", "#4E79A7"), ("PGO", "E2_PGO_WIN", "E3_PGO_SEG", "#E15759")]:
        ys = [float(sum_rows[("Normal_9", wc)]["dt_mean_t_cm"]), float(sum_rows[("Normal_9", sc)]["dt_mean_t_cm"])]
        ax.plot(xs, ys, "-o", lw=2.2, ms=6.5, color=col, label=ptag)
        for xi, yi in zip(xs, ys):
            ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, 8 if ptag == "GLIM" else -13), ha="center", fontsize=7.5)
    inter_n9 = pair_rows[("Normal_9", "I=(E3-E2)-(E1-E0)", "dt_t_cm")]["mean_diff"]
    ax.set_xticks(xs); ax.set_xticklabels(x_lbls)
    ax.set_ylabel("Normal 9 Mean DT6 T Error (cm)")
    ax.set_title(f"D. Normal 9 DT6 Translation  (I={inter_n9} cm)")
    ax.set_ylim(2.836, 2.888)
    ax.legend(loc="upper left", frameon=True)

    fig.suptitle("EXP-106 Fig. 4 — Interaction: Pose Source (GLIM vs PGO) × Extraction Scope (Window vs Segment)", y=1.02, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig4_scope_pose_interaction")


def main() -> None:
    print(f"[EXP-106] Rendering 4 figures -> {FIG_DIR}")
    fig1_window_vs_segment_map()
    fig2_support_distance_vs_plane_quality()
    fig3_extrinsic_error_all11()
    fig4_scope_pose_interaction()
    print("[EXP-106] All 4 figures done.")


if __name__ == "__main__":
    main()
