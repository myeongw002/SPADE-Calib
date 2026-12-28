#!/usr/bin/env python3
"""Generate the 3 publication-quality figures for SPADE-EXP-107 (300 dpi PNG + PDF)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path("/home/myungw00/PROJECT/SPADE-Calib")
OUT_DIR = REPO / "results/exp107_overlap_redundancy_20261228"
FIG_DIR = OUT_DIR / "figures"
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp107_cache"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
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
    d = np.load(CACHE_DIR / "fig1_seq04_wall_pts.npz")
    pts = d["pts_xyz"]
    owner = d["owner"]
    ca, na = d["plane_a_c"], d["plane_a_n"]
    cb, nb = d["plane_b_c"], d["plane_b_n"]
    sfm = d["sfm_pts_w"]
    sfm_ow = d["sfm_owner_win"]
    meta = json.loads(str(d["meta"]))

    # Per-sequence map-level raw point reuse from plane_support_overlap.csv
    seq_labels, seq_ratios = [], []
    with (OUT_DIR / "plane_support_overlap.csv").open() as fh:
        for r in csv.DictReader(fh):
            if r["subset"] == "ALL" and r["seq"] != "ALL":
                seq_labels.append(r["seq"])
                seq_ratios.append(float(r["shared_raw_pt_ratio"]) * 100.0)
    # Remove duplicate 'ALL' if present and add cleanly as 'All'
    seq_labels = [s for s in seq_labels if s != "ALL11" and s != "ALL"]
    seq_ratios = seq_ratios[:len(seq_labels)]

    fig = plt.figure(figsize=(12.2, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.05, 1.05], wspace=0.28)

    # Panel (a): World XY BEV of active Coarse_it0 cross-window cluster pair
    ax0 = fig.add_subplot(gs[0, 0])
    m1 = owner == 1
    m2 = owner == 2
    m3 = owner == 3
    ax0.scatter(pts[m1, 0], pts[m1, 1], s=2.2, c="#1f77b4", alpha=0.42, linewidths=0, label=f"Win 0 only ({int(m1.sum()):,})")
    ax0.scatter(pts[m2, 0], pts[m2, 1], s=4.5, c="#ff7f0e", alpha=0.72, linewidths=0, label=f"Win 1 only ({int(m2.sum()):,})")
    if m3.any():
        ax0.scatter(pts[m3, 0], pts[m3, 1], s=8.0, c="#d62728", alpha=0.95, linewidths=0, label=f"Shared raw ({int(m3.sum()):,})")
    ms0 = sfm_ow == 0
    ms1 = sfm_ow == 1
    ax0.scatter(sfm[ms0, 0], sfm[ms0, 1], s=20, marker="^", facecolor="#084081", edgecolor="white", linewidths=0.4, label=f"SfM w0 ({int(ms0.sum())})", zorder=4)
    ax0.scatter(sfm[ms1, 0], sfm[ms1, 1], s=20, marker="s", facecolor="#b30000", edgecolor="white", linewidths=0.4, label=f"SfM w1 ({int(ms1.sum())})", zorder=4)
    # Plane centroids & normals (scaled for visibility)
    ax0.scatter([ca[0]], [ca[1]], s=65, marker="X", color="#08306b", edgecolor="white", linewidths=0.7, zorder=5)
    ax0.scatter([cb[0]], [cb[1]], s=65, marker="X", color="#7f2704", edgecolor="white", linewidths=0.7, zorder=5)
    scale = 4.0
    ax0.arrow(ca[0], ca[1], na[0] * scale, na[1] * scale, head_width=0.6, head_length=0.7, fc="#08306b", ec="#08306b", zorder=5)
    ax0.arrow(cb[0], cb[1], nb[0] * scale, nb[1] * scale, head_width=0.6, head_length=0.7, fc="#7f2704", ec="#7f2704", zorder=5)
    ax0.set_title("(a) Active Pair BEV: Seq 04 Wall_Y cid=5\n(w0 v1693 vs w1 v1374; 0 active Wall_X pairs)")
    ax0.set_xlabel("World X (m)")
    ax0.set_ylabel("World Y (m)")
    ax0.set_aspect("equal", adjustable="datalim")
    ax0.grid(True, alpha=0.25, linestyle="--")
    ax0.legend(loc="best", frameon=True, framealpha=0.92, fontsize=6.7, markerscale=1.2)
    ax0.text(
        0.02, 0.03,
        f"owner 3 (shared raw pts) = {int(m3.sum())}\n"
        f"A4: ang={meta['a4_ang_deg']:.2f} deg, off={meta['a4_off_cm']:.1f} cm\n"
        f"c2p={meta['a4_c2p_cm']:.1f} cm (disjoint patches)",
        transform=ax0.transAxes,
        fontsize=6.7,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f0", edgecolor="#cb181d", alpha=0.94),
    )

    # Panel (b): Cross-section along plane_a normal vs height Z
    ax1 = fig.add_subplot(gs[0, 1])
    na_u = na / np.linalg.norm(na)
    pa_d = (pts - ca) @ na_u
    sa_d = (sfm - ca) @ na_u
    ax1.scatter(pa_d[m1], pts[m1, 2], s=2.2, c="#1f77b4", alpha=0.35, linewidths=0, label="Win 0 raw pts")
    ax1.scatter(pa_d[m2], pts[m2, 2], s=4.5, c="#ff7f0e", alpha=0.68, linewidths=0, label="Win 1 raw pts")
    ax1.scatter(sa_d[ms0], sfm[ms0, 2], s=18, marker="^", facecolor="#084081", edgecolor="white", linewidths=0.35, zorder=4)
    ax1.scatter(sa_d[ms1], sfm[ms1, 2], s=18, marker="s", facecolor="#b30000", edgecolor="white", linewidths=0.35, zorder=4)
    ax1.axvline(0.0, color="#08306b", linestyle="--", linewidth=1.1, label="Plane A (n_A)")
    cb_d = float((cb - ca) @ na_u)
    ax1.axvline(cb_d, color="#7f2704", linestyle=":", linewidth=1.3, label=f"Plane B ctr ({cb_d*100:+.1f} cm)")
    ax1.set_title("(b) Cross-Section Along Plane A Normal\n(SfM p2p med = 7.08 cm)")
    ax1.set_xlabel("Signed distance to Plane A (m)")
    ax1.set_ylabel("World Z (m)")
    ax1.grid(True, alpha=0.25, linestyle="--")
    ax1.legend(loc="best", frameon=True, framealpha=0.92, fontsize=6.7)

    # Panel (c): Map-level raw-point reuse across all 11 sequences
    ax2 = fig.add_subplot(gs[0, 2])
    x = np.arange(len(seq_labels))
    colors = ["#d62728" if s == "04" else ("#ff7f0e" if s == "01" else "#4e79a7") for s in seq_labels]
    bars = ax2.bar(x, seq_ratios, color=colors, edgecolor="white", linewidth=0.5, width=0.72)
    ax2.axhline(24.33, color="#222222", linestyle="--", linewidth=1.1, label="All-11 pooled: 24.33%\n(mult = 1.244x)")
    for b, s, v in zip(bars, seq_labels, seq_ratios):
        if s in ("01", "03", "04"):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(seq_labels)
    ax2.set_ylim(0, 35)
    ax2.set_xlabel("KITTI Sequence")
    ax2.set_ylabel("Shared Raw LiDAR Point Ratio (%)")
    ax2.set_title("(c) Map-Level Raw-Point Reuse (E2_PGO_WIN)\n(Active overlap != Map-level overlap)")
    ax2.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

    fig.suptitle(
        "Fig. 1. Active Cross-Window Cluster Provenance (Seq 04) vs Map-Level Raw LiDAR Reuse (All 11, E2_PGO_WIN)",
        fontsize=10.6, fontweight="bold", y=1.02,
    )
    _save(fig, "fig1_shared_lidar_observation")


def plot_fig2() -> None:
    f2 = json.loads((CACHE_DIR / "fig2_cluster_metrics.json").read_text())
    seqs = ["01", "04", "06", "07"]
    stages = ["Coarse_it0", "Fine_it5"]
    grp_colors = {"Ground": "#4e79a7", "Wall_X": "#e15759", "Wall_Y": "#59a14f"}
    grp_markers = {"Ground": "o", "Wall_X": "^", "Wall_Y": "s"}

    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.4), sharex=False, sharey=False)
    for r, st in enumerate(stages):
        for c, s in enumerate(seqs):
            ax = axes[r, c]
            entry = f2[f"seq_{s}_{st}"]
            cl = entry["clusters"]
            ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=0.9, zorder=1)
            for grp in ("Ground", "Wall_Y", "Wall_X"):
                sub = [x for x in cl if x["group"] == grp]
                if not sub:
                    continue
                xs = np.array([x["hess_share"] for x in sub]) * 100.0
                ys = np.array([x["grad_share"] for x in sub]) * 100.0
                infl = np.array([x["loo_infl_cm"] for x in sub])
                sizes = np.clip(14.0 + infl * 5.0, 14.0, 220.0)
                ax.scatter(
                    xs, ys, s=sizes,
                    c=grp_colors[grp], marker=grp_markers[grp],
                    alpha=0.78, edgecolor="white", linewidths=0.45, zorder=3,
                )
            # Annotate top 2 by LOO influence (plus rank-flip Seq 04 Fine_it5 cid=4)
            top = sorted(cl, key=lambda x: x["loo_infl_cm"], reverse=True)[:2]
            if s == "04" and st == "Fine_it5":
                rf = [x for x in cl if x["cid"] == 4]
                if rf and rf[0] not in top:
                    top.append(rf[0])
            for idx_t, t in enumerate(top):
                tx = t["hess_share"] * 100.0
                ty = t["grad_share"] * 100.0
                lbl = f"c{t['cid']}:{t['loo_infl_cm']:.1f}cm"
                if s == "04" and st == "Fine_it5" and t["cid"] == 4:
                    lbl = f"c4 (rank 3→2!)"
                    ax.scatter([tx], [ty], s=95, facecolors="none", edgecolors="#111111", linewidths=1.5, zorder=4)
                dx = -44 if tx > 55 else 8
                if ty < 6:
                    dy = 11 + idx_t * 9
                elif ty > 82:
                    dy = -12
                else:
                    dy = -11 if idx_t % 2 == 1 else 7
                ax.annotate(
                    lbl, (tx, ty), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.2, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#444444", lw=0.6),
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84),
                )
            # Set adaptive upper limit so clusters are well-spaced
            mx = max(
                [x["hess_share"] * 100.0 for x in cl] + [x["grad_share"] * 100.0 for x in cl] + [12.0]
            )
            lim = min(103.0, max(20.0, mx * 1.15))
            ax.set_xlim(-lim * 0.04, lim)
            ax.set_ylim(-lim * 0.04, lim)
            # Re-draw diagonal within limits
            ax.lines[0].set_data([0, lim], [0, lim])
            ax.set_title(
                f"Seq {s} | {st}\n(n_cl={entry['n_clusters']}, λ_min={entry['lambda_min_active']:.1f})",
                fontsize=8.6,
            )
            ax.grid(True, alpha=0.22, linestyle="--")
            if r == 1:
                ax.set_xlabel("Hessian Share along v0 (%)")
            if c == 0:
                ax.set_ylabel("Gradient |Share| along v0 (%)")

    # Shared legend
    handles = [
        Line2D([0], [0], marker="o", color="w", label="Ground", markerfacecolor=grp_colors["Ground"], markersize=7),
        Line2D([0], [0], marker="^", color="w", label="Wall_X", markerfacecolor=grp_colors["Wall_X"], markersize=7.5),
        Line2D([0], [0], marker="s", color="w", label="Wall_Y", markerfacecolor=grp_colors["Wall_Y"], markersize=7),
        Line2D([0], [0], linestyle="--", color="#888888", label="y = x (equal share)"),
        Line2D([0], [0], marker="o", color="w", label="Size ∝ LOO |Δt| (cm)", markerfacecolor="#bbbbbb", markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Rank flip (3→2)", markerfacecolor="none", markeredgecolor="#111111", markeredgewidth=1.3, markersize=8),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=True, bbox_to_anchor=(0.5, 0.965), fontsize=7.6)
    fig.suptitle(
        "Fig. 2. Per-Cluster Hessian Share vs Gradient |Share| Along Weakest Direction v0 (E2_PGO_WIN, Size = LOO Recomputed |Δt|)",
        fontsize=10.5, fontweight="bold", y=1.01,
    )
    fig.subplots_adjust(top=0.87, hspace=0.33, wspace=0.26)
    _save(fig, "fig2_info_grad_loo_influence")


def plot_fig3() -> None:
    s04_rows = list(csv.DictReader((OUT_DIR / "seq04_e2_e3_comparison.csv").open()))
    e2_json = json.loads((CACHE_DIR / "diag_seq_04_E2_PGO_WIN.json").read_text())
    e3_json = json.loads((CACHE_DIR / "diag_seq_04_E3_PGO_SEG.json").read_text())
    e2_npz = np.load(CACHE_DIR / "diag_seq_04_E2_PGO_WIN.npz")
    e3_npz = np.load(CACHE_DIR / "diag_seq_04_E3_PGO_SEG.npz")
    X_gt = np.asarray(e2_json["X_gt"], dtype=float)
    tz_gt = float(X_gt[2, 3])

    def _tz_traj(npz_obj) -> tuple[list[str], list[float]]:
        labels = ["Init"]
        vals = [(float(npz_obj["it0_X_before"][2, 3]) - tz_gt) * 100.0]
        for i in range(6):
            st = f"it{i}"
            labels.append(f"C{i}" if i < 3 else f"F{i}")
            vals.append((float(npz_obj[f"{st}_X_after"][2, 3]) - tz_gt) * 100.0)
        return labels, vals

    fig = plt.figure(figsize=(12.0, 8.2))
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.28)

    # (a) Signed tz error trajectory (E2 vs E3, Coarse it0..2 & Fine it3..5 + DT)
    ax_a = fig.add_subplot(gs[0, 0])
    lb_e2, tz_e2 = _tz_traj(e2_npz)
    _, tz_e3 = _tz_traj(e3_npz)
    # Append final DT tz error
    lb_e2.append("DT")
    tz_e2.append((float(np.asarray(e2_json["X_dt"])[2, 3]) - tz_gt) * 100.0)
    tz_e3.append((float(np.asarray(e3_json["X_dt"])[2, 3]) - tz_gt) * 100.0)
    x = np.arange(len(lb_e2))
    ax_a.axhline(0.0, color="#333333", linestyle="-", linewidth=0.8, alpha=0.6)
    ax_a.plot(x, tz_e2, "-o", color="#1f77b4", linewidth=2.0, markersize=5.5, label=f"E2_PGO_WIN (DT L2={e2_json.get('dt_t_cm', 1.52):.2f} cm)")
    ax_a.plot(x, tz_e3, "-s", color="#d62728", linewidth=2.0, markersize=5.5, label=f"E3_PGO_SEG (DT L2={e3_json.get('dt_t_cm', 33.91):.2f} cm)")
    ax_a.axvspan(0.5, 3.5, color="#fee0d2", alpha=0.25, label="Coarse stage")
    ax_a.annotate("it0: -20.85 cm\n(2× E2 jump)", (1, tz_e3[1]), xytext=(0.05, -26.0),
                  fontsize=6.6, fontweight="bold", color="#a50f15",
                  bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cb181d", lw=0.5, alpha=0.92),
                  arrowprops=dict(arrowstyle="->", color="#a50f15", lw=0.9))
    ax_a.annotate("it1: -36.21 cm\n(cid=7 hijack)", (2, tz_e3[2]), xytext=(3.15, -24.0),
                  fontsize=6.6, fontweight="bold", color="#a50f15",
                  bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cb181d", lw=0.5, alpha=0.92),
                  arrowprops=dict(arrowstyle="->", color="#a50f15", lw=0.9))
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(lb_e2)
    ax_a.set_ylim(-54, 30)
    ax_a.set_ylabel("Signed t_z Error (cm)")
    ax_a.set_title("(a) Seq 04 Signed t_z Error Trajectory (E2 vs E3)")
    ax_a.grid(True, alpha=0.25, linestyle="--")
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.7)

    # (b) Wall_X PID decomposition |r_GT| median comparison
    ax_b = fig.add_subplot(gs[0, 1])
    agent_b = json.loads((CACHE_DIR / "agent_b_summary.json").read_text())
    pdiff = agent_b["seq04_e2_vs_e3_wall_x_pid_diff"]
    cats = ["it0\nShared\n(n=180)", "it0\nE3-only\n(n=16)", "it5\nE2-only\n(n=52)", "it5\nE3-only\n(n=57)"]
    vals = [
        pdiff["it0"]["shared_rgt_med_e2_cm"],
        pdiff["it0"]["only_e3_rgt_med_cm"],
        pdiff["it5"]["only_e2_rgt_med_cm"],
        pdiff["it5"]["only_e3_rgt_med_cm"],
    ]
    cols = ["#7f7f7f", "#2ca02c", "#1f77b4", "#d62728"]
    bars = ax_b.bar(np.arange(len(cats)), vals, color=cols, edgecolor="white", width=0.62)
    for b, v in zip(bars, vals):
        ax_b.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.2f} cm", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_b.set_xticks(np.arange(len(cats)))
    ax_b.set_xticklabels(cats)
    ax_b.set_ylim(0, 50)
    ax_b.set_ylabel("Median |r_GT| (cm)")
    ax_b.set_title("(b) Wall_X Landmark |r_GT| Split: E3's 16 New it0 PIDs\nAre CLEANER (2.27 cm) Than Shared E2 PIDs (33.09 cm)")
    ax_b.grid(True, axis="y", alpha=0.25, linestyle="--")

    # (c) Dominant Wall_X cluster Hessian_z vs Gradient_z share & LOO dtz
    ax_c = fig.add_subplot(gs[1, 0])
    labels_c = [
        "E2 it0\ncid=85", "E3 it0\ncid=63",
        "E2 it1\ncid=29", "E3 it1\ncid=7",
        "E2 it5\ncid=85", "E3 it5\ncid=7",
    ]
    hess_c = [float(r["wx_dom_hess_z_share"]) * 100.0 for r in s04_rows]
    grad_c = [float(r["wx_dom_grad_z_share"]) * 100.0 for r in s04_rows]
    xc = np.arange(len(labels_c))
    w = 0.36
    b1 = ax_c.bar(xc - w / 2, hess_c, width=w, color="#4e79a7", label="Hessian_z share (%)")
    b2 = ax_c.bar(xc + w / 2, grad_c, width=w, color="#e15759", label="Gradient_z |share| (%)")
    for idx_i, (bh, bg, row) in enumerate(zip(b1, b2, s04_rows)):
        if labels_c[idx_i].endswith(("cid=29", "cid=7")) and "it1" in labels_c[idx_i]:
            ratio = grad_c[idx_i] / max(hess_c[idx_i], 1e-6)
            ax_c.text(xc[idx_i] + w / 2, grad_c[idx_i] + 2.0, f"{ratio:.1f}×", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#a50f15")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(labels_c, fontsize=7.5)
    ax_c.set_ylim(0, 108)
    ax_c.set_ylabel("Share along Camera Z (%)")
    ax_c.set_title("(c) Dominant Wall_X Cluster: Low-Hessian / High-Gradient\nHijacking at Coarse it1 (E3 cid=7: 13.8% H_zz vs 46.4% g_z)")
    ax_c.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)

    # (d) BEV of Seq 04 Coarse_it0 Wall_X correspondences (shared 180 vs E3-only 16)
    ax_d = fig.add_subplot(gs[1, 1])
    # Compute world points: P_w = C_p + ... Wait, diag npz stores P_c (camera frame) and C_p, N_p (world frame)
    # Transform P_c into world frame? Better: plot C_p (LiDAR plane centroids on Wall_X) and residual magnitude |r_GT|
    gid2 = e2_npz["it0_G_id"]
    gid3 = e3_npz["it0_G_id"]
    m2 = gid2 == 1
    m3 = gid3 == 1
    pid2 = set(int(p) for p in e2_npz["it0_pid"][m2])
    pid3_arr = e3_npz["it0_pid"][m3]
    cp3 = e3_npz["it0_C_p"][m3]
    np3 = e3_npz["it0_N_p"][m3]
    pc3 = e3_npz["it0_P_c"][m3]
    # Compute GT residual in world frame: r_gt = N_p . (R_gt^T (P_c - t_gt) - C_p)
    R_gt = X_gt[:3, :3]
    t_gt = X_gt[:3, 3]
    P_l_gt = (R_gt.T @ (pc3 - t_gt).T).T
    r_gt_cm = np.abs(np.sum(np3 * (P_l_gt - cp3), axis=1)) * 100.0
    is_new = np.array([int(p) not in pid2 for p in pid3_arr])
    # Plot in LiDAR/world XY coordinates (P_l_gt for true landmark position)
    sc = ax_d.scatter(
        P_l_gt[~is_new, 0], P_l_gt[~is_new, 1],
        c=np.clip(r_gt_cm[~is_new], 0, 50), cmap="YlOrRd", vmin=0, vmax=50,
        s=26, edgecolor="#333333", linewidths=0.3, alpha=0.88, label="Shared E2&E3 (n=180)",
    )
    ax_d.scatter(
        P_l_gt[is_new, 0], P_l_gt[is_new, 1],
        c="#1b9e77", marker="*", s=110, edgecolor="white", linewidths=0.5,
        zorder=5, label="E3-only new (n=16, med 2.3 cm)",
    )
    cbar = fig.colorbar(sc, ax=ax_d, pad=0.02, shrink=0.92)
    cbar.set_label("|r_GT| (cm)")
    ax_d.set_xlabel("World / LiDAR X (m)")
    ax_d.set_ylabel("World / LiDAR Y (m)")
    ax_d.set_title("(d) Seq 04 Coarse_it0 Wall_X Landmarks (BEV)")
    ax_d.grid(True, alpha=0.25, linestyle="--")
    ax_d.legend(loc="best", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.suptitle(
        "Fig. 3. Seq 04 Root-Cause Mechanism: E2_PGO_WIN (1.52 cm) vs E3_PGO_SEG (33.91 cm) Driven by Basin Shift, Not Redundancy",
        fontsize=10.5, fontweight="bold", y=1.01,
    )
    fig.subplots_adjust(top=0.90)
    _save(fig, "fig3_seq04_e2_e3_mechanism")


def main() -> None:
    plot_fig1()
    plot_fig2()
    plot_fig3()


if __name__ == "__main__":
    main()
