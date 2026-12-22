#!/usr/bin/env python3
"""Generate ONLY the 3 required Stage-1 Surface C3 Failure Diagnosis figures.

  Fig 1: Iteration-wise signed tx, ty, tz, L2 trans error, and rotation error (01, 04, 06, 07)
  Fig 2: Plane-group linearized update contributions & Hessian eigenvalues / weak direction
  Fig 3: Actual SfM-LiDAR correspondences — Seq 01 pre/post-divergence vs Seq 06 convergence
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results/surface_failure_diagnosis_20261222"
FIG_DIR = OUT_DIR / "figures"
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/surface_diag_cache"
)


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def plot_fig1(trace_rows: list[dict]) -> None:
    seqs = ["01", "04", "06", "07"]
    titles = {
        "01": "Seq 01 (FAIL — Highway, DegGuard=True)",
        "04": "Seq 04 (FAIL — Bias Trap, R fixed->6-DoF)",
        "06": "Seq 06 (CONTROL — 82.6→4.6 cm)",
        "07": "Seq 07 (CONTROL — 35.7→2.9 cm)",
    }
    stage_order = ["HE", "GndPre", "Coarse_it0", "Coarse_it1", "Coarse_it2", "Fine_it3", "Fine_it4", "Fine_it5"]
    x_labels = ["HE", "Pre", "C0", "C1", "C2", "F3", "F4", "F5"]

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.2), sharex=True)
    for col, s in enumerate(seqs):
        rmap = {r["stage"]: r for r in trace_rows if r["seq"] == s}
        xs = np.arange(len(stage_order))
        tx = [float(rmap[k]["tx_err_cm"]) for k in stage_order]
        ty = [float(rmap[k]["ty_err_cm"]) for k in stage_order]
        tz = [float(rmap[k]["tz_err_cm"]) for k in stage_order]
        tl2 = [float(rmap[k]["t_l2_cm"]) for k in stage_order]
        rdeg = [float(rmap[k]["r_deg"]) for k in stage_order]

        ax_t = axes[0, col]
        ax_t.axvline(1.5, color="#555", ls="--", lw=0.9, alpha=0.6)
        ax_t.axvline(4.5, color="#888", ls="--", lw=0.9, alpha=0.6)
        ax_t.axhline(0.0, color="#aaa", lw=0.7)
        ax_t.plot(xs, tx, "o-", label="tx_err", color="#d62728", lw=1.8, ms=4.5)
        ax_t.plot(xs, ty, "s-", label="ty_err", color="#2ca02c", lw=1.8, ms=4.5)
        ax_t.plot(xs, tz, "^-", label="tz_err", color="#1f77b4", lw=1.8, ms=4.5)
        ax_t.set_title(titles[s], fontsize=10.5, fontweight="bold")
        if col == 0:
            ax_t.set_ylabel("Signed Error (cm)", fontsize=10)
        ax_t.grid(alpha=0.25)
        ax_t.text(0.5, 0.94, "Pre", transform=ax_t.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, color="#555")
        ax_t.text(3.0, 0.94, "Coarse", transform=ax_t.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, color="#555")
        ax_t.text(6.0, 0.94, "Fine", transform=ax_t.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, color="#555")
        if col == 3:
            ax_t.legend(loc="best", fontsize=8)

        ax_l = axes[1, col]
        ax_l.axvline(1.5, color="#555", ls="--", lw=0.9, alpha=0.6)
        ax_l.axvline(4.5, color="#888", ls="--", lw=0.9, alpha=0.6)
        l1 = ax_l.plot(xs, tl2, "D-", color="#111111", lw=2.0, ms=4.8, label="Trans L2 (cm)")
        ax_l.set_xticks(xs)
        ax_l.set_xticklabels(x_labels, fontsize=8.5)
        if col == 0:
            ax_l.set_ylabel("Trans L2 Error (cm)", fontsize=10)
        ax_l.grid(alpha=0.25)

        ax_r = ax_l.twinx()
        l2 = ax_r.plot(xs, rdeg, "x--", color="#9467bd", lw=1.6, ms=5.5, label="Rot Err (deg)")
        if col == 3:
            ax_r.set_ylabel("Rotation Error (deg)", fontsize=10, color="#9467bd")
        ax_r.tick_params(axis="y", labelcolor="#9467bd", labelsize=8)
        if col == 0:
            lines = l1 + l2
            ax_l.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8)

    fig.suptitle("Figure 1: Stage-wise Surface C3 Trajectory — Signed Translation, L2, and Rotation Error (N3_METRIC_RELATIVE)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig1_stage_iteration_trace.png", dpi=180)
    plt.close(fig)


def _find_col(row: dict, candidates: list[str], default: float = 0.0) -> float:
    for c in candidates:
        if c in row and row[c] != "":
            return float(row[c])
    return default


def plot_fig2(group_rows: list[dict], hess_rows: list[dict]) -> None:
    # Show key iterations: (seq, iter, label)
    targets = [
        ("01", 0, "01 C0\n(+95.5cm X)"),
        ("01", 1, "01 C1\n(+35.8cm X)"),
        ("01", 3, "01 F3\n(deg, WY=6)"),
        ("04", 0, "04 C0\n(-56.4cm Z)"),
        ("04", 3, "04 F3\n(R fix, Z trap)"),
        ("06", 0, "06 C0\n(-58.2cm L2)"),
        ("07", 0, "07 C0\n(-14.6cm L2)"),
        ("07", 3, "07 F3\n(-5.5cm L2)"),
    ]
    g_colors = {"ground": "#2ca02c", "wall_x": "#d62728", "wall_y": "#1f77b4"}

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.6))
    x = np.arange(len(targets))
    w = 0.24

    # Top row: Linearized camera X and Z translation update by plane group
    for panel_idx, (axis_key, axis_lbl, comp_idx) in enumerate([("dtx_cm", "Linearized Δtx (cm) — Camera X", 0), ("dtz_cm", "Linearized Δtz (cm) — Camera Z", 2)]):
        ax = axes[0, panel_idx]
        ax.axhline(0.0, color="#888", lw=0.8)
        for gi, gname in enumerate(["ground", "wall_x", "wall_y"]):
            vals = []
            for s, it, _ in targets:
                match = [
                    r for r in group_rows
                    if r["seq"] == s and int(r["iter"]) == it
                    and r["eval_pose"] == "before"
                    and r["group"] == gname
                ]
                if not match:
                    vals.append(0.0)
                else:
                    vals.append(float(match[0][axis_key]))
            ax.bar(x + (gi - 1) * w, vals, width=w, color=g_colors[gname], label=gname, alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels([t[2] for t in targets], fontsize=8.5)
        ax.set_ylabel(axis_lbl, fontsize=10)
        ax.set_title(f"Plane-Group Update Contribution ({axis_lbl.split('—')[0].strip()})", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.5, loc="best")

    # Bottom-left: Min eigenvalue comparison across all 6 iters for 01, 04, 06, 07 (H_tt c_scale vs H_tt f=0.10 vs H_t_marg f=0.10)
    ax_h = axes[1, 0]
    ax_h.axhline(1.0, color="#d62728", ls="--", lw=1.3, label="eig_thresh = 1.0")
    seq_colors = {"01": "#d62728", "04": "#ff7f0e", "06": "#2ca02c", "07": "#1f77b4"}
    for s in ("01", "04", "06", "07"):
        its = list(range(6))
        e_tt_c, e_tt_f, e_tm_f = [], [], []
        for it in its:
            rmap_m = {r["matrix"]: float(r["eig0"]) for r in hess_rows if r["seq"] == s and int(r["iter"]) == it}
            e_tt_c.append(rmap_m.get("info_Htt_c", np.nan))
            e_tt_f.append(rmap_m.get("solver_Htt_f", np.nan))
            e_tm_f.append(rmap_m.get("solver_Htm_f", np.nan))
        ax_h.plot(its, e_tt_c, "o-", color=seq_colors[s], lw=1.6, ms=4.5, label=f"Seq {s} H_tt (c_scale)")
        if s in ("01", "04"):
            ax_h.plot(its, e_tt_f, "s--", color=seq_colors[s], lw=1.2, ms=3.8, alpha=0.85, label=f"Seq {s} H_tt (f=0.10)")
            ax_h.plot(its, e_tm_f, "x:", color=seq_colors[s], lw=1.3, ms=5.0, alpha=0.9, label=f"Seq {s} H_t_marg (f=0.10)")
    ax_h.set_yscale("log")
    ax_h.set_xticks(range(6))
    ax_h.set_xticklabels(["C0", "C1", "C2", "F3", "F4", "F5"], fontsize=9)
    ax_h.set_ylabel("Smallest Eigenvalue (log scale)", fontsize=10)
    ax_h.set_ylim(0.15, 2500.0)
    ax_h.set_title("Min Eigenvalue: c_scale Inflation & H_tt vs Schur H_t_marg", fontsize=10.5, fontweight="bold")
    ax_h.grid(True, which="both", alpha=0.22)
    ax_h.legend(fontsize=6.8, ncol=2, loc="center right", bbox_to_anchor=(1.0, 0.50))

    # Bottom-right: Seq 01 weakest direction component |v0| & actual update proj onto v0
    ax_w = axes[1, 1]
    its = np.arange(6)
    e0_info, e0_sol, e0_marg, proj_dt = [], [], [], []
    meta01 = json.loads((CACHE_DIR / "seq_01_meta.json").read_text())
    for it in its:
        im = meta01["iters"][it]
        X_b = np.array(im["X_before"])
        X_a = np.array(im["X_accepted"])
        dt_vec = (X_a[:3, 3] - X_b[:3, 3]) * 100.0
        v0 = np.array(im["vec_tt"])[:, 0]
        rmap_m = {r["matrix"]: float(r["eig0"]) for r in hess_rows if r["seq"] == "01" and int(r["iter"]) == it}
        e0_info.append(rmap_m.get("info_Htt_c", np.nan))
        e0_sol.append(rmap_m.get("solver_Htt_f", np.nan))
        e0_marg.append(rmap_m.get("solver_Htm_f", np.nan))
        proj_dt.append(abs(float(np.dot(v0, dt_vec))))
    ax_w.bar(its - 0.18, e0_info, width=0.26, color="#ff7f0e", label="eig0(H_tt, c_scale)")
    ax_w.bar(its + 0.08, e0_sol, width=0.26, color="#1f77b4", label="eig0(H_tt, f=0.10)")
    ax_w.bar(its + 0.34, e0_marg, width=0.26, color="#d62728", label="eig0(H_t_marg, f=0.10)")
    ax_w.axhline(1.0, color="#111", ls="--", lw=1.1, label="eig_thresh=1.0")
    ax_w.set_xticks(its)
    ax_w.set_xticklabels(["C0", "C1", "C2", "F3*", "F4*", "F5*"], fontsize=9)
    ax_w.set_ylabel("Eigenvalue (Seq 01 Weak Dir ≈ Camera X)", fontsize=9.5)
    ax_w2 = ax_w.twinx()
    ax_w2.plot(its, proj_dt, "D-", color="#111111", lw=1.8, ms=5.0, label="|v0·Δt| (cm)")
    ax_w2.set_ylabel("|v0·Δt| Update Projection (cm)", fontsize=9.5)
    ax_w.set_ylim(0.0, 3.35)
    ax_w2.set_ylim(-5.0, 112.0)
    ax_w.set_title("Seq 01: Weak Dir (|v0_x|≥0.999) Allowed Despite eig0<1 (*=deg)", fontsize=10.2, fontweight="bold")
    ax_w.grid(axis="y", alpha=0.25)
    h1, l1 = ax_w.get_legend_handles_labels()
    h2, l2 = ax_w2.get_legend_handles_labels()
    ax_w.legend(h1 + h2, l1 + l2, fontsize=7.4, loc="upper left", ncol=2)

    fig.suptitle("Figure 2: Plane-Group Update Decomposition & Hessian Observability Audit", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig2_group_contrib_and_hessian.png", dpi=180)
    plt.close(fig)


def plot_fig3() -> None:
    """Actual 3D correspondences (LiDAR anchor top-down XY) for:
      - Seq 01 Coarse_it0 (pre-divergence)
      - Seq 01 Fine_it3 (post-divergence, has_n=False Wall_Y mismatch!)
      - Seq 06 Coarse_it0 (good convergence control)
    """
    panels = [
        ("01", 0, "Seq 01 Coarse_it0 (Pre-jump: L2 17.9→84.2 cm)\nGround=+0.177m GT bias, WX=15"),
        ("01", 3, "Seq 01 Fine_it3 (Post-jump: L2 119.3→126.2 cm)\n92.3% has_n=False, WY r_gt=+1.287m!"),
        ("06", 0, "Seq 06 Coarse_it0 (Control: L2 64.0→5.8 cm)\nDense balanced G / WX / WY"),
    ]
    g_colors = {0: "#2ca02c", 1: "#d62728", 2: "#1f77b4"}
    g_names = {0: "Ground", 1: "Wall_X", 2: "Wall_Y"}

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
    for ax, (s, it, title) in zip(axes, panels):
        meta = json.loads((CACHE_DIR / f"seq_{s}_meta.json").read_text())
        data = np.load(CACHE_DIR / f"seq_{s}_trace.npz")
        im = meta["iters"][it]
        X_b = np.array(im["X_before"])
        T_lc = np.linalg.inv(X_b)
        P_c = data[f"it{it}_P_c"]
        C_p = data[f"it{it}_C_p"]
        G_id = data[f"it{it}_G_id"]
        has_n = data[f"it{it}_sfm_has_n"]
        r_gt = data[f"it{it}_r_gt"]
        P_l = P_c @ T_lc[:3, :3].T + T_lc[:3, 3]

        # Plot background raw ground / plane centroids from windows that contributed most
        win_idx = data[f"it{it}_win_idx"]
        uniq_wins, w_cnts = np.unique(win_idx, return_counts=True)
        bg_win = int(uniq_wins[np.argmax(w_cnts)])
        if f"win_{bg_win}_raw_g_xyz" in data:
            rg = data[f"win_{bg_win}_raw_g_xyz"]
            ax.scatter(rg[:, 0], rg[:, 1], s=1.0, c="#dddddd", zorder=0, label="Raw ground (top win)")

        # Subsample Seq 06 lines for visual clarity while keeping all points for Seq 01
        n_pts = len(P_l)
        if n_pts > 450:
            rng = np.random.default_rng(42)
            idx_draw = rng.choice(n_pts, size=450, replace=False)
        else:
            idx_draw = np.arange(n_pts)

        # Draw correspondence segments (SfM -> plane centroid)
        for i in idx_draw:
            col = "#ff00ff" if (s == "01" and it == 3 and G_id[i] == 2) else g_colors[int(G_id[i])]
            lw = 1.6 if (s == "01" and it == 3 and G_id[i] == 2) else 0.55
            alpha = 0.95 if (s == "01" and it == 3 and G_id[i] == 2) else 0.38
            ax.plot([P_l[i, 0], C_p[i, 0]], [P_l[i, 1], C_p[i, 1]], color=col, lw=lw, alpha=alpha, zorder=1)

        for g in (0, 1, 2):
            m = (G_id == g)
            m_sub = m[idx_draw]
            if np.any(m_sub):
                pts_g = P_l[idx_draw[m_sub]]
                cps_g = C_p[idx_draw[m_sub]]
                ax.scatter(cps_g[:, 0], cps_g[:, 1], s=16, marker="s", c=g_colors[g], edgecolors="k", linewidths=0.25, zorder=3,
                           label=f"{g_names[g]} (n={int(m.sum())})")
                hn_sub = has_n[idx_draw[m_sub]]
                if np.any(hn_sub):
                    ax.scatter(pts_g[hn_sub, 0], pts_g[hn_sub, 1], s=12, marker="o", c=g_colors[g], alpha=0.85, zorder=4)
                if np.any(~hn_sub):
                    ax.scatter(pts_g[~hn_sub, 0], pts_g[~hn_sub, 1], s=20, marker="x", c=g_colors[g], lw=1.0, zorder=5)

        if s == "01" and it == 3:
            wy = G_id == 2
            if np.any(wy):
                ax.scatter(P_l[wy, 0], P_l[wy, 1], s=65, facecolors="none", edgecolors="#ff00ff", linewidths=1.6, zorder=6,
                           label=f"WY |r_gt| med={np.median(np.abs(r_gt[wy])):.2f}m")

        ax.scatter([0], [0], s=70, marker="^", c="k", zorder=7, label="LiDAR Origin")
        ax.set_xlabel("Anchor LiDAR X — Forward (m)", fontsize=9.5)
        ax.set_ylabel("Anchor LiDAR Y — Left (m)", fontsize=9.5)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlim(-17, 36)
        ax.set_ylim(-18, 18)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.3, loc="upper right")

    fig.suptitle("Figure 3: Actual SfM–LiDAR Correspondences (Anchor LiDAR Top-Down XY; ○=has_n, ×=has_n=False, □=Plane Centroid)",
                 fontsize=11.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG_DIR / "fig3_seq01_vs_seq06_correspondences.png", dpi=180)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    trace_rows = _read_csv(OUT_DIR / "stage_iteration_trace.csv")
    group_rows = _read_csv(OUT_DIR / "plane_group_contribution.csv")
    hess_rows = _read_csv(OUT_DIR / "hessian_analysis.csv")
    plot_fig1(trace_rows)
    plot_fig2(group_rows, hess_rows)
    plot_fig3()
    print("Saved 3 figures to", FIG_DIR)


if __name__ == "__main__":
    main()
