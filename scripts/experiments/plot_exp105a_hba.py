#!/usr/bin/env python3
"""Generate all 6 required 300-dpi publication figures (PNG + PDF) for SPADE-EXP-105A.

Output directory: results/exp105a_hba_trajectory_20261224/figures/
  1. fig1_hba_hierarchy_pipeline.{png,pdf}
  2. fig2_seq_trajectories_bev.{png,pdf}
  3. fig3_multilag_rpe.{png,pdf}
  4. fig4_window_ate_anchor.{png,pdf}
  5. fig5_seq01_02_slip_study.{png,pdf}
  6. fig6_paired_improvement.{png,pdf}
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_exp105a_hba_trajectory import (
    DEFAULT_OUT_DIR,
    DEFAULT_TRACE_PATH,
    SEQ_RPE_LAGS,
    compute_hba_layer_plan,
)

SEQS = [f"{i:02d}" for i in range(11)]
MLABELS = {
    "L0_GLIM": "L0 GLIM64",
    "L1_BALM_LOCAL": "L1 BALM2 Local",
    "L2_BALM_PGO": "L2 BALM2+PGO",
    "L3_HBA": "L3 HBA",
}
MCOLORS = {
    "L0_GLIM": "#dc2626",
    "L1_BALM_LOCAL": "#0d9488",
    "L2_BALM_PGO": "#2563eb",
    "L3_HBA": "#7c3aed",
}
MMARKERS = {
    "L0_GLIM": "o",
    "L1_BALM_LOCAL": "s",
    "L2_BALM_PGO": "D",
    "L3_HBA": "^",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _save(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fig_dir / stem}.{{png,pdf}}")


def _parse_layer_order(val: str | int) -> int:
    s = str(val).strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    return int(digits) if digits else 0


def _load_seq07_layers(out_dir: Path) -> tuple[list[dict[str, Any]], bool]:
    """Load actual KITTI 07 layer stats from Agent A's CSV, or fall back to nominal plan."""
    layer_csv = out_dir / "hba_layer_statistics.csv"
    if layer_csv.is_file():
        rows = _read_csv(layer_csv)
        s07 = [r for r in rows if r.get("seq", "").zfill(2) == "07"]
        if s07:
            parsed = []
            for r in sorted(s07, key=lambda x: _parse_layer_order(x.get("layer", x.get("layer_idx", 0)))):
                raw_lbl = str(r.get("layer", r.get("layer_idx", len(parsed)))).strip()
                n_in = int(float(r.get("pose_size", r.get("n_in", r.get("n_input_poses", r.get("n_scans", 0))))))
                n_win = int(float(r.get("n_windows", r.get("n_output_keyframes", r.get("n_out", 0)))))
                n_tail = int(float(r.get("tail", r.get("n_tail_rem", 0))))
                last_ws = int(float(r.get("last_win_size", 0))) if r.get("last_win_size") else 0
                runtime_s = float(r["runtime_s"]) if r.get("runtime_s") else float("nan")
                parsed.append({
                    "layer": raw_lbl,
                    "n_in": n_in,
                    "n_windows": n_win,
                    "n_tail_rem": n_tail,
                    "last_win_size": last_ws,
                    "runtime_s": runtime_s,
                })
            return parsed, True
    meta_07 = out_dir / "trajectories" / "07" / "pose_metadata.json"
    if meta_07.is_file():
        meta = json.loads(meta_07.read_text(encoding="utf-8"))
        ls = meta.get("layer_stats") or meta.get("layers")
        if isinstance(ls, list) and ls:
            parsed = []
            for i, d in enumerate(ls):
                n_in = int(d.get("pose_size", d.get("n_in", d.get("n_input_poses", d.get("n_scans", 0)))))
                n_win = int(d.get("n_windows", d.get("n_output_keyframes", d.get("n_out", 0))))
                parsed.append({
                    "layer": str(d.get("layer", f"L{i+1}")),
                    "n_in": n_in,
                    "n_windows": n_win,
                    "n_tail_rem": int(d.get("tail", d.get("n_tail_rem", 0))),
                    "last_win_size": int(d.get("last_win_size", 0)),
                    "runtime_s": float(d.get("runtime_s", float("nan"))),
                })
            return parsed, True
    return compute_hba_layer_plan(1091, win_size=10, gap=5), False


def plot_fig1_hierarchy_pipeline(out_dir: Path, fig_dir: Path) -> None:
    """Figure 1: Actual KITTI 07 HBA Hierarchy (WIN_SIZE=10, GAP=5, overlap, Local BA -> Global BA -> PGO)."""
    layers, is_actual = _load_seq07_layers(out_dir)
    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    source_tag = "Actual KITTI 07 HBA Run" if is_actual else "Nominal Plan (KITTI 07: 1,091 Scans)"
    ax.text(
        7.0, 5.45,
        f"Figure 1. HBA Hierarchical Architecture — {source_tag}  (WIN_SIZE = 10, GAP = 5, Overlap = 5 scans)",
        ha="center", va="center", fontsize=12.0, fontweight="bold", color="#111827",
    )

    # Top row: pipeline stages
    global_in = layers[-1]["n_in"] if layers else 0
    stages = [
        (0.4, 3.05, 2.1, 1.85, "#fee2e2", "#dc2626", "Input GLIM64\nLiDAR Poses", f"KITTI Seq 07\n{layers[0]['n_in']} scans\n(GT-free)"),
        (3.0, 3.05, 3.3, 1.85, "#ede9fe", "#7c3aed", "Bottom-Up Local BA\n(Layers L1..L2)", "WIN_SIZE=10, GAP=5\n50% sliding overlap\nOctree plane BA"),
        (6.8, 3.05, 2.6, 1.85, "#dbeafe", "#2563eb", "Global BA\n(Top Keyframes)", f"{global_in} keyframes\nJoint plane-pose\noptimization"),
        (9.9, 3.05, 2.3, 1.85, "#dcfce7", "#16a34a", "Top-Down\nGTSAM/SE(3) PGO", "Propagate keyframes\nto all scans\nLoop/odom factors"),
        (12.6, 3.05, 1.15, 1.85, "#fef3c7", "#d97706", "L3_HBA\nOutput", f"{layers[0]['n_in']}\nposes\nxyzw"),
    ]
    for x, y, w, h, fc, ec, title, body in stages:
        box = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=9.1, fontweight="bold", color="#111827")
        ax.text(x + w / 2, y + h * 0.29, body, ha="center", va="center", fontsize=7.8, color="#374151")

    for x0, x1 in [(2.55, 2.95), (6.35, 6.75), (9.45, 9.85), (12.25, 12.55)]:
        ax.annotate("", xy=(x1, 3.98), xytext=(x0, 3.98), arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#374151"))

    # Bottom row: actual per-layer scan/keyframe pyramid
    ax.text(7.0, 2.52, "Per-Layer Scan / Keyframe Reduction (KITTI Seq 07)", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#1f2937")
    n_l = len(layers)
    bar_w = min(2.0, 10.6 / max(n_l, 1))
    gap_x = (12.0 - n_l * bar_w) / max(n_l - 1, 1) if n_l > 1 else 0.0
    max_in = max(l["n_in"] for l in layers) if layers else 1
    palette = ["#6d28d9", "#7c3aed", "#8b5cf6", "#2563eb", "#0d9488", "#16a34a"]

    for i, ld in enumerate(layers):
        x = 1.0 + i * (bar_w + gap_x)
        frac = max(0.18, np.log1p(ld["n_in"]) / max(np.log1p(max_in), 1e-9))
        bh = 1.45 * frac
        color = palette[i % len(palette)]
        rect = mpatches.FancyBboxPatch(
            (x, 0.55), bar_w, bh, boxstyle="round,pad=0.03,rounding_size=0.08",
            facecolor=color, edgecolor="white", linewidth=1.2, alpha=0.88,
        )
        ax.add_patch(rect)
        ax.text(x + bar_w / 2, 0.55 + bh / 2, f"{ld['n_in']}\nin", ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")
        lbl_str = str(ld["layer"]) if str(ld["layer"]).startswith("L") else f"Layer {ld['layer']}"
        tail_info = f" (last={ld['last_win_size']})" if ld.get("last_win_size") else ""
        rt_val = ld.get("runtime_s", float("nan"))
        rt_info = f"\n{rt_val:.1f}s" if np.isfinite(rt_val) else ""
        ax.text(x + bar_w / 2, 0.25, f"{lbl_str}\n→ {ld['n_windows']} win/kf{tail_info}{rt_info}", ha="center", va="center", fontsize=7.6, color="#1f2937")
        if i < n_l - 1:
            ax.annotate("", xy=(x + bar_w + gap_x - 0.05, 1.15), xytext=(x + bar_w + 0.05, 1.15),
                        arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#4b5563"))

    # Overlap diagram note
    ax.set_ylim(-0.32, 5.8)
    ax.text(
        7.0, -0.16,
        "Sliding window example: [0..9], [5..14], [10..19], ... (50% overlap; GAP=5 scans).  Zero GT inputs used anywhere in HBA.",
        ha="center", va="center", fontsize=7.8, style="italic", color="#4b5563",
    )
    _save(fig, fig_dir, "fig1_hba_hierarchy_pipeline")


def plot_fig2_seq_trajectories_bev(traces: dict[str, Any], fig_dir: Path) -> None:
    """Figure 2: All 11 KITTI BEV (GT / GLIM / HBA), equal aspect ratio, error legend & inset."""
    bev = traces["seq_bev_traces"]
    methods_present = [m for m in ("L0_GLIM", "L3_HBA") if m in bev["00"]["methods"]]
    fig, axes = plt.subplots(3, 4, figsize=(16.0, 12.2))
    axes_flat = axes.ravel()

    for idx, seq in enumerate(SEQS):
        ax = axes_flat[idx]
        entry = bev[seq]
        gt = np.array(entry["gt_xz"], dtype=np.float64)
        ax.plot(gt[:, 0], gt[:, 1], color="#111827", linewidth=2.0, label="GT", zorder=2)

        max_ate_m = 0.0
        for m in methods_present:
            md = entry["methods"][m]
            xz = np.array(md["xz_umeyama"], dtype=np.float64)
            ls = "--" if m == "L0_GLIM" else "-"
            lw = 1.45 if m == "L0_GLIM" else 1.5
            ax.plot(xz[:, 0], xz[:, 1], color=MCOLORS[m], linestyle=ls, linewidth=lw,
                    label=f"{'GLIM' if m == 'L0_GLIM' else 'HBA'} ({md['ate_t_rmse_m']:.2f} m)", zorder=3 if m == "L3_HBA" else 2)
            max_ate_m = max(max_ate_m, float(md["ate_t_rmse_m"]))

        ax.scatter([gt[0, 0]], [gt[0, 1]], s=28, color="#16a34a", zorder=5, edgecolors="white", linewidths=0.5)
        ax.set_aspect("equal", adjustable="datalim")
        deg_tag = " *" if entry["methods"]["L0_GLIM"]["is_degenerate"] else ""
        ax.set_title(f"Seq {seq}{deg_tag}  ({entry['gt_path_len_m']:.0f} m, n={entry['n_common_frames']})", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("World X (m)", fontsize=7.5)
        ax.set_ylabel("World Z (m)", fontsize=7.5)
        ax.grid(True, alpha=0.22)
        ax.tick_params(labelsize=7.5)
        ax.legend(fontsize=7.2, frameon=True, loc="best", framealpha=0.88)

        # Zoomed inset where trajectory span is large relative to error
        span = max(float(np.ptp(gt[:, 0])), float(np.ptp(gt[:, 1])), 1.0)
        if max_ate_m / span < 0.025 and len(gt) > 10:
            ci = int(len(gt) * 0.65)
            cx, cz = gt[ci, 0], gt[ci, 1]
            half_r = max(span * 0.06, max_ate_m * 4.5, 4.0)
            ins = ax.inset_axes([0.04, 0.04, 0.34, 0.34])
            ins.plot(gt[:, 0], gt[:, 1], color="#111827", linewidth=1.6)
            for m in methods_present:
                xz = np.array(entry["methods"][m]["xz_umeyama"], dtype=np.float64)
                ins.plot(xz[:, 0], xz[:, 1], color=MCOLORS[m], linestyle="--" if m == "L0_GLIM" else "-", linewidth=1.2)
            ins.set_xlim(cx - half_r, cx + half_r)
            ins.set_ylim(cz - half_r, cz + half_r)
            ins.set_xticks([]); ins.set_yticks([])
            ins.set_facecolor("#f9fafb")
            for sp in ins.spines.values():
                sp.set_edgecolor("#6b7280"); sp.set_linewidth(0.8)

    # 12th panel: summary legend & notes
    ax_info = axes_flat[11]
    ax_info.axis("off")
    lines = [
        "BEV Comparison Summary",
        "──────────────────────────",
        "Alignment: Rigid SE(3) Umeyama",
        "           (scale = 1, det(R) = +1)",
        "Axes: KITTI GT BEV X vs Z (equal)",
        "* = straight-line degenerate",
        "    position SVD (s2/s1 < 0.05)",
        "Insets: zoomed where ATE/span < 2.5%",
        "",
        "Green dot = start frame",
        "Black line = KITTI GT LiDAR",
        "Red dashed = L0 GLIM64",
    ]
    if "L3_HBA" in methods_present:
        lines.append("Purple solid = L3 HBA")
    else:
        lines.append("(Baseline-only preview: no L3_HBA)")
    ax_info.text(0.08, 0.90, "\n".join(lines), va="top", ha="left", fontsize=9.2,
                 family="monospace", color="#1f2937",
                 bbox=dict(boxstyle="round,pad=0.6", facecolor="#f3f4f6", edgecolor="#d1d5db"))

    fig.suptitle("Figure 2. All-11 KITTI BEV Trajectories (Rigid SE(3) Umeyama, scale = 1, Equal Aspect Ratio)", fontsize=13.0, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    _save(fig, fig_dir, "fig2_seq_trajectories_bev")


def plot_fig3_multilag_rpe(out_dir: Path, fig_dir: Path) -> None:
    """Figure 3: Multi-lag RPE (T & R separated) across lag=1,2,5,10,20,40,80."""
    seq_rpe = _read_csv(out_dir / "trajectory_rpe_per_lag.csv")
    win_rpe = _read_csv(out_dir / "window_trajectory_quality.csv")
    lags = list(SEQ_RPE_LAGS)
    seq_methods = sorted({r["method"] for r in seq_rpe})
    win_lags = (2, 10, 40)
    win_methods = [m for m in ("L1_BALM_LOCAL", "L2_BALM_PGO") if any(r["method"] == m for r in win_rpe)]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.0), sharex=True)
    xs = np.arange(len(lags))
    win_xs = [lags.index(l) for l in win_lags]

    panels = [
        (0, 0, "rpe_t_med_cm", "Translation RPE — Seq Median (cm)", "Translation RPE Median (cm)"),
        (0, 1, "rpe_t_rmse_cm", "Translation RPE — Seq Mean of RMSE (cm)", "Translation RPE RMSE (cm)"),
        (1, 0, "rpe_r_med_deg", "Rotation RPE — Seq Median (deg)", "Rotation RPE Median (deg)"),
        (1, 1, "rpe_r_rmse_deg", "Rotation RPE — Seq Mean of RMSE (deg)", "Rotation RPE RMSE (deg)"),
    ]

    for r_i, c_i, col_key, title, ylabel in panels:
        ax = axes[r_i, c_i]
        # Sequence-level lines (GLIM / HBA)
        for m in seq_methods:
            ys = []
            for lg in lags:
                vals = [float(r[col_key]) for r in seq_rpe if r["method"] == m and int(r["lag_frames"]) == lg and np.isfinite(float(r[col_key]))]
                ys.append(float(np.mean(vals)) if vals else float("nan"))
            ax.plot(xs, ys, marker=MMARKERS[m], linewidth=2.1, markersize=6.5,
                    color=MCOLORS[m], label=f"{MLABELS[m]} (seq-level, n=11)")

        # Window-support BALM2 / PGO clearly separated with dotted line & hollow markers
        for m in win_methods:
            if "med" in col_key:
                wk = col_key.replace("rpe_t_med_cm", "rpe{lg}_t_med_cm").replace("rpe_r_med_deg", "rpe{lg}_r_med_deg")
            else:
                wk = col_key.replace("rpe_t_rmse_cm", "rpe{lg}_t_rmse_cm").replace("rpe_r_rmse_deg", "rpe{lg}_r_rmse_deg")
            ys_w = []
            for lg in win_lags:
                key_l = wk.format(lg=lg)
                seq_vals = []
                for s in SEQS:
                    sv = [float(r[key_l]) for r in win_rpe if r["seq"] == s and r["method"] == m and np.isfinite(float(r[key_l]))]
                    if sv:
                        seq_vals.append(float(np.mean(sv)))
                ys_w.append(float(np.mean(seq_vals)) if seq_vals else float("nan"))
            ax.plot(win_xs, ys_w, marker=MMARKERS[m], linestyle=":", linewidth=1.7, markersize=6.0,
                    markerfacecolor="white", markeredgewidth=1.6, color=MCOLORS[m],
                    label=f"{MLABELS[m]} (win-support only)")

        ax.set_yscale("log")
        ax.set_xticks(xs); ax.set_xticklabels([str(l) for l in lags])
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.grid(True, which="both", alpha=0.22)
        if r_i == 1:
            ax.set_xlabel("Original KITTI Frame ID Lag (frames; ~0.10 s/frame)")
        ax.legend(fontsize=7.3, frameon=True, loc="upper left")

    fig.suptitle(
        "Figure 3. Multi-Lag RPE by Original Frame ID Difference (Solid = Full-Seq Support; Dotted Hollow = W2 Window Support Only)",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    _save(fig, fig_dir, "fig3_multilag_rpe")


def plot_fig4_window_ate_anchor(out_dir: Path, fig_dir: Path) -> None:
    """Figure 4: L0/L1/L2/L3 Window ATE & Anchor-relative T/R (median + full tail/outliers, log scale)."""
    rows = _read_csv(out_dir / "window_trajectory_quality.csv")
    methods = [m for m in ("L0_GLIM", "L1_BALM_LOCAL", "L2_BALM_PGO", "L3_HBA") if any(r["method"] == m for r in rows)]
    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.4))
    metrics = [
        ("ate_t_rmse_cm", "Window SE(3) ATE_t RMSE (cm)", "Window ATE_t RMSE (n=395, log)"),
        ("anc_t_rmse_cm", "Anchor-Relative Trans. RMSE (cm)", "Anchor-Relative T RMSE (n=395, log)"),
        ("anc_r_rmse_deg", "Anchor-Relative Rot. RMSE (deg)", "Anchor-Relative R RMSE (n=395, log)"),
    ]

    for ax, (mk, ylabel, title) in zip(axes, metrics):
        data = [np.array([float(r[mk]) for r in rows if r["method"] == m], dtype=np.float64) for m in methods]
        pos = np.arange(len(methods))

        # Boxplot without hiding fliers
        bp = ax.boxplot(
            data, positions=pos, widths=0.44, showfliers=False,
            patch_artist=True, medianprops=dict(color="#111827", linewidth=2.0),
            whiskerprops=dict(color="#4b5563", linewidth=1.2),
            capprops=dict(color="#4b5563", linewidth=1.2),
        )
        for patch, m in zip(bp["boxes"], methods):
            patch.set_facecolor(MCOLORS[m]); patch.set_alpha(0.32); patch.set_edgecolor(MCOLORS[m]); patch.set_linewidth(1.5)

        # Jittered strip of ALL points including extreme outliers
        for i, (arr, m) in enumerate(zip(data, methods)):
            jitter = rng.uniform(-0.14, 0.14, size=len(arr))
            ax.scatter(i + jitter, np.maximum(arr, 1e-3), s=9, alpha=0.42, color=MCOLORS[m], edgecolors="none")
            med = float(np.median(arr))
            p95 = float(np.percentile(arr, 95))
            mx = float(np.max(arr))
            ax.scatter([i], [p95], s=36, marker="_", color="#111827", linewidths=2.2, zorder=5)
            unit = "cm" if "cm" in mk else "°"
            ax.text(
                i, mx * 1.18,
                f"med={med:.2f}\np95={p95:.2f}\nmax={mx:.1f}{unit}",
                ha="center", va="bottom", fontsize=6.9, color="#1f2937",
            )

        ax.set_yscale("log")
        ymin = min(float(np.min(a[a > 0])) for a in data) * 0.65
        ymax = max(float(np.max(a)) for a in data) * 3.8
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(pos)
        ax.set_xticklabels([MLABELS[m].replace(" ", "\n") for m in methods], fontsize=8.4)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.grid(True, which="both", axis="y", alpha=0.22)

    fig.suptitle(
        "Figure 4. Window-Level ATE & Anchor-Relative Error Across All 395 W2 Windows (Log Scale — Full Tail & Outliers Shown)",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    _save(fig, fig_dir, "fig4_window_ate_anchor")


def plot_fig5_seq01_02_slip_study(traces: dict[str, Any], fig_dir: Path) -> None:
    """Figure 5: Seq 01 s0 w7/w8 and Seq 02 s9 w1 trajectory + signed longitudinal error."""
    wtraces = traces["window_traces"]
    keys = [k for k in ("seq01_s0_w7", "seq01_s0_w8", "seq02_s9_w1") if k in wtraces]
    if not keys:
        print("  [SKIP] fig5: no window traces found")
        return

    fig, axes = plt.subplots(2, len(keys), figsize=(5.2 * len(keys), 8.2))
    if len(keys) == 1:
        axes = axes.reshape(2, 1)

    for ci, key in enumerate(keys):
        wt = wtraces[key]
        fids = np.array(wt["frame_ids"])
        gt_xz = np.array(wt["gt_xz"], dtype=np.float64)
        title_base = f"Seq {wt['seq']} s{wt['seg_id']} w{wt['win_id']}  [{wt['w_start']},{wt['w_stop']})"

        # Top: first-frame aligned BEV (X-Z) trajectory
        ax_t = axes[0, ci]
        ax_t.plot(gt_xz[:, 0], gt_xz[:, 1], color="#111827", linewidth=2.2, label="GT")
        for m in ("L0_GLIM", "L1_BALM_LOCAL", "L2_BALM_PGO", "L3_HBA"):
            if m not in wt["methods"]:
                continue
            xz = np.array(wt["methods"][m]["ff_xz"], dtype=np.float64)
            ls = "--" if m == "L0_GLIM" else ("-." if m == "L1_BALM_LOCAL" else "-")
            ax_t.plot(xz[:, 0], xz[:, 1], color=MCOLORS[m], linestyle=ls, linewidth=1.6,
                      label=f"{MLABELS[m]} ({wt['methods'][m]['ate_t_rmse_cm']:.1f} cm)")
        ax_t.scatter([gt_xz[0, 0]], [gt_xz[0, 1]], s=36, color="#16a34a", zorder=5)
        ax_t.set_aspect("equal", adjustable="datalim")
        ax_t.set_title(f"{title_base}\nFirst-Frame Aligned BEV (X–Z)", fontsize=9.8, fontweight="bold")
        ax_t.set_xlabel("World X (m)"); ax_t.set_ylabel("World Z (m)")
        ax_t.grid(True, alpha=0.22)
        ax_t.legend(fontsize=7.2, frameon=True, loc="best")

        # Bottom: signed longitudinal error vs frame ID
        ax_b = axes[1, ci]
        ax_b.axhline(0.0, color="#111827", linewidth=1.0, linestyle=":")
        for m in ("L0_GLIM", "L1_BALM_LOCAL", "L2_BALM_PGO", "L3_HBA"):
            if m not in wt["methods"]:
                continue
            le = np.array(wt["methods"][m]["signed_long_err_m"], dtype=np.float64)
            ls = "--" if m == "L0_GLIM" else ("-." if m == "L1_BALM_LOCAL" else "-")
            ax_b.plot(fids, le, color=MCOLORS[m], linestyle=ls, linewidth=1.7,
                      marker=MMARKERS[m], markersize=3.0, label=f"{MLABELS[m]} (max={np.max(np.abs(le)):.2f} m)")
        ax_b.axvline(wt["anchor_frame"], color="#6b7280", linestyle="--", linewidth=0.9, label=f"anchor={wt['anchor_frame']}")
        ax_b.set_xlabel("KITTI Frame ID")
        ax_b.set_ylabel("Signed Longitudinal Error (m)")
        ax_b.set_title(f"{title_base}\nSigned Forward Error (E_0i[:3,3]_x)", fontsize=9.5, fontweight="bold")
        ax_b.grid(True, alpha=0.22)
        ax_b.legend(fontsize=7.0, frameon=True, loc="best")

    fig.suptitle("Figure 5. Severe Slip Case Study — Seq 01 s0 w7/w8 & Seq 02 s9 w1", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, fig_dir, "fig5_seq01_02_slip_study")


def plot_fig6_paired_improvement(out_dir: Path, fig_dir: Path) -> None:
    """Figure 6: Per-sequence paired deltas (ATE, RPE@10, Anchor T, Anchor R) colored imp vs deg."""
    rows = _read_csv(out_dir / "window_trajectory_quality.csv")
    has_l3 = any(r["method"] == "L3_HBA" for r in rows)
    ma, mb = ("L3_HBA", "L0_GLIM") if has_l3 else ("L2_BALM_PGO", "L0_GLIM")
    pair_label = "L3_HBA − L0_GLIM" if has_l3 else "L2_BALM_PGO − L0_GLIM (baseline-only preview)"

    metrics = [
        ("ate_t_rmse_cm", "Δ Window ATE_t Mean (cm)"),
        ("rpe10_t_rmse_cm", "Δ Window RPE@10 T Mean (cm)"),
        ("anc_t_rmse_cm", "Δ Anchor-Rel T Mean (cm)"),
        ("anc_r_rmse_deg", "Δ Anchor-Rel R Mean (deg)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.2))
    x = np.arange(len(SEQS))

    for ax, (mk, ylabel) in zip(axes.ravel(), metrics):
        deltas = []
        for s in SEQS:
            va = np.mean([float(r[mk]) for r in rows if r["seq"] == s and r["method"] == ma])
            vb = np.mean([float(r[mk]) for r in rows if r["seq"] == s and r["method"] == mb])
            deltas.append(va - vb)
        da = np.array(deltas, dtype=np.float64)
        colors = ["#0d9488" if d < -1e-12 else ("#dc2626" if d > 1e-12 else "#9ca3af") for d in da]
        ax.bar(x, da, color=colors, edgecolor="white", linewidth=0.7, width=0.68)
        ax.axhline(0.0, color="#111827", linewidth=1.1)

        n_imp = int(np.sum(da < -1e-12))
        n_deg = int(np.sum(da > 1e-12))
        ax.set_xticks(x); ax.set_xticklabels(SEQS)
        ax.set_xlabel("KITTI Sequence")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel}\n(Improved: {n_imp}/11  |  Degraded: {n_deg}/11  |  Mean Δ={np.mean(da):+.3f})", fontsize=9.8, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.25)

    p_imp = mpatches.Patch(color="#0d9488", label="Improvement (Δ < 0, lower error)")
    p_deg = mpatches.Patch(color="#dc2626", label="Degradation (Δ > 0, higher error)")
    fig.legend(handles=[p_imp, p_deg], loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.965), fontsize=9.0)
    fig.suptitle(f"Figure 6. Per-Sequence Paired Improvement: {pair_label} (n = 11 Independent Sequences)", fontsize=12.4, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, fig_dir, "fig6_paired_improvement")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EXP-105A figures (300-dpi PNG + PDF)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--trace-path", type=Path, default=DEFAULT_TRACE_PATH)
    args = parser.parse_args()

    out_dir = args.out_dir
    fig_dir = out_dir / "figures"
    traces = json.loads(args.trace_path.read_text(encoding="utf-8"))

    print(f"[EXP-105A] Generating 6 figures under {fig_dir} (mode={traces.get('mode')})...")
    plot_fig1_hierarchy_pipeline(out_dir, fig_dir)
    plot_fig2_seq_trajectories_bev(traces, fig_dir)
    plot_fig3_multilag_rpe(out_dir, fig_dir)
    plot_fig4_window_ate_anchor(out_dir, fig_dir)
    plot_fig5_seq01_02_slip_study(traces, fig_dir)
    plot_fig6_paired_improvement(out_dir, fig_dir)
    print("[EXP-105A] All 6 figures generated.")


if __name__ == "__main__":
    main()
