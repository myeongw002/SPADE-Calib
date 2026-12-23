#!/usr/bin/env python3
"""Generate ONLY the 3 required SPADE-EXP-098 figures (PNG + PDF):
  1. fig1_dt_mode_all11.{png,pdf} — KITTI 00-10 A0, A1, A2 final T & R comparison
  2. fig2_seq04_r0_r3_trace.{png,pdf} — Seq 04 R0-R3 stage-wise tx, ty, tz & rotation error
  3. fig3_seq04_coupling_fixed_vs_rematch.{png,pdf} — Seq 04 Fixed vs Rematch & coupling prediction
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results/dt_decoupling_rotation_coupling_20261223"
FIG_DIR = OUT_DIR / "figures"


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def _save(fig, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=180)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def plot_fig1() -> None:
    rows = _read_csv(OUT_DIR / "dt_mode_ablation_per_seq.csv")
    by = {(r["condition"], r["seq"]): r for r in rows}
    seqs = [f"{i:02d}" for i in range(11)]
    colors = {"A0": "#d62728", "A1": "#ff7f0e", "A2": "#1f77b4"}
    labels = {"A0": "A0: Legacy D0 + Auto (15.27 cm)", "A1": "A1: D1 + Auto (6.76 cm)", "A2": "A2: D1 + Always 6-DoF (4.75 cm)"}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.0, 7.6), sharex=True)
    x = np.arange(len(seqs))
    w = 0.26

    for mi, m in enumerate(("A0", "A1", "A2")):
        tvals = [float(by[(m, s)]["dt_t_cm"]) for s in seqs]
        rvals = [float(by[(m, s)]["dt_r_deg"]) for s in seqs]
        off = (mi - 1) * w
        ax1.bar(x + off, tvals, width=w, color=colors[m], label=labels[m], alpha=0.88)
        ax2.bar(x + off, rvals, width=w, color=colors[m], label=m, alpha=0.88)
        for bi, (s, v) in enumerate(zip(seqs, tvals)):
            if s in ("01", "04"):
                ax1.text(bi + off, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
        for bi, (s, v) in enumerate(zip(seqs, rvals)):
            if s in ("01", "04"):
                ax2.text(bi + off, v + 0.008, f"{v:.2f}°", ha="center", va="bottom", fontsize=6.8, rotation=90)

    ax1.axhline(5.0, color="#2ca02c", ls="--", lw=0.9, alpha=0.7, label="5 cm target")
    ax1.axhline(10.0, color="#777", ls=":", lw=0.9, alpha=0.7, label="10 cm")
    ax1.set_ylim(0, 145)
    ax1.set_ylabel("Final DT Trans Error (cm)", fontsize=10.5)
    ax1.set_title("Final DT Translation Error (A1 vs A2 differs ONLY on Seq 01*)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.6, loc="upper right")

    ax2.axhline(0.20, color="#2ca02c", ls="--", lw=0.9, alpha=0.7, label="0.20°")
    ax2.set_ylim(0, 0.46)
    ax2.set_ylabel("Final DT Rot Error (deg)", fontsize=10.5)
    ax2.set_title("Final DT Rotation Error (Seq 01: 0.230° → 0.297° trade-off)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s}*" if s == "01" else s for s in seqs], fontsize=9.8)
    ax2.set_xlabel("KITTI Odometry Sequence (* = mode changed A1 rfixed → A2 6dof)", fontsize=10.2)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.6, loc="upper right")

    fig.suptitle("Figure 1 (EXP-098): KITTI 00–10 DT Mode Decoupling Comparison (A0, A1, A2)",
                 fontsize=12.4, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, "fig1_dt_mode_all11")


def plot_fig2() -> None:
    rows = _read_csv(OUT_DIR / "seq04_iteration_trace.csv")
    conds = ["R0", "R1", "R2", "R3"]
    clrs = {"R0": "#d62728", "R1": "#2ca02c", "R2": "#1f77b4", "R3": "#9467bd"}
    mkrs = {"R0": "o", "R1": "s", "R2": "^", "R3": "D"}
    lbls = {
        "R0": "R0: HE R + Trans Coarse",
        "R1": "R1: Oracle R_GT + Trans Coarse",
        "R2": "R2: RotOnly + Trans Coarse",
        "R3": "R3: 6-DoF Joint Coarse",
    }

    # Build unified stage axis (include RotOnly slot for R2)
    stage_order = ["Initial", "RotOnly", "Coarse_it0", "Coarse_it1", "Coarse_it2", "Fine_it3", "Fine_it4", "Fine_it5", "Final_DT"]
    x_labels = ["Init", "Rot", "C0", "C1", "C2", "F3", "F4", "F5", "DT"]
    cond_col = "cond" if "cond" in rows[0] else "condition"
    tx_col = "tx_err_cm" if "tx_err_cm" in rows[0] else "tx_cm"
    ty_col = "ty_err_cm" if "ty_err_cm" in rows[0] else "ty_cm"
    tz_col = "tz_err_cm" if "tz_err_cm" in rows[0] else "tz_cm"

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), sharex=True)
    panels = [
        (axes[0, 0], tx_col, "Signed tx Error (cm) — Camera X", "Camera X (tx_err)"),
        (axes[0, 1], ty_col, "Signed ty Error (cm) — Camera Y", "Camera Y (ty_err)"),
        (axes[1, 0], tz_col, "Signed tz Error (cm) — Camera Z", "Camera Z (tz_err — Trapped ≈ -39 cm!)"),
        (axes[1, 1], "r_deg", "Rotation Geodesic Error (deg)", "Rotation Error (deg)"),
    ]
    for ax, col, ylabel, title in panels:
        ax.axvline(2.0 - 0.5, color="#888", ls="--", lw=0.8, alpha=0.5)
        ax.axvline(5.0 - 0.5, color="#555", ls="--", lw=0.9, alpha=0.6)
        ax.axvline(8.0 - 0.5, color="#222", ls=":", lw=1.0, alpha=0.7)
        ax.axhline(0.0, color="#aaa", lw=0.7)
        for c in conds:
            crows = [r for r in rows if r[cond_col] == c]
            rmap = {r["stage"]: r for r in crows}
            xs, ys = [], []
            for xi, st in enumerate(stage_order):
                if st in rmap:
                    xs.append(xi)
                    ys.append(float(rmap[st][col]))
            ax.plot(xs, ys, marker=mkrs[c], color=clrs[c], lw=1.8, ms=4.8, label=lbls[c])
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.set_xticks(range(len(x_labels)))
        ax.set_xticklabels(x_labels, fontsize=9)
    axes[0, 0].legend(fontsize=8.0, loc="best")

    fig.suptitle("Figure 2 (EXP-098): Seq 04 R0–R3 Stage-wise Translation & Rotation — Oracle R_GT Still Falls into -38.9 cm Z Basin",
                 fontsize=12.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, "fig2_seq04_r0_r3_trace")


def plot_fig3() -> None:
    frows = _read_csv(OUT_DIR / "seq04_fixed_vs_rematch.csv")
    prows = _read_csv(OUT_DIR / "rotation_coupling_prediction.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Left panel: Fixed vs Rematch Coarse_it0 dtz (cm) & Final L2 (cm)
    labels_f = [f"{r['case']}\n({r['rot_source']})" if "rot_source" in r else f"{r.get('case','')}\n{r.get('rotation','')}" for r in frows]
    dtz_vals = [float(r.get("dtz_cm", r.get("dtz", 0.0))) for r in frows]
    dtx_vals = [float(r.get("dtx_cm", r.get("dtx", 0.0))) for r in frows]
    l2_vals = [float(r.get("final_l2_cm", r.get("final_l2", 0.0))) for r in frows]

    xf = np.arange(len(frows))
    wf = 0.28
    ax1.axhline(0.0, color="#888", lw=0.8)
    b1 = ax1.bar(xf - wf, dtx_vals, width=wf, color="#2ca02c", label="Δtx step (cm)")
    b2 = ax1.bar(xf, dtz_vals, width=wf, color="#d62728", label="Δtz step (cm)")
    b3 = ax1.bar(xf + wf, l2_vals, width=wf, color="#1f77b4", label="Post-C0 L2 err (cm)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + (1.5 if h >= 0 else -1.8),
                     f"{h:.1f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.3)
    ax1.set_xticks(xf)
    ax1.set_xticklabels(labels_f, fontsize=8.8)
    ax1.set_ylabel("Translation Step / Error (cm)", fontsize=10)
    ax1.set_title("Seq 04 Coarse_it0: Fixed vs Rematch (HE vs GT Rot)", fontsize=10.6, fontweight="bold")
    ax1.set_ylim(-68, 56)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.0, loc="upper left", ncol=3)

    # Right panel: Z-axis Coupling Prediction Breakdown (exact values from rotation_coupling_prediction.csv)
    q_col = "item"
    z_col = "z_cm"
    pmap = {r[q_col]: float(r[z_col]) for r in prows if r.get(z_col, "") != ""}

    items = [
        ("Pred Total\n(-H_tt⁻¹H_tRδθ)", pmap["delta_t_pred_coupling"], "#9467bd"),
        ("Ground\nContrib", pmap["delta_t_pred_gnd"], "#2ca02c"),
        ("Wall_X\nContrib", pmap["delta_t_pred_wx"], "#d62728"),
        ("Wall_Y\nContrib", pmap["delta_t_pred_wy"], "#1f77b4"),
        ("Actual Shift\n(R1_F − R0)", pmap["actual_shift_R1_fixed_minus_R0"], "#111111"),
        ("Actual Shift\n(R1_M − R0)", pmap["actual_shift_R1_rematch_minus_R0"], "#555555"),
        ("IRLS Weight\nShift (Z)", pmap["diff_weight_shift_and_IRLS"], "#ff7f0e"),
    ]
    xp = np.arange(len(items))
    vals = [x[1] for x in items]
    bars = ax2.bar(xp, vals, width=0.58, color=[x[2] for x in items], alpha=0.88)
    ax2.axhline(0.0, color="#888", lw=0.8)
    for bar, v in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + (0.45 if v >= 0 else -0.45),
                 f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([x[0] for x in items], fontsize=7.7)
    ax2.set_ylabel("Camera Z Shift (cm)", fontsize=10)
    ax2.set_title("Linearized Coupling vs Actual Shift (Z-axis, Coarse_it0)", fontsize=10.6, fontweight="bold")
    ax2.set_ylim(-12.5, 13.0)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 3 (EXP-098): Seq 04 Coupling — Rotation Explains +3.2 cm (5.7%); Wall_X Bias Drives -53.2 cm",
                 fontsize=12.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, "fig3_seq04_coupling_fixed_vs_rematch")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1()
    plot_fig2()
    plot_fig3()
    print("Saved 3 PNG+PDF figure pairs to", FIG_DIR)


if __name__ == "__main__":
    main()
