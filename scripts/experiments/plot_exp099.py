#!/usr/bin/env python3
"""Generate ONLY the 3 required SPADE-EXP-099 figures (PNG + PDF).

Figures:
  1. fig1_seq04_wallx_correspondences.{png,pdf}
     - BEV overview + zoomed Cluster 0 cross-section (BALM2 plane, GT/GLIM raw scan27, P0, P2)
     - Actual KITTI Seq 04 Camera2 RGB overlays (f=27 top observer, f=31 showing Cluster 0 & 1)
  2. fig2_depth_triang_vs_gt_residual.{png,pdf}
     - Seq 04 vs Seq 06: Depth, Triangulation Angle, Hull Distance vs signed & abs r_GT
  3. fig3_retriangulation_p0_p1_p2.{png,pdf}
     - Paired P0/P1/P2 residuals, algebraic decomposition, and dt_z update impact
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3

CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp099_cache"
)
OUT_DIR = ROOT / "results/wallx_structural_bias_20261223"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "pdf.fonttype": 42,
})


def _load_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def _project(pts_c: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = pts_c[:, 2]
    ok = z > 0.5
    uv = np.full((len(pts_c), 2), np.nan, dtype=np.float64)
    uv[ok, 0] = K[0, 0] * (pts_c[ok, 0] / z[ok]) + K[0, 2]
    uv[ok, 1] = K[1, 1] * (pts_c[ok, 1] / z[ok]) + K[1, 2]
    return uv, ok


def plot_fig1(npz04, rows_a04: list[dict], rows_b04: list[dict]) -> None:
    K = npz04["K"]
    X_gt = npz04["gt_T_C2_L"]
    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]
    T_W_C2 = npz04["gt_T_W_C2"]
    T_W_L_gt = np.einsum("nij,jk->nik", T_W_C2, X_gt)
    T_glim = load_glim_se3(Path(G64_PATTERN.format(seq="04")).expanduser().resolve())
    anc = 65

    wx_mask = npz04["corr_G_id"] == 1
    P0_c = npz04["corr_P_c"][wx_mask]  # anchor 65 camera frame
    C_p = npz04["corr_C_p"][wx_mask]   # anchor 65 LiDAR frame
    N_p = npz04["corr_N_p"][wx_mask].copy()
    for i in range(len(N_p)):
        if (R_gt @ N_p[i])[2] < 0:
            N_p[i] = -N_p[i]
    plns = npz04["corr_pln_local_idx"][wx_mask]
    pids = npz04["corr_sfm_pid"][wx_mask]
    r_p0 = np.array([float(r["r_p0"]) for r in rows_b04])
    r_p2 = np.array([float(r["r_p2"]) for r in rows_b04])

    # Reconstruct P2 in anchor 65 camera frame by re-triangulating? Wait — P2 is in CSV or shift along N_p!
    # We stored p2_x, p2_y, p2_z? Let's check exact columns; else use exact triangulation!
    from exp099_geometry import triangulate_multiview_dlt_and_refine
    obs_pid = npz04["obs_pid"]
    obs_fid = npz04["obs_fid"]
    obs_u = npz04["obs_u"]
    obs_v = npz04["obs_v"]
    gt_R_cw = npz04["gt_R_cw"]
    gt_t_cw = npz04["gt_t_cw"]

    P2_c = np.zeros_like(P0_c)
    for i, pid in enumerate(pids):
        sel = obs_pid == pid
        fids = obs_fid[sel]
        uv = np.column_stack([obs_u[sel], obs_v[sel]])
        tri = triangulate_multiview_dlt_and_refine(K, gt_R_cw[fids], gt_t_cw[fids], uv)
        P2_c[i] = gt_R_cw[anc] @ tri["X_w"] + gt_t_cw[anc]

    # Convert P0, P2 to anchor=65 LiDAR frame using X_gt
    P0_L = (P0_c - t_gt[None, :]) @ R_gt
    P2_L = (P2_c - t_gt[None, :]) @ R_gt
    # Project P0_L onto plane for correspondence lines
    proj_P0_L = P0_L - (np.einsum("ij,ij->i", P0_L - C_p, N_p)[:, None]) * N_p

    # Load raw scan 27 for GT vs GLIM comparison in L_65
    lidar_dir = KITTI / "data_odometry_velodyne/sequences/04/velodyne"
    scan27 = np.fromfile(lidar_dir / "000027.bin", dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    T_gt_65_27 = np.linalg.inv(T_W_L_gt[anc]) @ T_W_L_gt[27]
    T_gl_65_27 = np.linalg.inv(T_glim[anc]) @ T_glim[27]
    s27_gt = scan27 @ T_gt_65_27[:3, :3].T + T_gt_65_27[:3, 3]
    s27_gl = scan27 @ T_gl_65_27[:3, :3].T + T_gl_65_27[:3, 3]

    # Plane support points cached for Cluster 0
    cl0_sup = np.vstack([npz04[f"sup_w0_p{p}"] for p in (104, 256, 307, 308, 375)])
    # Filter to near Cluster 0 plane
    cl0_c = np.mean(C_p[plns != 452], axis=0)
    cl0_sup_p = cl0_sup[(np.abs(cl0_sup[:, 0] - cl0_c[0]) < 0.20) & (np.linalg.norm(cl0_sup - cl0_c, axis=1) < 3.5)]
    win_cloud = npz04["win_cloud_w0"]

    fig = plt.figure(figsize=(14.5, 9.2))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0], width_ratios=[1.08, 1.0], hspace=0.30, wspace=0.18)

    # Panel A: BEV overview in Anchor=65 LiDAR frame
    ax_bev = fig.add_subplot(gs[0, 0])
    m_bg = (win_cloud[:, 0] > -35) & (win_cloud[:, 0] < 10) & (win_cloud[:, 1] > -12) & (win_cloud[:, 1] < 32)
    ax_bev.scatter(win_cloud[m_bg, 0], win_cloud[m_bg, 1], s=0.6, c="#b8c0c8", alpha=0.35, rasterized=True, label="BALM2 win0 cloud")
    # Camera trajectory f=0..65 in L_65
    traj_L = np.array([(np.linalg.inv(T_W_L_gt[anc]) @ T_W_L_gt[f])[:3, 3] for f in range(0, 66)])
    ax_bev.plot(traj_L[:36, 0], traj_L[:36, 1], "-", color="#2b8cbe", lw=2.0, label="Obs frames f=0..35")
    ax_bev.plot(traj_L[35:, 0], traj_L[35:, 1], "--", color="#74a9cf", lw=1.5, label="Unobs gap f=35..65")
    ax_bev.scatter([traj_L[27, 0]], [traj_L[27, 1]], s=55, c="#2b8cbe", marker="^", zorder=5, label="f=27 (103/122 obs)")
    ax_bev.scatter([0], [0], s=80, c="black", marker="s", zorder=6, label="Anchor f=65 (origin)")

    is_cl0 = plns != 452
    ax_bev.scatter(cl0_sup_p[::4, 0], cl0_sup_p[::4, 1], s=2.5, c="#fdae61", alpha=0.8, rasterized=True, label="BALM2 Cluster 0 wall")
    ax_bev.scatter(C_p[:, 0], C_p[:, 1], s=42, c="#d95f02", marker="*", zorder=6, label="Plane centroids (6)")
    ax_bev.scatter(P0_L[is_cl0, 0], P0_L[is_cl0, 1], s=14, c="#e41a1c", alpha=0.85, label="P0 orig SfM (122)")
    ax_bev.scatter(P2_L[is_cl0, 0], P2_L[is_cl0, 1], s=14, c="#009e73", alpha=0.85, label="P2 GT Cam2 re-tri")
    ax_bev.scatter(P0_L[~is_cl0, 0], P0_L[~is_cl0, 1], s=32, c="#e41a1c", marker="D", edgecolors="k", lw=0.5, label="Cluster 1 (p452, n=2)")
    # Zoom box
    rect = Rectangle((-26.1, 15.2), 1.6, 4.6, fill=False, edgecolor="k", lw=1.2, ls="--")
    ax_bev.add_patch(rect)
    ax_bev.set_title("(a) Seq 04 Window 0 BEV (Anchor f=65 LiDAR frame)")
    ax_bev.set_xlabel("LiDAR X_L [m] (≈ Camera Z_C)")
    ax_bev.set_ylabel("LiDAR Y_L [m] (≈ −Camera X_C)")
    ax_bev.set_xlim(-32, 6)
    ax_bev.set_ylim(-6, 30)
    ax_bev.grid(True, alpha=0.25)
    ax_bev.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, fontsize=6.4, bbox_to_anchor=(0.01, 0.01))

    # Panel B: Zoomed Cluster 0 X_L vs Y_L cross-section (reveals P0, P2, GLIM, GT!)
    ax_z = fig.add_subplot(gs[0, 1])
    m_s27_gt = (s27_gt[:, 0] > -26.0) & (s27_gt[:, 0] < -24.5) & (s27_gt[:, 1] > 15.5) & (s27_gt[:, 1] < 19.6) & (s27_gt[:, 2] > -1.9) & (s27_gt[:, 2] < 0.6)
    m_s27_gl = (s27_gl[:, 0] > -26.0) & (s27_gl[:, 0] < -24.5) & (s27_gl[:, 1] > 15.5) & (s27_gl[:, 1] < 19.6) & (s27_gl[:, 2] > -1.9) & (s27_gl[:, 2] < 0.6)
    ax_z.scatter(s27_gt[m_s27_gt, 0], s27_gt[m_s27_gt, 1], s=5, c="#1b9e77", alpha=0.45, rasterized=True, label=f"scan27→L65 GT (med={np.median(s27_gt[m_s27_gt,0]):.3f} m)")
    ax_z.scatter(s27_gl[m_s27_gl, 0], s27_gl[m_s27_gl, 1], s=5, c="#7570b3", alpha=0.45, rasterized=True, label=f"scan27→L65 GLIM (med={np.median(s27_gl[m_s27_gl,0]):.3f} m)")
    # Correspondence lines (subset of 40 for clarity)
    for i in np.flatnonzero(is_cl0):
        ax_z.plot([P0_L[i, 0], proj_P0_L[i, 0]], [P0_L[i, 1], proj_P0_L[i, 1]], color="#e41a1c", alpha=0.22, lw=0.7)
        ax_z.plot([P0_L[i, 0], P2_L[i, 0]], [P0_L[i, 1], P2_L[i, 1]], color="#009e73", alpha=0.30, lw=0.7)
    ax_z.scatter(P0_L[is_cl0, 0], P0_L[is_cl0, 1], s=22, c="#e41a1c", edgecolors="white", lw=0.3, zorder=5, label=f"P0 orig SfM (med={np.median(P0_L[is_cl0,0]):.3f} m)")
    ax_z.scatter(P2_L[is_cl0, 0], P2_L[is_cl0, 1], s=22, c="#009e73", marker="^", edgecolors="white", lw=0.3, zorder=5, label=f"P2 GT Cam2 (med={np.median(P2_L[is_cl0,0]):.3f} m)")
    ax_z.axvline(float(np.median(C_p[is_cl0, 0])), color="#d95f02", lw=1.8, ls="-", label=f"BALM2 plane (med={np.median(C_p[is_cl0,0]):.3f} m)")
    ax_z.axvline(float(np.median(s27_gt[m_s27_gt, 0])), color="#1b9e77", lw=1.2, ls="--")
    ax_z.axvline(float(np.median(s27_gl[m_s27_gl, 0])), color="#7570b3", lw=1.2, ls=":")
    # Annotate decomposition gap cleanly above the point cloud (white pill backgrounds)
    y_ann = 19.58
    x_p0, x_p2, x_gt, x_bm = (
        float(np.median(P0_L[is_cl0, 0])),
        float(np.median(P2_L[is_cl0, 0])),
        float(np.median(s27_gt[m_s27_gt, 0])),
        float(np.median(C_p[is_cl0, 0])),
    )
    ax_z.annotate("", xy=(x_p2, y_ann), xytext=(x_p0, y_ann), arrowprops=dict(arrowstyle="<->", color="#009e73", lw=1.4))
    ax_z.text((x_p0 + x_p2) / 2, y_ann + 0.06, f"COLMAP\n+{(x_p2-x_p0)*100:.1f}cm", ha="center", va="bottom", fontsize=6.7, color="#006d4f",
              bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.88, ec="none"))
    ax_z.annotate("", xy=(x_gt, y_ann), xytext=(x_p2, y_ann), arrowprops=dict(arrowstyle="<->", color="#222", lw=1.4))
    ax_z.text((x_p2 + x_gt) / 2, y_ann + 0.06, f"Resid.\n+{(x_gt-x_p2)*100:.1f}cm", ha="center", va="bottom", fontsize=6.7, color="#222",
              bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.88, ec="none"))
    ax_z.annotate("", xy=(x_bm, y_ann - 0.16), xytext=(x_gt, y_ann - 0.16), arrowprops=dict(arrowstyle="<->", color="#7570b3", lw=1.4))
    ax_z.text((x_bm + x_gt) / 2 + 0.04, y_ann - 0.24, f"GLIM\n+{(x_bm-x_gt)*100:.1f}cm", ha="center", va="top", fontsize=6.7, color="#50488e",
              bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.88, ec="none"))
    ax_z.set_title("(b) Zoom: Cluster 0 (120/122 pts, 98.9% of Z-gradient)")
    ax_z.set_xlabel("LiDAR X_L [m] (normal ≈ +1)")
    ax_z.set_ylabel("LiDAR Y_L [m]")
    ax_z.set_xlim(-25.80, -24.90)
    ax_z.set_ylim(15.60, 20.15)
    ax_z.grid(True, alpha=0.25)
    ax_z.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.7)

    # Panel C & D: Actual KITTI Seq 04 Camera2 RGB overlays (f=27 & f=31)
    img_dir = KITTI / "data_odometry_color/sequences/04/image_2"
    for panel_idx, (fid, title_note) in enumerate([
        (27, "(c) Camera2 f=27 (103/122 Wall_X obs — Cluster 0 physical object)"),
        (31, "(d) Camera2 f=31 (88/122 Wall_X obs — Cluster 0 & Cluster 1 p452)"),
    ]):
        ax_im = fig.add_subplot(gs[1, panel_idx])
        im = np.asarray(Image.open(img_dir / f"{fid:06d}.png"))
        ax_im.imshow(im)

        T_cf_canc = np.linalg.inv(T_W_C2[fid]) @ T_W_C2[anc]
        R_fa, t_fa = T_cf_canc[:3, :3], T_cf_canc[:3, 3]
        P0_f = (R_fa @ P0_c.T).T + t_fa
        P2_f = (R_fa @ P2_c.T).T + t_fa
        Cp_c = (R_gt @ C_p.T).T + t_gt
        Cp_f = (R_fa @ Cp_c.T).T + t_fa
        sup_c = (R_gt @ cl0_sup_p.T).T + t_gt
        sup_f = (R_fa @ sup_c.T).T + t_fa

        # Plot raw scan27/31 projection of Cluster 0 wall in translucent orange
        uv_sup, ok_sup = _project(sup_f[::4], K)
        in_im = ok_sup & (uv_sup[:, 0] >= 0) & (uv_sup[:, 0] < im.shape[1]) & (uv_sup[:, 1] >= 0) & (uv_sup[:, 1] < im.shape[0])
        ax_im.scatter(uv_sup[in_im, 0], uv_sup[in_im, 1], s=1.8, c="#fdae61", alpha=0.45, label="BALM2 Cluster 0 wall")

        uv_p0, ok0 = _project(P0_f, K)
        uv_p2, ok2 = _project(P2_f, K)
        uv_cp, okc = _project(Cp_f, K)
        m0 = is_cl0 & ok0 & (uv_p0[:, 0] >= 0) & (uv_p0[:, 0] < im.shape[1]) & (uv_p0[:, 1] >= 0) & (uv_p0[:, 1] < im.shape[0])
        m2 = is_cl0 & ok2 & (uv_p2[:, 0] >= 0) & (uv_p2[:, 0] < im.shape[1]) & (uv_p2[:, 1] >= 0) & (uv_p2[:, 1] < im.shape[0])
        ax_im.scatter(uv_p0[m0, 0], uv_p0[m0, 1], s=16, c="#e41a1c", edgecolors="white", lw=0.3, label="P0 SfM (Cl0)")
        ax_im.scatter(uv_p2[m2, 0], uv_p2[m2, 1], s=16, c="#00e5a8", marker="^", edgecolors="k", lw=0.3, label="P2 GT re-tri (Cl0)")
        # Cluster 1 (p452)
        m1 = (~is_cl0) & ok0 & (uv_p0[:, 0] >= 0) & (uv_p0[:, 0] < im.shape[1])
        if np.any(m1):
            ax_im.scatter(uv_p0[m1, 0], uv_p0[m1, 1], s=48, c="magenta", marker="D", edgecolors="white", lw=0.6, label="Cluster 1 (p452)")
        # Unique plane centroids (offset label cleanly to avoid overlap)
        uniq_pl = np.unique(plns)
        for pl in uniq_pl:
            ii = int(np.flatnonzero(plns == pl)[0])
            if okc[ii] and 0 <= uv_cp[ii, 0] < im.shape[1] and 0 <= uv_cp[ii, 1] < im.shape[0]:
                ax_im.scatter([uv_cp[ii, 0]], [uv_cp[ii, 1]], s=58, c="yellow", marker="*", edgecolors="k", lw=0.5, zorder=6)
                if pl in (256, 375, 452):
                    dx = 10 if pl != 375 else -12
                    dy = -8 if pl != 375 else 14
                    ax_im.text(uv_cp[ii, 0] + dx, uv_cp[ii, 1] + dy, f"p{pl}", color="yellow", fontsize=6.2, fontweight="bold",
                               bbox=dict(boxstyle="round,pad=0.10", fc="black", alpha=0.65, lw=0))

        # Tight crop around the Wall_X ROI on f=27
        if fid == 27:
            x_min, x_max = max(0, np.nanmin(uv_p2[m2, 0]) - 25), min(im.shape[1], np.nanmax(uv_p2[m2, 0]) + 25)
            y_min, y_max = max(0, np.nanmin(uv_p2[m2, 1]) - 25), min(im.shape[0], np.nanmax(uv_p2[m2, 1]) + 25)
            ax_im.add_patch(Rectangle((x_min, y_min), x_max - x_min, y_max - y_min, fill=False, edgecolor="yellow", lw=1.2, ls="--"))
            # Add inset showing high-res physical object (NO orange wash so texture/wall/windows are crystal clear!)
            axins = ax_im.inset_axes([0.55, 0.44, 0.43, 0.52])
            axins.imshow(im)
            axins.scatter(uv_p0[m0, 0], uv_p0[m0, 1], s=18, c="#e41a1c", edgecolors="white", lw=0.3, alpha=0.9)
            axins.scatter(uv_p2[m2, 0], uv_p2[m2, 1], s=18, c="#00e5a8", marker="^", edgecolors="k", lw=0.3, alpha=0.9)
            axins.set_xlim(x_min, x_max)
            axins.set_ylim(y_max, y_min)
            axins.set_xticks([])
            axins.set_yticks([])
            axins.set_title("Zoom (no LiDAR wash)", fontsize=6.5, color="yellow", backgroundcolor="black", pad=2)
            for sp in axins.spines.values():
                sp.set_edgecolor("yellow")
                sp.set_linewidth(1.5)
        ax_im.set_xlim(0, im.shape[1])
        ax_im.set_ylim(im.shape[0], 0)
        ax_im.set_title(title_note)
        ax_im.set_xlabel("u [px]")
        ax_im.set_ylabel("v [px]")
        ax_im.legend(loc="lower left", fontsize=6.5, frameon=True, framealpha=0.85)

    fig.suptitle("SPADE-EXP-099 Fig. 1 — KITTI Seq 04 Wall_X Correspondences, BALM2 Plane & Camera2 Physical Objects", fontsize=11.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig1_seq04_wallx_correspondences.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_seq04_wallx_correspondences.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_seq04_wallx_correspondences.{png,pdf}")


def plot_fig2(rows_a: list[dict]) -> None:
    def _arr(seq, col):
        return np.array([float(r[col]) for r in rows_a if r["seq"] == seq], dtype=np.float64)

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.2), sharey="row")
    x_specs = [
        ("Z_c", "Anchor Camera Z_c [m]"),
        ("max_triang_deg_cache", "Max Triangulation Angle [deg]"),
        ("dist_to_hull_2d", "2D Distance Outside Hull [m]"),
    ]
    for col_i, (col, xlabel) in enumerate(x_specs):
        # Row 0: signed r_GT (cm)
        ax_s = axes[0, col_i]
        # Row 1: abs r_GT (cm)
        ax_a = axes[1, col_i]
        for seq, color, marker, alpha, label in [
            ("06", "#377eb8", "o", 0.45, "Seq 06 control (n=327)"),
            ("04", "#e41a1c", "^", 0.78, "Seq 04 Wall_X (n=122)"),
        ]:
            x = _arr(seq, col)
            y = _arr(seq, "r_gt") * 100.0
            ok = np.isfinite(x) & np.isfinite(y)
            ax_s.scatter(x[ok], y[ok], s=18 if seq == "04" else 13, c=color, marker=marker, alpha=alpha, label=label)
            ax_a.scatter(x[ok], np.abs(y[ok]), s=18 if seq == "04" else 13, c=color, marker=marker, alpha=alpha, label=label)
        ax_s.axhline(0.0, color="k", lw=0.8, ls="--")
        ax_s.axhline(-35.57, color="#e41a1c", lw=0.9, ls=":", alpha=0.8, label="04 med -35.6 cm" if col_i == 0 else None)
        ax_s.set_title(f"Signed r_GT vs {xlabel.split(' [')[0]}")
        ax_s.grid(True, alpha=0.25)
        ax_a.set_title(f"|r_GT| vs {xlabel.split(' [')[0]}")
        ax_a.set_xlabel(xlabel)
        ax_a.grid(True, alpha=0.25)
        if col_i == 0:
            ax_s.set_ylabel("Signed r_GT [cm]")
            ax_a.set_ylabel("|r_GT| [cm]")
            ax_s.legend(loc="lower right", frameon=True, fontsize=7.5)
        # Clip extreme outlier visualization smoothly only if huge? Keep full scale on Seq 06 with clear label
        ax_s.set_ylim(-85, 110)
        ax_a.set_ylim(0, 110)
        if col_i == 2:
            ax_s.annotate("06 tail:\n+157..+222 cm\n(outside hull)", xy=(1.8, 100), ha="center", va="top", fontsize=6.8, color="#377eb8")

    # Add Spearman annotations
    from scipy.stats import spearmanr
    for col_i, (col, _) in enumerate(x_specs):
        lines_s, lines_a = [], []
        for seq in ("04", "06"):
            x = _arr(seq, col)
            y = _arr(seq, "r_gt") * 100.0
            ok = np.isfinite(x) & np.isfinite(y)
            rho_s, _ = spearmanr(x[ok], y[ok])
            rho_a, _ = spearmanr(x[ok], np.abs(y[ok]))
            lines_s.append(f"{seq}: ρ={rho_s:+.2f}")
            lines_a.append(f"{seq}: ρ={rho_a:+.2f}")
        axes[0, col_i].text(0.03, 0.96, "\n".join(lines_s), transform=axes[0, col_i].transAxes, va="top", fontsize=7.5,
                            bbox=dict(boxstyle="round,pad=0.22", fc="white", alpha=0.85, ec="#ccc"))
        axes[1, col_i].text(0.03, 0.96, "\n".join(lines_a), transform=axes[1, col_i].transAxes, va="top", fontsize=7.5,
                            bbox=dict(boxstyle="round,pad=0.22", fc="white", alpha=0.85, ec="#ccc"))

    fig.suptitle("SPADE-EXP-099 Fig. 2 — Depth, Triangulation Angle & Hull Distance vs Full GT Residual (Seq 04 vs Seq 06)", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(wspace=0.10, hspace=0.28, top=0.89)
    fig.savefig(FIG_DIR / "fig2_depth_triang_vs_gt_residual.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_depth_triang_vs_gt_residual.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_depth_triang_vs_gt_residual.{png,pdf}")


def plot_fig3(rows_b: list[dict], rows_t: list[dict]) -> None:
    fig = plt.figure(figsize=(14.5, 5.2))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 0.95, 1.25], wspace=0.28)

    # Panel A: Paired P0 -> P1 -> P2 trajectories per landmark (Seq 04 & Seq 06 summary)
    ax0 = fig.add_subplot(gs[0, 0])
    rb04 = [r for r in rows_b if r["seq"] == "04"]
    rb06 = [r for r in rows_b if r["seq"] == "06"]
    r04 = np.array([[float(r["r_p0"]), float(r["r_p1"]), float(r["r_p2"])] for r in rb04]) * 100.0
    r06 = np.array([[float(r["r_p0"]), float(r["r_p1"]), float(r["r_p2"])] for r in rb06]) * 100.0

    xs = np.array([0, 1, 2])
    # Faint lines for Seq 06 sample (every 3rd) and all Seq 04
    for i in range(0, len(r06), 3):
        ax0.plot(xs, r06[i], color="#377eb8", alpha=0.09, lw=0.7)
    for i in range(len(r04)):
        ax0.plot(xs, r04[i], color="#e41a1c", alpha=0.22, lw=0.8)
    med04 = np.median(r04, axis=0)
    med06 = np.median(r06, axis=0)
    ax0.plot(xs, med04, "-o", color="#b2182b", lw=2.6, ms=7, label=f"04 med: {med04[0]:.1f}→{med04[1]:.1f}→{med04[2]:.1f} cm")
    ax0.plot(xs, med06, "-s", color="#2166ac", lw=2.4, ms=6.5, label=f"06 med: {med06[0]:.1f}→{med06[1]:.1f}→{med06[2]:.1f} cm")
    ax0.axhline(0.0, color="k", lw=0.8, ls="--")
    ax0.set_xticks(xs)
    ax0.set_xticklabels(["P0\n(Orig SfM)", "P1\n(COLMAP re-tri)", "P2\n(GT Cam2 re-tri)"])
    ax0.set_ylabel("Fixed-Plane Residual at X_GT [cm]")
    ax0.set_title("(a) Paired Landmark Residuals (P0→P1→P2)")
    ax0.set_ylim(-75, 55)
    ax0.grid(True, alpha=0.25)
    ax0.legend(loc="lower right", frameon=True, fontsize=7.5)

    # Panel B: Algebraic decomposition boxplot (Seq 04 vs Seq 06)
    ax1 = fig.add_subplot(gs[0, 1])
    d04 = [
        (r04[:, 1] - r04[:, 0]),  # delta_r_retri
        (r04[:, 2] - r04[:, 1]),  # delta_r_pose
        r04[:, 2],                # r_remaining
    ]
    d06 = [
        (r06[:, 1] - r06[:, 0]),
        (r06[:, 2] - r06[:, 1]),
        r06[:, 2],
    ]
    pos04 = np.array([0.8, 2.0, 3.2])
    pos06 = np.array([1.2, 2.4, 3.6])
    bp04 = ax1.boxplot(d04, positions=pos04, widths=0.33, patch_artist=True, showfliers=False)
    bp06 = ax1.boxplot(d06, positions=pos06, widths=0.33, patch_artist=True, showfliers=False)
    for b in bp04["boxes"]:
        b.set_facecolor("#ef8a62")
        b.set_alpha(0.85)
    for b in bp06["boxes"]:
        b.set_facecolor("#67a9cf")
        b.set_alpha(0.85)
    for m in bp04["medians"] + bp06["medians"]:
        m.set_color("k")
        m.set_linewidth(1.5)
    ax1.axhline(0.0, color="k", lw=0.8, ls="--")
    ax1.set_xticks([1.0, 2.2, 3.4])
    ax1.set_xticklabels(["Δr_retri\n(P1−P0)", "Δr_pose\n(P2−P1)", "r_rem\n(P2)"])
    ax1.set_ylabel("Signed Residual Component [cm]")
    ax1.set_title("(b) Algebraic Residual Decomposition")
    ax1.set_ylim(-50, 32)
    ax1.grid(True, alpha=0.25)
    ax1.legend([bp04["boxes"][0], bp06["boxes"][0]], ["Seq 04 (n=122)", "Seq 06 (n=327)"], loc="lower left", fontsize=7.5)
    # Annotate Seq 04 medians
    for px, arr in zip(pos04, d04):
        mv = float(np.median(arr))
        ax1.text(px, mv + (2.0 if mv >= 0 else -4.0), f"{mv:+.1f}", ha="center", va="center", fontsize=6.8, color="#8c1d18", fontweight="bold")

    # Panel C: Coarse_it0 dt_z translation update impact (Seq 04 from_X_GT & from_X_GndPre vs Seq 06)
    ax2 = fig.add_subplot(gs[0, 2])
    conds = ["P0_full", "P1_common", "P2_common", "NO_WallX"]
    labels = ["P0\n(Orig)", "P1\n(COLMAP)", "P2\n(GT Cam2)", "NO_WallX\n(G+WY)"]
    lookup = {(r["seq"], r["start_point"], r["condition"]): float(r["dt_z_cm"]) for r in rows_t}

    x = np.arange(len(conds))
    w = 0.20
    s04_gt = [lookup[("04", "from_X_GT", c)] for c in conds]
    s04_pre = [lookup[("04", "from_X_GndPre", c)] for c in conds]
    s06_gt = [lookup[("06", "from_X_GT", c)] for c in conds]
    s06_pre = [lookup[("06", "from_X_GndPre", c)] for c in conds]

    b1 = ax2.bar(x - 1.5 * w, s04_gt, w, color="#e41a1c", label="04 from X_GT (bias)")
    b2 = ax2.bar(x - 0.5 * w, s04_pre, w, color="#fb9a99", edgecolor="#b2182b", lw=0.6, label="04 from GndPre (+17.1)")
    b3 = ax2.bar(x + 0.5 * w, s06_gt, w, color="#1f78b4", label="06 from X_GT (bias)")
    b4 = ax2.bar(x + 1.5 * w, s06_pre, w, color="#a6cee3", edgecolor="#1f78b4", lw=0.6, label="06 from GndPre (+27.6)")
    ax2.axhline(0.0, color="k", lw=0.8)
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            if abs(h) >= 2.0:
                ax2.text(bar.get_x() + bar.get_width() / 2, h - 1.3, f"{h:.0f}", ha="center", va="top", fontsize=6.2, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Coarse_it0 Update Δt_z [cm]")
    ax2.set_title("(c) Translation Update Impact (Wall_X Only Replaced)")
    ax2.set_ylim(-68, 8)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="lower right", frameon=True, fontsize=6.8)

    fig.suptitle("SPADE-EXP-099 Fig. 3 — Re-triangulation (P0/P1/P2) Residual Decomposition & Coarse_it0 Δt_z Impact", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(top=0.84)
    fig.savefig(FIG_DIR / "fig3_retriangulation_p0_p1_p2.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_retriangulation_p0_p1_p2.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_retriangulation_p0_p1_p2.{png,pdf}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    npz04 = np.load(CACHE_DIR / "seq_04_exp099.npz")
    rows_a = _load_csv(OUT_DIR / "wallx_landmark_details.csv")
    rows_b = _load_csv(OUT_DIR / "retriangulation_per_landmark.csv")
    rows_t = _load_csv(OUT_DIR / "translation_update_impact.csv")

    rows_a04 = [r for r in rows_a if r["seq"] == "04"]
    rows_b04 = [r for r in rows_b if r["seq"] == "04"]

    plot_fig1(npz04, rows_a04, rows_b04)
    plot_fig2(rows_a)
    plot_fig3(rows_b, rows_t)


if __name__ == "__main__":
    main()
