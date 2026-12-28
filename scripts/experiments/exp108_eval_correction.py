#!/usr/bin/env python3
"""SPADE-EXP-108 Evaluation Correction (Agent A).

Never modifies results/exp108_sfm_reliability_20261228/.
Writes exclusively to results/exp108_evaluation_correction_20261228/ and
scratch/exp108_cache/corr_norm_seq_*.npz.

Performs:
  A1. Exact P->NP and NP->P flip-rate correction (R_any vs R_trial vs p_i distribution)
      reproducing EXP-108's RNG sequence bit-for-bit on the exact same strat_idx & seed.
  A2. Exact separation of Normal RMS, Mean, STD (ddof=1), Median, and p90 angular dev.
  A3. Common-support AUROC / AUPRC / Spearman re-evaluation across all 9 metrics
      (plus unique-PID dedup and seq-balanced macro w/ paired bootstrap B=10,000, seed=0).
  A4. Distance vs PCA eigenvalue ratio (l3/l2) complementarity analysis.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp108_agent_b_normal_corr import _fast_auprc, _fast_auroc, _pca_single
from exp108_common import K_NN_PCA
from exp_all11_common import ALL_SEQS, write_csv

EXP107_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp107_cache"
)
EXP108_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp108_cache"
)
EXP108_OUT = ROOT / "results/exp108_sfm_reliability_20261228"
OUT_DIR = ROOT / "results/exp108_evaluation_correction_20261228"
K_TRIALS = 16


def _bucket_shares(p: np.ndarray) -> dict[str, float]:
    n = max(len(p), 1)
    return {
        "p_eq_0": round(100.0 * float(np.sum(p == 0.0)) / n, 2),
        "p_0_to_010": round(100.0 * float(np.sum((p > 0.0) & (p <= 0.10))) / n, 2),
        "p_010_to_025": round(100.0 * float(np.sum((p > 0.10) & (p <= 0.25))) / n, 2),
        "p_025_to_050": round(100.0 * float(np.sum((p > 0.25) & (p <= 0.50))) / n, 2),
        "p_gt_050": round(100.0 * float(np.sum(p > 0.50)) / n, 2),
    }


def _reproduce_normal_trials_seq(seq: str, ref_norm_row: dict[str, str]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Bit-for-bit replay of EXP-108's 16-trial fixed-neighbor cov perturbation RNG."""
    z_sfm = np.load(EXP108_CACHE / f"sfm_cache_seq_{seq}.npz")
    z_unc = np.load(EXP108_CACHE / f"unc_seq_{seq}.npz")

    strat = z_unc["strat_idx"]
    pts_all = z_sfm["lm_xyz_anchor"]
    nbr_all = z_sfm["lm_pca_nbr_idx"]
    win_start = z_sfm["lm_win_local_start"]
    lm_win = z_sfm["lm_win_idx"]
    lm_has_n = z_sfm["lm_has_n"]
    lm_n = z_sfm["lm_sfm_n"]
    lm_cov = z_unc["lm_cov_anchor"]
    lm_rank = z_unc["lm_rank"]

    rng = np.random.default_rng(42 + int(seq))
    n_s = len(strat)
    ang_mean = np.full(n_s, np.nan)
    ang_rms = np.full(n_s, np.nan)
    ang_std = np.full(n_s, np.nan)   # ddof=1 around mean angle
    ang_med = np.full(n_s, np.nan)
    ang_p90 = np.full(n_s, np.nan)
    init_has_n = np.zeros(n_s, dtype=bool)
    flip_cnt = np.zeros(n_s, dtype=np.int32)
    valid_s = np.zeros(n_s, dtype=bool)

    win_to_spos: dict[int, list[int]] = defaultdict(list)
    for si, gi in enumerate(strat):
        if nbr_all[gi, 0] >= 0:
            win_to_spos[int(lm_win[gi])].append(si)

    for wi, sposes in win_to_spos.items():
        wa, wb = int(win_start[wi]), int(win_start[wi + 1])
        pts_w = pts_all[wa:wb]
        n_w = len(pts_w)
        if n_w < K_NN_PCA:
            continue
        cov_w = lm_cov[wa:wb]
        rk_w = lm_rank[wa:wb]
        L_w = np.zeros_like(cov_w)
        ok_w = (rk_w == 3) & np.all(np.isfinite(cov_w), axis=(1, 2))
        if np.any(ok_w):
            cw_ok = cov_w[ok_w] + 1e-12 * np.eye(3)[None, :, :]
            ev_c, vec_c = np.linalg.eigh(cw_ok)
            ev_c = np.clip(ev_c, 0.0, 25.0)
            L_w[ok_w] = vec_c * np.sqrt(ev_c)[:, None, :]

        for si in sposes:
            gi = int(strat[si])
            li = gi - wa
            nbr_li = nbr_all[gi]
            n0 = lm_n[gi]
            h0 = bool(lm_has_n[gi])
            init_has_n[si] = h0
            valid_s[si] = True

            pts_nb = pts_w[nbr_li]
            pt_ref = pts_w[li]
            # Consume exact same 16 bootstrap draws to preserve RNG alignment with EXP-108
            for _ in range(K_TRIALS):
                pick = rng.integers(0, K_NN_PCA, size=K_NN_PCA)
                _ = _pca_single(pts_nb[pick], pt_ref)

            L_nb = L_w[nbr_li]
            angs_f = np.empty(K_TRIALS, dtype=np.float64)
            fl = 0
            for t_i in range(K_TRIALS):
                noise = rng.normal(0.0, 1.0, size=(K_NN_PCA, 3))
                d_nb = np.einsum("kij,kj->ki", L_nb, noise)
                pts_pert = pts_nb + d_nb
                ref_pert = pts_pert[0] if nbr_li[0] == li else pt_ref
                nf, hf, _, _ = _pca_single(pts_pert, ref_pert)
                angs_f[t_i] = math.degrees(math.acos(float(np.clip(abs(np.dot(n0, nf)), 0.0, 1.0))))
                if h0 != hf:
                    fl += 1
            flip_cnt[si] = fl
            ang_mean[si] = float(np.mean(angs_f))
            ang_rms[si] = float(np.sqrt(np.mean(angs_f * angs_f)))
            ang_std[si] = float(np.std(angs_f, ddof=1))
            ang_med[si] = float(np.median(angs_f))
            ang_p90[si] = float(np.percentile(angs_f, 90))

        # Consume exact same 6 rebuilt-tree noise draws to keep RNG aligned across windows
        for _ in range(6):
            _ = rng.normal(0.0, 1.0, size=(n_w, 3))

    # Summarize P->NP and NP->P separately
    mp = valid_s & init_has_n
    mnp = valid_s & (~init_has_n)
    p_flips = flip_cnt[mp].astype(np.float64) / K_TRIALS
    np_flips = flip_cnt[mnp].astype(np.float64) / K_TRIALS

    r_any_p = 100.0 * float(np.mean(p_flips > 0.0)) if len(p_flips) else float("nan")
    r_trial_p = 100.0 * float(np.mean(p_flips)) if len(p_flips) else float("nan")
    r_any_np = 100.0 * float(np.mean(np_flips > 0.0)) if len(np_flips) else float("nan")
    r_trial_np = 100.0 * float(np.mean(np_flips)) if len(np_flips) else float("nan")

    ref_p_any = float(ref_norm_row["p_to_np_pct"])
    ref_np_any = float(ref_norm_row["np_to_p_pct"])
    ref_rms = float(ref_norm_row["norm_std_cov_fix_med_deg"])
    rms_med = float(np.nanmedian(ang_rms))
    # Strict reproduction parity check vs EXP-108
    assert abs(r_any_p - ref_p_any) <= 0.02, f"Seq {seq}: P->NP R_any {r_any_p:.2f} vs EXP-108 {ref_p_any:.2f}"
    assert abs(r_any_np - ref_np_any) <= 0.02, f"Seq {seq}: NP->P R_any {r_any_np:.2f} vs EXP-108 {ref_np_any:.2f}"
    assert abs(rms_med - ref_rms) <= 0.01, f"Seq {seq}: RMS {rms_med:.3f} vs EXP-108 {ref_rms:.3f}"

    bp = _bucket_shares(p_flips)
    bnp = _bucket_shares(np_flips)

    row = {
        "seq": seq,
        "n_strat_valid": int(np.sum(valid_s)),
        "k_trials": K_TRIALS,
        "n_p0": int(np.sum(mp)),
        "n_np0": int(np.sum(mnp)),
        "p2np_r_any_pct": round(r_any_p, 2),
        "p2np_exp108_ref_pct": ref_p_any,
        "p2np_r_trial_pct": round(r_trial_p, 2),
        "p2np_pi_med": round(float(np.median(p_flips)), 4),
        "p2np_pi_mean": round(float(np.mean(p_flips)), 4),
        "p2np_pi_p90": round(float(np.percentile(p_flips, 90)), 4),
        "p2np_pi_p95": round(float(np.percentile(p_flips, 95)), 4),
        "p2np_eq0_pct": bp["p_eq_0"],
        "p2np_0_010_pct": bp["p_0_to_010"],
        "p2np_010_025_pct": bp["p_010_to_025"],
        "p2np_025_050_pct": bp["p_025_to_050"],
        "p2np_gt050_pct": bp["p_gt_050"],
        "np2p_r_any_pct": round(r_any_np, 2),
        "np2p_r_trial_pct": round(r_trial_np, 2),
        "np2p_pi_med": round(float(np.median(np_flips)), 4),
        "np2p_pi_mean": round(float(np.mean(np_flips)), 4),
        "np2p_pi_p90": round(float(np.percentile(np_flips, 90)), 4),
        "np2p_pi_p95": round(float(np.percentile(np_flips, 95)), 4),
        "np2p_eq0_pct": bnp["p_eq_0"],
        "np2p_0_010_pct": bnp["p_0_to_010"],
        "np2p_010_025_pct": bnp["p_010_to_025"],
        "np2p_025_050_pct": bnp["p_025_to_050"],
        "np2p_gt050_pct": bnp["p_gt_050"],
        "ang_mean_med_deg": round(float(np.nanmedian(ang_mean)), 3),
        "ang_rms_med_deg": round(rms_med, 3),
        "ang_rms_p90_deg": round(float(np.nanpercentile(ang_rms, 90)), 3),
        "ang_std_ddof1_med_deg": round(float(np.nanmedian(ang_std)), 3),
        "ang_std_ddof1_p90_deg": round(float(np.nanpercentile(ang_std, 90)), 3),
        "ang_med_med_deg": round(float(np.nanmedian(ang_med)), 3),
        "ang_p90_med_deg": round(float(np.nanmedian(ang_p90)), 3),
        "exp108_rms_ref_deg": ref_rms,
    }

    # Map back to full landmark array for A3 common-support evaluation
    n_lm = len(pts_all)
    lm_rms = np.full(n_lm, np.nan)
    lm_std = np.full(n_lm, np.nan)
    lm_mean = np.full(n_lm, np.nan)
    lm_p2np_pi = np.full(n_lm, np.nan)
    lm_rms[strat] = ang_rms
    lm_std[strat] = ang_std
    lm_mean[strat] = ang_mean
    lm_p2np_pi[strat] = flip_cnt.astype(np.float64) / K_TRIALS
    np.savez_compressed(
        EXP108_CACHE / f"corr_norm_seq_{seq}.npz",
        strat_idx=strat, ang_mean=ang_mean, ang_rms=ang_rms,
        ang_std=ang_std, ang_med=ang_med, ang_p90=ang_p90,
        flip_cnt=flip_cnt, init_has_n=init_has_n,
    )
    print(
        f"[Corr Seq {seq}] P->NP R_any={r_any_p:.2f}% (ref {ref_p_any:.2f}%) "
        f"R_trial={r_trial_p:.2f}% | NP->P R_trial={r_trial_np:.2f}% | "
        f"RMS={rms_med:.2f}deg vs STD={row['ang_std_ddof1_med_deg']:.2f}deg",
        flush=True,
    )
    return row, {"lm_rms": lm_rms, "lm_std": lm_std, "lm_mean": lm_mean}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_rows = {r["seq"]: r for r in csv.DictReader((EXP108_OUT / "normal_reliability.csv").open())}

    corr_rows = []
    # Collect E2_PGO_WIN active arrays for A3 (common-support) & A4 (complementarity)
    arr_chunks: list[dict[str, np.ndarray]] = []
    for seq in ALL_SEQS:
        row, lm_maps = _reproduce_normal_trials_seq(seq, ref_rows[seq])
        corr_rows.append(row)

        z_sfm = np.load(EXP108_CACHE / f"sfm_cache_seq_{seq}.npz")
        z_unc = np.load(EXP108_CACHE / f"unc_seq_{seq}.npz")
        z107 = np.load(EXP107_CACHE / f"diag_seq_{seq}_E2_PGO_WIN.npz")
        X_gt = z_sfm["X_gt"]
        R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]

        lm_seg = z_sfm["lm_seg_id"]
        lm_anc = z_sfm["lm_anc_fid"]
        lm_pid = z_sfm["lm_pid"]
        lm_eig = z_sfm["lm_pca_eig_asc"]
        lm_has_n = z_sfm["lm_has_n"]
        lm_sfm_w = z_sfm["lm_sfm_w"]
        lm_tr_len = z_sfm["lm_track_len"]
        lm_cov = z_unc["lm_cov_anchor"]
        lm_rank = z_unc["lm_rank"]
        lm_depth = z_unc["lm_depth_med_m"]
        lm_tri = z_unc["lm_tri_max_deg"]
        lm_sdep = z_unc["lm_sigma_depth_obs"]
        lm_reproj = z_unc["lm_reproj_mean"]
        lm_rng = np.linalg.norm(z_sfm["lm_xyz_anchor"], axis=1)

        l3 = np.maximum(lm_eig[:, 0], 0.0)
        l2 = np.maximum(lm_eig[:, 1], 1e-12)
        lm_q = l3 / l2

        sap = {(int(lm_seg[i]), int(lm_anc[i]), int(lm_pid[i])): i for i in range(len(lm_pid))}
        for it in (0, 1, 5):
            pfx = f"it{it}"
            seg_a = z107[f"{pfx}_seg"]
            anc_a = z107[f"{pfx}_anc"]
            pid_a = z107[f"{pfx}_pid"]
            pc_a = z107[f"{pfx}_P_c"]
            cp_a = z107[f"{pfx}_C_p"]
            np_a = z107[f"{pfx}_N_p"]
            gid_a = z107[f"{pfx}_G_id"]
            Xb = z107[f"{pfx}_X_before"]
            idxs = np.array([sap[(int(s), int(a), int(p))] for s, a, p in zip(seg_a, anc_a, pid_a)], dtype=np.int64)
            r_gt_abs = np.abs(np.einsum("ij,ij->i", (pc_a - t_gt) @ R_gt - cp_a, np_a))
            u_c = np_a @ Xb[:3, :3].T
            Ca = lm_cov[idxs]
            ok_c = (lm_rank[idxs] == 3) & np.all(np.isfinite(Ca), axis=(1, 2))
            sp = np.full(len(idxs), np.nan)
            if np.any(ok_c):
                sp[ok_c] = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", u_c[ok_c], Ca[ok_c], u_c[ok_c]), 0.0))
            arr_chunks.append({
                "seq": np.full(len(idxs), int(seq), dtype=np.int16),
                "it": np.full(len(idxs), it, dtype=np.int8),
                "gid": gid_a.astype(np.int8),
                "pid": pid_a.astype(np.int64),
                "has_n": lm_has_n[idxs].astype(np.int8),
                "r_gt_abs": r_gt_abs.astype(np.float32),
                "rng_m": lm_rng[idxs].astype(np.float32),
                "pca_normal_rms": lm_maps["lm_rms"][idxs].astype(np.float32),
                "pca_normal_std_true": lm_maps["lm_std"][idxs].astype(np.float32),
                "pca_native_ratio": lm_q[idxs].astype(np.float32),
                "existing_sfm_dist_risk": (1.0 / np.maximum(lm_sfm_w[idxs], 1e-6)).astype(np.float32),
                "sigma_plane": sp.astype(np.float32),
                "sigma_depth": lm_sdep[idxs].astype(np.float32),
                "neg_tri_angle": (-lm_tri[idxs]).astype(np.float32),
                "neg_track_len": (-lm_tr_len[idxs]).astype(np.float32),
                "reproj_err": lm_reproj[idxs].astype(np.float32),
            })

    write_csv(OUT_DIR / "corrected_normal_stability.csv", corr_rows)
    D = {k: np.concatenate([c[k] for c in arr_chunks]) for k in arr_chunks[0].keys()}

    # A3: Common-support vs Original available-support evaluation
    # Pre-specified risk directions (higher = riskier; NEVER flipped)
    metric_keys = [
        ("pca_normal_rms", "pca_normal_rms"),
        ("pca_normal_std_true", "pca_normal_std_true"),
        ("pca_native_ratio", "pca_native_ratio"),
        ("existing_sfm_dist_risk", "existing_sfm_dist_risk"),
        ("sigma_plane", "sigma_plane"),
        ("sigma_depth", "sigma_depth"),
        ("tri_angle_neg", "neg_tri_angle"),
        ("track_len_neg", "neg_track_len"),
        ("reproj_err", "reproj_err"),
    ]
    rgt = D["r_gt_abs"].astype(np.float64)
    seqs = D["seq"]
    its = D["it"]
    pids = D["pid"]

    common_mask = np.isfinite(rgt)
    for _, mk in metric_keys:
        common_mask &= np.isfinite(D[mk])
    n_common = int(np.sum(common_mask))

    # Deduplicated unique (seq, pid) within common mask (prefer Fine_it5)
    ord_u = np.argsort(-its)
    seen_sp: set[int] = set()
    uniq_common = np.zeros(len(rgt), dtype=bool)
    keys_sp = seqs.astype(np.int64) * 10_000_000_000 + pids.astype(np.int64)
    for idx in ord_u:
        if not common_mask[idx]:
            continue
        kk = int(keys_sp[idx])
        if kk not in seen_sp:
            seen_sp.add(kk)
            uniq_common[idx] = True

    rng_b = np.random.default_rng(0)
    pred_rows = []
    macro_common = []

    def _eval_scope(scope: str, mask: np.ndarray) -> None:
        r_s = rgt[mask]
        y10, y25, y50 = r_s > 0.10, r_s > 0.25, r_s > 0.50
        for name, mk in metric_keys:
            sc = D[mk][mask].astype(np.float64)
            ok = np.isfinite(sc) & np.isfinite(r_s)
            if int(np.sum(ok)) < 30:
                continue
            r_ok, sc_ok = r_s[ok], sc[ok]
            pred_rows.append({
                "scope": scope, "metric": name, "n_obs": int(np.sum(ok)),
                "prev_10cm_pct": round(100.0 * float(np.mean(y10[ok])), 2),
                "prev_25cm_pct": round(100.0 * float(np.mean(y25[ok])), 2),
                "prev_50cm_pct": round(100.0 * float(np.mean(y50[ok])), 2),
                "spearman": round(float(spearmanr(sc_ok, r_ok).statistic), 4),
                "auroc_10cm": round(_fast_auroc(y10[ok], sc_ok), 4),
                "auroc_25cm": round(_fast_auroc(y25[ok], sc_ok), 4),
                "auroc_50cm": round(_fast_auroc(y50[ok], sc_ok), 4),
                "auprc_25cm": round(_fast_auprc(y25[ok], sc_ok), 4),
                "auroc_25cm_ci_lo": "", "auroc_25cm_ci_hi": "",
                "auprc_25cm_ci_lo": "", "auprc_25cm_ci_hi": "",
            })

    _eval_scope("orig_available_support", np.isfinite(rgt))
    _eval_scope("common_support_pooled", common_mask)
    _eval_scope("common_support_unique_pid", uniq_common)

    # Sequence-balanced macro on common support (B=10,000, seed=0)
    for name, mk in metric_keys:
        s_a10, s_a25, s_a50, s_ap25, s_sp = [], [], [], [], []
        for s_i in range(11):
            ms = common_mask & (seqs == s_i)
            if int(np.sum(ms)) < 15:
                continue
            rs = rgt[ms]; scs = D[mk][ms].astype(np.float64)
            s_sp.append(float(spearmanr(scs, rs).statistic))
            a10 = _fast_auroc(rs > 0.10, scs)
            a25 = _fast_auroc(rs > 0.25, scs)
            a50 = _fast_auroc(rs > 0.50, scs)
            ap25 = _fast_auprc(rs > 0.25, scs)
            if math.isfinite(a10): s_a10.append(a10)
            if math.isfinite(a25): s_a25.append(a25)
            if math.isfinite(a50): s_a50.append(a50)
            if math.isfinite(ap25): s_ap25.append(ap25)

        def _boot(vals: list[float]) -> tuple[float, float, float]:
            if not vals:
                return float("nan"), float("nan"), float("nan")
            a = np.asarray(vals, dtype=np.float64)
            m = float(np.mean(a))
            if len(a) < 2:
                return m, m, m
            idx = rng_b.integers(0, len(a), size=(10000, len(a)))
            bm = np.mean(a[idx], axis=1)
            lo, hi = np.percentile(bm, [2.5, 97.5])
            return m, float(lo), float(hi)

        m_sp, _, _ = _boot(s_sp)
        m_a10, _, _ = _boot(s_a10)
        m_a25, lo_a25, hi_a25 = _boot(s_a25)
        m_a50, _, _ = _boot(s_a50)
        m_ap25, lo_ap25, hi_ap25 = _boot(s_ap25)
        mr = {
            "scope": "common_support_macro_seq", "metric": name, "n_obs": len(s_a25),
            "prev_10cm_pct": "", "prev_25cm_pct": "", "prev_50cm_pct": "",
            "spearman": round(m_sp, 4),
            "auroc_10cm": round(m_a10, 4) if math.isfinite(m_a10) else "",
            "auroc_25cm": round(m_a25, 4) if math.isfinite(m_a25) else "",
            "auroc_50cm": round(m_a50, 4) if math.isfinite(m_a50) else "",
            "auprc_25cm": round(m_ap25, 4) if math.isfinite(m_ap25) else "",
            "auroc_25cm_ci_lo": round(lo_a25, 4) if math.isfinite(lo_a25) else "",
            "auroc_25cm_ci_hi": round(hi_a25, 4) if math.isfinite(hi_a25) else "",
            "auprc_25cm_ci_lo": round(lo_ap25, 4) if math.isfinite(lo_ap25) else "",
            "auprc_25cm_ci_hi": round(hi_ap25, 4) if math.isfinite(hi_ap25) else "",
        }
        pred_rows.append(mr)
        macro_common.append(mr)

    write_csv(OUT_DIR / "common_support_prediction.csv", pred_rows)

    # A4: Distance vs PCA complementarity on FULL active E2 correspondences
    rng_m = D["rng_m"].astype(np.float64)
    drisk = D["existing_sfm_dist_risk"].astype(np.float64)
    qpca = D["pca_native_ratio"].astype(np.float64)
    gids = D["gid"]
    has_n = D["has_n"].astype(bool)

    comp_rows = []
    ok_all = np.isfinite(drisk) & np.isfinite(qpca) & np.isfinite(rgt)
    corr_sp = float(spearmanr(drisk[ok_all], qpca[ok_all]).statistic)
    corr_pr = float(pearsonr(drisk[ok_all], qpca[ok_all]).statistic)
    comp_rows.append({
        "analysis": "overall_corr", "slice": "ALL_E2", "n_obs": int(np.sum(ok_all)),
        "prev_25cm_pct": round(100.0 * float(np.mean(rgt[ok_all] > 0.25)), 2),
        "dist_pca_spearman": round(corr_sp, 4),
        "dist_pca_pearson": round(corr_pr, 4),
        "pca_auroc25": round(_fast_auroc(rgt[ok_all] > 0.25, qpca[ok_all]), 4),
        "pca_spearman": round(float(spearmanr(qpca[ok_all], rgt[ok_all]).statistic), 4),
        "dist_auroc25": round(_fast_auroc(rgt[ok_all] > 0.25, drisk[ok_all]), 4),
        "dist_spearman": round(float(spearmanr(drisk[ok_all], rgt[ok_all]).statistic), 4),
    })

    # Inside distance bins -> PCA prediction
    for lbl, lo, hi in [("rng_2_10m", 2.0, 10.0), ("rng_10_20m", 10.0, 20.0), ("rng_20_35m", 20.0, 35.01)]:
        m = ok_all & (rng_m >= lo) & (rng_m < hi)
        if int(np.sum(m)) >= 50:
            comp_rows.append({
                "analysis": "within_dist_bin", "slice": lbl, "n_obs": int(np.sum(m)),
                "prev_25cm_pct": round(100.0 * float(np.mean(rgt[m] > 0.25)), 2),
                "dist_pca_spearman": round(float(spearmanr(drisk[m], qpca[m]).statistic), 4),
                "dist_pca_pearson": round(float(pearsonr(drisk[m], qpca[m]).statistic), 4),
                "pca_auroc25": round(_fast_auroc(rgt[m] > 0.25, qpca[m]), 4),
                "pca_spearman": round(float(spearmanr(qpca[m], rgt[m]).statistic), 4),
                "dist_auroc25": round(_fast_auroc(rgt[m] > 0.25, drisk[m]), 4),
                "dist_spearman": round(float(spearmanr(drisk[m], rgt[m]).statistic), 4),
            })

    # Inside PCA ratio bins -> Distance prediction
    for lbl, lo, hi in [("q_0_0.03", 0.0, 0.03), ("q_0.03_0.06", 0.03, 0.06), ("q_0.06_0.10", 0.06, 0.10), ("q_gt_0.10", 0.10, 10.0)]:
        m = ok_all & (qpca >= lo) & (qpca < hi)
        if int(np.sum(m)) >= 50:
            comp_rows.append({
                "analysis": "within_pca_bin", "slice": lbl, "n_obs": int(np.sum(m)),
                "prev_25cm_pct": round(100.0 * float(np.mean(rgt[m] > 0.25)), 2),
                "dist_pca_spearman": round(float(spearmanr(drisk[m], qpca[m]).statistic), 4),
                "dist_pca_pearson": round(float(pearsonr(drisk[m], qpca[m]).statistic), 4),
                "pca_auroc25": round(_fast_auroc(rgt[m] > 0.25, qpca[m]), 4),
                "pca_spearman": round(float(spearmanr(qpca[m], rgt[m]).statistic), 4),
                "dist_auroc25": round(_fast_auroc(rgt[m] > 0.25, drisk[m]), 4),
                "dist_spearman": round(float(spearmanr(drisk[m], rgt[m]).statistic), 4),
            })

    # By group, stage, and has_n
    for analysis, pairs in [
        ("by_group", [("Ground", gids == 0), ("Wall_X", gids == 1), ("Wall_Y", gids == 2)]),
        ("by_stage", [("Coarse_it0", its == 0), ("Coarse_it1", its == 1), ("Fine_it5", its == 5)]),
        ("by_has_n", [("has_n_True", has_n), ("has_n_False", ~has_n)]),
    ]:
        for lbl, m0 in pairs:
            m = ok_all & m0
            if int(np.sum(m)) >= 50:
                comp_rows.append({
                    "analysis": analysis, "slice": lbl, "n_obs": int(np.sum(m)),
                    "prev_25cm_pct": round(100.0 * float(np.mean(rgt[m] > 0.25)), 2),
                    "dist_pca_spearman": round(float(spearmanr(drisk[m], qpca[m]).statistic), 4),
                    "dist_pca_pearson": round(float(pearsonr(drisk[m], qpca[m]).statistic), 4),
                    "pca_auroc25": round(_fast_auroc(rgt[m] > 0.25, qpca[m]), 4),
                    "pca_spearman": round(float(spearmanr(qpca[m], rgt[m]).statistic), 4),
                    "dist_auroc25": round(_fast_auroc(rgt[m] > 0.25, drisk[m]), 4),
                    "dist_spearman": round(float(spearmanr(drisk[m], rgt[m]).statistic), 4),
                })

    write_csv(OUT_DIR / "complementarity_analysis.csv", comp_rows)

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_total_e2_rows": int(len(rgt)),
        "n_common_support_rows": n_common,
        "n_common_support_unique_pids": int(np.sum(uniq_common)),
        "dist_pca_overall_spearman": round(corr_sp, 4),
        "dist_pca_overall_pearson": round(corr_pr, 4),
        "corrected_normal_stability": corr_rows,
        "common_support_macro": macro_common,
        "complementarity": comp_rows,
    }
    (OUT_DIR / "exp108_correction_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[AgentA CORR DONE] n_common={n_common:,} uniq={int(np.sum(uniq_common)):,} dist-pca r={corr_sp:.4f} ({summary['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
