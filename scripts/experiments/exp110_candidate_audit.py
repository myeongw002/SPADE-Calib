#!/usr/bin/env python3
"""SPADE-EXP-110 Candidate Loss Audit (A2) & k-Sufficiency Diagnostic (A3).

Audits how many SfM points are lost by M0_LEGACY's first-ang_ok-then-perp_gate
rule at exact EXP-107 M0 states (X_before), and quantifies offline whether
expanding centroid KD-Tree candidate budget k from 8 to 16 or 32 reveals new
valid or GT-closer plane candidates (post-hoc diagnostic ONLY — GT is NEVER
used in any matcher).

Single-thread BLAS/OMP env vars are set prior to importing NumPy/SciPy.
"""
from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp110_common import (
    EXP107_CACHE,
    FINE_START_IT,
    K_CAND,
    MAX_PERP_GND,
    MAX_PERP_WALL,
    RADII,
    load_sequence_bundle,
    prepare_window_candidates,
)
from exp110_match_legacy import match_window_m0_legacy
from exp_all11_common import ALL_SEQS, json_default, write_csv

DEFAULT_AUDIT_ITERS: tuple[int, ...] = (0, 1, 3, 5)
DEFAULT_K_LIST: tuple[int, ...] = (8, 16, 32)
DEFAULT_K_SEQS: tuple[str, ...] = ("01", "04", "06")

A2_COUNT_KEYS: tuple[str, ...] = (
    "total_sfm_pts",
    "n_in_radius",
    "n_normal_ray_pass",
    "n_valid_any",
    "n_first_selected",
    "n_first_perp_rejected",
    "n_first_rejected_but_other_valid",
    "n_first_rejected_no_other_valid",
    "n_alt_smaller_perp",
    "n_pre_m3",
    "n_final_residuals",
    "n_m3_removed",
)


def stage_name_for_iter(it: int) -> str:
    return f"{'Fine' if it >= FINE_START_IT else 'Coarse'}_it{it}"


def _build_pairs(
    seqs: Sequence[str],
    conds: Sequence[str],
    include_04_e3: bool,
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for s in seqs:
        for c in conds:
            key = (str(s), str(c))
            if key not in seen:
                seen.add(key)
                pairs.append(key)
    if include_04_e3 and ("04", "E3_PGO_SEG") not in seen:
        pairs.append(("04", "E3_PGO_SEG"))
    return pairs


def audit_window_candidates(
    cand: dict[str, Any],
    m0_res: dict[str, Any],
) -> dict[str, int]:
    """Compute exact per-window M0 candidate loss accounting counts."""
    n_pts = int(cand["n_pts"])
    out = {k: 0 for k in A2_COUNT_KEYS}
    out["total_sfm_pts"] = n_pts
    out["n_final_residuals"] = int(m0_res["stats"]["n_final"])
    out["n_m3_removed"] = int(m0_res["stats"]["n_m3_removed"])
    out["n_pre_m3"] = int(m0_res["stats"]["n_pre_m3"])

    if cand["empty"] or n_pts == 0:
        return out

    valid_cand = cand["valid_cand"]
    ang_ok = cand["ang_ok"]
    perp_ok = cand["perp_ok"]
    perp_all = cand["perp_all"]
    c_valid = cand["c_valid"]

    in_rad = np.any(valid_cand, axis=1)
    any_ok = np.any(ang_ok, axis=1)
    valid_any = np.any(c_valid, axis=1)

    out["n_in_radius"] = int(np.sum(in_rad))
    out["n_normal_ray_pass"] = int(np.sum(any_ok))
    out["n_valid_any"] = int(np.sum(valid_any))

    if not np.any(any_ok):
        return out

    sel_pts = np.flatnonzero(any_ok)
    first_k = np.argmax(ang_ok[any_ok], axis=1)
    n_first = int(len(sel_pts))
    first_perp_ok = perp_ok[sel_pts, first_k]
    first_rejected = ~first_perp_ok
    has_any_valid_sel = valid_any[sel_pts]

    n_first_rej = int(np.sum(first_rejected))
    n_rej_other = int(np.sum(first_rejected & has_any_valid_sel))
    n_rej_none = int(n_first_rej - n_rej_other)

    # Check if any alternative valid candidate (k != first_k) has strictly smaller perp_dist
    alt_valid = c_valid[sel_pts].copy()
    alt_valid[np.arange(n_first), first_k] = False
    first_perp = perp_all[sel_pts, first_k]
    alt_smaller = np.any(alt_valid & (perp_all[sel_pts] < first_perp[:, None]), axis=1)

    out["n_first_selected"] = n_first
    out["n_first_perp_rejected"] = n_first_rej
    out["n_first_rejected_but_other_valid"] = n_rej_other
    out["n_first_rejected_no_other_valid"] = n_rej_none
    out["n_alt_smaller_perp"] = int(np.sum(alt_smaller))
    return out


def finalize_audit_row(
    seq: str,
    cond: str,
    it: int,
    counts: dict[str, int],
) -> dict[str, Any]:
    """Attach metadata and normalized recovery/alternative fractions."""
    tot = int(counts["total_sfm_pts"])
    n_first = int(counts["n_first_selected"])
    n_rej = int(counts["n_first_perp_rejected"])
    n_rej_other = int(counts["n_first_rejected_but_other_valid"])
    n_alt = int(counts["n_alt_smaller_perp"])
    row: dict[str, Any] = {
        "seq": str(seq),
        "cond": str(cond),
        "iter": int(it),
        "stage": stage_name_for_iter(it),
    }
    for k in A2_COUNT_KEYS:
        row[k] = int(counts[k])
    row["recoverable_rate"] = float(n_rej_other / max(n_rej, 1))
    row["recoverable_frac_of_total"] = float(n_rej_other / max(tot, 1))
    row["alt_smaller_perp_frac"] = float(n_alt / max(n_first, 1))
    return row


def run_candidate_loss_audit(
    seqs: Sequence[str],
    conds: Sequence[str] = ("E2_PGO_WIN",),
    *,
    include_04_e3: bool = False,
    iters: Sequence[int] = DEFAULT_AUDIT_ITERS,
    k_cand: int = K_CAND,
) -> list[dict[str, Any]]:
    """Run A2 candidate loss audit on exact EXP-107 M0 X_before states."""
    pairs = _build_pairs(seqs, conds, include_04_e3)
    rows: list[dict[str, Any]] = []

    for seq, cond in pairs:
        diag_path = EXP107_CACHE / f"diag_seq_{seq}_{cond}.npz"
        if not diag_path.is_file():
            raise FileNotFoundError(f"Missing EXP-107 diag cache: {diag_path}")
        bundle = load_sequence_bundle(
            seq,
            cond,
            attach_patches=False,
            attach_obs_rays=False,
            attach_dt=False,
        )
        active = bundle["active"]
        z_diag = np.load(diag_path)

        for it in iters:
            key = f"it{int(it)}_X_before"
            if key not in z_diag.files:
                continue
            X_before = np.asarray(z_diag[key], dtype=np.float64)
            rad = RADII[it]
            mp_g = MAX_PERP_GND[it]
            mp_w = MAX_PERP_WALL[it]
            is_fine = int(it) >= FINE_START_IT
            use_m3 = is_fine

            agg = {k: 0 for k in A2_COUNT_KEYS}
            for item in active:
                cand = prepare_window_candidates(
                    item,
                    X_before,
                    rad=rad,
                    mp_g=mp_g,
                    mp_w=mp_w,
                    is_fine=is_fine,
                    k_cand=k_cand,
                    legacy_c3_fine_match=True,
                )
                m0_res = match_window_m0_legacy(
                    item,
                    X_before,
                    it=int(it),
                    rad=rad,
                    mp_g=mp_g,
                    mp_w=mp_w,
                    is_fine=is_fine,
                    use_m3=use_m3,
                    cand=cand,
                )
                wc = audit_window_candidates(cand, m0_res)
                for k in A2_COUNT_KEYS:
                    agg[k] += wc[k]

            rows.append(finalize_audit_row(seq, cond, int(it), agg))
    return rows


def compute_k_sufficiency_window(
    item: dict[str, Any],
    X_before: np.ndarray,
    X_gt: np.ndarray,
    *,
    rad: float,
    mp_g: float,
    mp_w: float,
    is_fine: bool,
    ks: tuple[int, int, int] = DEFAULT_K_LIST,
) -> dict[str, int]:
    """Compare nested k=8 vs 16 vs 32 candidate pools on one window (post-hoc GT oracle)."""
    k_small, k_mid, k_max = ks
    out = {
        "total_sfm_pts": int(len(item["sfm_c"])),
        "n_valid_any_k8": 0,
        "n_valid_any_k16": 0,
        "n_valid_any_k32": 0,
        "n_new_valid_only_gt8": 0,
        "n_new_valid_k16_vs_k8": 0,
        "n_new_valid_k32_vs_k16": 0,
        "best_perp_improved_count_gt8": 0,
        "gt_oracle_best_perp_improved_gt8": 0,
    }
    cand = prepare_window_candidates(
        item,
        X_before,
        rad=rad,
        mp_g=mp_g,
        mp_w=mp_w,
        is_fine=is_fine,
        k_cand=k_max,
        legacy_c3_fine_match=True,
    )
    if cand["empty"] or cand["n_pts"] == 0:
        return out

    k_eff = int(cand["k_eff"])
    k8 = min(k_small, k_eff)
    k16 = min(k_mid, k_eff)
    k32 = min(k_max, k_eff)

    c_valid = cand["c_valid"]
    perp_all = cand["perp_all"]

    v8 = np.any(c_valid[:, :k8], axis=1)
    v16 = np.any(c_valid[:, :k16], axis=1)
    v32 = np.any(c_valid[:, :k32], axis=1)

    out["n_valid_any_k8"] = int(np.sum(v8))
    out["n_valid_any_k16"] = int(np.sum(v16))
    out["n_valid_any_k32"] = int(np.sum(v32))
    out["n_new_valid_only_gt8"] = int(np.sum(v32 & ~v8))
    out["n_new_valid_k16_vs_k8"] = int(np.sum(v16 & ~v8))
    out["n_new_valid_k32_vs_k16"] = int(np.sum(v32 & ~v16))

    if k32 > k8 and np.any(v8):
        perp_masked = np.where(c_valid, perp_all, np.inf)
        best_p8 = np.min(perp_masked[:, :k8], axis=1)
        best_p32 = np.min(perp_masked[:, :k32], axis=1)
        out["best_perp_improved_count_gt8"] = int(np.sum(v8 & (best_p32 < best_p8)))

        # Post-hoc diagnostic ONLY: GT plane residual at X_gt across the same candidate pool
        T_lc_gt = np.linalg.inv(X_gt)
        pc = np.asarray(item["sfm_c"], dtype=np.float64)
        pl_gt = pc @ T_lc_gt[:3, :3].T + T_lc_gt[:3, 3]
        perp_gt = np.abs(np.einsum("nki,nki->nk", pl_gt[:, None, :] - cand["cand_c"], cand["cand_n"]))
        perp_gt_masked = np.where(c_valid, perp_gt, np.inf)
        gt_best_p8 = np.min(perp_gt_masked[:, :k8], axis=1)
        gt_best_p32 = np.min(perp_gt_masked[:, :k32], axis=1)
        out["gt_oracle_best_perp_improved_gt8"] = int(np.sum(v8 & (gt_best_p32 < gt_best_p8)))

    return out


def run_k_sufficiency_diagnostic(
    seqs: Sequence[str] = DEFAULT_K_SEQS,
    include_04_e3: bool = True,
    *,
    iters: Sequence[int] = DEFAULT_AUDIT_ITERS,
    ks: tuple[int, int, int] = DEFAULT_K_LIST,
) -> list[dict[str, Any]]:
    """Run offline A3 k=8 vs 16 vs 32 sufficiency diagnostic on fixed M0 states."""
    pairs = _build_pairs(seqs, ("E2_PGO_WIN",), include_04_e3)
    rows: list[dict[str, Any]] = []
    count_keys = (
        "total_sfm_pts",
        "n_valid_any_k8",
        "n_valid_any_k16",
        "n_valid_any_k32",
        "n_new_valid_only_gt8",
        "n_new_valid_k16_vs_k8",
        "n_new_valid_k32_vs_k16",
        "best_perp_improved_count_gt8",
        "gt_oracle_best_perp_improved_gt8",
    )

    for seq, cond in pairs:
        diag_path = EXP107_CACHE / f"diag_seq_{seq}_{cond}.npz"
        if not diag_path.is_file():
            raise FileNotFoundError(f"Missing EXP-107 diag cache: {diag_path}")
        bundle = load_sequence_bundle(
            seq,
            cond,
            attach_patches=False,
            attach_obs_rays=False,
            attach_dt=False,
        )
        active = bundle["active"]
        X_gt = bundle["X_gt"]
        z_diag = np.load(diag_path)

        for it in iters:
            key = f"it{int(it)}_X_before"
            if key not in z_diag.files:
                continue
            X_before = np.asarray(z_diag[key], dtype=np.float64)
            rad = RADII[it]
            mp_g = MAX_PERP_GND[it]
            mp_w = MAX_PERP_WALL[it]
            is_fine = int(it) >= FINE_START_IT

            agg = {k: 0 for k in count_keys}
            for item in active:
                wk = compute_k_sufficiency_window(
                    item,
                    X_before,
                    X_gt,
                    rad=rad,
                    mp_g=mp_g,
                    mp_w=mp_w,
                    is_fine=is_fine,
                    ks=ks,
                )
                for k in count_keys:
                    agg[k] += wk[k]

            v8 = agg["n_valid_any_k8"]
            v32 = agg["n_valid_any_k32"]
            row: dict[str, Any] = {
                "seq": str(seq),
                "cond": str(cond),
                "iter": int(it),
                "stage": stage_name_for_iter(int(it)),
                **agg,
                "new_valid_frac_of_k32": float(agg["n_new_valid_only_gt8"] / max(v32, 1)),
                "best_perp_improved_frac_of_k8": float(agg["best_perp_improved_count_gt8"] / max(v8, 1)),
                "gt_oracle_improved_frac_of_k8": float(agg["gt_oracle_best_perp_improved_gt8"] / max(v8, 1)),
            }
            rows.append(row)
    return rows


def _save_k_diag(out_path: Path, rows: list[dict[str, Any]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".csv":
        write_csv(out_path, rows)
    else:
        payload = {
            "note": "Post-hoc offline diagnostic ONLY; GT is never used in any matcher.",
            "ks": list(DEFAULT_K_LIST),
            "rows": rows,
        }
        out_path.write_text(json.dumps(payload, indent=2, default=json_default), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-110 A2 candidate loss audit & A3 k-sufficiency diagnostic")
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS), help="Sequences for A2 audit")
    parser.add_argument("--conds", nargs="+", default=["E2_PGO_WIN"], help="Conditions for A2 audit")
    parser.add_argument("--include-04-e3", action="store_true", help="Also include (04, E3_PGO_SEG)")
    parser.add_argument("--iters", nargs="+", type=int, default=list(DEFAULT_AUDIT_ITERS))
    parser.add_argument("--out-csv", type=Path, default=None, help="Output CSV path for A2 audit")
    parser.add_argument("--k-diag-out", type=Path, default=None, help="Optional JSON/CSV output path for A3 diagnostic")
    parser.add_argument("--k-seqs", nargs="+", default=list(DEFAULT_K_SEQS), help="Sequences for A3 diagnostic")
    args = parser.parse_args()

    a2_rows = run_candidate_loss_audit(
        args.seqs,
        args.conds,
        include_04_e3=args.include_04_e3,
        iters=args.iters,
    )
    if args.out_csv is not None:
        write_csv(args.out_csv, a2_rows)
        print(f"[A2] Wrote {len(a2_rows)} rows to {args.out_csv}", flush=True)
    else:
        for r in a2_rows:
            print(
                f"[A2] {r['seq']} {r['cond']} {r['stage']}: "
                f"tot={r['total_sfm_pts']} in_rad={r['n_in_radius']} ang={r['n_normal_ray_pass']} "
                f"rej={r['n_first_perp_rejected']} rec={r['n_first_rejected_but_other_valid']} "
                f"({r['recoverable_rate']:.3f}) alt_lt={r['n_alt_smaller_perp']} "
                f"m3_rem={r['n_m3_removed']} final={r['n_final_residuals']}",
                flush=True,
            )

    if args.k_diag_out is not None:
        a3_rows = run_k_sufficiency_diagnostic(
            seqs=tuple(args.k_seqs),
            include_04_e3=args.include_04_e3,
            iters=args.iters,
        )
        _save_k_diag(args.k_diag_out, a3_rows)
        print(f"[A3] Wrote {len(a3_rows)} rows to {args.k_diag_out}", flush=True)


if __name__ == "__main__":
    main()
