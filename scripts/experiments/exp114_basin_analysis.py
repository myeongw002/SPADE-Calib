#!/usr/bin/env python3
"""SPADE-EXP-114 Agent D: Basin, Convergence, Solution-Equivalence & Failure Analyst.

Reads per-sequence checkpoint JSONs produced by Agent A (`seq_{seq}_inits.json`) and
Agent C (`seq_{seq}_114a_f384.json`, `seq_{seq}_114b_axis_f384.json`,
`seq_{seq}_114b_joint_f384.json`, `seq_{seq}_114e_rays_f384.json`) defensively and
emits:
  1. solution_equivalence.csv  (EXP-114C)
  2. translation_basin.csv     (EXP-114B Axis Translation-only, I1 & I2)
  3. rotation_basin.csv        (EXP-114B Axis Rotation-only, I1 & I2)
  4. joint_basin.csv           (EXP-114B Joint 5x5x8, I1 & I2)
  5. failure_analysis.csv      (F0..F8 across loaded groups & subsets)
  6. basin_analysis_summary.json (Tables 6/7/8, EXP-114E ray analysis, H1-H6 evidence)

Strictly diagnostic and read-only on src/, prior results/*, and prior exp104..113 scripts.
No plotting or full KITTI execution. Sets single-thread BLAS/OMP env vars before imports.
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
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp114_common import (
    ALL_SEQS,
    CONFIG_HASH,
    CONFIG_VERSION,
    DT_MIN_ACTIVE,
    EQUIV_LOOSE_R_DEG,
    EQUIV_LOOSE_T_CM,
    EQUIV_MOD_R_DEG,
    EQUIV_MOD_T_CM,
    EQUIV_STRICT_R_DEG,
    EQUIV_STRICT_T_CM,
    EXPERIMENT_ID,
    INITS_CACHE_DIR,
    OUT_DIR,
    RUNS_CACHE_DIR,
    SUBSETS,
    classify_failure,
    classify_solution_equivalence,
    eval_pose_vs_gt,
    load_seq_base_meta,
    pose_distance_se3,
    write_csv_rows,
    write_json_atomic,
)

NOTE_OPERATIONAL_EQUIV = "operational_proximity_not_mathematical_basin_proof"
GT_DT_COND_ID = "A0_GT_DT"
FULL_DT_COND_ID = "A5_MULTI_HE_SURFACE_DT"
OUTER_ITERS: tuple[str, ...] = ("I1", "I2")
FAILURE_CLASSES: tuple[str, ...] = ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8")
FAILURE_CLASS_SET = frozenset(FAILURE_CLASSES)

GROUP_FILES: dict[str, str] = {
    "114A": "seq_{seq}_114a_f384.json",
    "114B_AXIS": "seq_{seq}_114b_axis_f384.json",
    "114B_JOINT": "seq_{seq}_114b_joint_f384.json",
    "114E": "seq_{seq}_114e_rays_f384.json",
}

SOLUTION_EQUIV_FIELDS: list[str] = [
    "seq",
    "group",
    "cond_id",
    "outer_iter",
    "gt_t_cm",
    "gt_r_deg",
    "dT_to_gt_dt_cm",
    "dR_to_gt_dt_deg",
    "strict_eq_gt_dt",
    "moderate_eq_gt_dt",
    "loose_eq_gt_dt",
    "dT_to_full_dt_cm",
    "dR_to_full_dt_deg",
    "strict_eq_full_dt",
    "moderate_eq_full_dt",
    "loose_eq_full_dt",
    "final_cost",
    "common_cost_gt_dt",
    "common_cost_full_dt",
    "jaccard_gt_dt",
    "jaccard_full_dt",
    "opt_status",
    "update_t_cm",
    "update_r_deg",
    "init_to_final_t_cm",
    "init_to_final_r_deg",
    "failure_class",
    "note",
]

TRANSLATION_BASIN_FIELDS: list[str] = [
    "seq",
    "cond_id",
    "mag_cm",
    "axis",
    "sign",
    "outer_iter",
    "init_t_cm",
    "init_r_deg",
    "final_t_cm",
    "final_r_deg",
    "dT_to_gt_dt_cm",
    "dR_to_gt_dt_deg",
    "strict_eq_gt_dt",
    "moderate_eq_gt_dt",
    "loose_eq_gt_dt",
    "dT_to_full_dt_cm",
    "dR_to_full_dt_deg",
    "strict_eq_full_dt",
    "moderate_eq_full_dt",
    "loose_eq_full_dt",
    "joint_5_02",
    "joint_10_05",
    "failure_class",
    "init_med_dt_px",
    "init_gate_survival",
    "n_active",
    "opt_status",
    "nfev",
]

ROTATION_BASIN_FIELDS: list[str] = [
    "seq",
    "cond_id",
    "mag_deg",
    "axis",
    "sign",
    "outer_iter",
    "init_t_cm",
    "init_r_deg",
    "final_t_cm",
    "final_r_deg",
    "dT_to_gt_dt_cm",
    "dR_to_gt_dt_deg",
    "strict_eq_gt_dt",
    "moderate_eq_gt_dt",
    "loose_eq_gt_dt",
    "dT_to_full_dt_cm",
    "dR_to_full_dt_deg",
    "strict_eq_full_dt",
    "moderate_eq_full_dt",
    "loose_eq_full_dt",
    "joint_5_02",
    "joint_10_05",
    "failure_class",
    "init_med_dt_px",
    "init_gate_survival",
    "n_active",
    "opt_status",
    "nfev",
]

JOINT_BASIN_FIELDS: list[str] = [
    "seq",
    "cond_id",
    "t_mag_cm",
    "r_mag_deg",
    "dir_id",
    "outer_iter",
    "init_t_cm",
    "init_r_deg",
    "final_t_cm",
    "final_r_deg",
    "dT_to_gt_dt_cm",
    "dR_to_gt_dt_deg",
    "strict_eq_gt_dt",
    "moderate_eq_gt_dt",
    "loose_eq_gt_dt",
    "dT_to_full_dt_cm",
    "dR_to_full_dt_deg",
    "strict_eq_full_dt",
    "moderate_eq_full_dt",
    "loose_eq_full_dt",
    "joint_5_02",
    "joint_10_05",
    "failure_class",
    "init_med_dt_px",
    "init_gate_survival",
    "n_active",
    "opt_status",
    "nfev",
]

FAILURE_ANALYSIS_FIELDS: list[str] = [
    "subset",
    "group",
    "bucket",
    "outer_iter",
    "failure_class",
    "count",
    "total",
    "fraction",
    "worst_seq",
    "worst_t_cm",
    "worst_r_deg",
]


# ---------------------------------------------------------------------------
# Generic Defensive Parsing & Sanitization Helpers
# ---------------------------------------------------------------------------
def _clean_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _clean_int(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return int(round(f)) if math.isfinite(f) and abs(f - round(f)) < 1e-9 else None
    try:
        return int(str(val).strip())
    except (TypeError, ValueError):
        return None


def _clean_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, np.integer)):
        return bool(int(val))
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "ok"):
            return True
        if s in ("false", "0", "no", "fail", "failed"):
            return False
    return None


def _first_present(d: dict[str, Any] | None, keys: tuple[str, ...]) -> Any:
    if not isinstance(d, dict):
        return None
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _csv_val(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return f if math.isfinite(f) else ""
    return str(val)


def _sanitize_row(row: dict[str, Any], fieldnames: list[str]) -> dict[str, Any]:
    return {k: _csv_val(row.get(k)) for k in fieldnames}


def _sanitize_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _parse_pose4x4(val: Any) -> np.ndarray | None:
    if val is None:
        return None
    if isinstance(val, dict):
        val = _first_present(
            val,
            ("X_4x4", "X", "pose_4x4", "pose", "T_4x4", "matrix", "X_final_4x4", "X_init_4x4"),
        )
    if val is None:
        return None
    try:
        arr = np.asarray(val, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape != (4, 4) or not bool(np.all(np.isfinite(arr))):
        return None
    return arr


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {"runs": data}


def _normalize_outer_iter(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip().upper()
    if s in ("I1", "1", "ITER1", "OUTER1"):
        return "I1"
    if s in ("I2", "2", "ITER2", "OUTER2"):
        return "I2"
    return None


def _extract_run_list(
    payload: dict[str, Any],
    *,
    preferred_keys: tuple[str, ...] = ("runs", "conditions", "results", "items", "records", "entries"),
) -> list[tuple[str, dict[str, Any]]]:
    container: Any = None
    for k in preferred_keys:
        if k in payload and payload[k] is not None:
            container = payload[k]
            break
    if container is None:
        return []
    out: list[tuple[str, dict[str, Any]]] = []
    if isinstance(container, dict):
        for k, v in container.items():
            if isinstance(v, dict):
                cond_id = str(_first_present(v, ("cond_id", "run_id", "id", "name", "key")) or k)
                out.append((cond_id, v))
    elif isinstance(container, list):
        for idx, item in enumerate(container):
            if not isinstance(item, dict):
                continue
            cond_id = str(
                _first_present(item, ("cond_id", "run_id", "id", "name", "key")) or f"run_{idx}"
            )
            out.append((cond_id, item))
    return out


def _extract_outer_iters(run: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract {'I1': dict, 'I2': dict} defensively from any Agent C run schema."""
    result: dict[str, dict[str, Any]] = {}

    # 1. Nested outer_iters / iters / iterations container (dict or list)
    oi_container = _first_present(run, ("outer_iters", "iters", "iterations", "iter_results"))
    if isinstance(oi_container, dict):
        for k, v in oi_container.items():
            oi = _normalize_outer_iter(k)
            if oi is not None and isinstance(v, dict):
                result[oi] = v
    elif isinstance(oi_container, list):
        for item in oi_container:
            if not isinstance(item, dict):
                continue
            oi = _normalize_outer_iter(
                _first_present(item, ("outer_iter", "iter", "iter_name", "stage", "name"))
            )
            if oi is not None:
                result[oi] = item

    # 2. Direct I1 / I2 sub-dicts or flat X_I1_4x4 / X_I2_4x4 fields
    for oi in OUTER_ITERS:
        if oi not in result:
            sub = _first_present(run, (oi, f"{oi}_metrics", f"{oi.lower()}", f"{oi.lower()}_metrics"))
            if isinstance(sub, dict):
                result[oi] = dict(sub)
        pose_flat = _parse_pose4x4(
            _first_present(
                run,
                (
                    f"X_{oi}_4x4",
                    f"X_{oi}",
                    f"X_final_{oi}_4x4",
                    f"X_final_{oi}",
                    f"{oi}_pose_4x4",
                    f"{oi}_pose",
                    f"X_{oi.lower()}_4x4",
                    f"X_{oi.lower()}",
                ),
            )
        )
        if pose_flat is not None:
            result.setdefault(oi, {})
            if _parse_pose4x4(
                _first_present(
                    result[oi],
                    ("X_4x4", "X_final_4x4", "X_out_4x4", "X_final", "X_opt", "X", "pose_4x4", "pose"),
                )
            ) is None:
                result[oi]["X_4x4"] = pose_flat

    # 3. Single-iteration flat run record fallback
    if not result:
        oi = _normalize_outer_iter(_first_present(run, ("outer_iter", "iter", "stage")))
        if oi is not None:
            result[oi] = run
        elif _parse_pose4x4(
            _first_present(
                run, ("X_4x4", "X_final_4x4", "X_out_4x4", "X_final", "X_opt_4x4", "X_opt", "pose_4x4")
            )
        ) is not None:
            result["I2"] = run

    return result


def _resolve_alias_run(run: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Resolve runner `alias_of` pointer against payload['runs'] while preserving condition_id & meta."""
    alias = run.get("alias_of")
    if not alias:
        return run
    runs_map = payload.get("runs")
    if not isinstance(runs_map, dict):
        return run
    visited: set[str] = set()
    cur_alias = str(alias)
    canon: dict[str, Any] | None = None
    while cur_alias and cur_alias not in visited:
        visited.add(cur_alias)
        cand = runs_map.get(cur_alias)
        if not isinstance(cand, dict):
            break
        nxt = cand.get("alias_of")
        if nxt:
            cur_alias = str(nxt)
            continue
        canon = cand
        break
    if canon is None:
        return run
    merged = dict(canon)
    merged["condition_id"] = run.get("condition_id", canon.get("condition_id"))
    merged["alias_of"] = alias
    if "meta" in run and isinstance(run["meta"], dict):
        merged["meta"] = run["meta"]
    if "X_init_4x4" in run and run["X_init_4x4"] is not None:
        merged["X_init_4x4"] = run["X_init_4x4"]
    return merged


def _run_with_meta(run: dict[str, Any]) -> dict[str, Any]:
    meta = run.get("meta")
    if isinstance(meta, dict):
        out = dict(meta)
        inner = meta.get("meta")
        if isinstance(inner, dict):
            out = {**inner, **out}
        out.update({k: v for k, v in run.items() if k != "meta" and v is not None})
        return out
    return run


def _extract_inits_info(inits_payload: dict[str, Any] | None) -> tuple[np.ndarray | None, dict[str, dict[str, Any]]]:
    """Return (X_gt, {cond_id: {'X_init': ndarray|None, 'init_ok': bool}})."""
    if not isinstance(inits_payload, dict):
        return None, {}
    X_gt = _parse_pose4x4(
        _first_present(inits_payload, ("X_gt_4x4", "X_gt", "gt_pose_4x4", "gt_pose", "gt", "X_gt_pose"))
    )
    init_map: dict[str, dict[str, Any]] = {}
    container = _first_present(inits_payload, ("inits", "conditions", "poses", "methods", "entries"))
    if isinstance(container, dict):
        for k, v in container.items():
            if isinstance(v, dict):
                pose = _parse_pose4x4(v)
                ok_raw = _clean_bool(_first_present(v, ("init_ok", "ok", "valid", "available")))
                init_ok = ok_raw if ok_raw is not None else (pose is not None)
                init_map[str(k)] = {"X_init": pose, "init_ok": init_ok}
            else:
                pose = _parse_pose4x4(v)
                init_map[str(k)] = {"X_init": pose, "init_ok": pose is not None}
    elif isinstance(container, list):
        for item in container:
            if not isinstance(item, dict):
                continue
            k = _first_present(item, ("cond_id", "init_id", "id", "name", "key"))
            if k is None:
                continue
            pose = _parse_pose4x4(item)
            ok_raw = _clean_bool(_first_present(item, ("init_ok", "ok", "valid", "available")))
            init_ok = ok_raw if ok_raw is not None else (pose is not None)
            init_map[str(k)] = {"X_init": pose, "init_ok": init_ok}
    if X_gt is None and GT_DT_COND_ID in init_map and init_map[GT_DT_COND_ID]["X_init"] is not None:
        X_gt = init_map[GT_DT_COND_ID]["X_init"]
    return X_gt, init_map


def _lookup_init_entry(init_map: dict[str, dict[str, Any]], cond_id: str) -> dict[str, Any] | None:
    if cond_id in init_map:
        return init_map[cond_id]
    if cond_id.endswith("_DT") and cond_id[:-3] in init_map:
        return init_map[cond_id[:-3]]
    return None


def _extract_common_support(
    run: dict[str, Any],
    iter_rec: dict[str, Any],
    top_cs: Any,
    cond_id: str,
    outer_iter: str,
    ref_tag: str,  # "gt_dt" or "full_dt"
) -> tuple[float | None, float | None]:
    """Extract (common_cost, jaccard) vs ref_tag defensively from nested or flat schemas."""
    ref_aliases = (
        ("gt_dt", "vs_gt_dt", "A0_GT_DT", "X_GT_DT", "gt")
        if ref_tag == "gt_dt"
        else ("full_dt", "vs_full_dt", "A5_MULTI_HE_SURFACE_DT", "X_FULL_DT", "full")
    )

    def _pull_pair(d: Any) -> tuple[float | None, float | None]:
        if not isinstance(d, dict):
            return None, None
        cost = _clean_float(
            _first_present(
                d,
                (
                    f"common_cost_{ref_tag}",
                    f"cost_common_{ref_tag}",
                    "common_cost",
                    "cost_common",
                    "mean_common_cost",
                    "cost_mean",
                    "cost",
                ),
            )
        )
        jac = _clean_float(
            _first_present(
                d,
                (
                    f"jaccard_{ref_tag}",
                    f"support_jaccard_{ref_tag}",
                    "jaccard",
                    "support_jaccard",
                    "iou",
                    "overlap_jaccard",
                ),
            )
        )
        return cost, jac

    cost: float | None = None
    jac: float | None = None

    # 1. Direct flat keys on iter_rec then run (including exp114_dt_runner keys)
    for src in (iter_rec, run):
        if cost is None:
            cost = _clean_float(
                _first_present(
                    src,
                    (
                        f"common_cost_{ref_tag}",
                        f"cost_common_{ref_tag}",
                        f"common_support_cost_vs_{ref_tag}",
                    ),
                )
            )
        if jac is None:
            jac = _clean_float(
                _first_present(
                    src,
                    (
                        f"jaccard_{ref_tag}",
                        f"support_jaccard_{ref_tag}",
                        f"active_jaccard_vs_{ref_tag}",
                    ),
                )
            )

    # 2. Nested common_support dict on iter_rec then run
    for src in (iter_rec, run):
        for alias in ref_aliases:
            for cs_key in (f"common_support_{alias}", f"common_support_vs_{alias}"):
                c, j = _pull_pair(src.get(cs_key))
                if cost is None and c is not None:
                    cost = c
                if jac is None and j is not None:
                    jac = j
        cs = src.get("common_support")
        if isinstance(cs, dict):
            for alias in ref_aliases:
                c, j = _pull_pair(cs.get(alias))
                if cost is None and c is not None:
                    cost = c
                if jac is None and j is not None:
                    jac = j

    # 3. Top-level common_support table in checkpoint
    if isinstance(top_cs, dict):
        # Pattern A: {cond_id: {I1: {gt_dt: {...}}, ...}} or {cond_id: {gt_dt: {...}}}
        entry = top_cs.get(cond_id)
        if not isinstance(entry, dict):
            entry = top_cs.get(f"{cond_id}:{outer_iter}") or top_cs.get(f"{cond_id}_{outer_iter}")
        if isinstance(entry, dict):
            oi_entry = entry.get(outer_iter)
            if isinstance(oi_entry, dict):
                entry = oi_entry
            for alias in ref_aliases:
                c, j = _pull_pair(entry.get(alias))
                if cost is None and c is not None:
                    cost = c
                if jac is None and j is not None:
                    jac = j
            if cost is None and jac is None:
                # Try flat keys on entry
                cost = _clean_float(_first_present(entry, (f"common_cost_{ref_tag}",)))
                jac = _clean_float(_first_present(entry, (f"jaccard_{ref_tag}",)))
        # Pattern B: {gt_dt: {cond_id: {I1: {...}}}}
        for alias in ref_aliases:
            ref_tbl = top_cs.get(alias)
            if isinstance(ref_tbl, dict):
                c_entry = ref_tbl.get(cond_id) or ref_tbl.get(f"{cond_id}:{outer_iter}")
                if isinstance(c_entry, dict):
                    if isinstance(c_entry.get(outer_iter), dict):
                        c_entry = c_entry[outer_iter]
                    c, j = _pull_pair(c_entry)
                    if cost is None and c is not None:
                        cost = c
                    if jac is None and j is not None:
                        jac = j

    return cost, jac


def _dist_and_equiv(
    X: np.ndarray | None,
    X_ref: np.ndarray | None,
) -> tuple[float | None, float | None, int | None, int | None, int | None]:
    if X is None or X_ref is None:
        return None, None, None, None, None
    d = pose_distance_se3(X, X_ref)
    dT = float(d["dT_cm"])
    dR = float(d["dR_deg"])
    eq = classify_solution_equivalence(dT, dR)
    return dT, dR, int(eq["strict_equiv"]), int(eq["moderate_equiv"]), int(eq["loose_equiv"])


def _normalize_sign(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, (int, float, np.integer, np.floating)):
        return "+" if float(raw) >= 0.0 else "-"
    s = str(raw).strip().lower()
    if s in ("+", "+1", "1", "pos", "positive", "plus"):
        return "+"
    if s in ("-", "-1", "neg", "negative", "minus"):
        return "-"
    return s


def _parse_axis_metadata(cond_id: str, run: dict[str, Any], default_kind: str | None = None) -> tuple[str | None, str, str, float | None]:
    """Return (kind in {'trans','rot'}, axis in {'Tx','Ty','Tz','Rx','Ry','Rz'}, sign in {'+','-'}, mag)."""
    rm = _run_with_meta(run)
    kind_raw = _first_present(rm, ("kind", "pert_type", "perturbation_type", "mode", "type", "category"))
    kind: str | None = default_kind
    if kind_raw is not None:
        kr = str(kind_raw).strip().lower()
        if kr.startswith("t") or "trans" in kr:
            kind = "trans"
        elif kr.startswith("r") or "rot" in kr:
            kind = "rot"

    axis_raw = _first_present(rm, ("axis_label", "axis", "dof", "component", "axis_name"))
    sign = _normalize_sign(_first_present(rm, ("sign", "dir_sign", "direction_sign")))
    axis = ""

    if axis_raw is not None:
        a = str(axis_raw).strip()
        if a and a[0] in ("+", "-"):
            if not sign:
                sign = a[0]
            a = a[1:]
        au = a.upper()
        if au in ("TX", "TY", "TZ"):
            axis = "T" + au[1].lower()
            kind = kind or "trans"
        elif au in ("RX", "RY", "RZ"):
            axis = "R" + au[1].lower()
            kind = kind or "rot"
        elif au in ("X", "Y", "Z"):
            if kind is None:
                if _first_present(rm, ("mag_cm", "t_mag_cm", "magnitude_cm", "req_t_cm")) is not None:
                    kind = "trans"
                elif _first_present(rm, ("mag_deg", "r_mag_deg", "magnitude_deg", "req_r_deg")) is not None:
                    kind = "rot"
            prefix = "T" if kind == "trans" else ("R" if kind == "rot" else "")
            axis = prefix + au.lower()
        else:
            axis = a

    # Fallback from dir_id (e.g. pX, nY, pRx, nRz)
    if (not axis or not sign) and rm.get("dir_id"):
        m_dir = re.match(r"^([pn])([Rr]?[XYZxyz])$", str(rm["dir_id"]).strip())
        if m_dir:
            if not sign:
                sign = "+" if m_dir.group(1) == "p" else "-"
            tok = m_dir.group(2)
            if len(tok) == 2:
                if not axis:
                    axis = "R" + tok[1].lower()
                kind = kind or "rot"
            else:
                if not axis:
                    axis = ("R" if kind == "rot" else "T") + tok.lower()

    # Fallback parse from cond_id e.g. T_+Tx_10cm, R_-Rz_0.5deg, B_TRANS_005cm_pX, B_ROT_1p0deg_pRx
    if not axis or not sign or kind is None:
        m = re.search(r"([+-]?)([TRtr][XYZxyz])(?:[^A-Za-z0-9]|$)", cond_id)
        if m:
            if not sign and m.group(1):
                sign = m.group(1)
            tok = m.group(2)
            if not axis:
                axis = tok[0].upper() + tok[1].lower()
            if kind is None:
                kind = "trans" if tok[0].upper() == "T" else "rot"
    if not axis or not sign or kind is None:
        m2 = re.search(r"_([pn])([Rr]?[XYZxyz])$", cond_id)
        if m2:
            if not sign:
                sign = "+" if m2.group(1) == "p" else "-"
            tok = m2.group(2)
            if len(tok) == 2:
                axis = axis or ("R" + tok[1].lower())
                kind = kind or "rot"
            else:
                kind = kind or ("rot" if "ROT" in cond_id.upper() else "trans")
                axis = axis or (("R" if kind == "rot" else "T") + tok.lower())

    if kind is None:
        if _first_present(rm, ("mag_cm", "t_mag_cm", "magnitude_cm")) is not None:
            kind = "trans"
        elif _first_present(rm, ("mag_deg", "r_mag_deg", "magnitude_deg")) is not None:
            kind = "rot"
        elif _clean_float(rm.get("req_t_cm")) not in (None, 0.0):
            kind = "trans"
        elif _clean_float(rm.get("req_r_deg")) not in (None, 0.0):
            kind = "rot"

    if kind == "trans":
        mag = _clean_float(_first_present(rm, ("mag_cm", "t_mag_cm", "magnitude_cm", "req_t_cm", "mag")))
    elif kind == "rot":
        mag = _clean_float(_first_present(rm, ("mag_deg", "r_mag_deg", "magnitude_deg", "req_r_deg", "mag")))
    else:
        mag = _clean_float(_first_present(rm, ("mag",)))

    if mag is None:
        m_num = re.search(r"(\d+(?:[p.]\d+)?)\s*(cm|deg)", cond_id, flags=re.IGNORECASE)
        if m_num:
            mag = float(m_num.group(1).replace("p", "."))
            if kind is None:
                kind = "trans" if m_num.group(2).lower() == "cm" else "rot"

    return kind, axis, sign, mag


def _parse_joint_metadata(cond_id: str, run: dict[str, Any]) -> tuple[float | None, float | None, str]:
    rm = _run_with_meta(run)
    t_mag = _clean_float(_first_present(rm, ("t_mag_cm", "mag_cm", "trans_mag_cm", "t_cm_init_mag", "req_t_cm")))
    r_mag = _clean_float(_first_present(rm, ("r_mag_deg", "mag_deg", "rot_mag_deg", "r_deg_init_mag", "req_r_deg")))
    dir_id_raw = _first_present(rm, ("dir_id", "direction_id", "dir", "d_idx", "dir_idx"))
    dir_id = str(dir_id_raw) if dir_id_raw is not None else ""
    if t_mag is None:
        m = re.search(r"(?:[tT][_=]?|_)(\d+(?:[p.]\d+)?)\s*cm", cond_id)
        if m:
            t_mag = float(m.group(1).replace("p", "."))
    if r_mag is None:
        m = re.search(r"(?:[rR][_=]?|_)(\d+(?:[p.]\d+)?)\s*deg", cond_id)
        if m:
            r_mag = float(m.group(1).replace("p", "."))
    if not dir_id:
        m = re.search(r"(?:dir|d)[_=]?(\d+)", cond_id, flags=re.IGNORECASE)
        if m:
            dir_id = f"d{m.group(1)}"
    return t_mag, r_mag, dir_id


def _parse_ray_metadata(cond_id: str, run: dict[str, Any], default_ray_name: str | None = None) -> tuple[str, float | None, str | None]:
    rm = _run_with_meta(run)
    source_cond_raw = _first_present(rm, ("source_init", "source_cond", "from_cond", "endpoint", "base_cond"))
    source_cond = str(source_cond_raw) if source_cond_raw is not None else None
    ray_name_raw = _first_present(
        rm, ("ray_name", "ray_id", "dir_id", "ray", "source_init", "source_cond", "from_cond", "endpoint", "base_cond")
    )
    if ray_name_raw is not None:
        ray_name = str(ray_name_raw)
    elif default_ray_name is not None:
        ray_name = default_ray_name
    else:
        m_rn = re.match(r"^B_RAY_(.+)_a\d+", cond_id)
        ray_name = m_rn.group(1) if m_rn else cond_id
    alpha = _clean_float(_first_present(rm, ("alpha", "ray_alpha", "t")))
    if alpha is None:
        m = re.search(r"(?:alpha|a)[_=]?(\d+(?:\.\d+)?)", cond_id, flags=re.IGNORECASE)
        if m:
            s_a = m.group(1)
            alpha = float(s_a) / 100.0 if ("." not in s_a and len(s_a) == 3 and s_a.startswith("0")) else float(s_a)
    return ray_name, alpha, source_cond


def _evaluate_run_iteration(
    *,
    seq: str,
    cond_id: str,
    outer_iter: str,
    run: dict[str, Any],
    iter_rec: dict[str, Any],
    prev_X: np.ndarray | None,
    X_init: np.ndarray | None,
    X_gt: np.ndarray | None,
    X_gt_dt: np.ndarray | None,
    X_full_dt: np.ndarray | None,
    init_ok_fallback: bool,
) -> dict[str, Any]:
    """Compute unified normalized metrics for one (run, outer_iter) record."""
    X_final = _parse_pose4x4(
        _first_present(
            iter_rec, ("X_after_4x4", "X_4x4", "X_final_4x4", "X_out_4x4", "X_final", "X_opt_4x4", "X_opt", "X", "pose_4x4", "pose")
        )
    )

    init_ok_val = _clean_bool(_first_present(iter_rec, ("init_ok",)))
    if init_ok_val is None:
        init_ok_val = _clean_bool(_first_present(run, ("init_ok",)))
    init_ok = init_ok_fallback if init_ok_val is None else init_ok_val

    n_visible = _clean_int(_first_present(iter_rec, ("n_visible", "n_vis", "init_n_visible", "n_in_view")))
    if n_visible is None:
        n_visible = _clean_int(_first_present(run, ("n_visible", "n_vis", "init_n_visible", "n_in_view")))

    n_active = _clean_int(
        _first_present(iter_rec, ("n_active", "n_act", "init_n_active", "active_count", "final_n_active"))
    )
    if n_active is None:
        n_active = _clean_int(_first_present(run, ("n_active", "n_act", "init_n_active", "active_count")))

    skipped_raw = _clean_bool(
        _first_present(iter_rec, ("skipped_insufficient", "skipped", "insufficient_support"))
    )
    if skipped_raw is None:
        skipped_raw = _clean_bool(
            _first_present(run, ("skipped_insufficient", "skipped", "insufficient_support"))
        )
    skipped_insufficient = bool(skipped_raw) if skipped_raw is not None else False

    opt_status = _clean_int(_first_present(iter_rec, ("opt_status", "status", "scipy_status", "solver_status")))
    if opt_status is None:
        opt_status = _clean_int(_first_present(run, ("opt_status", "status", "scipy_status", "solver_status")))

    opt_success_raw = _clean_bool(_first_present(iter_rec, ("opt_success", "success")))
    if opt_success_raw is None:
        opt_success_raw = _clean_bool(_first_present(run, ("opt_success", "success")))

    hard_discard_raw = _clean_bool(_first_present(iter_rec, ("is_hard_discard", "hard_discard", "discarded")))
    if hard_discard_raw is None:
        hard_discard_raw = _clean_bool(_first_present(run, ("is_hard_discard", "hard_discard", "discarded")))
    is_hard_discard = bool(hard_discard_raw) if hard_discard_raw is not None else (opt_status == 0)

    # Initial vs GT error
    if X_init is not None and X_gt is not None:
        init_gt = eval_pose_vs_gt(X_init, X_gt)
        init_t_cm = float(init_gt["t_cm"])
        init_r_deg = float(init_gt["r_deg"])
    elif isinstance(run.get("eval_init"), dict):
        init_t_cm = _clean_float(run["eval_init"].get("t_cm"))
        init_r_deg = _clean_float(run["eval_init"].get("r_deg"))
    else:
        init_t_cm = _clean_float(_first_present(run, ("init_t_cm", "init_gt_t_cm")))
        init_r_deg = _clean_float(_first_present(run, ("init_r_deg", "init_gt_r_deg")))

    # Final vs GT error
    if X_final is not None and X_gt is not None:
        fin_gt = eval_pose_vs_gt(X_final, X_gt)
        gt_t_cm = float(fin_gt["t_cm"])
        gt_r_deg = float(fin_gt["r_deg"])
        joint_5_02 = int(fin_gt["joint_5_02"])
        joint_10_05 = int(fin_gt["joint_10_05"])
    elif isinstance(iter_rec.get("eval_after"), dict):
        ea = iter_rec["eval_after"]
        gt_t_cm = _clean_float(ea.get("t_cm"))
        gt_r_deg = _clean_float(ea.get("r_deg"))
        joint_5_02 = _clean_int(ea.get("joint_5_02"))
        joint_10_05 = _clean_int(ea.get("joint_10_05"))
    else:
        gt_t_cm = _clean_float(_first_present(iter_rec, ("gt_t_cm", "final_t_cm", "t_cm")))
        gt_r_deg = _clean_float(_first_present(iter_rec, ("gt_r_deg", "final_r_deg", "r_deg")))
        if gt_t_cm is not None and gt_r_deg is not None:
            joint_5_02 = int(gt_t_cm < 5.0 and gt_r_deg < 0.2)
            joint_10_05 = int(gt_t_cm < 10.0 and gt_r_deg < 0.5)
        else:
            joint_5_02 = _clean_int(_first_present(iter_rec, ("joint_5_02",)))
            joint_10_05 = _clean_int(_first_present(iter_rec, ("joint_10_05",)))

    # Distance to X_GT_DT and X_FULL_DT
    dT_gt, dR_gt, s_gt, m_gt, l_gt = _dist_and_equiv(X_final, X_gt_dt)
    dT_full, dR_full, s_full, m_full, l_full = _dist_and_equiv(X_final, X_full_dt)

    # Update step (I1: init->I1, I2: I1->I2)
    if prev_X is not None and X_final is not None:
        d_upd = pose_distance_se3(X_final, prev_X)
        update_t_cm: float | None = float(d_upd["dT_cm"])
        update_r_deg: float | None = float(d_upd["dR_deg"])
    else:
        update_t_cm = _clean_float(_first_present(iter_rec, ("update_t_cm", "step_t_cm")))
        update_r_deg = _clean_float(_first_present(iter_rec, ("update_r_deg", "step_r_deg")))

    # Init-to-final displacement
    if X_init is not None and X_final is not None:
        d_i2f = pose_distance_se3(X_final, X_init)
        init_to_final_t_cm: float | None = float(d_i2f["dT_cm"])
        init_to_final_r_deg: float | None = float(d_i2f["dR_deg"])
    else:
        init_to_final_t_cm = _clean_float(_first_present(iter_rec, ("init_to_final_t_cm", "disp_t_cm")))
        init_to_final_r_deg = _clean_float(_first_present(iter_rec, ("init_to_final_r_deg", "disp_r_deg")))

    final_cost = _clean_float(
        _first_present(iter_rec, ("cost_after", "final_cost", "cost", "opt_cost", "objective", "loss", "mean_cost"))
    )
    init_med_dt_px = _clean_float(
        _first_present(iter_rec, ("init_med_dt_px", "init_median_dt_px", "med_dt_px_init", "median_dt_px"))
    )
    if init_med_dt_px is None:
        init_med_dt_px = _clean_float(
            _first_present(run, ("init_med_dt_px", "init_median_dt_px", "med_dt_px_init", "median_dt_px"))
        )
    init_gate_survival = _clean_float(
        _first_present(iter_rec, ("init_gate_survival", "gate_survival_init", "init_inlier_rate", "gate_survival"))
    )
    if init_gate_survival is None:
        init_gate_survival = _clean_float(
            _first_present(run, ("init_gate_survival", "gate_survival_init", "init_inlier_rate", "gate_survival"))
        )
    nfev = _clean_int(_first_present(iter_rec, ("nfev", "n_fev", "func_evals")))
    if nfev is None:
        nfev = _clean_int(_first_present(run, ("nfev", "n_fev", "func_evals")))

    # Failure class with strict priority order F0 > F1 > F2 > F4 > F3 > F8/F6/F7/F5
    stored_fc = _first_present(iter_rec, ("failure_class",)) or _first_present(run, ("failure_class",))
    stored_fc_str = str(stored_fc).strip().upper() if stored_fc is not None else None
    pre_ok = (
        init_ok
        and (n_visible is None or n_visible >= DT_MIN_ACTIVE)
        and (not skipped_insufficient)
        and (n_active is None or n_active >= DT_MIN_ACTIVE)
        and (not is_hard_discard)
    )
    if opt_status is None and opt_success_raw is None and pre_ok and stored_fc_str in FAILURE_CLASS_SET:
        failure_class = stored_fc_str
    else:
        opt_success = (
            opt_success_raw
            if opt_success_raw is not None
            else (opt_status is not None and opt_status > 0)
        )
        failure_class = classify_failure(
            init_ok=init_ok,
            n_visible=n_visible,
            n_active=n_active,
            skipped_insufficient=skipped_insufficient,
            opt_status=opt_status,
            opt_success=opt_success,
            is_hard_discard=is_hard_discard,
            t_cm=gt_t_cm,
            r_deg=gt_r_deg,
        )

    return {
        "seq": seq,
        "cond_id": cond_id,
        "outer_iter": outer_iter,
        "X_final": X_final,
        "init_t_cm": init_t_cm,
        "init_r_deg": init_r_deg,
        "gt_t_cm": gt_t_cm,
        "gt_r_deg": gt_r_deg,
        "dT_to_gt_dt_cm": dT_gt,
        "dR_to_gt_dt_deg": dR_gt,
        "strict_eq_gt_dt": s_gt,
        "moderate_eq_gt_dt": m_gt,
        "loose_eq_gt_dt": l_gt,
        "dT_to_full_dt_cm": dT_full,
        "dR_to_full_dt_deg": dR_full,
        "strict_eq_full_dt": s_full,
        "moderate_eq_full_dt": m_full,
        "loose_eq_full_dt": l_full,
        "joint_5_02": joint_5_02,
        "joint_10_05": joint_10_05,
        "final_cost": final_cost,
        "update_t_cm": update_t_cm,
        "update_r_deg": update_r_deg,
        "init_to_final_t_cm": init_to_final_t_cm,
        "init_to_final_r_deg": init_to_final_r_deg,
        "init_med_dt_px": init_med_dt_px,
        "init_gate_survival": init_gate_survival,
        "n_active": n_active,
        "opt_status": opt_status,
        "nfev": nfev,
        "failure_class": failure_class,
    }


# ---------------------------------------------------------------------------
# Aggregation & Statistical Helpers (sequence-balanced macro means, radii, rays)
# ---------------------------------------------------------------------------
def _mean_finite(vals: list[float | int | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(sum(clean) / len(clean)) if clean else None


def _max_finite(vals: list[float | int | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(max(clean)) if clean else None


def _median_finite(vals: list[float | int | None]) -> float | None:
    clean = sorted(float(v) for v in vals if v is not None and math.isfinite(float(v)))
    if not clean:
        return None
    n = len(clean)
    mid = n // 2
    if n % 2 == 1:
        return float(clean[mid])
    return float(0.5 * (clean[mid - 1] + clean[mid]))


def _macro_seq_mean(rows: list[dict[str, Any]], key: str) -> float | None:
    by_seq: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = _clean_float(r.get(key))
        if v is not None:
            by_seq[str(r["seq"])].append(v)
    if not by_seq:
        return None
    seq_means = [sum(vs) / len(vs) for vs in by_seq.values()]
    return float(sum(seq_means) / len(seq_means))


def _worst_row(rows: list[dict[str, Any]], t_key: str = "final_t_cm", r_key: str = "final_r_deg") -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_score = -1.0
    for r in rows:
        t = _clean_float(r.get(t_key))
        rot = _clean_float(r.get(r_key))
        if t is None and rot is None:
            continue
        score = math.hypot((t or 0.0) / 5.0, (rot or 0.0) / 0.2)
        if score > best_score:
            best_score = score
            best = r
    return best


def _failure_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {fc: 0 for fc in FAILURE_CLASSES}
    for r in rows:
        fc = str(r.get("failure_class", ""))
        if fc in counts:
            counts[fc] += 1
    return counts


def _compute_basin_radii(mag_rates: list[tuple[float, float | None]]) -> dict[str, float | None]:
    """Return conservative monotonic and max-passing radii for 50%, 80%, 100% thresholds."""
    pairs = sorted((float(m), r) for m, r in mag_rates if r is not None)
    if not pairs:
        return {
            "r50": None,
            "r80": None,
            "r100": None,
            "max_passing_50": None,
            "max_passing_80": None,
            "max_passing_100": None,
        }
    out: dict[str, float | None] = {}
    for pct, thr in ((50, 0.50), (80, 0.80), (100, 1.0 - 1e-12)):
        mono_r = 0.0
        for m, r in pairs:
            if r >= thr:
                mono_r = m
            else:
                break
        passing = [m for m, r in pairs if r >= thr]
        out[f"r{pct}"] = float(mono_r)
        out[f"max_passing_{pct}"] = float(max(passing)) if passing else 0.0
    return out


def _summarize_axis_group(
    rows: list[dict[str, Any]],
    *,
    mag_key: str,
    axes_order: tuple[str, ...],
    subset_seqs: tuple[str, ...],
) -> dict[str, Any]:
    seq_set = set(subset_seqs)
    sub_rows = [r for r in rows if r["seq"] in seq_set and _clean_float(r.get(mag_key)) is not None]
    out: dict[str, Any] = {}
    for oi in OUTER_ITERS:
        oi_rows = [r for r in sub_rows if r["outer_iter"] == oi]
        if not oi_rows:
            continue
        mags = sorted({float(r[mag_key]) for r in oi_rows})
        by_mag: dict[str, Any] = {}
        radius_inputs: dict[str, list[tuple[float, float | None]]] = defaultdict(list)

        for mag in mags:
            mr = [r for r in oi_rows if abs(float(r[mag_key]) - mag) < 1e-9]
            seqs_present = sorted({str(r["seq"]) for r in mr})
            j5_macro = _macro_seq_mean(mr, "joint_5_02")
            j10_macro = _macro_seq_mean(mr, "joint_10_05")
            s_gt_macro = _macro_seq_mean(mr, "strict_eq_gt_dt")
            m_gt_macro = _macro_seq_mean(mr, "moderate_eq_gt_dt")
            l_gt_macro = _macro_seq_mean(mr, "loose_eq_gt_dt")
            s_full_macro = _macro_seq_mean(mr, "strict_eq_full_dt")
            m_full_macro = _macro_seq_mean(mr, "moderate_eq_full_dt")
            l_full_macro = _macro_seq_mean(mr, "loose_eq_full_dt")

            radius_inputs["joint_5_02_macro"].append((mag, j5_macro))
            radius_inputs["joint_10_05_macro"].append((mag, j10_macro))
            radius_inputs["strict_eq_gt_dt_macro"].append((mag, s_gt_macro))
            radius_inputs["moderate_eq_gt_dt_macro"].append((mag, m_gt_macro))
            radius_inputs["loose_eq_gt_dt_macro"].append((mag, l_gt_macro))

            per_axis: dict[str, Any] = {}
            per_axis_sign: dict[str, Any] = {}
            asymmetry: dict[str, Any] = {}
            for ax in axes_order:
                ax_rows = [r for r in mr if r.get("axis") == ax]
                per_axis[ax] = {
                    "n_runs": len(ax_rows),
                    "joint_5_02_macro": _macro_seq_mean(ax_rows, "joint_5_02"),
                    "joint_10_05_macro": _macro_seq_mean(ax_rows, "joint_10_05"),
                    "strict_eq_gt_dt_macro": _macro_seq_mean(ax_rows, "strict_eq_gt_dt"),
                    "mean_final_t_cm": _mean_finite([r.get("final_t_cm") for r in ax_rows]),
                    "mean_final_r_deg": _mean_finite([r.get("final_r_deg") for r in ax_rows]),
                }
                p_rows = [r for r in ax_rows if r.get("sign") == "+"]
                n_rows = [r for r in ax_rows if r.get("sign") == "-"]
                for sgn, s_rows in (("+", p_rows), ("-", n_rows)):
                    per_axis_sign[f"{sgn}{ax}"] = {
                        "n_runs": len(s_rows),
                        "joint_5_02_macro": _macro_seq_mean(s_rows, "joint_5_02"),
                        "joint_10_05_macro": _macro_seq_mean(s_rows, "joint_10_05"),
                        "strict_eq_gt_dt_macro": _macro_seq_mean(s_rows, "strict_eq_gt_dt"),
                        "mean_final_t_cm": _mean_finite([r.get("final_t_cm") for r in s_rows]),
                        "mean_final_r_deg": _mean_finite([r.get("final_r_deg") for r in s_rows]),
                    }
                p_rate = per_axis_sign[f"+{ax}"]["joint_5_02_macro"]
                n_rate = per_axis_sign[f"-{ax}"]["joint_5_02_macro"]
                asymmetry[ax] = {
                    "plus_rate_joint_5_02": p_rate,
                    "minus_rate_joint_5_02": n_rate,
                    "signed_diff_plus_minus": (p_rate - n_rate) if (p_rate is not None and n_rate is not None) else None,
                    "abs_diff": abs(p_rate - n_rate) if (p_rate is not None and n_rate is not None) else None,
                }

            w = _worst_row(mr, "final_t_cm", "final_r_deg")
            by_mag[f"{mag:g}"] = {
                "mag": mag,
                "n_seqs": len(seqs_present),
                "n_runs": len(mr),
                "joint_5_02_macro": j5_macro,
                "joint_10_05_macro": j10_macro,
                "joint_5_02_micro": _mean_finite([r.get("joint_5_02") for r in mr]),
                "joint_10_05_micro": _mean_finite([r.get("joint_10_05") for r in mr]),
                "strict_eq_gt_dt_macro": s_gt_macro,
                "moderate_eq_gt_dt_macro": m_gt_macro,
                "loose_eq_gt_dt_macro": l_gt_macro,
                "strict_eq_full_dt_macro": s_full_macro,
                "moderate_eq_full_dt_macro": m_full_macro,
                "loose_eq_full_dt_macro": l_full_macro,
                "mean_final_t_cm": _mean_finite([r.get("final_t_cm") for r in mr]),
                "max_final_t_cm": _max_finite([r.get("final_t_cm") for r in mr]),
                "mean_final_r_deg": _mean_finite([r.get("final_r_deg") for r in mr]),
                "max_final_r_deg": _max_finite([r.get("final_r_deg") for r in mr]),
                "mean_init_gate_survival": _mean_finite([r.get("init_gate_survival") for r in mr]),
                "worst_seq": w["seq"] if w else None,
                "worst_cond_id": w["cond_id"] if w else None,
                "worst_t_cm": w.get("final_t_cm") if w else None,
                "worst_r_deg": w.get("final_r_deg") if w else None,
                "worst_failure_class": w.get("failure_class") if w else None,
                "per_axis": per_axis,
                "per_axis_sign": per_axis_sign,
                "axis_plus_minus_asymmetry": asymmetry,
                "failure_class_counts": _failure_counts(mr),
            }

        radii = {k: _compute_basin_radii(v) for k, v in radius_inputs.items()}
        out[oi] = {
            "by_magnitude": by_mag,
            "basin_radii": radii,
        }
    return out


def _summarize_joint_group(rows: list[dict[str, Any]], *, subset_seqs: tuple[str, ...]) -> dict[str, Any]:
    seq_set = set(subset_seqs)
    sub_rows = [
        r
        for r in rows
        if r["seq"] in seq_set
        and _clean_float(r.get("t_mag_cm")) is not None
        and _clean_float(r.get("r_mag_deg")) is not None
    ]
    out: dict[str, Any] = {}
    for oi in OUTER_ITERS:
        oi_rows = [r for r in sub_rows if r["outer_iter"] == oi]
        if not oi_rows:
            continue
        cells_keys = sorted({(float(r["t_mag_cm"]), float(r["r_mag_deg"])) for r in oi_rows})
        cells: dict[str, Any] = {}
        c100 = 0
        c80 = 0
        c50 = 0
        for t_mag, r_mag in cells_keys:
            cr = [
                r
                for r in oi_rows
                if abs(float(r["t_mag_cm"]) - t_mag) < 1e-9 and abs(float(r["r_mag_deg"]) - r_mag) < 1e-9
            ]
            j5_macro = _macro_seq_mean(cr, "joint_5_02")
            j10_macro = _macro_seq_mean(cr, "joint_10_05")
            if j5_macro is not None:
                if j5_macro >= 1.0 - 1e-12:
                    c100 += 1
                if j5_macro >= 0.80:
                    c80 += 1
                if j5_macro >= 0.50:
                    c50 += 1
            w = _worst_row(cr, "final_t_cm", "final_r_deg")
            cells[f"t{t_mag:g}_r{r_mag:g}"] = {
                "t_mag_cm": t_mag,
                "r_mag_deg": r_mag,
                "n_seqs": len({str(r["seq"]) for r in cr}),
                "n_runs": len(cr),
                "joint_5_02_macro": j5_macro,
                "joint_10_05_macro": j10_macro,
                "joint_5_02_micro": _mean_finite([r.get("joint_5_02") for r in cr]),
                "joint_10_05_micro": _mean_finite([r.get("joint_10_05") for r in cr]),
                "strict_eq_gt_dt_macro": _macro_seq_mean(cr, "strict_eq_gt_dt"),
                "moderate_eq_gt_dt_macro": _macro_seq_mean(cr, "moderate_eq_gt_dt"),
                "loose_eq_gt_dt_macro": _macro_seq_mean(cr, "loose_eq_gt_dt"),
                "strict_eq_full_dt_macro": _macro_seq_mean(cr, "strict_eq_full_dt"),
                "moderate_eq_full_dt_macro": _macro_seq_mean(cr, "moderate_eq_full_dt"),
                "loose_eq_full_dt_macro": _macro_seq_mean(cr, "loose_eq_full_dt"),
                "mean_final_t_cm": _mean_finite([r.get("final_t_cm") for r in cr]),
                "mean_final_r_deg": _mean_finite([r.get("final_r_deg") for r in cr]),
                "worst_seq": w["seq"] if w else None,
                "worst_cond_id": w["cond_id"] if w else None,
                "worst_t_cm": w.get("final_t_cm") if w else None,
                "worst_r_deg": w.get("final_r_deg") if w else None,
                "failure_class_counts": _failure_counts(cr),
            }
        out[oi] = {
            "cells": cells,
            "grid_summary": {
                "n_cells": len(cells),
                "cells_100pct_joint_5_02": c100,
                "cells_80pct_joint_5_02": c80,
                "cells_50pct_joint_5_02": c50,
            },
        }
    return out


def _summarize_solution_equiv(rows: list[dict[str, Any]], *, subset_seqs: tuple[str, ...]) -> dict[str, Any]:
    seq_set = set(subset_seqs)
    sub = [r for r in rows if r["seq"] in seq_set]
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in sub:
        by_key[(str(r["group"]), str(r["cond_id"]), str(r["outer_iter"]))].append(r)
    out: dict[str, Any] = {}
    for (grp, cid, oi), grp_rows in sorted(by_key.items()):
        out.setdefault(grp, {}).setdefault(cid, {})[oi] = {
            "n_seqs": len({str(r["seq"]) for r in grp_rows}),
            "mean_gt_t_cm": _mean_finite([r.get("gt_t_cm") for r in grp_rows]),
            "median_gt_t_cm": _median_finite([r.get("gt_t_cm") for r in grp_rows]),
            "max_gt_t_cm": _max_finite([r.get("gt_t_cm") for r in grp_rows]),
            "mean_gt_r_deg": _mean_finite([r.get("gt_r_deg") for r in grp_rows]),
            "median_gt_r_deg": _median_finite([r.get("gt_r_deg") for r in grp_rows]),
            "max_gt_r_deg": _max_finite([r.get("gt_r_deg") for r in grp_rows]),
            "mean_dT_to_gt_dt_cm": _mean_finite([r.get("dT_to_gt_dt_cm") for r in grp_rows]),
            "mean_dR_to_gt_dt_deg": _mean_finite([r.get("dR_to_gt_dt_deg") for r in grp_rows]),
            "strict_eq_gt_dt_rate": _mean_finite([r.get("strict_eq_gt_dt") for r in grp_rows]),
            "moderate_eq_gt_dt_rate": _mean_finite([r.get("moderate_eq_gt_dt") for r in grp_rows]),
            "loose_eq_gt_dt_rate": _mean_finite([r.get("loose_eq_gt_dt") for r in grp_rows]),
            "mean_dT_to_full_dt_cm": _mean_finite([r.get("dT_to_full_dt_cm") for r in grp_rows]),
            "mean_dR_to_full_dt_deg": _mean_finite([r.get("dR_to_full_dt_deg") for r in grp_rows]),
            "strict_eq_full_dt_rate": _mean_finite([r.get("strict_eq_full_dt") for r in grp_rows]),
            "moderate_eq_full_dt_rate": _mean_finite([r.get("moderate_eq_full_dt") for r in grp_rows]),
            "loose_eq_full_dt_rate": _mean_finite([r.get("loose_eq_full_dt") for r in grp_rows]),
            "mean_common_cost_gt_dt": _mean_finite([r.get("common_cost_gt_dt") for r in grp_rows]),
            "mean_common_cost_full_dt": _mean_finite([r.get("common_cost_full_dt") for r in grp_rows]),
            "mean_jaccard_gt_dt": _mean_finite([r.get("jaccard_gt_dt") for r in grp_rows]),
            "mean_jaccard_full_dt": _mean_finite([r.get("jaccard_full_dt") for r in grp_rows]),
            "failure_class_counts": _failure_counts(grp_rows),
        }
    return out


def _is_nonincreasing(vals: list[float | None], tol: float = 1e-9) -> bool | None:
    clean = [v for v in vals if v is not None]
    if len(clean) < 2:
        return None
    return all(clean[i + 1] <= clean[i] + tol for i in range(len(clean) - 1))


def _is_nondecreasing(vals: list[float | None], tol: float = 1e-9) -> bool | None:
    clean = [v for v in vals if v is not None]
    if len(clean) < 2:
        return None
    return all(clean[i + 1] >= clean[i] - tol for i in range(len(clean) - 1))


def _summarize_exp114e_rays(
    ray_records: list[dict[str, Any]],
    equiv_114a_index: dict[tuple[str, str, str], dict[str, Any]],
    *,
    subset_seqs: tuple[str, ...],
) -> dict[str, Any]:
    seq_set = set(subset_seqs)
    sub = [r for r in ray_records if r["seq"] in seq_set and _clean_float(r.get("alpha")) is not None]
    if not sub:
        return {}
    by_ray: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sub:
        by_ray[str(r["ray_name"])].append(r)

    out: dict[str, Any] = {}
    for ray_name, rlist in sorted(by_ray.items()):
        # Determine optional source_cond for alpha=1.0 endpoint lookup in 114A
        source_cond = next((r.get("source_cond") for r in rlist if r.get("source_cond")), None)
        if source_cond is None and any(k[1] == ray_name for k in equiv_114a_index):
            source_cond = ray_name

        out[ray_name] = {}
        for oi in OUTER_ITERS:
            oi_rows = [r for r in rlist if r["outer_iter"] == oi]
            if not oi_rows:
                continue
            seqs_present = sorted({str(r["seq"]) for r in oi_rows})
            augmented: list[dict[str, Any]] = list(oi_rows)
            for seq in seqs_present:
                existing_alphas = {round(float(r["alpha"]), 6) for r in oi_rows if r["seq"] == seq}
                if 0.0 not in existing_alphas and (seq, GT_DT_COND_ID, oi) in equiv_114a_index:
                    ep0 = equiv_114a_index[(seq, GT_DT_COND_ID, oi)]
                    augmented.append(
                        {
                            "seq": seq,
                            "ray_name": ray_name,
                            "alpha": 0.0,
                            "outer_iter": oi,
                            "endpoint_source": "114A_A0_GT_DT",
                            "init_t_cm": ep0.get("init_t_cm"),
                            "init_r_deg": ep0.get("init_r_deg"),
                            "gt_t_cm": ep0.get("gt_t_cm"),
                            "gt_r_deg": ep0.get("gt_r_deg"),
                            "dT_to_gt_dt_cm": ep0.get("dT_to_gt_dt_cm"),
                            "dR_to_gt_dt_deg": ep0.get("dR_to_gt_dt_deg"),
                            "strict_eq_gt_dt": ep0.get("strict_eq_gt_dt"),
                            "moderate_eq_gt_dt": ep0.get("moderate_eq_gt_dt"),
                            "loose_eq_gt_dt": ep0.get("loose_eq_gt_dt"),
                            "joint_5_02": ep0.get("joint_5_02"),
                            "joint_10_05": ep0.get("joint_10_05"),
                            "failure_class": ep0.get("failure_class"),
                        }
                    )
                if (
                    source_cond is not None
                    and 1.0 not in existing_alphas
                    and (seq, source_cond, oi) in equiv_114a_index
                ):
                    ep1 = equiv_114a_index[(seq, source_cond, oi)]
                    augmented.append(
                        {
                            "seq": seq,
                            "ray_name": ray_name,
                            "alpha": 1.0,
                            "outer_iter": oi,
                            "endpoint_source": f"114A_{source_cond}",
                            "init_t_cm": ep1.get("init_t_cm"),
                            "init_r_deg": ep1.get("init_r_deg"),
                            "gt_t_cm": ep1.get("gt_t_cm"),
                            "gt_r_deg": ep1.get("gt_r_deg"),
                            "dT_to_gt_dt_cm": ep1.get("dT_to_gt_dt_cm"),
                            "dR_to_gt_dt_deg": ep1.get("dR_to_gt_dt_deg"),
                            "strict_eq_gt_dt": ep1.get("strict_eq_gt_dt"),
                            "moderate_eq_gt_dt": ep1.get("moderate_eq_gt_dt"),
                            "loose_eq_gt_dt": ep1.get("loose_eq_gt_dt"),
                            "joint_5_02": ep1.get("joint_5_02"),
                            "joint_10_05": ep1.get("joint_10_05"),
                            "failure_class": ep1.get("failure_class"),
                        }
                    )

            alphas = sorted({float(r["alpha"]) for r in augmented})
            by_alpha: dict[str, Any] = {}
            j5_series: list[float | None] = []
            dT_series: list[float | None] = []
            gt_t_series: list[float | None] = []
            alpha_j5_pairs: list[tuple[float, float | None]] = []
            for a in alphas:
                ar = [r for r in augmented if abs(float(r["alpha"]) - a) < 1e-9]
                j5 = _macro_seq_mean(ar, "joint_5_02")
                dt_gt = _mean_finite([r.get("dT_to_gt_dt_cm") for r in ar])
                gt_t = _mean_finite([r.get("gt_t_cm") for r in ar])
                j5_series.append(j5)
                dT_series.append(dt_gt)
                gt_t_series.append(gt_t)
                alpha_j5_pairs.append((a, j5))
                by_alpha[f"{a:g}"] = {
                    "alpha": a,
                    "n_seqs": len({str(r["seq"]) for r in ar}),
                    "joint_5_02_macro": j5,
                    "joint_10_05_macro": _macro_seq_mean(ar, "joint_10_05"),
                    "strict_eq_gt_dt_macro": _macro_seq_mean(ar, "strict_eq_gt_dt"),
                    "moderate_eq_gt_dt_macro": _macro_seq_mean(ar, "moderate_eq_gt_dt"),
                    "loose_eq_gt_dt_macro": _macro_seq_mean(ar, "loose_eq_gt_dt"),
                    "mean_init_t_cm": _mean_finite([r.get("init_t_cm") for r in ar]),
                    "mean_init_r_deg": _mean_finite([r.get("init_r_deg") for r in ar]),
                    "mean_gt_t_cm": gt_t,
                    "mean_gt_r_deg": _mean_finite([r.get("gt_r_deg") for r in ar]),
                    "mean_dT_to_gt_dt_cm": dt_gt,
                    "mean_dR_to_gt_dt_deg": _mean_finite([r.get("dR_to_gt_dt_deg") for r in ar]),
                    "failure_class_counts": _failure_counts(ar),
                }

            # Per-sequence monotonicity checks
            seq_mono_j5 = 0
            seq_checked = 0
            per_seq_thresholds: dict[str, Any] = {}
            for seq in seqs_present:
                sr = sorted(
                    [r for r in augmented if r["seq"] == seq],
                    key=lambda x: float(x["alpha"]),
                )
                s_j5 = [_clean_float(r.get("joint_5_02")) for r in sr]
                s_gt_t = [_clean_float(r.get("gt_t_cm")) for r in sr]
                s_dt_gt = [_clean_float(r.get("dT_to_gt_dt_cm")) for r in sr]
                m_j5 = _is_nonincreasing(s_j5)
                if m_j5 is not None:
                    seq_checked += 1
                    if m_j5:
                        seq_mono_j5 += 1
                passing = [float(r["alpha"]) for r in sr if r.get("joint_5_02") == 1]
                failing = [float(r["alpha"]) for r in sr if r.get("joint_5_02") == 0]
                loose_pass = [float(r["alpha"]) for r in sr if r.get("loose_eq_gt_dt") == 1]
                per_seq_thresholds[seq] = {
                    "is_monotone_nonincreasing_joint_5_02": m_j5,
                    "is_monotone_nondecreasing_gt_t_cm": _is_nondecreasing(s_gt_t),
                    "is_monotone_nondecreasing_dT_to_gt_dt_cm": _is_nondecreasing(s_dt_gt),
                    "max_passing_alpha_joint_5_02": max(passing) if passing else None,
                    "first_failing_alpha_joint_5_02": min(failing) if failing else None,
                    "max_passing_alpha_loose_eq_gt_dt": max(loose_pass) if loose_pass else None,
                }

            radii_alpha = _compute_basin_radii(alpha_j5_pairs)
            first_fail_macro = next(
                (a for a, r in alpha_j5_pairs if r is not None and r < 1.0 - 1e-12),
                None,
            )
            out[ray_name][oi] = {
                "source_cond": source_cond,
                "n_seqs": len(seqs_present),
                "by_alpha": by_alpha,
                "macro_monotone_nonincreasing_joint_5_02": _is_nonincreasing(j5_series),
                "macro_monotone_nondecreasing_gt_t_cm": _is_nondecreasing(gt_t_series),
                "macro_monotone_nondecreasing_dT_to_gt_dt_cm": _is_nondecreasing(dT_series),
                "seq_monotone_joint_5_02_count": seq_mono_j5,
                "seq_checked_count": seq_checked,
                "macro_first_failing_alpha_joint_5_02": first_fail_macro,
                "threshold_alpha_50": radii_alpha["r50"],
                "threshold_alpha_80": radii_alpha["r80"],
                "threshold_alpha_100": radii_alpha["r100"],
                "per_seq": per_seq_thresholds,
            }
    return out


def _build_failure_rows_and_summary(
    all_tagged_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    csv_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    for subset_name, subset_seqs in SUBSETS.items():
        seq_set = set(subset_seqs)
        sub_all = [r for r in all_tagged_rows if r["seq"] in seq_set]
        if not sub_all:
            continue
        summary[subset_name] = {}

        # Group by (group, bucket, outer_iter)
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        by_group_oi: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in sub_all:
            grp = str(r["group"])
            oi = str(r["outer_iter"])
            bucket = str(r["bucket"])
            grouped[(grp, bucket, oi)].append(r)
            by_group_oi[(grp, oi)].append(r)

        # Also add an "ALL" bucket per (group, outer_iter) for multi-bucket groups
        for (grp, oi), g_rows in by_group_oi.items():
            buckets_present = {str(r["bucket"]) for r in g_rows}
            if len(buckets_present) > 1:
                grouped[(grp, "ALL", oi)] = list(g_rows)

        for (grp, bucket, oi), b_rows in sorted(grouped.items()):
            total = len(b_rows)
            for fc in FAILURE_CLASSES:
                fc_rows = [r for r in b_rows if r.get("failure_class") == fc]
                cnt = len(fc_rows)
                w = _worst_row(fc_rows, "t_cm", "r_deg")
                csv_rows.append(
                    {
                        "subset": subset_name,
                        "group": grp,
                        "bucket": bucket,
                        "outer_iter": oi,
                        "failure_class": fc,
                        "count": cnt,
                        "total": total,
                        "fraction": float(cnt / total) if total > 0 else 0.0,
                        "worst_seq": w["seq"] if w else "",
                        "worst_t_cm": w.get("t_cm") if w else None,
                        "worst_r_deg": w.get("r_deg") if w else None,
                    }
                )

        for (grp, oi), g_rows in sorted(by_group_oi.items()):
            counts = _failure_counts(g_rows)
            total = len(g_rows)
            per_seq_worst: dict[str, Any] = {}
            for seq in sorted({str(r["seq"]) for r in g_rows}):
                sr = [r for r in g_rows if r["seq"] == seq]
                w = _worst_row(sr, "t_cm", "r_deg")
                if w is not None:
                    per_seq_worst[seq] = {
                        "failure_class": w.get("failure_class"),
                        "bucket": w.get("bucket"),
                        "cond_id": w.get("cond_id"),
                        "t_cm": w.get("t_cm"),
                        "r_deg": w.get("r_deg"),
                    }
            summary[subset_name].setdefault(grp, {})[oi] = {
                "total": total,
                "counts": counts,
                "fractions": {fc: (float(counts[fc] / total) if total > 0 else 0.0) for fc in FAILURE_CLASSES},
                "per_seq_worst": per_seq_worst,
            }

    return csv_rows, summary


def _build_hypotheses_evidence(
    *,
    equiv_summary_all11: dict[str, Any],
    table6_all11: dict[str, Any],
    table7_all11: dict[str, Any],
    table8_all11: dict[str, Any],
    rays_all11: dict[str, Any],
    failure_summary_all11: dict[str, Any],
) -> dict[str, Any]:
    a11 = equiv_summary_all11.get("114A", {})

    def _get_114a(cid: str, oi: str = "I2") -> dict[str, Any] | None:
        return a11.get(cid, {}).get(oi)

    # H1: Nominal / zero-t init fails vs A5 / A0
    a0 = _get_114a(GT_DT_COND_ID, "I2")
    a5 = _get_114a(FULL_DT_COND_ID, "I2")
    a1 = _get_114a("A1_NOMINAL_N0_DT", "I2")
    a1b = _get_114a("A1b_NOMINAL_N0_SURFACE_DT", "I2")
    a7 = _get_114a("A7_ROT_HE_ZERO_T_DT", "I2")
    if a5 and (a1 or a1b or a7):
        nom_t = (a1 or {}).get("mean_gt_t_cm")
        a5_t = a5.get("mean_gt_t_cm")
        if nom_t is not None and a5_t is not None:
            h1_status = "supported" if nom_t > a5_t + 1.0 else "not_supported"
        else:
            h1_status = "partially_supported"
    else:
        h1_status = "insufficient_data"

    # H2: Hand-eye & multi-scale initialization contribution
    a2 = _get_114a("A2_GLOBAL_HE_DT", "I2")
    a3 = _get_114a("A3_MULTI_HE_DT", "I2")
    a4a = _get_114a("A4a_GLOBAL_SCALE_FIXED_WINDOWS", "I2")
    a4b = _get_114a("A4b_GLOBAL_INIT_MULTI_SCALE", "I2")
    a5b = _get_114a("A5b_MULTI_INIT_GLOBAL_SCALE", "I2")
    if a2 and a3:
        t2, t3 = a2.get("mean_gt_t_cm"), a3.get("mean_gt_t_cm")
        if t2 is not None and t3 is not None:
            h2_status = "supported" if t3 < t2 else "not_supported"
        else:
            h2_status = "partially_supported"
    else:
        h2_status = "insufficient_data"

    # H3: Surface / Ground intermediate refinement contribution
    a6 = _get_114a("A6_MULTI_HE_GROUND_DT", "I2")
    if a3 and a5:
        t3, t5 = a3.get("mean_gt_t_cm"), a5.get("mean_gt_t_cm")
        if t3 is not None and t5 is not None:
            h3_status = "supported" if t5 < t3 else "not_supported"
        else:
            h3_status = "partially_supported"
    else:
        h3_status = "insufficient_data"

    # H4: Operational solution equivalence (114C) between A5 and A0_GT_DT
    if a5 and a0:
        mod_rate = a5.get("moderate_eq_gt_dt_rate")
        loose_rate = a5.get("loose_eq_gt_dt_rate")
        if mod_rate is not None and mod_rate >= 0.8:
            h4_status = "supported"
        elif loose_rate is not None and loose_rate >= 0.5:
            h4_status = "partially_supported"
        else:
            h4_status = "not_supported"
    else:
        h4_status = "insufficient_data"

    # H5: Local basin radii & failure mode breakdown (114B)
    t_i2 = table6_all11.get("I2", {})
    r_i2 = table7_all11.get("I2", {})
    j_i2 = table8_all11.get("I2", {})
    if t_i2 or r_i2 or j_i2:
        t_rad = t_i2.get("basin_radii", {}).get("joint_5_02_macro", {})
        r_rad = r_i2.get("basin_radii", {}).get("joint_5_02_macro", {})
        h5_status = "supported" if (t_rad.get("r100") is not None or r_rad.get("r100") is not None) else "partially_supported"
    else:
        t_rad = {}
        r_rad = {}
        h5_status = "insufficient_data"

    # H6: Ray interpolation degradation (114E)
    if rays_all11:
        mono_flags = [
            rays_all11[rn]["I2"]["macro_monotone_nonincreasing_joint_5_02"]
            for rn in rays_all11
            if "I2" in rays_all11[rn]
        ]
        if mono_flags and all(f is True for f in mono_flags):
            h6_status = "supported"
        elif any(f is True for f in mono_flags):
            h6_status = "partially_supported"
        else:
            h6_status = "not_supported"
    else:
        h6_status = "insufficient_data"

    return {
        "H1_initialization_necessity": {
            "id": "H1",
            "status": h1_status,
            "evidence_metrics": {
                "A0_GT_DT_I2_mean_gt_t_cm": a0.get("mean_gt_t_cm") if a0 else None,
                "A1_NOMINAL_N0_DT_I2_mean_gt_t_cm": a1.get("mean_gt_t_cm") if a1 else None,
                "A1b_NOMINAL_N0_SURFACE_DT_I2_mean_gt_t_cm": a1b.get("mean_gt_t_cm") if a1b else None,
                "A5_MULTI_HE_SURFACE_DT_I2_mean_gt_t_cm": a5.get("mean_gt_t_cm") if a5 else None,
                "A7_ROT_HE_ZERO_T_DT_I2_mean_gt_t_cm": a7.get("mean_gt_t_cm") if a7 else None,
            },
        },
        "H2_handeye_and_multiscale_init": {
            "id": "H2",
            "status": h2_status,
            "evidence_metrics": {
                "A2_GLOBAL_HE_DT_I2_mean_gt_t_cm": a2.get("mean_gt_t_cm") if a2 else None,
                "A3_MULTI_HE_DT_I2_mean_gt_t_cm": a3.get("mean_gt_t_cm") if a3 else None,
                "A4a_GLOBAL_SCALE_FIXED_WINDOWS_I2_mean_gt_t_cm": a4a.get("mean_gt_t_cm") if a4a else None,
                "A4b_GLOBAL_INIT_MULTI_SCALE_I2_mean_gt_t_cm": a4b.get("mean_gt_t_cm") if a4b else None,
                "A5b_MULTI_INIT_GLOBAL_SCALE_I2_mean_gt_t_cm": a5b.get("mean_gt_t_cm") if a5b else None,
            },
        },
        "H3_surface_and_ground_refinement": {
            "id": "H3",
            "status": h3_status,
            "evidence_metrics": {
                "A3_MULTI_HE_DT_I2_mean_gt_t_cm": a3.get("mean_gt_t_cm") if a3 else None,
                "A5_MULTI_HE_SURFACE_DT_I2_mean_gt_t_cm": a5.get("mean_gt_t_cm") if a5 else None,
                "A6_MULTI_HE_GROUND_DT_I2_mean_gt_t_cm": a6.get("mean_gt_t_cm") if a6 else None,
            },
        },
        "H4_operational_solution_equivalence": {
            "id": "H4",
            "status": h4_status,
            "note": NOTE_OPERATIONAL_EQUIV,
            "evidence_metrics": {
                "A5_vs_A0_strict_eq_rate_I2": a5.get("strict_eq_gt_dt_rate") if a5 else None,
                "A5_vs_A0_moderate_eq_rate_I2": a5.get("moderate_eq_gt_dt_rate") if a5 else None,
                "A5_vs_A0_loose_eq_rate_I2": a5.get("loose_eq_gt_dt_rate") if a5 else None,
                "A5_vs_A0_mean_dT_cm_I2": a5.get("mean_dT_to_gt_dt_cm") if a5 else None,
                "A5_vs_A0_mean_dR_deg_I2": a5.get("mean_dR_to_gt_dt_deg") if a5 else None,
            },
        },
        "H5_bounded_local_basin": {
            "id": "H5",
            "status": h5_status,
            "evidence_metrics": {
                "translation_basin_radii_cm_I2_joint_5_02": t_rad,
                "rotation_basin_radii_deg_I2_joint_5_02": r_rad,
                "joint_grid_summary_I2": j_i2.get("grid_summary") if j_i2 else None,
                "failure_counts_114B_TRANS_I2": (failure_summary_all11.get("114B_TRANS", {}).get("I2", {}) or {}).get("counts"),
                "failure_counts_114B_ROT_I2": (failure_summary_all11.get("114B_ROT", {}).get("I2", {}) or {}).get("counts"),
                "failure_counts_114B_JOINT_I2": (failure_summary_all11.get("114B_JOINT", {}).get("I2", {}) or {}).get("counts"),
            },
        },
        "H6_ray_interpolation_monotonicity": {
            "id": "H6",
            "status": h6_status,
            "evidence_metrics": {
                ray_name: {
                    "macro_monotone_I2": rays_all11[ray_name].get("I2", {}).get("macro_monotone_nonincreasing_joint_5_02"),
                    "threshold_alpha_50_I2": rays_all11[ray_name].get("I2", {}).get("threshold_alpha_50"),
                    "threshold_alpha_80_I2": rays_all11[ray_name].get("I2", {}).get("threshold_alpha_80"),
                    "threshold_alpha_100_I2": rays_all11[ray_name].get("I2", {}).get("threshold_alpha_100"),
                }
                for ray_name in sorted(rays_all11)
            },
        },
    }


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def build_basin_and_equiv_outputs(
    *,
    runs_dir: Path | str = RUNS_CACHE_DIR,
    inits_dir: Path | str = INITS_CACHE_DIR,
    out_dir: Path | str = OUT_DIR,
    seqs: tuple[str, ...] = ALL_SEQS,
) -> dict[str, Any]:
    runs_path = Path(runs_dir)
    inits_path = Path(inits_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    loaded_seqs_by_group: dict[str, list[str]] = {
        "INITS": [],
        "114A": [],
        "114B_AXIS": [],
        "114B_JOINT": [],
        "114E": [],
    }

    # Pre-load Agent A init files per sequence
    gt_by_seq: dict[str, np.ndarray | None] = {}
    inits_by_seq: dict[str, dict[str, dict[str, Any]]] = {}
    for seq in seqs:
        p = inits_path / f"seq_{seq}_inits.json"
        payload = _read_json_safe(p)
        if payload is not None:
            loaded_seqs_by_group["INITS"].append(seq)
            X_gt, init_map = _extract_inits_info(payload)
            gt_by_seq[seq] = X_gt
            inits_by_seq[seq] = init_map
        else:
            gt_by_seq[seq] = None
            inits_by_seq[seq] = {}

    # Pre-load 114A per sequence to extract reference poses X_GT_DT (A0) and X_FULL_DT (A5)
    payloads_114a: dict[str, dict[str, Any]] = {}
    ref_gt_dt: dict[tuple[str, str], np.ndarray] = {}
    ref_full_dt: dict[tuple[str, str], np.ndarray] = {}
    for seq in seqs:
        payload = _read_json_safe(runs_path / GROUP_FILES["114A"].format(seq=seq))
        if payload is None:
            continue
        loaded_seqs_by_group["114A"].append(seq)
        payloads_114a[seq] = payload
        if gt_by_seq.get(seq) is None:
            X_gt_p = _parse_pose4x4(
                _first_present(payload, ("X_gt_4x4", "X_gt", "gt_pose_4x4", "gt_pose", "gt"))
            )
            if X_gt_p is not None:
                gt_by_seq[seq] = X_gt_p
        for cond_id, raw_run in _extract_run_list(payload):
            if cond_id not in (GT_DT_COND_ID, FULL_DT_COND_ID):
                continue
            run = _resolve_alias_run(raw_run, payload)
            oi_map = _extract_outer_iters(run)
            for oi, rec in oi_map.items():
                pose = _parse_pose4x4(
                    _first_present(rec, ("X_after_4x4", "X_4x4", "X_final_4x4", "X_out_4x4", "X_final", "X_opt_4x4", "X_opt", "X", "pose_4x4", "pose"))
                )
                if pose is None:
                    continue
                if cond_id == GT_DT_COND_ID:
                    ref_gt_dt[(seq, oi)] = pose
                elif cond_id == FULL_DT_COND_ID:
                    ref_full_dt[(seq, oi)] = pose

    def _get_run_gt(seq: str, payload: dict[str, Any]) -> np.ndarray | None:
        X_gt = gt_by_seq.get(seq)
        if X_gt is None:
            X_gt = _parse_pose4x4(
                _first_present(payload, ("X_gt_4x4", "X_gt", "gt_pose_4x4", "gt_pose", "gt"))
            )
            if X_gt is None:
                try:
                    X_gt = np.asarray(load_seq_base_meta(seq)["X_gt"], dtype=np.float64)
                except Exception:
                    X_gt = None
            if X_gt is not None:
                gt_by_seq[seq] = X_gt
        return X_gt

    equiv_rows: list[dict[str, Any]] = []
    equiv_114a_index: dict[tuple[str, str, str], dict[str, Any]] = {}
    trans_rows: list[dict[str, Any]] = []
    rot_rows: list[dict[str, Any]] = []
    joint_rows: list[dict[str, Any]] = []
    ray_records: list[dict[str, Any]] = []
    failure_tagged_rows: list[dict[str, Any]] = []

    # ---- 1. Process 114A ----
    for seq in seqs:
        payload = payloads_114a.get(seq)
        if payload is None:
            continue
        X_gt = _get_run_gt(seq, payload)
        top_cs = payload.get("common_support")
        init_map = inits_by_seq.get(seq, {})
        for cond_id, raw_run in _extract_run_list(payload):
            run = _resolve_alias_run(raw_run, payload)
            init_entry = _lookup_init_entry(init_map, cond_id)
            X_init = _parse_pose4x4(_first_present(run, ("X_init_4x4", "X_init", "init_pose_4x4", "init_pose", "X_0")))
            if X_init is None and init_entry is not None:
                X_init = init_entry["X_init"]
            if X_init is None and cond_id == GT_DT_COND_ID:
                X_init = X_gt
            init_ok_fb = bool(init_entry["init_ok"]) if init_entry is not None else True
            oi_map = _extract_outer_iters(run)
            prev_X = X_init
            for oi in OUTER_ITERS:
                if oi not in oi_map:
                    continue
                m = _evaluate_run_iteration(
                    seq=seq,
                    cond_id=cond_id,
                    outer_iter=oi,
                    run=run,
                    iter_rec=oi_map[oi],
                    prev_X=prev_X,
                    X_init=X_init,
                    X_gt=X_gt,
                    X_gt_dt=ref_gt_dt.get((seq, oi)),
                    X_full_dt=ref_full_dt.get((seq, oi)),
                    init_ok_fallback=init_ok_fb,
                )
                if m["X_final"] is not None:
                    prev_X = m["X_final"]
                cc_gt, jac_gt = _extract_common_support(run, oi_map[oi], top_cs, cond_id, oi, "gt_dt")
                cc_full, jac_full = _extract_common_support(run, oi_map[oi], top_cs, cond_id, oi, "full_dt")
                row = {
                    "seq": seq,
                    "group": "114A",
                    "cond_id": cond_id,
                    "outer_iter": oi,
                    "gt_t_cm": m["gt_t_cm"],
                    "gt_r_deg": m["gt_r_deg"],
                    "dT_to_gt_dt_cm": m["dT_to_gt_dt_cm"],
                    "dR_to_gt_dt_deg": m["dR_to_gt_dt_deg"],
                    "strict_eq_gt_dt": m["strict_eq_gt_dt"],
                    "moderate_eq_gt_dt": m["moderate_eq_gt_dt"],
                    "loose_eq_gt_dt": m["loose_eq_gt_dt"],
                    "dT_to_full_dt_cm": m["dT_to_full_dt_cm"],
                    "dR_to_full_dt_deg": m["dR_to_full_dt_deg"],
                    "strict_eq_full_dt": m["strict_eq_full_dt"],
                    "moderate_eq_full_dt": m["moderate_eq_full_dt"],
                    "loose_eq_full_dt": m["loose_eq_full_dt"],
                    "final_cost": m["final_cost"],
                    "common_cost_gt_dt": cc_gt,
                    "common_cost_full_dt": cc_full,
                    "jaccard_gt_dt": jac_gt,
                    "jaccard_full_dt": jac_full,
                    "opt_status": m["opt_status"],
                    "update_t_cm": m["update_t_cm"],
                    "update_r_deg": m["update_r_deg"],
                    "init_to_final_t_cm": m["init_to_final_t_cm"],
                    "init_to_final_r_deg": m["init_to_final_r_deg"],
                    "failure_class": m["failure_class"],
                    "note": NOTE_OPERATIONAL_EQUIV,
                }
                equiv_rows.append(row)
                equiv_114a_index[(seq, cond_id, oi)] = {
                    **row,
                    "init_t_cm": m["init_t_cm"],
                    "init_r_deg": m["init_r_deg"],
                    "joint_5_02": m["joint_5_02"],
                    "joint_10_05": m["joint_10_05"],
                }
                failure_tagged_rows.append(
                    {
                        "seq": seq,
                        "group": "114A",
                        "bucket": cond_id,
                        "cond_id": cond_id,
                        "outer_iter": oi,
                        "failure_class": m["failure_class"],
                        "t_cm": m["gt_t_cm"],
                        "r_deg": m["gt_r_deg"],
                    }
                )

    # ---- 2. Process 114B Axis (translation & rotation) ----
    for seq in seqs:
        payload = _read_json_safe(runs_path / GROUP_FILES["114B_AXIS"].format(seq=seq))
        if payload is None:
            continue
        loaded_seqs_by_group["114B_AXIS"].append(seq)
        X_gt = _get_run_gt(seq, payload)
        init_map = inits_by_seq.get(seq, {})

        axis_batches: list[tuple[str | None, list[tuple[str, dict[str, Any]]]]] = []
        t_runs = _extract_run_list(payload, preferred_keys=("translation", "trans", "trans_runs", "translation_runs"))
        r_runs = _extract_run_list(payload, preferred_keys=("rotation", "rot", "rot_runs", "rotation_runs"))
        if t_runs or r_runs:
            if t_runs:
                axis_batches.append(("trans", t_runs))
            if r_runs:
                axis_batches.append(("rot", r_runs))
        else:
            axis_batches.append((None, _extract_run_list(payload)))

        for default_kind, batch in axis_batches:
            for cond_id, raw_run in batch:
                run = _resolve_alias_run(raw_run, payload)
                kind, axis, sign, mag = _parse_axis_metadata(cond_id, run, default_kind=default_kind)
                if kind not in ("trans", "rot"):
                    continue
                init_entry = _lookup_init_entry(init_map, cond_id)
                X_init = _parse_pose4x4(_first_present(run, ("X_init_4x4", "X_init", "init_pose_4x4", "init_pose", "X_0")))
                if X_init is None and init_entry is not None:
                    X_init = init_entry["X_init"]
                init_ok_fb = bool(init_entry["init_ok"]) if init_entry is not None else True
                oi_map = _extract_outer_iters(run)
                prev_X = X_init
                for oi in OUTER_ITERS:
                    if oi not in oi_map:
                        continue
                    m = _evaluate_run_iteration(
                        seq=seq,
                        cond_id=cond_id,
                        outer_iter=oi,
                        run=run,
                        iter_rec=oi_map[oi],
                        prev_X=prev_X,
                        X_init=X_init,
                        X_gt=X_gt,
                        X_gt_dt=ref_gt_dt.get((seq, oi)),
                        X_full_dt=ref_full_dt.get((seq, oi)),
                        init_ok_fallback=init_ok_fb,
                    )
                    if m["X_final"] is not None:
                        prev_X = m["X_final"]
                    common = {
                        "seq": seq,
                        "cond_id": cond_id,
                        "axis": axis,
                        "sign": sign,
                        "outer_iter": oi,
                        "init_t_cm": m["init_t_cm"],
                        "init_r_deg": m["init_r_deg"],
                        "final_t_cm": m["gt_t_cm"],
                        "final_r_deg": m["gt_r_deg"],
                        "dT_to_gt_dt_cm": m["dT_to_gt_dt_cm"],
                        "dR_to_gt_dt_deg": m["dR_to_gt_dt_deg"],
                        "strict_eq_gt_dt": m["strict_eq_gt_dt"],
                        "moderate_eq_gt_dt": m["moderate_eq_gt_dt"],
                        "loose_eq_gt_dt": m["loose_eq_gt_dt"],
                        "dT_to_full_dt_cm": m["dT_to_full_dt_cm"],
                        "dR_to_full_dt_deg": m["dR_to_full_dt_deg"],
                        "strict_eq_full_dt": m["strict_eq_full_dt"],
                        "moderate_eq_full_dt": m["moderate_eq_full_dt"],
                        "loose_eq_full_dt": m["loose_eq_full_dt"],
                        "joint_5_02": m["joint_5_02"],
                        "joint_10_05": m["joint_10_05"],
                        "failure_class": m["failure_class"],
                        "init_med_dt_px": m["init_med_dt_px"],
                        "init_gate_survival": m["init_gate_survival"],
                        "n_active": m["n_active"],
                        "opt_status": m["opt_status"],
                        "nfev": m["nfev"],
                    }
                    if kind == "trans":
                        trans_rows.append({"mag_cm": mag, **common})
                        bkt = f"t_{mag:g}cm" if mag is not None else "t_unknown"
                        grp_name = "114B_TRANS"
                    else:
                        rot_rows.append({"mag_deg": mag, **common})
                        bkt = f"r_{mag:g}deg" if mag is not None else "r_unknown"
                        grp_name = "114B_ROT"
                    failure_tagged_rows.append(
                        {
                            "seq": seq,
                            "group": grp_name,
                            "bucket": bkt,
                            "cond_id": cond_id,
                            "outer_iter": oi,
                            "failure_class": m["failure_class"],
                            "t_cm": m["gt_t_cm"],
                            "r_deg": m["gt_r_deg"],
                        }
                    )

    # ---- 3. Process 114B Joint ----
    for seq in seqs:
        payload = _read_json_safe(runs_path / GROUP_FILES["114B_JOINT"].format(seq=seq))
        if payload is None:
            continue
        loaded_seqs_by_group["114B_JOINT"].append(seq)
        X_gt = _get_run_gt(seq, payload)
        init_map = inits_by_seq.get(seq, {})
        for cond_id, raw_run in _extract_run_list(
            payload, preferred_keys=("runs", "joint_runs", "grid", "results", "items", "records", "entries")
        ):
            run = _resolve_alias_run(raw_run, payload)
            t_mag, r_mag, dir_id = _parse_joint_metadata(cond_id, run)
            init_entry = _lookup_init_entry(init_map, cond_id)
            X_init = _parse_pose4x4(_first_present(run, ("X_init_4x4", "X_init", "init_pose_4x4", "init_pose", "X_0")))
            if X_init is None and init_entry is not None:
                X_init = init_entry["X_init"]
            init_ok_fb = bool(init_entry["init_ok"]) if init_entry is not None else True
            oi_map = _extract_outer_iters(run)
            prev_X = X_init
            for oi in OUTER_ITERS:
                if oi not in oi_map:
                    continue
                m = _evaluate_run_iteration(
                    seq=seq,
                    cond_id=cond_id,
                    outer_iter=oi,
                    run=run,
                    iter_rec=oi_map[oi],
                    prev_X=prev_X,
                    X_init=X_init,
                    X_gt=X_gt,
                    X_gt_dt=ref_gt_dt.get((seq, oi)),
                    X_full_dt=ref_full_dt.get((seq, oi)),
                    init_ok_fallback=init_ok_fb,
                )
                if m["X_final"] is not None:
                    prev_X = m["X_final"]
                joint_rows.append(
                    {
                        "seq": seq,
                        "cond_id": cond_id,
                        "t_mag_cm": t_mag,
                        "r_mag_deg": r_mag,
                        "dir_id": dir_id,
                        "outer_iter": oi,
                        "init_t_cm": m["init_t_cm"],
                        "init_r_deg": m["init_r_deg"],
                        "final_t_cm": m["gt_t_cm"],
                        "final_r_deg": m["gt_r_deg"],
                        "dT_to_gt_dt_cm": m["dT_to_gt_dt_cm"],
                        "dR_to_gt_dt_deg": m["dR_to_gt_dt_deg"],
                        "strict_eq_gt_dt": m["strict_eq_gt_dt"],
                        "moderate_eq_gt_dt": m["moderate_eq_gt_dt"],
                        "loose_eq_gt_dt": m["loose_eq_gt_dt"],
                        "dT_to_full_dt_cm": m["dT_to_full_dt_cm"],
                        "dR_to_full_dt_deg": m["dR_to_full_dt_deg"],
                        "strict_eq_full_dt": m["strict_eq_full_dt"],
                        "moderate_eq_full_dt": m["moderate_eq_full_dt"],
                        "loose_eq_full_dt": m["loose_eq_full_dt"],
                        "joint_5_02": m["joint_5_02"],
                        "joint_10_05": m["joint_10_05"],
                        "failure_class": m["failure_class"],
                        "init_med_dt_px": m["init_med_dt_px"],
                        "init_gate_survival": m["init_gate_survival"],
                        "n_active": m["n_active"],
                        "opt_status": m["opt_status"],
                        "nfev": m["nfev"],
                    }
                )
                bkt = (
                    f"t_{t_mag:g}cm_r_{r_mag:g}deg"
                    if (t_mag is not None and r_mag is not None)
                    else "joint_unknown"
                )
                failure_tagged_rows.append(
                    {
                        "seq": seq,
                        "group": "114B_JOINT",
                        "bucket": bkt,
                        "cond_id": cond_id,
                        "outer_iter": oi,
                        "failure_class": m["failure_class"],
                        "t_cm": m["gt_t_cm"],
                        "r_deg": m["gt_r_deg"],
                    }
                )

    # ---- 4. Process 114E Rays ----
    for seq in seqs:
        payload = _read_json_safe(runs_path / GROUP_FILES["114E"].format(seq=seq))
        if payload is None:
            continue
        loaded_seqs_by_group["114E"].append(seq)
        X_gt = _get_run_gt(seq, payload)
        top_cs = payload.get("common_support")
        init_map = inits_by_seq.get(seq, {})

        ray_batches: list[tuple[str | None, list[tuple[str, dict[str, Any]]]]] = []
        if isinstance(payload.get("rays"), dict):
            for rn, val in payload["rays"].items():
                if isinstance(val, list):
                    ray_batches.append(
                        (
                            str(rn),
                            [
                                (
                                    str(_first_present(item, ("cond_id", "run_id", "id", "name")) or f"{rn}_a{item.get('alpha', i)}"),
                                    item,
                                )
                                for i, item in enumerate(val)
                                if isinstance(item, dict)
                            ],
                        )
                    )
                elif isinstance(val, dict):
                    # Could be nested alpha dict or single run dict
                    if any(k in val for k in ("outer_iters", "X_I1_4x4", "X_I2_4x4", "X_final_4x4", "alpha")):
                        ray_batches.append((str(rn), [(str(rn), val)]))
                    else:
                        ray_batches.append(
                            (
                                str(rn),
                                [
                                    (str(_first_present(v, ("cond_id", "run_id", "id")) or f"{rn}_{k}"), v)
                                    for k, v in val.items()
                                    if isinstance(v, dict)
                                ],
                            )
                        )
        else:
            ray_batches.append(
                (None, _extract_run_list(payload, preferred_keys=("runs", "rays", "results", "items", "records")))
            )

        for default_rn, batch in ray_batches:
            for cond_id, raw_run in batch:
                run = _resolve_alias_run(raw_run, payload)
                ray_name, alpha, source_cond = _parse_ray_metadata(cond_id, run, default_ray_name=default_rn)
                init_entry = _lookup_init_entry(init_map, cond_id)
                X_init = _parse_pose4x4(_first_present(run, ("X_init_4x4", "X_init", "init_pose_4x4", "init_pose", "X_0")))
                if X_init is None and init_entry is not None:
                    X_init = init_entry["X_init"]
                init_ok_fb = bool(init_entry["init_ok"]) if init_entry is not None else True
                oi_map = _extract_outer_iters(run)
                prev_X = X_init
                for oi in OUTER_ITERS:
                    if oi not in oi_map:
                        continue
                    m = _evaluate_run_iteration(
                        seq=seq,
                        cond_id=cond_id,
                        outer_iter=oi,
                        run=run,
                        iter_rec=oi_map[oi],
                        prev_X=prev_X,
                        X_init=X_init,
                        X_gt=X_gt,
                        X_gt_dt=ref_gt_dt.get((seq, oi)),
                        X_full_dt=ref_full_dt.get((seq, oi)),
                        init_ok_fallback=init_ok_fb,
                    )
                    if m["X_final"] is not None:
                        prev_X = m["X_final"]
                    cc_gt, jac_gt = _extract_common_support(run, oi_map[oi], top_cs, cond_id, oi, "gt_dt")
                    cc_full, jac_full = _extract_common_support(run, oi_map[oi], top_cs, cond_id, oi, "full_dt")
                    equiv_rows.append(
                        {
                            "seq": seq,
                            "group": "114E",
                            "cond_id": cond_id,
                            "outer_iter": oi,
                            "gt_t_cm": m["gt_t_cm"],
                            "gt_r_deg": m["gt_r_deg"],
                            "dT_to_gt_dt_cm": m["dT_to_gt_dt_cm"],
                            "dR_to_gt_dt_deg": m["dR_to_gt_dt_deg"],
                            "strict_eq_gt_dt": m["strict_eq_gt_dt"],
                            "moderate_eq_gt_dt": m["moderate_eq_gt_dt"],
                            "loose_eq_gt_dt": m["loose_eq_gt_dt"],
                            "dT_to_full_dt_cm": m["dT_to_full_dt_cm"],
                            "dR_to_full_dt_deg": m["dR_to_full_dt_deg"],
                            "strict_eq_full_dt": m["strict_eq_full_dt"],
                            "moderate_eq_full_dt": m["moderate_eq_full_dt"],
                            "loose_eq_full_dt": m["loose_eq_full_dt"],
                            "final_cost": m["final_cost"],
                            "common_cost_gt_dt": cc_gt,
                            "common_cost_full_dt": cc_full,
                            "jaccard_gt_dt": jac_gt,
                            "jaccard_full_dt": jac_full,
                            "opt_status": m["opt_status"],
                            "update_t_cm": m["update_t_cm"],
                            "update_r_deg": m["update_r_deg"],
                            "init_to_final_t_cm": m["init_to_final_t_cm"],
                            "init_to_final_r_deg": m["init_to_final_r_deg"],
                            "failure_class": m["failure_class"],
                            "note": NOTE_OPERATIONAL_EQUIV,
                        }
                    )
                    ray_records.append(
                        {
                            "seq": seq,
                            "cond_id": cond_id,
                            "ray_name": ray_name,
                            "source_cond": source_cond,
                            "alpha": alpha,
                            "outer_iter": oi,
                            "init_t_cm": m["init_t_cm"],
                            "init_r_deg": m["init_r_deg"],
                            "gt_t_cm": m["gt_t_cm"],
                            "gt_r_deg": m["gt_r_deg"],
                            "dT_to_gt_dt_cm": m["dT_to_gt_dt_cm"],
                            "dR_to_gt_dt_deg": m["dR_to_gt_dt_deg"],
                            "strict_eq_gt_dt": m["strict_eq_gt_dt"],
                            "moderate_eq_gt_dt": m["moderate_eq_gt_dt"],
                            "loose_eq_gt_dt": m["loose_eq_gt_dt"],
                            "joint_5_02": m["joint_5_02"],
                            "joint_10_05": m["joint_10_05"],
                            "failure_class": m["failure_class"],
                        }
                    )
                    bkt = f"{ray_name}_a{alpha:g}" if alpha is not None else ray_name
                    failure_tagged_rows.append(
                        {
                            "seq": seq,
                            "group": "114E",
                            "bucket": bkt,
                            "cond_id": cond_id,
                            "outer_iter": oi,
                            "failure_class": m["failure_class"],
                            "t_cm": m["gt_t_cm"],
                            "r_deg": m["gt_r_deg"],
                        }
                    )

    # Sort deterministically
    equiv_rows.sort(key=lambda r: (str(r["group"]), str(r["cond_id"]), str(r["seq"]), str(r["outer_iter"])))
    trans_rows.sort(
        key=lambda r: (
            str(r["seq"]),
            float(r["mag_cm"]) if r["mag_cm"] is not None else -1.0,
            str(r["axis"]),
            str(r["sign"]),
            str(r["outer_iter"]),
        )
    )
    rot_rows.sort(
        key=lambda r: (
            str(r["seq"]),
            float(r["mag_deg"]) if r["mag_deg"] is not None else -1.0,
            str(r["axis"]),
            str(r["sign"]),
            str(r["outer_iter"]),
        )
    )
    joint_rows.sort(
        key=lambda r: (
            str(r["seq"]),
            float(r["t_mag_cm"]) if r["t_mag_cm"] is not None else -1.0,
            float(r["r_mag_deg"]) if r["r_mag_deg"] is not None else -1.0,
            str(r["dir_id"]),
            str(r["outer_iter"]),
        )
    )

    failure_csv_rows, failure_summary = _build_failure_rows_and_summary(failure_tagged_rows)

    # Write all 5 CSV files
    write_csv_rows(
        out_path / "solution_equivalence.csv",
        SOLUTION_EQUIV_FIELDS,
        [_sanitize_row(r, SOLUTION_EQUIV_FIELDS) for r in equiv_rows],
    )
    write_csv_rows(
        out_path / "translation_basin.csv",
        TRANSLATION_BASIN_FIELDS,
        [_sanitize_row(r, TRANSLATION_BASIN_FIELDS) for r in trans_rows],
    )
    write_csv_rows(
        out_path / "rotation_basin.csv",
        ROTATION_BASIN_FIELDS,
        [_sanitize_row(r, ROTATION_BASIN_FIELDS) for r in rot_rows],
    )
    write_csv_rows(
        out_path / "joint_basin.csv",
        JOINT_BASIN_FIELDS,
        [_sanitize_row(r, JOINT_BASIN_FIELDS) for r in joint_rows],
    )
    write_csv_rows(
        out_path / "failure_analysis.csv",
        FAILURE_ANALYSIS_FIELDS,
        [_sanitize_row(r, FAILURE_ANALYSIS_FIELDS) for r in failure_csv_rows],
    )

    # Build summary JSON aggregates across subsets
    table6: dict[str, Any] = {}
    table7: dict[str, Any] = {}
    table8: dict[str, Any] = {}
    equiv_summary: dict[str, Any] = {}
    ray_summary: dict[str, Any] = {}

    for subset_name, subset_seqs in SUBSETS.items():
        if trans_rows:
            s6 = _summarize_axis_group(
                trans_rows, mag_key="mag_cm", axes_order=("Tx", "Ty", "Tz"), subset_seqs=subset_seqs
            )
            if s6:
                table6[subset_name] = s6
        if rot_rows:
            s7 = _summarize_axis_group(
                rot_rows, mag_key="mag_deg", axes_order=("Rx", "Ry", "Rz"), subset_seqs=subset_seqs
            )
            if s7:
                table7[subset_name] = s7
        if joint_rows:
            s8 = _summarize_joint_group(joint_rows, subset_seqs=subset_seqs)
            if s8:
                table8[subset_name] = s8
        if equiv_rows:
            se = _summarize_solution_equiv(equiv_rows, subset_seqs=subset_seqs)
            if se:
                equiv_summary[subset_name] = se
        if ray_records:
            sr = _summarize_exp114e_rays(ray_records, equiv_114a_index, subset_seqs=subset_seqs)
            if sr:
                ray_summary[subset_name] = sr

    loaded_groups = [g for g, lst in loaded_seqs_by_group.items() if lst]
    missing_groups = [g for g, lst in loaded_seqs_by_group.items() if not lst]

    summary_payload = _sanitize_json(
        {
            "experiment": EXPERIMENT_ID,
            "config_version": CONFIG_VERSION,
            "config_hash": CONFIG_HASH,
            "note": NOTE_OPERATIONAL_EQUIV,
            "equivalence_thresholds": {
                "strict": {"t_cm": EQUIV_STRICT_T_CM, "r_deg": EQUIV_STRICT_R_DEG},
                "moderate": {"t_cm": EQUIV_MOD_T_CM, "r_deg": EQUIV_MOD_R_DEG},
                "loose": {"t_cm": EQUIV_LOOSE_T_CM, "r_deg": EQUIV_LOOSE_R_DEG},
            },
            "loaded_groups": loaded_groups,
            "missing_groups": missing_groups,
            "loaded_seqs_by_group": loaded_seqs_by_group,
            "row_counts": {
                "solution_equivalence": len(equiv_rows),
                "translation_basin": len(trans_rows),
                "rotation_basin": len(rot_rows),
                "joint_basin": len(joint_rows),
                "failure_analysis": len(failure_csv_rows),
            },
            "output_files": {
                "solution_equivalence_csv": str(out_path / "solution_equivalence.csv"),
                "translation_basin_csv": str(out_path / "translation_basin.csv"),
                "rotation_basin_csv": str(out_path / "rotation_basin.csv"),
                "joint_basin_csv": str(out_path / "joint_basin.csv"),
                "failure_analysis_csv": str(out_path / "failure_analysis.csv"),
                "basin_analysis_summary_json": str(out_path / "basin_analysis_summary.json"),
            },
            "solution_equivalence_summary": equiv_summary,
            "table6_translation_basin": table6,
            "table7_rotation_basin": table7,
            "table8_joint_basin": table8,
            "exp114e_ray_analysis": ray_summary,
            "failure_summary": failure_summary,
            "hypotheses_evidence": _build_hypotheses_evidence(
                equiv_summary_all11=equiv_summary.get("All_11", {}),
                table6_all11=table6.get("All_11", {}),
                table7_all11=table7.get("All_11", {}),
                table8_all11=table8.get("All_11", {}),
                rays_all11=ray_summary.get("All_11", {}),
                failure_summary_all11=failure_summary.get("All_11", {}),
            ),
        }
    )
    # Validate strict RFC 8259 JSON (zero NaN/Infinity tokens) before atomic write
    json.dumps(summary_payload, allow_nan=False)
    write_json_atomic(out_path / "basin_analysis_summary.json", summary_payload)
    return summary_payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SPADE-EXP-114 Agent D: Basin & Convergence Analysis")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_CACHE_DIR)
    ap.add_argument("--inits-dir", type=Path, default=INITS_CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument(
        "--seqs",
        nargs="+",
        default=list(ALL_SEQS),
        help="Sequence IDs to scan (default: All-11)",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = build_basin_and_equiv_outputs(
        runs_dir=args.runs_dir,
        inits_dir=args.inits_dir,
        out_dir=args.out_dir,
        seqs=tuple(args.seqs),
    )
    print(
        f"EXP-114 Agent D complete | loaded={summary['loaded_groups']} "
        f"| missing={summary['missing_groups']} | rows={summary['row_counts']} "
        f"| out_dir={args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
