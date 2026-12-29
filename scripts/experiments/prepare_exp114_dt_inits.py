#!/usr/bin/env python3
"""Prepare per-sequence group init JSONs for exp114_dt_runner.py.

Reads INITS_CACHE_DIR/seq_{seq}_inits.json (from exp114_motion_surface.py)
and writes atomically:
  - seq_{seq}_114a_f384.json      (11 core conditions)
  - seq_{seq}_114f.json           (6 frame-budget conditions)
  - seq_{seq}_114e_rays_f384.json (up to 15 geodesic ray interpolations)
  - seq_{seq}_114b_axis_f384.json (72 decoupled axis perturbations)
  - seq_{seq}_114b_joint_f384.json (200 antipodal joint perturbations)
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
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp114_common import (
    ALL_SEQS,
    CONFIG_HASH,
    CONFIG_VERSION,
    CORE_CONDITIONS,
    EXPERIMENT_ID,
    INITS_CACHE_DIR,
    JOINT_N_DIRECTIONS,
    JOINT_SEED,
    RAY_ALPHAS,
    load_seq_base_meta,
    write_json_atomic,
)
from exp114_perturbations import (
    DEFAULT_RAY_SOURCES,
    build_axis_perturbations,
    build_joint_perturbations,
    build_ray_interpolations,
)

BUDGET_CONDITIONS_114F: tuple[str, ...] = (
    "A0_GT_DT",
    "A1_NOMINAL_N0_DT",
    "A2_GLOBAL_HE_DT",
    "A3_MULTI_HE_DT",
    "A6_MULTI_HE_GROUND_DT",
    "A5_MULTI_HE_SURFACE_DT",
)


def _task_to_entry(task: dict[str, Any]) -> dict[str, Any]:
    meta = dict(task.get("meta", {}))
    X = np.asarray(task["X_init"], dtype=np.float64)
    return {
        "condition_id": str(task["cond_id"]),
        "category": str(task.get("category", "")),
        "init_ok": True,
        "X_init_4x4": X.tolist(),
        **meta,
        "meta": meta,
    }


def prepare_seq(seq: str) -> dict[str, int]:
    seq_s = str(seq).zfill(2)
    inits_p = INITS_CACHE_DIR / f"seq_{seq_s}_inits.json"
    if not inits_p.is_file():
        raise FileNotFoundError(f"Missing {inits_p}")
    raw = json.loads(inits_p.read_text(encoding="utf-8"))
    conds = raw["conditions"]

    base = load_seq_base_meta(seq_s)
    X_gt = np.asarray(base["X_gt"], dtype=np.float64)

    def _wrap(group: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "experiment": EXPERIMENT_ID,
            "config_version": CONFIG_VERSION,
            "config_hash": CONFIG_HASH,
            "seq": seq_s,
            "group": group,
            "items": items,
        }

    # 114a_f384
    items_114a: list[dict[str, Any]] = []
    for cid in CORE_CONDITIONS:
        ce = conds[cid]
        items_114a.append({
            "condition_id": cid,
            "init_ok": bool(ce.get("init_ok", False)),
            "X_init_4x4": ce.get("X_init_4x4"),
            "fp": ce.get("fp"),
            "error": ce.get("error"),
            "diagnostic_only": bool(ce.get("diagnostic_only", False)),
            "uses_multiscale_sfm": ce.get("uses_multiscale_sfm"),
            "uses_surface": ce.get("uses_surface"),
        })
    write_json_atomic(INITS_CACHE_DIR / f"seq_{seq_s}_114a_f384.json", _wrap("114a_f384", items_114a))

    # 114f
    items_114f = [it for it in items_114a if it["condition_id"] in BUDGET_CONDITIONS_114F]
    write_json_atomic(INITS_CACHE_DIR / f"seq_{seq_s}_114f.json", _wrap("114f", items_114f))

    # 114e_rays_f384
    named_inits: dict[str, np.ndarray | None] = {}
    for src in DEFAULT_RAY_SOURCES:
        ce = conds.get(src)
        if ce and ce.get("init_ok") and ce.get("X_init_4x4") is not None:
            named_inits[src] = np.asarray(ce["X_init_4x4"], dtype=np.float64)
        else:
            named_inits[src] = None
    ray_tasks = build_ray_interpolations(
        seq_s, X_gt, named_inits, alphas=RAY_ALPHAS, source_names=DEFAULT_RAY_SOURCES
    )
    items_114e = [_task_to_entry(t) for t in ray_tasks]
    write_json_atomic(
        INITS_CACHE_DIR / f"seq_{seq_s}_114e_rays_f384.json", _wrap("114e_rays_f384", items_114e)
    )

    # 114b_axis_f384
    axis_tasks = build_axis_perturbations(seq_s, X_gt)
    items_axis = [_task_to_entry(t) for t in axis_tasks]
    write_json_atomic(
        INITS_CACHE_DIR / f"seq_{seq_s}_114b_axis_f384.json", _wrap("114b_axis_f384", items_axis)
    )

    # 114b_joint_f384
    joint_tasks = build_joint_perturbations(seq_s, X_gt, seed=JOINT_SEED, n_dirs=JOINT_N_DIRECTIONS)
    items_joint = [_task_to_entry(t) for t in joint_tasks]
    write_json_atomic(
        INITS_CACHE_DIR / f"seq_{seq_s}_114b_joint_f384.json", _wrap("114b_joint_f384", items_joint)
    )

    return {
        "114a": len(items_114a),
        "114f": len(items_114f),
        "114e": len(items_114e),
        "114b_axis": len(items_axis),
        "114b_joint": len(items_joint),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare EXP-114 DT group init JSONs")
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    args = parser.parse_args()
    for seq in args.seqs:
        cnt = prepare_seq(seq)
        print(f"[Seq {str(seq).zfill(2)}] prepared {cnt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
