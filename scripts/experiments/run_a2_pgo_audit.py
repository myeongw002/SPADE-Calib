#!/usr/bin/env python3
"""TP-A2: existing point-to-plane PGO on the exact archived A1 scan sets.

No SfM, HE, plane extraction, cross-modal ICP, MVS or Local GLIM.
A0/A1 are read-only archive controls. A2 fits without GT; only then evaluates.
The legacy PGO is a small-angle correction graph, not nonlinear SE(3) PGO.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from evaluate_a1_poses import (
    LAGS, apply_archive, evaluate_segment, find_run, read, validate,
)
from run_segment_pose_audit import errors, glim_array
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar
from spade_calib.io.kitti import accumulate_kitti_rigid_window
from spade_calib.lidar.joint_solver import JointSettings
from spade_calib.lidar.pgo_solver import PGOSettings, solve_pgo


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def atomic_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def fit_pgo(cfg, entry, dest):
    """Fit using only the archived LiDAR inputs and solver settings."""
    frames = entry["scan_frames"]
    anchor = int(entry["anchor_frame"])
    k = frames.index(anchor)
    if cfg.get("method") != "joint":
        raise ValueError("Expected archived A1 Joint run")
    if entry["arms"]["A1"]["pose_refinement"]["method"] != "Joint":
        raise ValueError("A1 must be Joint, not another PGO run")
    if entry["arms"]["A1"]["status"] != "ok":
        raise ValueError("A1 not successful")
    if not isinstance(frames, list) or len(frames) < 2:
        raise ValueError("Invalid archived scan list")
    settings = JointSettings(anchor_scan_id=k, legacy_roi=False,
                             iterations=int(cfg["iterations"]))
    pgo_settings = PGOSettings(pairs=settings, iterations=settings.iterations)
    start = perf_counter()
    cloud = accumulate_kitti_rigid_window(
        Path(cfg["lidar_dir"]), Path(cfg["glim"]),
        Path(cfg["sequence"]) / "times.txt", frames,
        target_frame_id=anchor, glim_first_frame=int(cfg.get("glim_first_frame", 0)),
        max_range_m=float(cfg["max_range"]))
    result = solve_pgo(cloud, pgo_settings)
    D = validate(result.transforms, len(frames))
    if result.anchor_scan_id != k or not np.allclose(D[k], np.eye(4), atol=1e-7, rtol=0):
        raise ValueError("PGO anchor mismatch")
    if not np.array_equal(result.scan_ids, np.arange(len(frames))):
        raise ValueError("PGO scan coverage mismatch")
    if not np.isfinite(result.corrections).all():
        raise ValueError("Nonfinite PGO corrections")
    if not np.allclose(Rotation.from_rotvec(result.corrections[:, 3:]).as_matrix(),
                       D[:, :3, :3], atol=1e-7, rtol=0):
        raise ValueError("PGO correction/matrix mismatch")
    dest.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(dest / "pose_corrections.npz",
                        frame_ids=np.asarray(frames, dtype=int),
                        transforms=D, corrections=result.corrections)
    fit = dict(method=result.method, anchor_scan_id=k, anchor_frame=anchor,
               scan_frames=frames, elapsed_s=perf_counter()-start,
               settings=dict(pgo_iterations=pgo_settings.iterations,
                             pair_max_nfev=pgo_settings.pair_max_nfev,
                             joint_pair_settings=vars(settings)),
               reports=list(result.iterations),
               warning="Legacy frozen point-to-plane pair estimates and linearized correction graph. Native solver return is not a convergence guarantee.")
    atomic_json(dest / "fit.json", fit)
    return D, fit


def evaluate_a2(seq, entry, L, G, first, D):
    frames = np.asarray(entry["scan_frames"], int)
    k = int(np.flatnonzero(frames == entry["anchor_frame"])[0])
    idx = frames - first
    if idx.min() < 0 or idx.max() >= len(L) or frames.min() < 0 or frames.max() >= len(G):
        raise ValueError("Pose coverage mismatch")
    A0, A2 = apply_archive(L[idx], D, k)
    GT = G[frames]
    metrics, rows = {}, []
    for label, ref in (("first", 0), ("anchor", k)):
        metric, e, r, d = errors(A2, GT, frames, ref, 10)
        metric["rpe_by_lag"] = {
            str(lag): errors(A2, GT, frames, ref, lag)[0]["rpe"] for lag in LAGS}
        metrics[label] = metric
        rows.extend(dict(sequence=seq, segment=int(entry["segment_id"]), arm="A2",
                         reference=label, frame=int(f), frame_offset=int(f-frames[ref]),
                         position_error_m=float(x), rotation_error_deg=float(y),
                         dx_m=float(v[0]), dy_m=float(v[1]), dz_m=float(v[2]))
                    for f,x,y,v in zip(frames,e,r,d))
    return metrics, rows, {
        "correction_position_p50_p90_max_m": np.percentile(
            np.linalg.norm(A2[:, :3, 3]-A0[:, :3, 3], axis=1), [50,90,100]).tolist(),
        "correction_rotation_p50_p90_max_deg": np.percentile(
            np.rad2deg(Rotation.from_matrix(D[:, :3, :3]).magnitude()), [50,90,100]).tolist(),
    }


def flatten(s):
    rows = []
    for label in ("first", "anchor"):
        row = dict(sequence=s["sequence"], segment=s["segment"], reference=label, n=s["n"])
        for arm in ("A0","A1","A2"):
            m = s["metrics"][arm][label]
            for key in ("position_rmse_m","rotation_rmse_deg",
                        "endpoint_position_m","endpoint_rotation_deg"):
                row[f"{arm}_{key}"] = m[key]
            for lag,q in m["rpe_by_lag"].items():
                for key in ("translation_rmse_m","rotation_rmse_deg"):
                    row[f"{arm}_rpe{lag}_{key}"] = q[key] if q else None
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kitti", type=Path, required=True)
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--sequences", nargs="+", default=["07","09","10"])
    p.add_argument("--segments", nargs="+", type=int, default=list(range(8)))
    p.add_argument("--run", type=Path, help="Explicit archive for one sequence")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true", help="Check archive inputs only")
    a = p.parse_args()
    if a.run and len(a.sequences)!=1:
        p.error("--run requires one sequence")
    if len(set(a.sequences))!=len(a.sequences) or len(set(a.segments))!=len(a.segments):
        p.error("Duplicate selections")
    if not a.dry_run:
        a.out.mkdir(parents=True, exist_ok=False)
    summaries, flat, rows = [], [], []
    expected = len(a.sequences)*len(a.segments)

    def save():
        if a.dry_run:
            return
        atomic_json(a.out/"summary.json", dict(
            expected=expected, processed=len(summaries),
            successful=sum(s["status"]=="ok" for s in summaries),
            warning="A0/A1 archive controls; A2 uses existing PGO without GT. No fitted SE3/Sim3 alignment. Identical scan IDs and anchor. Solver structure, correspondence refresh and regularization all differ between A1 and A2; not an isolated loss ablation.",
            segments=summaries))
        atomic_csv(a.out/"results.csv", flat)
        atomic_csv(a.out/"per_frame.csv", rows)

    for seq in a.sequences:
        try:
            run = a.run or find_run(a.outputs,seq)
            cfg = read(run/"config.json")
            entries = {int(e["segment_id"]):e for e in read(run/"summary.json")["segments"]}
            _, L = glim_array(Path(cfg["glim"]))
            first = int(cfg.get("glim_first_frame",0))
            raw = np.loadtxt(a.kitti/"data_odometry_poses"/"poses"/f"{seq}.txt", ndmin=2)
            if raw.shape[1]!=12 or not np.isfinite(raw).all():
                raise ValueError("Invalid GT")
            G = np.repeat(np.eye(4)[None],len(raw),axis=0)
            G[:,:3,:]=raw.reshape(-1,3,4)
            G=G@kitti_gt_camera_lidar(a.kitti/"data_odometry_calib"/"sequences"/seq/"calib.txt",0)
            validate(G,len(G))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            for seg in a.segments:
                summaries.append(dict(sequence=seq,segment=seg,status="failed",reason=str(exc)))
            print(f"{seq}: FAILED {exc}",flush=True)
            save()
            continue
        for seg in a.segments:
            try:
                entry=entries[seg]
                s,r=evaluate_segment(run,seq,entry,L,G,first,LAGS)
                if s["method"]!="Joint" or cfg.get("method")!="joint":
                    raise ValueError("Expected archived Joint A1")
                frames=entry["scan_frames"]
                for f in frames:
                    path=Path(cfg["lidar_dir"])/f"{f:06d}.bin"
                    if not path.is_file() or path.stat().st_size<=0 or path.stat().st_size%16:
                        raise FileNotFoundError(f"Invalid archived scan: {path}")
                if not (Path(cfg["sequence"])/"times.txt").is_file():
                    raise FileNotFoundError("Missing times.txt")
                print(f"{seq}/seg{seg:02d}: {len(frames)} scans, anchor {entry['anchor_frame']}",flush=True)
                if a.dry_run:
                    summaries.append(dict(sequence=seq,segment=seg,status="ok"))
                    continue
                dest=a.out/seq/f"seg{seg:02d}"/"A2"
                D,fit=fit_pgo(cfg,entry,dest)
                metric,rr,correction=evaluate_a2(seq,entry,L,G,first,D)
                s["metrics"]["A2"]=metric
                s["A2_fit"]=fit
                s["A2_correction"]=correction
                f=flatten(s)
                summaries.append(s);flat.extend(f);rows.extend(r+rr)
                vals=[s["metrics"][arm]["anchor"]["position_rmse_m"]*100 for arm in ("A0","A1","A2")]
                print(f"{seq}/seg{seg:02d} anchor RMSE (cm): A0={vals[0]:.2f} A1={vals[1]:.2f} A2={vals[2]:.2f}",flush=True)
            except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError) as exc:
                summaries.append(dict(sequence=seq,segment=seg,status="failed",reason=str(exc)))
                print(f"{seq}/seg{seg:02d}: FAILED {exc}",flush=True)
            save()
    n=sum(s["status"]=="ok" for s in summaries)
    print(f"{n}/{expected} {'validated' if a.dry_run else 'evaluated'}",flush=True)
    return int(n!=expected)


if __name__=="__main__":
    raise SystemExit(main())
