#!/usr/bin/env python3
"""TP-A1: evaluate archived A0 and A1 LiDAR poses; no fitting or L1.
A1 transforms are target-frame corrections, NOT absolute poses.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from run_segment_pose_audit import glim_array, errors
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar

LAGS = (1, 5, 10, 20, 40)


def read(path):
    return json.loads(Path(path).read_text())


def relative(T, k):
    return np.linalg.inv(T[k]) @ T


def validate(T, n):
    T = np.asarray(T, float)
    if T.shape != (n, 4, 4) or not np.isfinite(T).all():
        raise ValueError("Invalid SE3 shape or nonfinite values")
    R = T[:, :3, :3]
    if (not np.allclose(T[:, 3], [0, 0, 0, 1], atol=1e-8, rtol=0)
        or not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-5, rtol=0)
        or not np.allclose(np.linalg.det(R), 1, atol=1e-5, rtol=0)):
        raise ValueError("Invalid SE3 matrices")
    return T


def apply_archive(L, D, anchor):
    """L: world-from-sensor; D: anchor-frame correction acting on points."""
    L = validate(L, len(L))
    D = validate(D, len(L))
    if not np.allclose(D[anchor], np.eye(4), atol=1e-7, rtol=0):
        raise ValueError("A1 fixed-anchor correction is not identity")
    A0 = relative(L, anchor)
    A1 = D @ A0
    validate(A1, len(L))
    return A0, A1


def find_run(root, seq):
    candidates = [root / "handeye" / seq / f"segment{seq}_trial1",
                  root / f"segment{seq}_trial1"]
    good = [p for p in candidates if (p / "config.json").is_file()
            and (p / "summary.json").is_file()]
    if not good:
        raise FileNotFoundError(f"No archived reconstruction for {seq}: {candidates}")
    if len(good) > 1 and good[0].resolve() != good[1].resolve():
        raise ValueError(f"Ambiguous archives for {seq}: {good}; use --run")
    return good[0]


def evaluate_segment(run, seq, entry, L, G, first, lags):
    seg = int(entry["segment_id"])
    path = run / f"segment_{seg:02d}" / "A1" / "pose_corrections.npz"
    if entry["arms"].get("A0", {}).get("status") != "ok":
        raise ValueError("A0 archive not successful")
    if entry["arms"].get("A1", {}).get("status") != "ok":
        raise ValueError("A1 archive not successful")
    with np.load(path, allow_pickle=False) as z:
        frames = z["frame_ids"]
        D = z["transforms"]
        corrections = z["corrections"]
    if (frames.ndim != 1 or frames.dtype.kind not in "iu" or len(frames) < 2
        or np.any(np.diff(frames) <= 0) or frames.tolist() != entry["scan_frames"]):
        raise ValueError("Archived scan membership/order mismatch")
    anchor = int(entry["anchor_frame"])
    ix = np.flatnonzero(frames == anchor)
    if len(ix) != 1:
        raise ValueError("Anchor missing")
    k = int(ix[0])
    for arm in ("A0", "A1"):
        if entry["arms"][arm]["pose_refinement"]["anchor_scan_id"] != k:
            raise ValueError("Anchor index mismatch")
    if (corrections.shape != (len(frames), 6) or not np.isfinite(corrections).all()
        or not np.allclose(corrections[k], 0, atol=1e-7, rtol=0)):
        raise ValueError("Invalid saved correction vectors")
    D = validate(D, len(frames))
    if not np.allclose(Rotation.from_rotvec(corrections[:, 3:]).as_matrix(),
                       D[:, :3, :3], atol=1e-7, rtol=0):
        raise ValueError("Correction rotation does not match archived matrices")
    idx = frames - first
    if idx.min() < 0 or idx.max() >= len(L) or frames.min() < 0 or frames.max() >= len(G):
        raise ValueError("GT/GLIM pose coverage mismatch")
    A0, A1 = apply_archive(L[idx], D, k)
    GT = G[frames]
    summary = dict(sequence=seq, segment=seg, status="ok", n=len(frames),
                   first_frame=int(frames[0]), last_frame=int(frames[-1]),
                   anchor_frame=anchor, method=entry["arms"]["A1"]["pose_refinement"]["method"],
                   archive=str(path.resolve()), scan_stride_contiguous=bool(np.all(np.diff(frames)==1)),
                   refinement_iterations=entry["arms"]["A1"]["pose_refinement"]["iterations"],
                   correction_position_p50_p90_max_m=np.percentile(
                       np.linalg.norm(A1[:, :3, 3]-A0[:, :3, 3], axis=1), [50,90,100]).tolist(),
                   correction_rotation_p50_p90_max_deg=np.percentile(np.rad2deg(
                       Rotation.from_matrix(D[:, :3, :3]).magnitude()), [50,90,100]).tolist(),
                   metrics={})
    rows = []
    for arm, T in (("A0", A0), ("A1", A1)):
        summary["metrics"][arm] = {}
        for label, ref in (("first", 0), ("anchor", k)):
            metric, e, r, d = errors(T, GT, frames, ref, 10)
            metric["rpe_by_lag"] = {str(lag): errors(T, GT, frames, ref, lag)[0]["rpe"]
                                    for lag in lags}
            summary["metrics"][arm][label] = metric
            rows.extend(dict(sequence=seq, segment=seg, arm=arm, reference=label,
                             frame=int(f), frame_offset=int(f-frames[ref]),
                             position_error_m=float(x), rotation_error_deg=float(y),
                             dx_m=float(v[0]), dy_m=float(v[1]), dz_m=float(v[2]))
                        for f,x,y,v in zip(frames,e,r,d))
    return summary, rows


def self_test():
    # Noncommuting correction and initial pose, with a nonidentity world anchor.
    L = np.repeat(np.eye(4)[None], 3, axis=0)
    L[:, :3, 3] = [[4,1,3], [5,1,3], [6,2,3]]
    L[:, :3, :3] = Rotation.from_euler("z", [20,30,40], degrees=True).as_matrix()
    D = np.repeat(np.eye(4)[None], 3, axis=0)
    D[0,:3,:3] = Rotation.from_euler("x", 10, degrees=True).as_matrix()
    D[0,:3,3] = [0.1,0.2,0.3]
    A0,A1 = apply_archive(L,D,1)
    p = np.array([1.,2.,3.,1.])
    assert np.allclose(A1[0] @ p, D[0] @ (np.linalg.inv(L[1]) @ (L[0] @ p)))
    assert not np.allclose(A1[0], A0[0] @ D[0])
    assert np.allclose(A1[1], np.eye(4))
    m,*_ = errors(A1,A1,np.arange(3),0,1)
    assert m["position_rmse_m"] < 1e-12 and m["rotation_rmse_deg"] < 1e-10
    print("Composition/gauge synthetic checks passed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kitti", type=Path)
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--sequences", nargs="+", default=["07","09","10"])
    p.add_argument("--segments", nargs="+", type=int, default=list(range(8)))
    p.add_argument("--run", type=Path, help="Explicit archive for a single sequence")
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return 0
    if not a.kitti or not a.out or (a.run and len(a.sequences)!=1):
        p.error("--kitti and --out required; --run only for one sequence")
    if len(set(a.sequences))!=len(a.sequences) or len(set(a.segments))!=len(a.segments):
        p.error("Duplicate sequence or segment selection")
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    summaries=[]; rows=[]; flat=[]
    for seq in a.sequences:
        try:
            run = a.run or find_run(a.outputs, seq)
            cfg=read(run/"config.json")
            entries=read(run/"summary.json")["segments"]
            byseg={int(e["segment_id"]):e for e in entries}
            _, L=glim_array(Path(cfg["glim"]))
            raw=np.loadtxt(a.kitti/"data_odometry_poses"/"poses"/f"{seq}.txt", ndmin=2)
            if raw.shape[1]!=12 or not np.isfinite(raw).all():
                raise ValueError("Invalid GT poses")
            G=np.repeat(np.eye(4)[None],len(raw),axis=0)
            G[:,:3,:]=raw.reshape(-1,3,4)
            G=G@kitti_gt_camera_lidar(a.kitti/"data_odometry_calib"/"sequences"/seq/"calib.txt",0)
            validate(G,len(G))
            first=int(cfg.get("glim_first_frame",0))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            for seg in a.segments:
                summaries.append(dict(sequence=seq,segment=seg,status="failed",reason=str(exc)))
            print(f"{seq}: FAILED {exc}",flush=True)
            continue
        for seg in a.segments:
            try:
                s,r=evaluate_segment(run,seq,byseg[seg],L,G,first,LAGS)
                summaries.append(s);rows.extend(r)
                for label in ("first","anchor"):
                    x,y=(s["metrics"][arm][label] for arm in ("A0","A1"))
                    f=dict(sequence=seq,segment=seg,reference=label,n=s["n"],method=s["method"])
                    for arm,m in (("A0",x),("A1",y)):
                        for key in ("position_rmse_m","rotation_rmse_deg","endpoint_position_m","endpoint_rotation_deg"):
                            f[f"{arm}_{key}"]=m[key]
                        for lag,q in m["rpe_by_lag"].items():
                            f[f"{arm}_rpe{lag}_translation_rmse_m"]=q["translation_rmse_m"] if q else None
                            f[f"{arm}_rpe{lag}_rotation_rmse_deg"]=q["rotation_rmse_deg"] if q else None
                    flat.append(f)
                x,y=(s["metrics"][arm]["anchor"]["position_rmse_m"] for arm in ("A0","A1"))
                print(f"{seq}/seg{seg:02d} anchor RMSE: {100*x:.2f} -> {100*y:.2f} cm",flush=True)
            except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
                summaries.append(dict(sequence=seq,segment=seg,status="failed",reason=str(exc)))
                print(f"{seq}/seg{seg:02d}: FAILED {exc}",flush=True)
    result=dict(expected=len(a.sequences)*len(a.segments),successful=sum(s["status"]=="ok" for s in summaries),
                warning="Evaluation only; no fitting, no L1. A0/A1 on exact same archived scan IDs. GLIM row mapping as in original reconstruction. GT defines LiDAR frame, not fit alignment.",
                segments=summaries)
    (a.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for name,data in (("results.csv",flat),("per_frame.csv",rows)):
        if data:
            with (a.out/name).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]))
                w.writeheader();w.writerows(data)
    print(f"{result['successful']}/{result['expected']} successful; {a.out}",flush=True)
    return int(result["successful"]!=result["expected"])


if __name__=="__main__":
    raise SystemExit(main())
