#!/usr/bin/env python3
"""MVS8-R: fixed-cloud constrained point-to-point ICP.

All translation parameters are in Camera2 axes, including reverse ICP.
No pose reconstruction, GT in fitting, scale changes, or soft priors.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from run_mvs_registration import (
    read, write, xyz_transform, xyz_only, target_cloud, voxel_ids,
    evaluate, icp_open3d, overlay, STAGES, REGISTRATION_ARMS,
    validate_extrinsic, kitti_gt_camera_lidar, evaluate_camera_lidar,
)


def constrained_icp(source, target, X0, axes, direction, stages=STAGES, iterations=50):
    """Exact fixed-pair least-squares translation in selected camera axes.

    Reverse NN query uses inverse rigid transform so the target tree is fixed.
    No rotation is estimated and no inactive translation component is changed.
    """
    X = validate_extrinsic(np.asarray(X0, float)).copy()
    axes = np.asarray(axes, dtype=int)
    if axes.ndim != 1 or len(axes)==0 or len(set(axes))!=len(axes) or not np.isin(axes,[0,1,2]).all():
        raise ValueError("Invalid free translation axes")
    if direction not in ("lidar_to_camera", "camera_to_lidar"):
        raise ValueError("Invalid direction")
    R = X[:3,:3].copy()
    reverse = direction == "camera_to_lidar"
    trace = []
    for h, gate in stages:
        s = source[voxel_ids(source,h)]
        t = target[voxel_ids(target,h)]
        rotated = s @ R.T
        tree = cKDTree(rotated if reverse else t)
        def pairs(offset):
            if reverse:
                d, ids = tree.query(t-offset, workers=1)
                keep = d<=gate
                residual = t[keep]-rotated[ids[keep]]-offset
            else:
                d, ids = tree.query(rotated+offset, workers=1)
                keep = d<=gate
                residual = t[ids[keep]]-rotated[keep]-offset
            return residual, d, keep
        def stats(d, keep):
            return dict(count=int(keep.sum()), fitness=float(keep.mean()),
                        euclidean_inlier_rmse_m=float(np.sqrt(np.mean(d[keep]**2))) if keep.any() else None,
                        clipped_rmse_m=float(np.sqrt(np.mean(np.minimum(d,gate)**2))))
        r,d,k = pairs(X[:3,3])
        stage = dict(voxel_m=h, gate_m=gate, direction=direction, source_count=len(t) if reverse else len(s),
                     target_count=len(s) if reverse else len(t), before=stats(d,k), iterations=[], status="max_iterations")
        for it in range(iterations):
            if len(r)<30:
                stage["status"]="insufficient_correspondences"; break
            step = np.zeros(3)
            step[axes] = r[:,axes].mean(axis=0)
            candidate = X[:3,3]+step
            rn,dn,kn = pairs(candidate)
            before, after = stats(d,k), stats(dn,kn)
            # The directed truncated quadratic is monotone for exact gated
            # translation updates; reject numerical violations or lost support.
            if len(rn)<30 or after["clipped_rmse_m"]>before["clipped_rmse_m"]+1e-10:
                stage["status"]="rejected_update"; break
            X[:3,3]=candidate
            stage["iterations"].append(dict(iteration=it, step_camera_m=step.tolist(), before=before, after=after))
            r,d,k=rn,dn,kn
            if (abs(after["fitness"]-before["fitness"])<1e-6 and
                abs(after["euclidean_inlier_rmse_m"]-before["euclidean_inlier_rmse_m"])<1e-6):
                stage["status"]="criteria_met";break
        stage["after"]=stats(d,k)
        stage["final_T_camera_lidar"]=X.tolist()
        trace.append(stage)
        if stage["status"] in ("insufficient_correspondences","rejected_update"):
            break
    frozen = np.setdiff1d(np.arange(3),axes)
    np.testing.assert_array_equal(X[:3,:3],X0[:3,:3])
    np.testing.assert_array_equal(X[frozen,3],X0[frozen,3])
    return X,trace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--b4",type=Path,required=True)
    p.add_argument("--c0",type=Path,required=True)
    p.add_argument("--pilot",type=Path,help="Optional MVS8 pilot for D1/D2; omit for C0 only")
    p.add_argument("--baseline-reg",type=Path,help="Existing MVS7 C0 registration folder for support and RA replay checks")
    p.add_argument("--calib",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--starts",nargs="+",choices=["HE","B4c"],default=["B4c"])
    p.add_argument("--save-overlays",action="store_true")
    a=p.parse_args()
    if a.out.exists():raise FileExistsError("Use fresh output")
    if len(set(a.starts))!=len(a.starts):p.error("Duplicate starts")
    ref=read(a.c0/"report.json"); prev=read(a.pilot/"summary.json") if a.pilot else None
    seg=int(a.c0.name.removeprefix("segment_"))
    anchor=int(ref["anchor_frame"])
    if prev is not None and (prev["status"]!="ok" or prev["segment"]!=seg or prev["anchor_frame"]!=anchor):
        raise ValueError("Pilot mismatch")
    arch=next(x for x in read(a.run/"summary.json")["segments"] if int(x["segment_id"])==seg)
    if int(arch["anchor_frame"])!=anchor:raise ValueError("Archived anchor mismatch")
    cfg=read(a.run/"config.json")
    if int(cfg.get("camera_index",2))!=2:raise ValueError("Expected Camera2")
    he=read(a.run/"segmented_handeye.json")["fit"]
    hs=next(x for x in he["segments"] if int(x["segment_id"])==seg)
    if not np.isclose(hs["sfm_scale_to_metric"],ref["sfm_scale_to_metric"],rtol=1e-9,atol=0):
        raise ValueError("Archived scale mismatch")
    if set(hs["image_names"])!=set(ref["selected_images"]):raise ValueError("Image membership mismatch")
    Xhe=validate_extrinsic(np.asarray(he["T_camera_lidar"],float))
    b=read(a.b4/"summary.json" if a.b4.is_dir() else a.b4)["experiments"]["B4c_w0.1"]
    if not b["success"]:raise ValueError("Invalid B4c")
    Xb=validate_extrinsic(np.asarray(b["final"]["T_camera_lidar"],float))
    Xgt=kitti_gt_camera_lidar(a.calib,2)
    starts={"HE":Xhe,"B4c":Xb}
    paths={"C0":a.c0}
    if a.pilot:paths.update({k:a.pilot/k/"mvs"/a.c0.name for k in ("D1","D2")})
    targets={}
    for name,folder in paths.items():
        report=read(folder/"report.json")
        if (report["status"]!="ok" or report["backends"]["pycolmap"]["status"]!="ok"
            or report["anchor_frame"]!=anchor or report["selected_images"]!=ref["selected_images"]
            or not np.isclose(report["sfm_scale_to_metric"],ref["sfm_scale_to_metric"],rtol=1e-9,atol=0)):
            raise ValueError(f"MVS provenance mismatch: {name}")
        if name!="C0":
            meta=report.get("pose_ablation") or {}
            if meta.get("arm")!=name or meta.get("oracle") is not False:
                raise ValueError(f"Wrong pose provenance: {name}")
            if not np.allclose(meta["input_T_camera_lidar"],Xhe if name=="D1" else Xb,rtol=0,atol=1e-8):
                raise ValueError(f"Pose input mismatch: {name}")
        elif report.get("pose_ablation") is not None:raise ValueError("Expected original C0")
        t,n=target_cloud(folder/"pycolmap"/"cloud_anchor_camera_m.ply")
        i=voxel_ids(t,.10); targets[name]=(t[i],n[i])
    raw=xyz_only(a.run/a.c0.name/"A0"/"cloud_voxel.ply")
    raw=raw[np.isfinite(raw).all(1)&(np.linalg.norm(raw,axis=1)<=67)]
    src=raw[voxel_ids(raw,.10)]
    # Exactly the original MVS7/8 overlap heuristic.
    mask=cKDTree(targets["C0"][0]).query(xyz_transform(src,Xhe),workers=1)[0]<=3.
    s=src[mask]
    for arm in ("D1","D2") if prev is not None else ():
        old=prev["arms"][arm]["runs"]["R0_HE"]["final_metrics"]
        if old["source_count"]!=len(s) or old["target_count"]!=len(targets[arm][0]):
            raise ValueError("Point count differs from MVS8")
    if len(s)<100:raise ValueError("Insufficient source")
    baseline=None
    if a.baseline_reg:
        old=read(a.baseline_reg/"summary.json")
        settings=old["settings"]
        if (old["segment"]!=seg or old["anchor"]!=anchor or old.get("oracle_mvs") is not False
            or old.get("pose_ablation") is not None or old["input_mvs_scale_multiplier"]!=1.
            or settings["iterations"]!=50 or settings["roi_distance_m"]!=3.
            or settings["stages"]!=[list(x) for x in STAGES]):
            raise ValueError("MVS7 C0 baseline mismatch")
        baseline=old["source_results"]["A0"]
        if (baseline["pre_roi_count"]!=len(src) or baseline["fixed_roi_count"]!=len(s)
            or baseline["source_frames"]!=arch["scan_frames"]):raise ValueError("Archived source mismatch")
        for label in a.starts:
            for direction in ("R0","R1"):
                oldrow=baseline["runs"][f"{direction}_{label}_o3d_point"]
                if (not np.allclose(oldrow["initial_T_camera_lidar"],starts[label],rtol=0,atol=1e-8)
                    or oldrow["final_metrics"]["target_count"]!=len(targets["C0"][0])):
                    raise ValueError("Baseline initial transform or target support mismatch")
    a.out.mkdir(parents=True)
    result=dict(status="running",segment=seg,anchor_frame=anchor,source_count=len(s),
                settings=dict(stages=STAGES,iterations=50,roi_distance_m=3.,starts=a.starts,
                              constraints={"RA":"SE3 native P2P","RB":"fixed R, free XYZ","RC":"fixed R and camera t_y, free XZ"}),
                inputs={k:str(v.resolve()) for k,v in paths.items()},
                baseline_reg=str(a.baseline_reg.resolve()) if a.baseline_reg else None,
                warning="GT only evaluation. RB/RC use custom exact translation updates and native-like stopping, not native Open3D. Same point sets, gates and stage schedule; constraints in camera axes. One segment, no held-out validation.",runs={})
    write(a.out/"summary.json",result)
    for geom,(t,n) in targets.items():
        for label in a.starts:
            X=starts[label]
            initial=evaluate(s,t,n,X)
            for direction in ("R0","R1"):
                d,stages=REGISTRATION_ARMS[direction]
                for constraint,axes in (("RA",None),("RB",[0,1,2]),("RC",[0,2])):
                    key=f"{geom}_{label}_{direction}_{constraint}"
                    print(key,flush=True)
                    if axes is None:
                        Y,trace=icp_open3d(s,t,n,X,method="o3d_point",stages=stages,iterations=50,direction=d)
                    else:
                        Y,trace=constrained_icp(s,t,X,axes,d,stages,50)
                    status="ok" if len(trace)==len(stages) and all(x["status"] in ("native_returned","criteria_met","max_iterations") for x in trace) else "incomplete"
                    err=evaluate_camera_lidar(Y,Xgt)
                    v=np.asarray(err["translation_error_vector_camera_m"])
                    row=dict(status=status,geometry=geom,start=label,direction=direction,constraint=constraint,
                             initial_T_camera_lidar=X.tolist(),final_T_camera_lidar=Y.tolist(),
                             initial_gt_error=evaluate_camera_lidar(X,Xgt),final_gt_error=err,
                             final_xz_error_m=float(np.linalg.norm(v[[0,2]])),
                             initial_metrics=initial,final_metrics=evaluate(s,t,n,Y),trace=trace)
                    if baseline is not None and geom=="C0" and constraint=="RA":
                        refrow=baseline["runs"][f"{direction}_{label}_o3d_point"]
                        Z=np.asarray(refrow["final_T_camera_lidar"],float)
                        from scipy.spatial.transform import Rotation
                        dt=float(np.linalg.norm(Y[:3,3]-Z[:3,3]))
                        dr=float(np.rad2deg(Rotation.from_matrix(Y[:3,:3]@Z[:3,:3].T).magnitude()))
                        row["baseline_replay"]={"translation_difference_m":dt,"rotation_difference_deg":dr,
                                                "within_1mm_0p01deg":dt<=.001 and dr<=.01,
                                                "archived_stage_statuses":[x["status"] for x in refrow["trace"]]}
                    result["runs"][key]=row
                    write(a.out/"summary.json",result)
                    if a.save_overlays:overlay(a.out/(key+".ply"),t,s,Y)
                    print(status,"t cm",100*err["translation_error_total_m"],"XZ cm",100*row["final_xz_error_m"],
                          "R deg",err["rotation_error_total_deg"],flush=True)
    result["status"]="ok" if all(r["status"]=="ok" for r in result["runs"].values()) else "incomplete"
    write(a.out/"summary.json",result)
    print(a.out/"summary.json")


if __name__=="__main__":
    main()
