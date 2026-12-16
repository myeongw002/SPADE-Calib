#!/usr/bin/env python3
"""MVS5: fixed-scale dense 3D-3D registration pilot, no plane extraction.

All source clouds are in anchor LiDAR axes, target in metric anchor Camera2.
GT-pose accumulation and GT starts are diagnostic only. Archived A0 is
GLIM rigid and uses the original reconstruction's input channel count.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar, evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import validate_extrinsic
from spade_calib.io.kitti import accumulate_kitti_rigid_window

STAGES = ((.50, 1.50), (.20, .60), (.10, .25))
REGISTRATION_ARMS = {
    "R0": ("lidar_to_camera", STAGES),
    "R1": ("camera_to_lidar", STAGES),
    "R2": ("lidar_to_camera", ((.10, .30),)),
    "R3": ("camera_to_lidar", ((.10, .30),)),
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def xyz_transform(p, X):
    return p @ X[:3,:3].T + X[:3,3]


def voxel_ids(p, h):
    if h <= 0:
        raise ValueError("Voxel must be positive")
    _, i = np.unique(np.floor(p/h).astype(np.int64), axis=0, return_index=True)
    return np.sort(i)


def xyz_only(path):
    import open3d as o3d
    pc = o3d.io.read_point_cloud(str(path))
    p = np.asarray(pc.points).copy()
    if not len(p) or not np.isfinite(p).all():
        raise ValueError(f"Empty/nonfinite PLY: {path}")
    return p


def target_cloud(path):
    import open3d as o3d
    pc = o3d.io.read_point_cloud(str(path))
    p, n = np.asarray(pc.points), np.asarray(pc.normals)
    if p.shape != n.shape or not len(p):
        raise ValueError("Expected MVS point normals")
    mag = np.linalg.norm(n, axis=1)
    r = np.linalg.norm(p, axis=1)
    keep = np.isfinite(p).all(1)&np.isfinite(n).all(1)&(mag>1e-8)&(r>=1)&(r<=65)
    if keep.sum()<100:
        raise ValueError("Insufficient valid target")
    return p[keep], n[keep]/mag[keep,None]


def gt_relative_lidar(poses, anchor, frame, X0):
    """poses: T_world_camera0; X0: T_camera0_lidar, NOT Camera2."""
    return np.linalg.inv(X0) @ np.linalg.inv(poses[anchor]) @ poses[frame] @ X0


def gt_raw64(scan_dir, frames, anchor, gt_poses, calib):
    poses = np.loadtxt(gt_poses, ndmin=2)
    if poses.shape[1] != 12 or not np.isfinite(poses).all() or max(frames)>=len(poses):
        raise ValueError("Invalid GT poses or frame range")
    T = np.repeat(np.eye(4)[None],len(poses),axis=0)
    T[:,:3,:] = poses.reshape(-1,3,4)
    X0 = kitti_gt_camera_lidar(calib,0)
    chunks = []
    for f in frames:
        a = np.fromfile(scan_dir/f"{f:06d}.bin",dtype="<f4")
        if not len(a) or len(a)%4:
            raise ValueError(f"Invalid raw scan {f}")
        p = a.reshape(-1,4)[:,:3].astype(float)
        r = np.linalg.norm(p,axis=1)
        p = p[np.isfinite(p).all(1)&(r>=1)&(r<=80)]
        p = xyz_transform(p,gt_relative_lidar(T,anchor,f,X0))
        chunks.append(p[np.linalg.norm(p,axis=1)<=67])
    return np.concatenate(chunks)


def statistics(d):
    d = np.asarray(d,float)
    if not len(d):
        return None
    return dict(count=len(d), rmse_m=float(np.sqrt(np.mean(d*d))),
                abs_p50_p90_m=np.percentile(abs(d),[50,90]).tolist())


def correspond(source, target, normals, tree, X, gate):
    p = xyz_transform(source,X)
    d,j = tree.query(p,workers=1)
    i = np.flatnonzero(d<=gate)
    return p[i],target[j[i]],normals[j[i]],d,i


def jacobian(p,n,lever):
    # Left rotation and additive left-frame displacement of all transformed points:
    # p_new = Exp(w) p + v; solve using x=[lever*w,v] in metres.
    return np.column_stack((np.cross(p,n)/lever,n))


def spectrum(J,w,lever):
    if not len(J):
        return None
    _,s,V = np.linalg.svd(J*np.sqrt(w[:,None]/len(J)),full_matrices=False)
    s=np.pad(s,(0,6-len(s)))
    rank=int(np.sum(s>max(1e-10,.01*s[0])))
    return dict(normalized_jacobian_singular_values=s.tolist(),rank_rel_1pct=rank,
                condition=float(s[0]/s[-1]) if s[-1]>1e-10 else None,
                weakest_scaled_direction=V[-1].tolist(),rotation_lever_m=lever,
                warning="Fixed current correspondences, robust-weighted local proxy; not calibrated covariance.")


def robust_cost(r,delta):
    a=np.abs(r)
    return float(np.mean(np.where(a<=delta,.5*r*r,delta*(a-.5*delta))))


def robust_weights(r,delta):
    return np.minimum(1.,delta/np.maximum(np.abs(r),1e-12))


def update(X,dx,lever,alpha=1.):
    R=Rotation.from_rotvec(dx[:3]*alpha/lever).as_matrix()
    Y=np.eye(4)
    Y[:3,:3]=R@X[:3,:3]
    Y[:3,3]=R@X[:3,3]+alpha*dx[3:]
    return Y


def evaluate(source,target,normals,X,gate=.25,lever=10.):
    tree=cKDTree(target)
    p,q,n,d,i=correspond(source,target,normals,tree,X,gate)
    r=np.einsum("ij,ij->i",p-q,n)
    reverse=cKDTree(xyz_transform(source,X)).query(target,workers=1)[0]
    return dict(source_count=len(source), target_count=len(target), threshold_m=gate,
                source_inlier_fraction=len(i)/len(source),
                source_nn_inliers=statistics(d[i]),source_nn_all=statistics(d),
                source_nn_clipped_rmse_m=float(np.sqrt(np.mean(np.minimum(d,gate)**2))),
                target_nn_all=statistics(reverse),target_within_gate_fraction=float(np.mean(reverse<=gate)),
                point_to_plane_inliers=statistics(r),
                local_spectrum=spectrum(jacobian(p,n,lever),robust_weights(r,.10),lever),
                warning="ROI chosen at HE before all fits; reverse metric on full target is not visibility-corrected completeness.")


def icp(source,target,normals,X0,method="plane",stages=STAGES,iterations=50,lever=10.):
    """Robust ICP with hard NN gate and fixed-correspondence backtracking.

    SVD least-squares uses a tiny numerical cutoff (not an observability prior).
    No GT, scale, pose or motion residuals inside this optimizer.
    """
    X=validate_extrinsic(np.asarray(X0,float)).copy()
    if method not in ("plane","point"):
        raise ValueError("Unknown ICP method")
    trace=[]
    for h,gate in stages:
        s=source[voxel_ids(source,h)]
        k=voxel_ids(target,h); t=target[k]; n=normals[k]
        tree=cKDTree(t)
        delta=max(.05,gate/3)
        stage=dict(voxel_m=h,gate_m=gate,huber_m=delta,iterations=[],status="max_iterations")
        for it in range(iterations):
            p,q,m,d,ids=correspond(s,t,n,tree,X,gate)
            if len(ids)<30:
                stage["status"]="insufficient_correspondences"
                break
            if method=="plane":
                r=np.einsum("ij,ij->i",p-q,m)
                J=jacobian(p,m,lever)
                w=robust_weights(r,delta)
            else:
                e=p-q
                r=np.linalg.norm(e,axis=1)
                # Cartesian residual Jacobian -[p]_x/lever, I.
                x,y,z=p.T; zero=np.zeros(len(p))
                B=np.stack([zero,z,-y,-z,zero,x,y,-x,zero],axis=1).reshape(-1,3,3)/lever
                J=np.concatenate([B,np.broadcast_to(np.eye(3),(len(p),3,3))],axis=2).reshape(-1,6)
                w=np.repeat(robust_weights(r,delta),3)
            rhs=r if method=="plane" else e.ravel()
            root=np.sqrt(w)
            dx=np.linalg.lstsq(J*root[:,None],-rhs*root,rcond=1e-6)[0]
            # Same trust-region step cap for all initializations.
            ratio=max(1.,np.linalg.norm(dx[:3])/lever/np.deg2rad(2),np.linalg.norm(dx[3:])/.30)
            dx/=ratio
            cost=robust_cost(r,delta)
            accepted=False
            for a in (1.,.5,.25,.125,.0625):
                R=Rotation.from_rotvec(a*dx[:3]/lever).as_matrix()
                pp=p@R.T+a*dx[3:]
                rr=(np.einsum("ij,ij->i",pp-q,m) if method=="plane" else np.linalg.norm(pp-q,axis=1))
                after=robust_cost(rr,delta)
                if after<=cost+1e-12:
                    X=update(X,dx,lever,a); accepted=True
                    break
            row=dict(iteration=it,inliers=len(ids),fitness=len(ids)/len(s),
                     fixed_pair_cost_before=cost,accepted=accepted)
            if accepted:
                row.update(fixed_pair_cost_after=after,rotation_step_deg=float(np.rad2deg(np.linalg.norm(a*dx[:3])/lever)),
                           translation_step_m=float(np.linalg.norm(a*dx[3:])))
            stage["iterations"].append(row)
            if not accepted:
                stage["status"]="line_search_stalled";break
            if np.linalg.norm(a*dx)<1e-5:
                stage["status"]="small_step";break
        trace.append(stage)
        print(f"  voxel {h:.2f}: {stage['status']}, {len(stage['iterations'])} iterations",flush=True)
    return X,trace


def split_similarity(S):
    """S maps metric LiDAR to nominal MVS camera units: S p = a R p + b.

    Correct the camera cloud about the anchor camera origin by k=1/a.
    Physical extrinsic is X=[R,b/a]; never scale the metric LiDAR geometry.
    """
    S=np.asarray(S,float)
    if S.shape!=(4,4) or not np.isfinite(S).all() or not np.allclose(S[3],[0,0,0,1],atol=1e-8):
        raise ValueError("Invalid similarity matrix")
    A=S[:3,:3]
    singular=np.linalg.svd(A,compute_uv=False)
    a=float(singular.mean())
    if a<=1e-8 or not np.allclose(singular,a,rtol=1e-6,atol=1e-10) or np.linalg.det(A)<=0:
        raise ValueError("Expected positive isotropic similarity")
    X=np.eye(4)
    X[:3,:3]=A/a
    X[:3,3]=S[:3,3]/a
    return validate_extrinsic(X),1./a


def registration_to_physical(S, direction, scaling):
    """Return metric T_camera_lidar and MVS scale multiplier.

    Reverse similarity maps nominal camera to metric lidar: p_L=a R q_C+b.
    Thus q_C corrected = a*q_C = R.T*(p_L-b).
    Forward similarity uses the inverse convention.
    """
    if direction not in ("lidar_to_camera","camera_to_lidar"):
        raise ValueError("Unknown registration direction")
    S=np.asarray(S,float)
    if scaling:
        # Validate before inversion, then use the existing forward convention.
        split_similarity(S)
        forward=S if direction=="lidar_to_camera" else np.linalg.inv(S)
        return split_similarity(forward)
    X=validate_extrinsic(S)
    return (X if direction=="lidar_to_camera" else validate_extrinsic(np.linalg.inv(X))),1.


def icp_open3d(source,target,normals,X0,method="o3d_huber",stages=STAGES,iterations=50,
               direction="lidar_to_camera"):
    """Native legacy Open3D ICP, same stage samples and gates as custom ICP.

    One native call per stage; native convergence and updates are intentionally
    not wrapped in the custom solver's trust-region or line search.
    """
    import open3d as o3d
    reg=o3d.pipelines.registration
    if method not in ("o3d_plane","o3d_huber","o3d_point","o3d_sim3"):
        raise ValueError("Unknown Open3D ICP method")
    X=validate_extrinsic(np.asarray(X0,float)).copy()
    if direction not in ("lidar_to_camera","camera_to_lidar"):
        raise ValueError("Unknown registration direction")
    reverse=direction=="camera_to_lidar"
    scaling=method=="o3d_sim3"
    if reverse:
        if method not in ("o3d_point","o3d_sim3"):
            raise ValueError("Reverse direction only implemented for point-to-point")
        source,target=target,source
        X=np.linalg.inv(X)
    trace=[]
    for h,gate in stages:
        si=voxel_ids(source,h); ti=voxel_ids(target,h)
        s=o3d.geometry.PointCloud()
        t=o3d.geometry.PointCloud()
        s.points=o3d.utility.Vector3dVector(source[si])
        t.points=o3d.utility.Vector3dVector(target[ti])
        if method in ("o3d_plane","o3d_huber"):
            t.normals=o3d.utility.Vector3dVector(normals[ti])
        delta=max(.05,gate/3)
        if method=="o3d_huber":
            estimator=reg.TransformationEstimationPointToPlane(reg.HuberLoss(delta))
        elif method=="o3d_plane":
            estimator=reg.TransformationEstimationPointToPlane()
        else:
            estimator=reg.TransformationEstimationPointToPoint(method=="o3d_sim3")
        before=reg.evaluate_registration(s,t,gate,X)
        def stats(res):
            count=len(res.correspondence_set)
            return dict(count=count,fitness=float(res.fitness),
                        euclidean_inlier_rmse_m=float(res.inlier_rmse) if count else None)
        row=dict(voxel_m=h,gate_m=gate,source_count=len(si),target_count=len(ti),
                 huber_m=delta if method=="o3d_huber" else None,
                 before=stats(before),initial_T_camera_lidar=X.tolist(),
                 max_iterations=iterations,relative_fitness=1e-6,relative_rmse=1e-6)
        row["direction"]=direction
        if reverse:
            row["initial_S_lidar_nominal_camera"]=row.pop("initial_T_camera_lidar")
            initial_physical,initial_k=registration_to_physical(X,direction,scaling)
            row["initial_T_camera_lidar"]=initial_physical.tolist()
            row["initial_mvs_scale_multiplier"]=initial_k
            row["gate_units"]="metric_lidar_m"
        elif scaling:
            row["initial_S_nominal_camera_lidar"]=row.pop("initial_T_camera_lidar")
            row["initial_mvs_scale_multiplier"]=split_similarity(X)[1]
            row["gate_units"]="nominal_mvs_camera_units"
        if len(before.correspondence_set)<30:
            row.update(status="insufficient_initial_correspondences",
                       final_T_camera_lidar=X.tolist())
        else:
            result=reg.registration_icp(s,t,gate,X,estimator,
                reg.ICPConvergenceCriteria(relative_fitness=1e-6,relative_rmse=1e-6,
                                           max_iteration=iterations))
            candidate=np.asarray(result.transformation).copy()
            row["after"]=stats(result)
            row["returned_T_camera_lidar"]=candidate.tolist() if np.isfinite(candidate).all() else None
            if len(result.correspondence_set)<30:
                row["status"]="insufficient_final_correspondences"
            elif not np.isfinite(candidate).all():
                row["status"]="nonfinite_transform"
            else:
                if method=="o3d_sim3":
                    try:
                        registration_to_physical(candidate,direction,True)
                    except (ValueError,np.linalg.LinAlgError):
                        row["status"]="invalid_similarity"
                    else:
                        X=candidate
                        row["status"]="native_returned"
                else:
                    X=validate_extrinsic(candidate)
                    row["status"]="native_returned"
            row["final_T_camera_lidar"]=X.tolist()
        if reverse:
            physical,k=registration_to_physical(X,direction,scaling)
            row["final_S_lidar_nominal_camera"]=row.pop("final_T_camera_lidar")
            row["returned_S_lidar_nominal_camera"]=row.pop("returned_T_camera_lidar",None)
            row["final_T_camera_lidar"]=physical.tolist()
            row["mvs_scale_multiplier"]=k
            if scaling:
                row["final_S_nominal_camera_lidar"]=np.linalg.inv(X).tolist()
        elif scaling:
            physical,k=split_similarity(X)
            row["final_S_nominal_camera_lidar"]=row.pop("final_T_camera_lidar")
            row["returned_S_nominal_camera_lidar"]=row.pop("returned_T_camera_lidar",None)
            row["final_T_camera_lidar"]=physical.tolist()
            row["mvs_scale_multiplier"]=k
        trace.append(row)
        print(f"  Open3D voxel {h:.2f}: {row['status']}",flush=True)
        if row["status"]!="native_returned":
            break
    return registration_to_physical(X,direction,scaling)[0],trace


def overlay(path,target,source,X):
    import open3d as o3d
    p=np.concatenate([target,xyz_transform(source,X)])
    c=np.repeat([[1.,.55,.08],[.05,.7,1.]], [len(target),len(source)],axis=0)
    pc=o3d.geometry.PointCloud()
    pc.points=o3d.utility.Vector3dVector(p)
    pc.colors=o3d.utility.Vector3dVector(c)
    if not o3d.io.write_point_cloud(str(path),pc):
        raise OSError(f"Cannot write {path}")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",type=Path,required=True,help="Original segment reconstruction")
    ap.add_argument("--mvs",type=Path,required=True,help="MVS1 segment_XX directory")
    ap.add_argument("--b4",type=Path,required=True,help="B4 summary.json or output folder")
    ap.add_argument("--b4-key",default="B4c_w0.1")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--sources",nargs="+",choices=["gt64","A0","glim64"],default=["gt64","A0"])
    ap.add_argument("--methods",nargs="+",choices=["plane","point","o3d_plane","o3d_huber","o3d_point","o3d_sim3"],default=["plane"])
    ap.add_argument("--arms",nargs="+",choices=list(REGISTRATION_ARMS),
                    help="R0/R1 multistage forward/reverse; R2/R3 fixed 0.30 m gate forward/reverse. Omit for legacy behavior.")
    ap.add_argument("--calib",type=Path,required=True)
    ap.add_argument("--gt-poses",type=Path)
    ap.add_argument("--raw64-dir",type=Path)
    ap.add_argument("--glim",type=Path,help="Override archived GLIM path")
    ap.add_argument("--times",type=Path,help="Override archived KITTI times.txt")
    ap.add_argument("--stride",type=int,default=5)
    ap.add_argument("--iterations",type=int,default=50)
    ap.add_argument("--roi-distance",type=float,default=3.)
    ap.add_argument("--roi-mvs",type=Path,help="Freeze HE overlap ROI using original C0 MVS segment")
    ap.add_argument("--mvs-scale-multiplier",type=float,default=1.,
                    help="Apply externally supplied scale about anchor camera origin before registration; oracle diagnostic for C1")
    ap.add_argument("--no-oracle",action="store_true",help="Do not run GT-start diagnostics")
    ap.add_argument("--pose-input-start",action="store_true",help="Also initialize at the X used to construct a MVS8 camera trajectory")
    a=ap.parse_args()
    if (not np.isfinite(a.mvs_scale_multiplier) or a.mvs_scale_multiplier<=0 or
        min(a.stride,a.iterations)<1 or a.roi_distance<=0 or
        len(set(a.sources))!=len(a.sources) or len(set(a.methods))!=len(a.methods)):
        ap.error("Invalid settings")
    if a.arms and (len(set(a.arms))!=len(a.arms) or not set(a.methods)<= {"o3d_point","o3d_sim3"}):
        ap.error("--arms requires unique arms and --methods o3d_point and/or o3d_sim3")
    if any(s in a.sources for s in ("gt64","glim64")) and a.raw64_dir is None:
        ap.error("--raw64-dir required for gt64/glim64")
    if "gt64" in a.sources and a.gt_poses is None:
        ap.error("--gt-poses required for gt64")
    if a.out.exists():
        raise FileExistsError("Use fresh output directory")
    rep=read(a.mvs/"report.json")
    old=read(a.run/"summary.json")
    cfg=read(a.run/"config.json")
    if int(cfg.get("camera_index",2))!=2:
        raise ValueError("This pilot expects Camera2")
    seg=int(a.mvs.name.removeprefix("segment_"))
    arch=next(r for r in old["segments"] if int(r["segment_id"])==seg)
    he=read(a.run/"segmented_handeye.json")["fit"]
    hs=next(r for r in he["segments"] if int(r["segment_id"])==seg)
    anchor=int(rep["anchor_frame"])
    if anchor!=int(arch["anchor_frame"]) or not np.isclose(rep["sfm_scale_to_metric"],hs["sfm_scale_to_metric"],rtol=1e-9,atol=0):
        raise ValueError("MVS/HE segment anchor or scale mismatch")
    if not set(rep["selected_images"])<=set(hs["image_names"]):
        raise ValueError("MVS image list does not belong to HE segment")
    Xhe=validate_extrinsic(np.array(he["T_camera_lidar"]))
    b4=read(a.b4/"summary.json" if a.b4.is_dir() else a.b4)
    b=b4["experiments"][a.b4_key]
    if not b.get("success") or "final" not in b:
        raise ValueError("B4 result not successful")
    Xb=validate_extrinsic(np.array(b["final"]["T_camera_lidar"]))
    Xgt=kitti_gt_camera_lidar(a.calib,2)
    starts={"HE":Xhe,"B4c":Xb}
    if not a.no_oracle:
        starts["GT_oracle"]=Xgt
    provenance=rep.get("pose_ablation") or {}
    if a.pose_input_start:
        if "input_T_camera_lidar" not in provenance:
            raise ValueError("--pose-input-start requires explicit MVS8 input extrinsic provenance")
        starts["pose_input"]=validate_extrinsic(np.asarray(provenance["input_T_camera_lidar"],float))
    target,normals=target_cloud(a.mvs/"pycolmap"/"cloud_anchor_camera_m.ply")
    base_scale=a.mvs_scale_multiplier
    if rep.get("pose_ablation") and base_scale!=1.:
        raise ValueError("Oracle fixed-pose MVS is already metric; do not apply another scale")
    if a.roi_mvs is not None:
        roi_rep=read(a.roi_mvs/"report.json")
        if (roi_rep["anchor_frame"]!=anchor or set(roi_rep["selected_images"])!=set(rep["selected_images"])
                or roi_rep.get("pose_ablation") is not None):
            raise ValueError("ROI reference must be original C0 with same anchor and images")
        roi_target,_=target_cloud(a.roi_mvs/"pycolmap"/"cloud_anchor_camera_m.ply")
        roi_target=roi_target[voxel_ids(roi_target,.10)]
    else:
        roi_target=target[voxel_ids(target,.10)]
    tree=cKDTree(roi_target)
    target=target*base_scale
    k=voxel_ids(target,.10); target,normals=target[k],normals[k]
    oracle_mvs=bool(provenance and provenance.get("oracle",True)) or base_scale!=1.
    frames=sorted({int(Path(x).stem) for x in rep["selected_images"]})
    chosen=sorted(set(frames[::a.stride]+[anchor,frames[-1]]))
    import open3d as o3d
    a.out.mkdir(parents=True)
    result=dict(segment=seg,anchor=anchor,scale=rep["sfm_scale_to_metric"]*base_scale,
        pose_ablation=rep.get("pose_ablation"),oracle_mvs=oracle_mvs,
        input_mvs_scale_multiplier=base_scale,roi_mvs=str(a.roi_mvs.resolve()) if a.roi_mvs else str(a.mvs.resolve()),
        settings=dict(stages=STAGES,iterations=a.iterations,roi_distance_m=a.roi_distance,
                      fixed_evaluation_voxel_m=.10, fixed_evaluation_gate_m=.25,
                      methods=a.methods,open3d_version=o3d.__version__,
                      registration_arms={arm:dict(direction=REGISTRATION_ARMS[arm][0],
                                                  stages=REGISTRATION_ARMS[arm][1])
                                         for arm in (a.arms or ["R0"])},
                      rotation_lever_m=10.,raw64_stride=a.stride,b4_key=a.b4_key),
        inputs=dict(run=str(a.run.resolve()),mvs=str(a.mvs.resolve()),b4=str(a.b4.resolve()),
                    raw64_dir=str(a.raw64_dir),archived_lidar_dir=cfg.get("lidar_dir")),
        source_results={}, warning="GT64 uses GT trajectory and extrinsic for accumulation: oracle only. GT-start also oracle. A0 channel count follows archived input, not inferred. No visibility/dynamic mask; HE-fixed overlap ROI is heuristic. Only o3d_sim3 refits a uniform MVS scale; no trajectory or MVS reconstruction refit.")
    for kind in a.sources:
        print(kind,flush=True)
        if kind=="gt64":
            raw=gt_raw64(a.raw64_dir,chosen,anchor,a.gt_poses,a.calib)
            used_frames=chosen
        elif kind=="glim64":
            raw=accumulate_kitti_rigid_window(a.raw64_dir,a.glim or cfg["glim"],
                a.times or Path(cfg["sequence"])/"times.txt",chosen,target_frame_id=anchor,
                glim_first_frame=int(cfg.get("glim_first_frame",0)),max_range_m=80.).xyz
            used_frames=chosen
        else:
            raw=xyz_only(a.run/a.mvs.name/"A0"/"cloud_voxel.ply")
            used_frames=arch["scan_frames"]
        raw=raw[np.isfinite(raw).all(1)&(np.linalg.norm(raw,axis=1)<=67)]
        source=raw[voxel_ids(raw,.10)]
        # Freeze candidate overlap region once at HE, never at GT or per-init.
        roi=tree.query(xyz_transform(source,Xhe),workers=1)[0]<=a.roi_distance
        s=source[roi]
        if len(s)<100:
            raise ValueError(f"{kind}: insufficient fixed overlap support")
        folder=a.out/kind;folder.mkdir()
        r=dict(source_frames=used_frames,pre_roi_count=len(source),fixed_roi_count=len(s),
               roi_fraction=float(roi.mean()),runs={},
               GT_reference_no_fit=dict(metrics=evaluate(s,target,normals,Xgt),
                                       T_camera_lidar=Xgt.tolist()))
        result["source_results"][kind]=r
        overlay(folder/"HE_before.ply",target,s,Xhe)
        overlay(folder/"B4c_before.ply",target,s,Xb)
        overlay(folder/"GT_reference.ply",target,s,Xgt)
        write(a.out/"summary.json",result)
        for name,X in starts.items():
            for method in a.methods:
                for arm in (a.arms or ["R0"]):
                    direction,stages=REGISTRATION_ARMS[arm]
                    key=("_".join((arm,name,method)) if a.arms else name+"_"+method)
                    print(key,flush=True)
                    tic=time.monotonic()
                    solver=icp_open3d if method.startswith("o3d_") else icp
                    kwargs=dict(method=method,iterations=a.iterations,stages=stages)
                    if method.startswith("o3d_"):
                        kwargs["direction"]=direction
                    Y,trace=solver(s,target,normals,X,**kwargs)
                    solver_seconds=time.monotonic()-tic
                    k=trace[-1]["mvs_scale_multiplier"] if method=="o3d_sim3" else 1.
                    corrected_target=target*k
                    row=dict(arm=arm,direction=direction,stages=stages,
                             initial_T_camera_lidar=X.tolist(),final_T_camera_lidar=Y.tolist(),
                             initial_gt_error=evaluate_camera_lidar(X,Xgt),final_gt_error=evaluate_camera_lidar(Y,Xgt),
                             initial_metrics=evaluate(s,target,normals,X),
                             final_metrics=evaluate(s,corrected_target,normals,Y),
                             final_metrics_fixed_original_mvs=evaluate(s,target,normals,Y) if method=="o3d_sim3" else None,
                             mvs_scale_multiplier=k,corrected_sfm_scale_to_metric=float(rep["sfm_scale_to_metric"])*base_scale*k,
                             input_mvs_scale_multiplier=base_scale,total_mvs_scale_multiplier=base_scale*k,
                             trace=trace,elapsed_s=time.monotonic()-tic,solver_seconds=solver_seconds,
                             backend="open3d_legacy" if method.startswith("o3d_") else "custom",
                             oracle=(oracle_mvs or kind=="gt64" or name=="GT_oracle"))
                    r["runs"][key]=row
                    if method=="o3d_sim3":
                        row["final_S_nominal_camera_lidar"]=trace[-1]["final_S_nominal_camera_lidar"]
                        row["scale_warning"]="Unconstrained ICP similarity; scale can absorb geometry/correspondence bias. Forward gates use original nominal MVS units; reverse gates use metric LiDAR metres. Common final metrics use corrected metric target; fixed-original-MVS metrics are separately recorded."
                    if direction=="camera_to_lidar":
                        row["final_S_lidar_nominal_camera"]=trace[-1]["final_S_lidar_nominal_camera"]
                    overlay(folder/(key+"_after.ply"),corrected_target,s,Y)
                    write(a.out/"summary.json",result)
    print(a.out/"summary.json")


if __name__=="__main__":
    main()
