#!/usr/bin/env python3
"""TP1: segment-local pose audit. No MVS, camera-LiDAR ICP or HE fitting.

prepare: freeze C0 image membership and crop archived synthetic LiDAR input.
ba: pure visual BA on the existing sparse submodel, fixed intrinsics/tracks.
evaluate: first-frame and original-anchor errors, identical common frames.
GT calibration/poses are read ONLY by evaluate.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from spade_calib.camera.segment_mvs import read_text_model
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.lidar.trajectory import GlimTrajectory
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar
from prepare_mvs_pose_ablation import pose_array, anchor_relative


def read(p):
    return json.loads(Path(p).read_text())


def write(p,d):
    p=Path(p)
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")


def camera_poses(model,names):
    v=np.array([[float(x) for x in model[1][n][0][1:8]] for n in names])
    R=Rotation.from_quat(v[:,[1,2,3,0]]).as_matrix().transpose(0,2,1)
    return pose_array(R,-np.einsum("nij,nj->ni",R,v[:,4:]))


def metric_camera(T,scale):
    T=anchor_relative(T,0)
    T[:,:3,3]*=scale
    return T


def glim_array(path):
    g=GlimTrajectory.from_array(np.loadtxt(path,ndmin=2))
    return g.timestamps,pose_array(Rotation.from_quat(g.quaternions_xyzw).as_matrix(),g.positions)


def prepare(a):
    cfg=read(a.run/"config.json")
    if int(cfg.get("camera_index",2))!=2:raise ValueError("Expected Camera2")
    rep=read(a.c0/"report.json")
    seg=int(a.c0.name.removeprefix("segment_"))
    hs=next(x for x in read(a.run/"segmented_handeye.json")["fit"]["segments"] if int(x["segment_id"])==seg)
    arch=next(x for x in read(a.run/"summary.json")["segments"] if int(x["segment_id"])==seg)
    scale=float(hs["sfm_scale_to_metric"])
    if rep.get("pose_ablation") is not None or not np.isclose(rep["sfm_scale_to_metric"],scale,rtol=1e-9,atol=0):
        raise ValueError("Expected original C0 with archived scale")
    names=sorted(rep["selected_images"],key=frame_id_from_name)
    frames=np.array([frame_id_from_name(n) for n in names])
    anchor=int(rep["anchor_frame"])
    if (len(frames)<3 or np.any(np.diff(frames)<=0) or anchor not in frames
        or int(arch["anchor_frame"])!=anchor or set(names)!=set(hs["image_names"])):
        raise ValueError("Archive membership/anchor mismatch")
    model=read_text_model(a.c0/"sparse")
    if set(model[1])!=set(names):raise ValueError("Sparse membership mismatch")
    C=metric_camera(camera_poses(model,names),scale)
    # Crop the continuous scan interval, not just registered image IDs.
    crop=np.arange(frames[0],frames[-1]+1)
    ts,L=glim_array(a.global_odom or Path(cfg["glim"]))
    gfirst=int(cfg.get("glim_first_frame",0))
    if crop[0]-gfirst<0 or crop[-1]-gfirst>=len(L):raise ValueError("Global GLIM coverage")
    lidar=Path(cfg["lidar_dir"])
    bins=[(lidar/f"{f:06d}.bin").resolve() for f in crop]
    if not all(p.is_file() and p.stat().st_size>0 and p.stat().st_size%16==0 for p in bins):
        raise ValueError("Missing/invalid archived KITTI XYZI scans")
    if a.out.exists():raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    folder=a.out/"scans";folder.mkdir()
    for i,p in enumerate(bins):(folder/f"{i:06d}.bin").symlink_to(p)
    np.savez_compressed(a.out/"global.npz",frames=frames,C=C,L=anchor_relative(L[frames-gfirst],0))
    write(a.out/"manifest.json",dict(segment=seg,anchor_frame=anchor,first_frame=int(frames[0]),last_frame=int(frames[-1]),
        camera_frames=frames.tolist(),image_names=names,scan_frames=crop.tolist(),scale=scale,
        sparse=str((a.c0/"sparse").resolve()),lidar_dir=str(lidar.resolve()),
        global_odom=str((a.global_odom or Path(cfg["glim"])).resolve()),
        global_glim_first_frame=gfirst,frame_period_s=float(a.frame_period),
        mapping="scans/000000.bin is original first_frame; each subsequent file is next original scan; global odom uses archived row-index convention"))
    print(f"Prepared {len(crop)} scans, {len(frames)} cameras, original frames {crop[0]}..{crop[-1]}",flush=True)


def support(model):
    return (tuple(sorted((k,tuple(v[1][2::3])) for k,v in model[1].items())),
            tuple(sorted((k,tuple(sorted(zip(v[8::2],v[9::2])))) for k,v in model[2].items())))


def ba(a):
    import pycolmap
    if not str(pycolmap.__version__).startswith("4.2."):raise RuntimeError("Use existing PyCOLMAP 4.2.x")
    m=read(a.out/"manifest.json")
    src=Path(m["sparse"])
    before=read_text_model(src)
    rec=pycolmap.Reconstruction(str(src))
    names=m["image_names"]
    C0=metric_camera(camera_poses(before,names),m["scale"])
    k=int(np.argmax(np.linalg.norm(C0[:,:3,3],axis=1)))
    baseline=float(np.linalg.norm(C0[k,:3,3]))
    if baseline<1.:raise ValueError("Insufficient metric gauge baseline")
    dest=a.out/"ba_sparse"
    if dest.exists() or (a.out/"ba.npz").exists():raise FileExistsError(dest)
    config=pycolmap.BundleAdjustmentConfig()
    for iid in rec.images:config.add_image(iid)
    for cid in rec.cameras:config.set_constant_cam_intrinsics(cid)
    config.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    opt=pycolmap.BundleAdjustmentOptions()
    opt.refine_focal_length=False
    opt.refine_principal_point=False
    opt.refine_extra_params=False
    opt.refine_sensor_from_rig=False
    opt.refine_rig_from_world=True
    opt.refine_points3D=True
    opt.min_track_length=2
    opt.ceres.use_gpu=False
    opt.ceres.loss_function_type=pycolmap.LossFunctionType.HUBER
    opt.ceres.loss_function_scale=1.
    opt.ceres.solver_options.max_num_iterations=a.iterations
    opt.ceres.solver_options.num_threads=a.threads
    rec.update_point_3d_errors()
    before_error=float(rec.compute_mean_reprojection_error())
    solver=pycolmap.create_default_bundle_adjuster(opt,config,rec)
    summary=solver.solve()
    print(summary.brief_report(),flush=True)
    if not summary.is_solution_usable():raise RuntimeError("BA unusable: "+summary.brief_report())
    rec.update_point_3d_errors()
    after_error=float(rec.compute_mean_reprojection_error())
    dest.mkdir()
    rec.write_text(str(dest))
    after=read_text_model(dest)
    if support(before)!=support(after):raise ValueError("BA changed image/track support")
    for name,(_,obs) in before[1].items():
        obs2=after[1][name][1]
        if not np.allclose(np.array(obs,float).reshape(-1,3)[:,:2],np.array(obs2,float).reshape(-1,3)[:,:2],rtol=0,atol=1e-8):
            raise ValueError("BA changed measured feature pixels")
    for cid,v in before[0].items():
        w=after[0][cid]
        if v[:4]!=w[:4] or not np.allclose(np.array(v[4:],float),np.array(w[4:],float),rtol=1e-12,atol=1e-12):
            raise ValueError("BA changed intrinsics")
    C1=metric_camera(camera_poses(after,names),m["scale"])
    # BA internal gauge is arbitrary. Rebase to first camera and enforce
    # the ORIGINAL (not GT) first-to-farthest-center metric baseline.
    length=float(np.linalg.norm(C1[k,:3,3]))
    if length<1e-8 or not np.isfinite(C1).all():raise ValueError("Degenerate BA")
    ratio=baseline/length
    C1[:,:3,3]*=ratio
    np.savez_compressed(a.out/"ba.npz",frames=np.array(m["camera_frames"]),C=C1)
    write(a.out/"ba_summary.json",dict(termination=summary.termination_type.name,usable=True,
        report=summary.brief_report(),images=len(names),points=len(before[2]),
        observations=sum(len(v[8:])//2 for v in before[2].values()),
        mean_reprojection_px_before=before_error,mean_reprojection_px_after=after_error,
        original_scale=m["scale"],gauge_frame=m["camera_frames"][k],gauge_baseline_m=baseline,
        post_BA_gauge_multiplier=ratio,metric_conversion_from_ba_sparse=m["scale"]*ratio,
        warning="No GT or LiDAR used. ba_sparse retains native BA gauge; metric first-frame camera poses in ba.npz. Baseline preservation is a gauge convention, not a proof of metric accuracy."))


def errors(A,B,frames,ref,lag):
    A=anchor_relative(A,ref);B=anchor_relative(B,ref)
    delta=A[:,:3,3]-B[:,:3,3]
    e=np.linalg.norm(delta,axis=1)
    r=np.rad2deg(Rotation.from_matrix(A[:,:3,:3]@B[:,:3,:3].transpose(0,2,1)).magnitude())
    lookup={int(f):i for i,f in enumerate(frames)}
    pairs=[(i,lookup[int(f)+lag]) for i,f in enumerate(frames) if int(f)+lag in lookup]
    def rms(x):return float(np.sqrt(np.mean(x*x)))
    rpe=None
    if pairs:
        i,j=np.array(pairs).T
        P=np.linalg.inv(A[i])@A[j];Q=np.linalg.inv(B[i])@B[j]
        t=np.linalg.norm(P[:,:3,3]-Q[:,:3,3],axis=1)
        rot=np.rad2deg(Rotation.from_matrix(P[:,:3,:3]@Q[:,:3,:3].transpose(0,2,1)).magnitude())
        rpe=dict(n=len(pairs),lag_frames=lag,translation_rmse_m=rms(t),rotation_rmse_deg=rms(rot))
    return dict(reference_frame=int(frames[ref]),n=len(frames),position_rmse_m=rms(e),
        rotation_rmse_deg=rms(r),position_p50_p90_max_m=np.percentile(e,[50,90,100]).tolist(),
        rotation_p50_p90_max_deg=np.percentile(r,[50,90,100]).tolist(),
        endpoint_position_m=float(e[-1]),endpoint_rotation_deg=float(r[-1]),
        signed_xyz_mean_m=delta.mean(0).tolist(),rpe=rpe),e,r,delta


def evaluate(a):
    m=read(a.out/"manifest.json")
    with np.load(a.out/"global.npz",allow_pickle=False) as z:
        frames=z["frames"]; C=z["C"]; L=z["L"]
    if frames.tolist()!=m["camera_frames"]:raise ValueError("Manifest mismatch")
    raw=np.loadtxt(a.gt_poses,ndmin=2)
    if raw.shape[1]!=12 or frames.min()<0 or frames.max()>=len(raw):raise ValueError("GT pose coverage")
    G=np.broadcast_to(np.eye(4),(len(frames),4,4)).copy()
    G[:,:3,:]=raw[frames].reshape(-1,3,4)
    X0=kitti_gt_camera_lidar(a.calib,0);X2=kitti_gt_camera_lidar(a.calib,2)
    GC=G@X0@np.linalg.inv(X2);GL=G@X0
    arms={"camera_global":(C,GC),"lidar_global":(L,GL)}
    if (a.out/"ba.npz").exists():
        with np.load(a.out/"ba.npz",allow_pickle=False) as z:
            if not np.array_equal(z["frames"],frames):raise ValueError("BA membership")
            arms["camera_local_BA"]=(z["C"],GC)
    common=np.ones(len(frames),bool)
    local_info=None
    if a.local_odom:
        if a.local_odom.name!="odom_lidar.txt":raise ValueError("Use odom_lidar.txt, not globally optimized traj_lidar")
        ts,T=glim_array(a.local_odom)
        if a.local_first_frame!=m["first_frame"]:raise ValueError("Local first pose must map to segment start")
        # Synthetic bag is 0.1s-spaced; detect missing interior frames via time.
        q=(ts-ts[0])/m["frame_period_s"]
        offset=np.rint(q).astype(int)
        if np.max(np.abs(q-offset))*m["frame_period_s"]>0.001 or not np.array_equal(offset,np.arange(len(T))):
            raise ValueError("Unexpected local pose timestamps; do not silently shift rows")
        if len(T)>len(m["scan_frames"]):raise ValueError("Local GLIM has more poses than crop")
        common=frames<=a.local_first_frame+len(T)-1
        if common.sum()<3:raise ValueError("Too few common poses")
        arms["lidar_local_GLIM"]=(T[frames[common]-a.local_first_frame],GL[common])
        local_info=dict(path=str(a.local_odom.resolve()),pose_count=len(T),scan_count=len(m["scan_frames"]),
            lost_tail_scans=len(m["scan_frames"])-len(T),last_frame=a.local_first_frame+len(T)-1,
            mapping="Explicit first-row assumption + contiguous synthetic timestamps, no extrapolation")
    tag="local" if a.local_odom else "global"
    dest=a.out/f"evaluation_{tag}"
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir()
    out=dict(segment=m["segment"],first_frame=int(frames[0]),anchor_frame=m["anchor_frame"],
        n_full=len(frames),n_common=int(common.sum()),local_glim=local_info,full={},common={},
        warning="GT evaluation only; no SE3/Sim3 fitted alignment. Separate sensor frames. BA gauge uses original baseline. Local vs global uses matched frame subset. First-row association assumes original converter and no missing leading poses.")
    rows=[]
    for group,mask in (("full",np.ones(len(frames),bool)),("common",common)):
        fs=frames[mask]
        for name,(A,B) in arms.items():
            if name=="lidar_local_GLIM":
                if group=="full":continue
            else:A=A[mask];B=B[mask]
            for label,ref in (("first",0),("anchor",int(np.where(fs==m["anchor_frame"])[0][0]) if m["anchor_frame"] in fs else None)):
                if ref is None:continue
                metrics,e,r,d=errors(A,B,fs,ref,a.lag)
                out[group].setdefault(name,{})[label]=metrics
                if label=="first":
                    rel=anchor_relative(B,0)
                    distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(rel[:,:3,3],axis=0),axis=1))]
                    rows.extend(dict(group=group,arm=name,frame=int(f),travel_m=float(s),position_error_m=float(x),
                        rotation_error_deg=float(y),dx_m=float(z[0]),dy_m=float(z[1]),dz_m=float(z[2]))
                        for f,s,x,y,z in zip(fs,distance,e,r,d))
    write(dest/"summary.json",out)
    with (dest/"per_frame.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(out["common"],indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("prepare");q.add_argument("--run",type=Path,required=True);q.add_argument("--c0",type=Path,required=True)
    q.add_argument("--out",type=Path,required=True);q.add_argument("--global-odom",type=Path);q.add_argument("--frame-period",type=float,default=.1)
    q=sub.add_parser("ba");q.add_argument("--out",type=Path,required=True);q.add_argument("--iterations",type=int,default=100);q.add_argument("--threads",type=int,default=8)
    q=sub.add_parser("evaluate");q.add_argument("--out",type=Path,required=True);q.add_argument("--calib",type=Path,required=True);q.add_argument("--gt-poses",type=Path,required=True)
    q.add_argument("--local-odom",type=Path);q.add_argument("--local-first-frame",type=int);q.add_argument("--lag",type=int,default=10)
    a=p.parse_args()
    if a.mode=="prepare" and (not np.isfinite(a.frame_period) or a.frame_period<=0):p.error("Invalid frame period")
    if a.mode=="ba" and min(a.iterations,a.threads)<1:p.error("Invalid BA settings")
    if a.mode=="evaluate" and (a.lag<1 or (a.local_odom is not None and a.local_first_frame is None)):p.error("Local odom requires explicit first frame; positive RPE lag")
    {"prepare":prepare,"ba":ba,"evaluate":evaluate}[a.mode](a)


if __name__=="__main__":main()
