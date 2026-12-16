#!/usr/bin/env python3
"""C0-C3 oracle camera-trajectory audit. No BA or extrinsic fitting.

Reuse the exact MVS1 segment image membership, intrinsics and feature tracks.
C2/C3 retriangulate tracks at fixed GLIM+GT-X / GT camera poses. Store the
metric geometry divided by the archived HE scale so the existing MVS runner
can convert it back to metric without changing its archived-scale checks.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from spade_calib.camera.segment_mvs import read_text_model
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.lidar.trajectory import GlimTrajectory
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar


def read(p):
    return json.loads(Path(p).read_text())


def write(p,d):
    Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")


def pose_array(R,t):
    T=np.repeat(np.eye(4)[None],len(R),axis=0)
    T[:,:3,:3]=R; T[:,:3,3]=t
    return T


def anchor_relative(T,index):
    return np.linalg.inv(T[index])@T


def umeyama(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=3 or len(x)<3:
        raise ValueError("Need matching Nx3 centers")
    xc=x-x.mean(0); yc=y-y.mean(0)
    var=np.mean(np.sum(xc*xc,axis=1))
    if var<1e-12: raise ValueError("No trajectory baseline")
    U,d,V=np.linalg.svd(yc.T@xc/len(x))
    D=np.diag([1.,1.,np.sign(np.linalg.det(U@V))])
    Q=U@D@V
    s=float(np.sum(d*np.diag(D))/var)
    if not np.isfinite(s) or s<=0: raise ValueError("Invalid oracle scale")
    b=y.mean(0)-s*Q@x.mean(0)
    return s,Q,b,d


def triangulate(C,d,minimum_angle_deg):
    """Least-squares intersection of metric world rays; reject small parallax."""
    if len(C)<2: return None
    if np.max(1.-np.clip(d@d[0],-1.,1.)) < 1.-np.cos(np.deg2rad(minimum_angle_deg)):
        return None
    A=np.eye(3)[None]-d[:,:,None]*d[:,None,:]
    H=A.sum(0)
    e=np.linalg.eigvalsh(H)
    if e[0]<=1e-9*e[-1]: return None
    p=np.linalg.solve(H,np.einsum("nij,nj->i",A,C))
    return p if np.isfinite(p).all() else None


def refit_tracks(model,names,Twc,scale,py_cameras,out,max_error,min_angle):
    cameras,images,points=model
    out.mkdir(parents=True,exist_ok=False)
    R=Twc[:,:3,:3]; C=Twc[:,:3,3]
    Rcw=R.transpose(0,2,1); t=-np.einsum("nij,nj->ni",Rcw,C)
    obs=[]; bearings=[]; fields=[]; camids=[]; lookup={}
    for i,name in enumerate(names):
        v,o=images[name]
        v=v.copy()
        q=Rotation.from_matrix(Rcw[i]).as_quat()[[3,0,1,2]]
        v[1:8]=[format(x,".17g") for x in np.r_[q,t[i]/scale]]
        fields.append(v); lookup[int(v[0])]=i
        cid=int(v[8]); camids.append(cid)
        arr=np.asarray(o,dtype=float).reshape(-1,3)
        uv=arr[:,:2].copy()
        cam=py_cameras[cid]
        if len(uv):
            ray=np.column_stack([cam.cam_from_img(np.ascontiguousarray(uv)),np.ones(len(uv))])
            ray=ray@R[i].T
            ray/=np.linalg.norm(ray,axis=1,keepdims=True)
        else:
            ray=np.empty((0,3))
        bearings.append(ray)
        # Preserve point2D indices exactly; restore links only for accepted tracks.
        o=o.copy();o[2::3]=["-1"]*(len(o)//3);obs.append(o)
    accepted={}; errors=[]; counts=np.zeros(len(names),dtype=int)
    for pid,v in points.items():
        entries=[(lookup[int(i)],int(j)) for i,j in zip(v[8::2],v[9::2]) if int(i) in lookup]
        if len(entries)<2:continue
        ii=np.array([i for i,j in entries],int)
        jj=np.array([j for i,j in entries],int)
        d=np.array([bearings[i][j] for i,j in entries])
        uv=np.array([[float(images[names[i]][1][3*j]),float(images[names[i]][1][3*j+1])] for i,j in entries])
        good=np.flatnonzero(np.isfinite(d).all(1))
        # Monotone reprojection trimming; never move the cameras.
        for _ in range(5):
            if len(good)<2:break
            p=triangulate(C[ii[good]],d[good],min_angle)
            if p is None:break
            xyz=np.einsum("nij,nj->ni",Rcw[ii[good]],p-C[ii[good]])
            pred=np.full((len(good),2),np.nan)
            for cid in set(camids[ii[g]] for g in good):
                mask=np.array([camids[ii[g]]==cid for g in good])
                ok=mask&(xyz[:,2]>0)
                if ok.any():
                    pred[ok]=py_cameras[cid].img_from_cam(np.ascontiguousarray(xyz[ok]))
            err=np.linalg.norm(pred-uv[good],axis=1)
            keep=np.isfinite(err)&(err<=max_error)
            if keep.all():
                track=[]
                for g in good:
                    i,j=entries[g]
                    if int(images[names[i]][1][3*j+2])!=pid:raise ValueError("Nonreciprocal track")
                    obs[i][3*j+2]=str(pid);counts[i]+=1
                    track.extend([fields[i][0],str(j)])
                accepted[pid]=[str(pid),*[format(x,".17g") for x in p/scale],
                               *v[4:7],format(float(err.mean()),".9g"),*track]
                errors.extend(err.tolist())
                break
            good=good[keep]
    if len(accepted)<100 or counts.min()<10:
        raise ValueError(f"Insufficient retriangulated tracks: points={len(accepted)}, min obs/image={counts.min()}")
    with (out/"cameras.txt").open("w") as f:
        for cid in sorted(set(camids)):f.write(" ".join(cameras[cid])+"\n")
    with (out/"images.txt").open("w") as f:
        for v,o in zip(fields,obs):f.write(" ".join(v)+"\n"+" ".join(o)+"\n")
    with (out/"points3D.txt").open("w") as f:
        for v in accepted.values():f.write(" ".join(v)+"\n")
    return dict(points=len(accepted),original_points=len(points),observations=int(counts.sum()),
                min_observations_per_image=int(counts.min()),reprojection_px_p50_p90_p99=np.percentile(errors,[50,90,99]).tolist(),
                encoding_scale_to_metric=scale,max_reprojection_px=max_error,min_triangulation_angle_deg=min_angle)


def trajectory_error(A,B):
    dt=np.linalg.norm(A[:,:3,3]-B[:,:3,3],axis=1)
    dr=Rotation.from_matrix(A[:,:3,:3]@B[:,:3,:3].transpose(0,2,1)).magnitude()*180/np.pi
    return dict(anchor_relative_position_rmse_m=float(np.sqrt(np.mean(dt**2))),
                position_p50_p90_max_m=np.percentile(dt,[50,90,100]).tolist(),
                rotation_p50_p90_max_deg=np.percentile(dr,[50,90,100]).tolist())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",type=Path,required=True)
    ap.add_argument("--mvs",type=Path,required=True,help="Existing C0 segment directory")
    ap.add_argument("--calib",type=Path,required=True)
    ap.add_argument("--gt-poses",type=Path,required=True)
    ap.add_argument("--glim",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--max-reprojection-px",type=float,default=4.)
    ap.add_argument("--min-angle-deg",type=float,default=1.)
    ap.add_argument("--scale-only",action="store_true")
    a=ap.parse_args()
    if a.max_reprojection_px<=0 or not 0<a.min_angle_deg<90:ap.error("Invalid track filters")
    if a.out.exists():raise FileExistsError("Use fresh output")
    rep=read(a.mvs/"report.json");cfg=read(a.run/"config.json")
    if int(cfg.get("camera_index",2))!=2:raise ValueError("Expected KITTI Camera2")
    names=rep["selected_images"]; anchor=names.index(rep["anchor_image"])
    frames=np.array([frame_id_from_name(n) for n in names])
    scale=float(rep["sfm_scale_to_metric"])
    seg=int(a.mvs.name.removeprefix("segment_"))
    he=read(a.run/"segmented_handeye.json")["fit"]
    hs=next(x for x in he["segments"] if int(x["segment_id"])==seg)
    if not np.isclose(scale,hs["sfm_scale_to_metric"],rtol=1e-9,atol=0) or not set(names)<=set(hs["image_names"]):
        raise ValueError("Archived segment/scale mismatch")
    model=read_text_model(a.mvs/"sparse")
    if set(names)!=set(model[1]):raise ValueError("Original sparse membership mismatch")
    v=np.array([[float(x) for x in model[1][n][0][1:8]] for n in names])
    Rcw=Rotation.from_quat(v[:,[1,2,3,0]]).as_matrix()
    Rwc=Rcw.transpose(0,2,1)
    C=-np.einsum("nij,nj->ni",Rwc,v[:,4:])
    sfm=pose_array(Rwc,C)
    raw=np.loadtxt(a.gt_poses,ndmin=2)
    if raw.shape[1]!=12 or frames.min()<0 or frames.max()>=len(raw) or not np.isfinite(raw).all():
        raise ValueError("GT pose rows invalid")
    gt=np.repeat(np.eye(4)[None],len(frames),axis=0);gt[:,:3,:]=raw[frames].reshape(-1,3,4)
    X0=kitti_gt_camera_lidar(a.calib,0);X2=kitti_gt_camera_lidar(a.calib,2)
    gt=gt@X0@np.linalg.inv(X2)
    gt=anchor_relative(gt,anchor)
    s,Q,b,d=umeyama(C,gt[:,:3,3])
    aligned=s*C@Q.T+b
    sfm_rel=anchor_relative(sfm,anchor)
    c0=sfm_rel.copy();c0[:,:3,3]*=scale
    c1=sfm_rel.copy();c1[:,:3,3]*=s
    a.out.mkdir(parents=True)
    report=dict(segment=seg,anchor_frame=int(frames[anchor]),selected_images=names,
                archived_he_scale=scale,oracle_trajectory_scale=s,oracle_scale_multiplier=s/scale,
                center_alignment_rmse_m=float(np.sqrt(np.mean(np.sum((aligned-gt[:,:3,3])**2,axis=1)))),
                alignment_cross_covariance_singular_values=d.tolist(),C0=trajectory_error(c0,gt),C1=trajectory_error(c1,gt),
                warning="Oracle diagnostic only. GT-derived scale/pose/Extrinsic are not independent calibration inputs. C2/C3 reuse tracks and intrinsics but retriangulate; no pose BA.")
    write(a.out/"summary.json",report)
    np.savez(a.out/"poses_metric.npz",frames=frames,C0=c0,C1=c1,C3=gt)
    if a.scale_only:
        print(json.dumps(report,indent=2));return
    import pycolmap
    if not str(pycolmap.__version__).startswith("4.2."):
        raise RuntimeError("This pilot expects existing PyCOLMAP 4.2.x")
    rec=pycolmap.Reconstruction(str(a.mvs/"sparse"))
    glim_path=a.glim or Path(cfg["glim"])
    g=GlimTrajectory.from_array(np.loadtxt(glim_path,ndmin=2))
    idx=frames-int(cfg.get("glim_first_frame",0))
    if idx.min()<0 or idx.max()>=len(g.positions):raise ValueError("GLIM frames outside trajectory")
    L=pose_array(Rotation.from_quat(g.quaternions_xyzw[idx]).as_matrix(),g.positions[idx])
    c2=anchor_relative(L@np.linalg.inv(X2),anchor)
    np.savez(a.out/"poses_metric.npz",frames=frames,C0=c0,C1=c1,C2=c2,C3=gt)
    for label,T in (("C2",c2),("C3",gt)):
        folder=a.out/label/"sparse"
        report[label]=trajectory_error(T,gt)
        report[label]["sparse"]=refit_tracks(model,names,T,scale,rec.cameras,folder,a.max_reprojection_px,a.min_angle_deg)
        # Fail early on incompatible model format or missing observations.
        checked=pycolmap.Reconstruction(str(folder))
        if len(checked.images)!=len(names) or len(checked.points3D)!=report[label]["sparse"]["points"]:
            raise ValueError("Prepared model round-trip mismatch")
        write(folder/"pose_ablation.json",dict(arm=label,oracle=True,anchor_image=rep["anchor_image"],
                    encoding_scale_to_metric=scale,source_mvs=str(a.mvs.resolve()),track_settings=report[label]["sparse"]))
        write(a.out/"summary.json",report)
        print(label,report[label],flush=True)
    print(a.out/"summary.json")


if __name__=="__main__":
    main()
