#!/usr/bin/env python3
"""MVS6: single-anchor depth objective profiles with Z-buffer vs surfel visibility.

Surfel disks only reject actual returns; no rendered depth is a residual.
GT-centered sweeps and GT64 are diagnostics, not a deployable optimizer.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from run_mvs_patch_comparison import cameras, read_dense
from run_mvs_registration import read, write, xyz_only, voxel_ids, gt_raw64, xyz_transform
from spade_calib.io.colmap import load_registered_images
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar
from spade_calib.selection.scale_segmentation import validate_extrinsic


def project(p, K, shape, border=0):
    h, w = shape
    z = p[:, 2]
    uv = p[:, :2] / np.where(z > 0, z, 1)[:, None]
    uv = uv * K[:2] + K[2:]
    ij = np.floor(uv + .5).astype(np.int64)
    ok = ((z >= 1.) & (z <= 65.) & (ij[:, 0] >= -border) &
          (ij[:, 0] < w+border) & (ij[:, 1] >= -border) &
          (ij[:, 1] < h+border))
    return ij, ok


def zbuffer(p, K, shape):
    ij, ok = project(p, K, shape)
    h, w = shape
    ids = np.flatnonzero(ok)
    flat = ij[ids, 1]*w + ij[ids, 0]
    d = np.full(h*w, np.inf)
    np.minimum.at(d, flat, p[ids, 2])
    # One actual nearest return per pixel, deterministic tie break.
    nearest = p[ids, 2] == d[flat]
    ids = ids[nearest]
    flat = flat[nearest]
    _, first = np.unique(flat, return_index=True)
    return d.reshape(shape), ids[first]


def local_normals(p, radius=.4, neighbors=24):
    """Conservative PCA: exclude sparse, line-like and nonplanar neighborhoods."""
    tree = cKDTree(p)
    n = np.zeros_like(p)
    valid = np.zeros(len(p), bool)
    for start in range(0, len(p), 8192):
        stop = min(start+8192, len(p))
        dd, ii = tree.query(p[start:stop], k=min(neighbors,len(p)),
                            distance_upper_bound=radius, workers=1)
        good = np.isfinite(dd)
        q = p[np.minimum(ii, len(p)-1)] - p[start:stop, None]
        q = np.where(good[..., None], q, 0.)
        count = good.sum(1)
        mean = q.sum(1)/np.maximum(count[:, None],1)
        q = np.where(good[..., None], q-mean[:,None], 0.)
        cov = np.einsum("nki,nkj->nij",q,q)/np.maximum(count[:,None,None],1)
        eig, vec = np.linalg.eigh(cov)
        accept = ((count >= 6) & (eig[:,2] > 1e-8) &
                  (eig[:,1] >= .10*eig[:,2]) & (eig[:,0] <= .08*eig[:,1]))
        n[start:stop] = vec[:,:,0]
        valid[start:stop] = accept
    return n, valid


def surfel_buffer(p, normals, supported, K, shape, radius=.15, max_px=4):
    """Render bounded tangent disks by ray-plane intersection, in camera z-depth.

    No extrapolation outside the physical disk or pixel footprint. Reject
    grazing rays. Unknown pixels remain +inf. No MVS depth used for visibility.
    """
    h, w = shape
    ij, ok = project(p, K, shape, border=max_px)
    ids = np.flatnonzero(ok & supported)
    pp, nn, xy = p[ids], normals[ids], ij[ids]
    numerator = np.einsum("ij,ij->i", pp, nn)
    d = np.full(h*w, np.inf)
    fx, fy, cx, cy = K
    for dy in range(-max_px,max_px+1):
        for dx in range(-max_px,max_px+1):
            u, v = xy[:,0]+dx, xy[:,1]+dy
            inside = (u>=0)&(u<w)&(v>=0)&(v<h)
            j = np.flatnonzero(inside)
            if not len(j):
                continue
            ray = np.column_stack(((u[j]-cx)/fx,(v[j]-cy)/fy,np.ones(len(j))))
            den = np.einsum("ij,ij->i",nn[j],ray)
            good = np.abs(den) >= .15*np.linalg.norm(ray,axis=1)
            depth = numerator[j]/np.where(good,den,1.)
            diff = ray*depth[:,None]-pp[j]
            good &= ((depth>=1.) & (depth<=65.) &
                     (np.einsum("ij,ij->i",diff,diff)<=radius**2))
            np.minimum.at(d, v[j[good]]*w+u[j[good]], depth[good])
    return d.reshape(shape)


def residuals(source, normal, supported, X, K, depth, roi, radius, max_px, margin):
    p = xyz_transform(source,X)
    z, ids = zbuffer(p,K,depth.shape)
    s = surfel_buffer(p,normal@X[:3,:3].T,supported,K,depth.shape,radius,max_px)
    ij,_ = project(p,K,depth.shape)
    u,v = ij[ids].T
    sd = s[v,u]
    visible = ~np.isfinite(sd) | (p[ids,2] <= sd+margin)
    target = depth[v,u]
    valid = roi[ids] & np.isfinite(target) & (target>=1.) & (target<=65.)
    r = p[ids,2]-target
    result={}
    for name, keep in (("zbuffer",valid),("surfel",valid&visible)):
        arr=np.full(len(source),np.nan)
        arr[ids[keep]]=r[keep]
        result[name]=arr
    maps={"zbuffer_depth":z,"surfel_occlusion_depth":s}
    retained=np.full(depth.shape,np.inf)
    retained[v[visible],u[visible]]=p[ids[visible],2]
    maps["surfel_retained_actual_depth"]=retained
    diag=dict(zbuffer_pixels=len(ids),surfel_removed=int((~visible).sum()),
              surfel_supported_zbuffer_pixels=int(np.isfinite(sd).sum()),
              surfel_removed_valid_roi=int((valid&~visible).sum()))
    return result,maps,diag


def stats(r, roi, reference, cap):
    valid=np.isfinite(r)
    a=np.abs(r[valid])
    # Missing-support penalty is a diagnostic, not a validated likelihood.
    # Reference is frozen at GT for each arm; not available at deployment.
    rr=r[reference]
    penalized=np.where(np.isfinite(rr),np.minimum(np.abs(rr),cap),cap)
    return dict(count=int(valid.sum()),coverage=float(valid.sum()/max(1,roi.sum())),
                rmse_m=float(np.sqrt(np.mean(a*a))) if len(a) else None,
                median_abs_m=float(np.median(a)) if len(a) else None,
                p90_abs_m=float(np.percentile(a,90)) if len(a) else None,
                clipped_rmse_m=float(np.sqrt(np.mean(np.minimum(a,cap)**2))) if len(a) else None,
                reference_count=int(reference.sum()),
                reference_retained=int(np.isfinite(rr).sum()),
                reference_penalty_rmse_m=float(np.sqrt(np.mean(penalized**2))) if len(rr) else None)


def perturb(X, axis, value):
    # Pure camera-coordinate translation or rotation about the camera origin.
    Y=X.copy()
    if axis<3:
        Y[axis,3]+=value
    else:
        w=np.zeros(3); w[axis-3]=np.deg2rad(value)
        Y[:3,:3]=Rotation.from_rotvec(w).as_matrix()@X[:3,:3]
    return Y


def self_test():
    # Foreground disk overlaps an adjacent pixel occupied by a rear point.
    K=np.array([100.,100.,5.,5.])
    p=np.array([[0.,0.,10.],[.2,0.,20.]])
    n=np.array([[0.,0.,1.],[0.,0.,1.]])
    depth=np.full((11,11),10.)
    r,_,d=residuals(p,n,np.array([True,False]),np.eye(4),K,depth,
                     np.ones(2,bool),.15,4,.25)
    assert np.isfinite(r["zbuffer"]).all()
    assert np.isfinite(r["surfel"][0]) and np.isnan(r["surfel"][1])
    assert d["surfel_removed"]==1
    r,_,_=residuals(p,n,np.zeros(2,bool),np.eye(4),K,depth,np.ones(2,bool),.15,4,.25)
    assert np.array_equal(r["zbuffer"],r["surfel"],equal_nan=True)
    print("MVS6 synthetic visibility checks passed.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    for flag in ("run","mvs","calib","gt-poses","raw64-dir","out"):
        ap.add_argument("--"+flag,type=Path)
    ap.add_argument("--sources",nargs="+",choices=["gt64","A0"],default=["gt64","A0"])
    ap.add_argument("--stride",type=int,default=5)
    ap.add_argument("--voxel",type=float,default=.10)
    ap.add_argument("--samples",type=int,default=11)
    ap.add_argument("--translation-range",type=float,default=1.)
    ap.add_argument("--rotation-range",type=float,default=2.)
    ap.add_argument("--normal-radius",type=float,default=.4)
    ap.add_argument("--surfel-radius",type=float,default=.15)
    ap.add_argument("--max-px",type=int,default=4)
    ap.add_argument("--margin",type=float,default=.25)
    ap.add_argument("--cap",type=float,default=.5)
    a=ap.parse_args()
    if a.self_test:
        self_test(); return
    if any(x is None for x in (a.run,a.mvs,a.calib,a.out)):
        ap.error("--run --mvs --calib --out required")
    if "gt64" in a.sources and (a.gt_poses is None or a.raw64_dir is None):
        ap.error("gt64 requires --gt-poses and --raw64-dir")
    if (a.samples<3 or a.samples%2!=1 or a.stride<1 or not 1<=a.max_px<=12 or
        len(set(a.sources))!=len(a.sources) or not np.isfinite(
            [a.voxel,a.translation_range,a.rotation_range,a.normal_radius,a.surfel_radius,a.margin,a.cap]).all() or
        min(a.voxel,a.translation_range,a.rotation_range,a.normal_radius,a.surfel_radius,a.cap)<=0 or a.margin<0):
        ap.error("Invalid settings")
    if a.out.exists():
        raise FileExistsError("Use fresh output directory")
    rep=read(a.mvs/"report.json"); cfg=read(a.run/"config.json")
    if int(cfg.get("camera_index",2))!=2:
        raise ValueError("Expected Camera2")
    seg=int(a.mvs.name.removeprefix("segment_"))
    he=read(a.run/"segmented_handeye.json")["fit"]
    hs=next(r for r in he["segments"] if int(r["segment_id"])==seg)
    arch=next(r for r in read(a.run/"summary.json")["segments"] if int(r["segment_id"])==seg)
    scale=float(rep["sfm_scale_to_metric"]); anchor=int(rep["anchor_frame"])
    if (not np.isclose(scale,hs["sfm_scale_to_metric"],rtol=1e-9,atol=0) or scale<=0 or
        anchor!=int(arch["anchor_frame"]) or not set(rep["selected_images"])<=set(hs["image_names"])):
        raise ValueError("MVS/HE provenance mismatch")
    dense=a.mvs/"dense"; name=rep["anchor_image"]
    rec=load_registered_images(dense/"sparse")[name]
    q=np.asarray(rec.qvec_wxyz)
    if (not np.allclose(Rotation.from_quat(q[[1,2,3,0]]).as_matrix(),rep["anchor_R_camera_world"],atol=1e-6) or
        not np.allclose(rec.tvec,rep["anchor_t_camera_world"],atol=1e-7)):
        raise ValueError("Anchor pose mismatch")
    depth=read_dense(dense/"stereo"/"depth_maps"/(name+".geometric.bin"),1)[...,0].astype(float)*scale
    h,w=depth.shape
    W,H,par=cameras(dense/"sparse")[rec.camera_id]
    fx,fy,cx,cy=(par[0],par[0],par[1],par[2]) if len(par)==3 else par
    K=np.array([fx*w/W,fy*h/H,cx*w/W,cy*h/H])
    if not np.isfinite(K).all() or min(K[:2])<=0:
        raise ValueError("Invalid intrinsics")
    Xhe=validate_extrinsic(np.asarray(he["T_camera_lidar"],float))
    Xgt=kitti_gt_camera_lidar(a.calib,2)
    frames=sorted({int(Path(x).stem) for x in rep["selected_images"]})
    chosen=sorted(set(frames[::a.stride]+[anchor,frames[-1]]))
    a.out.mkdir(parents=True)
    result=dict(segment=seg,anchor=anchor,anchor_image=name,scale=scale,depth_shape=[h,w],
        intrinsics_fx_fy_cx_cy=K.tolist(),settings={k:v for k,v in vars(a).items() if not isinstance(v,Path)},
        T_HE=Xhe.tolist(),T_GT=Xgt.tolist(),sources={},
        warning="Oracle-centered one-axis profiles only, no optimization. Nearest-pixel depth; fixed HE frustum ROI, no MVS-based rejection except valid depth. GT64 and A0 differ in frame count, trajectory and resolution. GT-frozen support penalty is diagnostic and not comparable as an absolute cost between arms. Surfel normals from fixed local PCA; bounded disks can over/under-occlude.")
    for kind in a.sources:
        tic=time.monotonic()
        raw=(gt_raw64(a.raw64_dir,chosen,anchor,a.gt_poses,a.calib) if kind=="gt64"
             else xyz_only(a.run/a.mvs.name/"A0"/"cloud_voxel.ply"))
        raw=raw[np.isfinite(raw).all(1)&(np.linalg.norm(raw,axis=1)<=67.)]
        source=raw[voxel_ids(raw,a.voxel)]
        if len(source)<100:
            raise ValueError("Too few source points")
        # Keep off-ROI points as possible occluders.
        _,roi=project(xyz_transform(source,Xhe),K,depth.shape)
        normal,supported=local_normals(source,a.normal_radius)
        folder=a.out/kind; folder.mkdir()
        def evaluate(X):
            return residuals(source,normal,supported,X,K,depth,roi,a.surfel_radius,a.max_px,a.margin)
        center,maps,diag=evaluate(Xgt)
        reference={k:np.isfinite(v) for k,v in center.items()}
        if min(x.sum() for x in reference.values())<30:
            raise ValueError("Too few GT reference matches")
        r=dict(source_count=len(source),roi_count=int(roi.sum()),normal_supported=int(supported.sum()),
            source_frames=chosen if kind=="gt64" else arch["scan_frames"],
            GT={k:stats(v,roi,reference[k],a.cap) for k,v in center.items()},GT_visibility=diag)
        result["sources"][kind]=r
        np.savez_compressed(folder/"GT_depths.npz",mvs_depth=depth,**maps)
        he_r,he_maps,he_diag=evaluate(Xhe)
        r["HE"]={k:stats(v,roi,reference[k],a.cap) for k,v in he_r.items()}
        r["HE_visibility"]=he_diag
        np.savez_compressed(folder/"HE_depths.npz",mvs_depth=depth,**he_maps)
        rows=[]
        with (folder/"profiles.csv").open("w",newline="") as f:
            writer=None
            for axis,label in enumerate(("tx","ty","tz","rx","ry","rz")):
                bound=a.translation_range if axis<3 else a.rotation_range
                for value in np.linspace(-bound,bound,a.samples):
                    rr,_,di=(center,maps,diag) if abs(value)<1e-12 else evaluate(perturb(Xgt,axis,value))
                    for arm,arr in rr.items():
                        row=dict(axis=label,offset=float(value),unit="m" if axis<3 else "deg",
                                 arm=arm,**stats(arr,roi,reference[arm],a.cap),**di)
                        if writer is None:
                            writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                        writer.writerow(row);rows.append(row)
                    f.flush()
                print(kind,label,"done",flush=True)
        r["profile_minima"]={}
        for arm in ("zbuffer","surfel"):
            r["profile_minima"][arm]={}
            for label in ("tx","ty","tz","rx","ry","rz"):
                subset=[x for x in rows if x["arm"]==arm and x["axis"]==label]
                r["profile_minima"][arm][label]={}
                for metric in ("clipped_rmse_m","reference_penalty_rmse_m"):
                    valid=[x for x in subset if x[metric] is not None]
                    best=min(valid,key=lambda x:(x[metric],abs(x["offset"]))) if valid else None
                    r["profile_minima"][arm][label][metric]=best
        r["elapsed_s"]=time.monotonic()-tic
        write(a.out/"summary.json",result)
    print(a.out/"summary.json")


if __name__=="__main__":
    main()
