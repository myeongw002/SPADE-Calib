#!/usr/bin/env python3
"""Audit HARD_T stable intervals and local LiDAR geometry, without fitting.

GT is evaluation-only. Replays the frozen EXP073 mask, evaluates exact raw-frame
lags and local windows, compares identical synthetic16 returns under GLIM/GT
relative poses. Single-scan coverage is a baseline, not a pose-error competitor.
"""
from __future__ import annotations
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from run_scale_partition_sweep import prepare, read, dump, csv_write
from run_scale_weighting_final import profile_scores, TAU, WIDTH, STRIDE
from run_scale_window_rejection import windows, reject
from visualize_pose_accumulation import poses, relative, transform
from spade_calib.io.kitti import load_kitti_trajectory_data, frame_id_from_name
from spade_calib.io.colmap import resolve_colmap_images
from spade_calib.selection.scale_segmentation import estimate_pair_scales
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar

LABELS = {0:"OTHER",1:"RETAINED",2:"FLAGGED"}
LAGS = (1,5,10,20,40)


def rmse(x):
    x=np.asarray(x,float)
    return float(np.sqrt(np.mean(x*x))) if x.size else None


def rms_stats(x):
    x=np.asarray(x,float)
    return dict(n=int(x.size),rmse=rmse(x),p50=float(np.median(x)) if x.size else None,
                p90=float(np.percentile(x,90)) if x.size else None)


def mark_regions(part,pairs,base,ws,min_pairs):
    hard,bad=reject(part,pairs,base,ws,TAU)
    g=part.groups(pairs)
    active=np.flatnonzero(np.bincount(g[hard],minlength=part.count)>=min_pairs)
    keep=hard & np.isin(g,active)
    retained=np.zeros(part.n_frames,bool)
    for i,j in pairs.indices[keep]:
        retained[i:j+1]=True
    if np.any(retained & bad):raise ValueError("Overlapping retained/flagged regions")
    labels=np.zeros(part.n_frames,np.int8)
    labels[retained]=1;labels[bad]=2
    return keep,labels,active


def rel_errors(T,G,i,j,scale=1.):
    A=np.linalg.inv(T[i])@T[j]
    B=np.linalg.inv(G[i])@G[j]
    ta=A[:,:3,3]*scale;tb=B[:,:3,3]
    length=np.linalg.norm(tb,axis=1)
    return dict(t=np.linalg.norm(ta-tb,axis=1),
                r=np.rad2deg(Rotation.from_matrix(B[:,:3,:3].transpose(0,2,1)@A[:,:3,:3]).magnitude()),
                gt_length=length,
                gt_rot=np.rad2deg(Rotation.from_matrix(B[:,:3,:3]).magnitude()),
                length_error=np.linalg.norm(ta,axis=1)-length)


def contiguous_runs(frames,labels,part):
    # Boundaries, raw-frame gaps and region transitions all split a run.
    out=[]
    for k,(a,b) in enumerate(part.intervals):
        cut=np.r_[a,np.flatnonzero((np.diff(frames[a:b])!=1)|
                              (np.diff(labels[a:b])!=0))+a+1,b]
        out.extend((k,int(l),int(r),int(labels[l])) for l,r in zip(cut[:-1],cut[1:]))
    return out


def count_voxels(points,size):
    return int(len(np.unique(np.floor(points/size).astype(np.int64),axis=0)))


def read_scan(path,max_range):
    v=np.fromfile(path,dtype="<f4")
    if len(v)%4 or not len(v):raise ValueError(f"Invalid scan {path}")
    p=v.reshape(-1,4)[:,:3].astype(float)
    d=np.linalg.norm(p,axis=1)
    p=p[np.isfinite(p).all(axis=1)&(d>=.5)&(d<=max_range)]
    if not len(p):raise ValueError(f"No usable returns {path}")
    return p


def anchor_planes(p,voxel,min_points):
    """Independent anchor scan only. Conservative finite local planar patches.

    Fit one PCA plane per anchor voxel. Reject nonplanar or line-like patches.
    These are reference proxies, not semantic/static labels or true surfaces.
    """
    key=np.floor(p/voxel).astype(np.int64)
    _,inv,cnt=np.unique(key,axis=0,return_inverse=True,return_counts=True)
    order=np.argsort(inv,kind="stable");stops=np.r_[0,np.cumsum(cnt)]
    centers=[];normals=[];radii=[];noise=[]
    for k in np.flatnonzero(cnt>=min_points):
        q=p[order[stops[k]:stops[k+1]]]
        c=q.mean(0);v=q-c
        e,U=np.linalg.eigh(v.T@v/len(v))
        if e[1]<.0025 or e[2]<=0 or e[1]/e[2]<.10 or e[0]>.03**2 or e[0]/e[1]>.04:
            continue
        n=U[:,0];t=v-np.outer(v@n,n)
        centers.append(c);normals.append(n);radii.append(np.max(np.linalg.norm(t,axis=1)))
        noise.append(np.sqrt(max(e[0],0)))
    return (np.asarray(centers,float).reshape(-1,3),
            np.asarray(normals,float).reshape(-1,3),
            np.asarray(radii,float),np.asarray(noise,float))


def plane_compare(gt,glim,ref,anchor_mask):
    """Select identical non-anchor return IDs with GT, then evaluate both arms.
    This oracle diagnostic is conditional on GT agreement to anchor patches.
    Does not count unmatched geometry or certify physical correspondences.
    """
    c,n,r,noise=ref
    result=dict(n_reference_planes=len(c),reference_plane_rms_m=rmse(noise),
                n_plane_returns=0,n_plane_patches=0,gt_plane_rmse_m=None,
                glim_plane_rmse_m=None,glim_minus_gt_normal_rmse_m=None,
                single_plane_points=0,single_plane_patches=0)
    if not len(c):return result
    tree=cKDTree(c)
    # Query up to 4 nearest patch centers; choose smallest normal distance
    # among finite patches satisfying tangential radius and normal tolerance.
    D,idx=tree.query(gt,k=min(4,len(c)),distance_upper_bound=1.5)
    if idx.ndim==1:idx=idx[:,None];D=D[:,None]
    valid=idx<len(c);safe=np.minimum(idx,len(c)-1)
    v=gt[:,None,:]-c[safe]
    dn=np.sum(v*n[safe],axis=2)
    dt=np.sqrt(np.maximum(0.,np.sum(v*v,axis=2)-dn*dn))
    ok=valid & (np.abs(dn)<=.10) & (dt<=r[safe]+.10)
    score=np.where(ok,np.abs(dn),np.inf)
    best=np.argmin(score,axis=1);row=np.arange(len(gt))
    found=np.isfinite(score[row,best]);ids=safe[row,best]
    anc=found&anchor_mask
    result.update(single_plane_points=int(anc.sum()),single_plane_patches=int(len(np.unique(ids[anc]))))
    m=found&~anchor_mask
    if not m.any():return result
    k=ids[m];a=np.sum((gt[m]-c[k])*n[k],axis=1)
    b=np.sum((glim[m]-c[k])*n[k],axis=1)
    result.update(n_plane_returns=int(m.sum()),n_plane_patches=int(len(np.unique(k))),
                  gt_plane_rmse_m=rmse(a),glim_plane_rmse_m=rmse(b),
                  glim_minus_gt_normal_rmse_m=rmse(b-a))
    return result


def run(a,seq,weighting):
    run,archive,ss,hs,X0,frames,pairs,ev,part,Xgt,_=prepare(a.outputs,a.kitti,seq)
    cfg=read(run/"config.json")
    base=ev.valid&(part.groups(pairs)>=0)
    Xref=np.asarray(archive["T_camera_lidar"],float)
    sbase=np.array([v["sfm_scale_to_metric"] for v in archive["segments"]])
    d=np.linalg.norm(pairs.tb,axis=1)
    he=estimate_pair_scales(pairs,Xref,ss)
    target=np.einsum("ni,ni->n",pairs.tb,he.target_m)/np.maximum(d,1e-15)
    ws=windows(part,pairs,base,d,target,WIDTH,STRIDE)
    keep,labels,active=mark_regions(part,pairs,base,ws,ss.min_pairs)
    rec=next(s for s in weighting["sequences"] if s["sequence"]==seq)
    hf=next(v for v in rec["arms"] if v["arm"]=="HARD_T" and v["status"]=="ok")
    bf=next(v for v in rec["arms"] if v["arm"]=="BASE" and v["status"]=="ok")
    if (list(part.boundaries)!=rec["boundaries"] or
        not np.allclose(Xref,bf["T_camera_lidar"],rtol=1e-7,atol=1e-7) or
        not np.allclose(sbase,bf["scales"],rtol=1e-7,atol=1e-7) or
        active.tolist()!=hf["active_segments"] or int(keep.sum())!=hf["n_translation"]):
        raise ValueError("EXP073 archive replay mismatch")
    # Exact pair-by-pair replay, not just counts.
    with (a.weighting/"pair_weights.csv").open(newline="") as f:
        saved=[r for r in csv.DictReader(f) if r["sequence"]==seq]
    if len(saved)!=pairs.count:raise ValueError("Saved pair membership mismatch")
    for k,r in enumerate(saved):
        i,j=pairs.indices[k]
        if (int(r["row"])!=k or int(r["frame_i"])!=frames[i] or
            int(r["frame_j"])!=frames[j] or (r["hard_keep"].lower()=="true")!=bool(keep[k]) or
            (r["eligible"].lower()=="true")!=bool(base[k])):
            raise ValueError(f"Pair replay mismatch at {seq}/{k}")
    shard=np.array([np.nan if v is None else v for v in hf["scales"]])
    samples=load_kitti_trajectory_data(Path(cfg["glim"]),resolve_colmap_images(Path(cfg["sfm"])),
                                      Path(cfg["sequence"])/"times.txt",
                                      glim_first_frame=int(cfg.get("glim_first_frame",0)))
    if not np.array_equal(frames,[frame_id_from_name(n) for n in samples.image_names]):
        raise ValueError("Frame mismatch")
    L=poses(samples.lidar_R_world,samples.lidar_t_world_m)
    C=poses(samples.camera_R_world_sfm,samples.camera_t_world_sfm)
    raw=np.loadtxt(a.kitti/"data_odometry_poses"/"poses"/f"{seq}.txt",ndmin=2)
    if raw.shape[1]!=12 or frames.min()<0 or frames.max()>=len(raw):raise ValueError("GT coverage")
    G=np.repeat(np.eye(4)[None],len(frames),axis=0);G[:,:3,:]=raw[frames].reshape(-1,3,4)
    calib=a.kitti/"data_odometry_calib"/"sequences"/seq/"calib.txt"
    GL=G@kitti_gt_camera_lidar(calib,0)
    GC=GL@np.linalg.inv(Xgt)
    runs=contiguous_runs(frames,labels,part)
    pose_rows=[];interval_rows=[];geometry=[];frame_rows=[]
    for k,l,r,label in runs:
        interval_rows.append(dict(sequence=seq,segment=k,region=LABELS[label],
                                  first_frame=int(frames[l]),last_frame=int(frames[r-1]),n_frames=r-l,
                                  base_scale=float(sbase[k]),hard_scale=float(shard[k]) if np.isfinite(shard[k]) else None))
        if not label:continue
        for lag in LAGS:
            if r-l<=lag:continue
            i=np.arange(l,r-lag);j=i+lag
            for sensor,T,GT,s in (("GLIM",L,GL,1.),("CAM_BASE",C,GC,sbase[k]),("CAM_HARD",C,GC,shard[k])):
                if not np.isfinite(s):continue
                e=rel_errors(T,GT,i,j,s)
                for h in range(len(i)):
                    pose_rows.append(dict(sequence=seq,segment=k,region=LABELS[label],sensor=sensor,
                         lag=lag,frame_i=int(frames[i[h]]),frame_j=int(frames[j[h]]),
                         **{name:float(v[h]) for name,v in e.items()}))
    max_range=min(float(cfg.get("max_range",65.)),a.max_range)
    @lru_cache(maxsize=64)
    def scan(i):
        return read_scan(Path(cfg["lidar_dir"])/f"{frames[i]:06d}.bin",max_range)
    # Fixed segment-aligned anchor grid; require entire window in same region,
    # same original segment and contiguous raw frame IDs. No GT-based selection.
    for k,l,r,label in runs:
        if not label:continue
        a0=part.intervals[k][0]
        for anchor in range(l,r):
            if (anchor-a0)%a.anchor_stride:continue
            possible=[h for h in a.half_windows if anchor-h>=l and anchor+h<r]
            if not possible:continue
            p0=scan(anchor)
            refpath=None if a.raw64_root is None else a.raw64_root/seq/"velodyne"/f"{frames[anchor]:06d}.bin"
            refpoints=p0 if refpath is None else read_scan(refpath,max_range)
            ref=anchor_planes(refpoints,a.plane_voxel,a.plane_min_points)
            # Pose arrays computed once for all requested widths.
            hmax=max(possible);idx=np.arange(anchor-hmax,anchor+hmax+1)
            A=relative(L[idx],hmax);B=relative(GL[idx],hmax)
            rawpts=[scan(int(i)) for i in idx]
            gp=[transform(p,t) for p,t in zip(rawpts,B)]
            lp=[transform(p,t) for p,t in zip(rawpts,A)]
            for h in possible:
                sl=slice(hmax-h,hmax+h+1);ii=idx[sl]
                gt=np.concatenate(gp[sl]);gl=np.concatenate(lp[sl])
                npts=[len(p) for p in rawpts[sl]]
                offsets=np.repeat(frames[ii]-frames[anchor],npts)
                am=offsets==0
                err=np.linalg.norm(gl-gt,axis=1)
                if np.max(err[am])>1e-7:raise ValueError("Anchor scan not identical")
                e=err[~am]
                row=dict(sequence=seq,segment=k,region=LABELS[label],anchor_frame=int(frames[anchor]),
                         half_window=h,n_scans=2*h+1,n_anchor_points=len(p0),n_accumulated_points=len(gt),
                         gt_path_m=float(np.sum(np.linalg.norm(np.diff(GL[ii,:3,3],axis=0),axis=1))),
                         single_voxels=count_voxels(p0,a.coverage_voxel),
                         gt_voxels=count_voxels(gt,a.coverage_voxel),
                         glim_voxels=count_voxels(gl,a.coverage_voxel),
                         displacement_rmse_m=rmse(e),displacement_p90_m=float(np.percentile(e,90)),
                         n_non_anchor_returns=int(len(e)),
                         reference="raw64" if refpath is not None else "synthetic16",
                         **plane_compare(gt,gl,ref,am))
                # Local anchor-relative pose errors, same frames as geometry.
                origin=np.full(len(ii),anchor,dtype=int)
                for name,T,GT,s in (("GLIM",L,GL,1.),("CAM_BASE",C,GC,sbase[k]),("CAM_HARD",C,GC,shard[k])):
                    if np.isfinite(s):
                        pe=rel_errors(T,GT,origin,ii,s)
                        row[name+"_anchor_t_rmse_m"]=rmse(pe["t"][ii!=anchor])
                        row[name+"_anchor_r_rmse_deg"]=rmse(pe["r"][ii!=anchor])
                geometry.append(row)
                for f in ii:
                    off=int(frames[f]-frames[anchor])
                    if off==0:continue
                    v=err[offsets==off]
                    frame_rows.append(dict(sequence=seq,segment=k,region=LABELS[label],
                                      anchor_frame=int(frames[anchor]),half_window=h,
                                      source_frame=int(frames[f]),offset=off,n_returns=len(v),
                                      displacement_rmse_m=rmse(v)))
    # Summaries retain per-segment groups, enabling paired within-segment analysis.
    print(f"{seq}: retained pairs {keep.sum()}/{base.sum()}, pose rows {len(pose_rows)}, geometry windows {len(geometry)}",flush=True)
    return pose_rows,interval_rows,geometry,frame_rows,dict(sequence=seq,base_pairs=int(base.sum()),
                        retained_pairs=int(keep.sum()),regions={v:int(np.sum(labels==k)) for k,v in LABELS.items()},
                        geometry_windows=len(geometry))


def aggregate(pose,geometry):
    from collections import defaultdict
    p=defaultdict(list);g=defaultdict(list)
    for r in pose:
        for seg in (r["segment"],"ALL"):
            p[r["sequence"],seg,r["region"],r["sensor"],r["lag"]].append(r)
    for r in geometry:
        for seg in (r["segment"],"ALL"):
            g[r["sequence"],seg,r["region"],r["half_window"]].append(r)
    pr=[];gr=[]
    for (seq,seg,region,sensor,lag),rs in p.items():
        pr.append(dict(sequence=seq,segment=seg,region=region,sensor=sensor,lag=lag,n_pairs=len(rs),
                       translation_rmse_m=rmse([r["t"] for r in rs]),
                       rotation_rmse_deg=rmse([r["r"] for r in rs]),
                       length_rmse_m=rmse([r["length_error"] for r in rs]),
                       mean_gt_length_m=float(np.mean([r["gt_length"] for r in rs])),
                       mean_gt_rotation_deg=float(np.mean([r["gt_rot"] for r in rs]))))
    for (seq,seg,region,h),rs in g.items():
        row=dict(sequence=seq,segment=seg,region=region,half_window=h,n_windows=len(rs))
        for key in ("gt_path_m","single_voxels","gt_voxels","glim_voxels","displacement_rmse_m",
                    "displacement_p90_m","n_reference_planes","n_plane_returns","n_plane_patches",
                    "single_plane_points","single_plane_patches","gt_plane_rmse_m","glim_plane_rmse_m",
                    "glim_minus_gt_normal_rmse_m","GLIM_anchor_t_rmse_m","GLIM_anchor_r_rmse_deg",
                    "CAM_BASE_anchor_t_rmse_m","CAM_BASE_anchor_r_rmse_deg",
                    "CAM_HARD_anchor_t_rmse_m","CAM_HARD_anchor_r_rmse_deg"):
            v=[r[key] for r in rs if r.get(key) is not None]
            row["mean_"+key]=float(np.mean(v)) if v else None
            row["n_"+key]=len(v)
        gr.append(row)
    return pr,gr


def self_test():
    rng=np.random.default_rng(42)
    p=np.c_[rng.uniform(.1,.8,300),rng.uniform(.1,.8,300),rng.normal(.5,.002,300)]
    ref=anchor_planes(p,1.,10)
    assert len(ref[0])==1
    gt=np.r_[p,p];gl=gt.copy();gl[300:,2]+=.05
    am=np.arange(600)<300
    s=plane_compare(gt,gl,ref,am)
    assert s["n_plane_returns"]==300 and s["single_plane_points"]==300
    assert abs(s["glim_minus_gt_normal_rmse_m"]-.05)<1e-5
    T=np.repeat(np.eye(4)[None],4,axis=0);T[:,0,3]=np.arange(4)
    C=T.copy();C[:,:3,3]/=5
    e=rel_errors(C,T,np.array([0,1]),np.array([2,3]),5)
    np.testing.assert_allclose(e["t"],0,atol=1e-12)
    print("Plane support and metric relative-pose checks passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kitti",type=Path)
    p.add_argument("--outputs",type=Path,default=Path("outputs"))
    p.add_argument("--weighting",type=Path,default=Path("outputs/handeye/scale_weighting_final"))
    p.add_argument("--out",type=Path)
    p.add_argument("--sequences",nargs="+",default=["07","09","10"])
    p.add_argument("--half-windows",nargs="+",type=int,default=[2,5,10,20])
    p.add_argument("--anchor-stride",type=int,default=20)
    p.add_argument("--max-range",type=float,default=40.)
    p.add_argument("--coverage-voxel",type=float,default=.2)
    p.add_argument("--plane-voxel",type=float,default=1.)
    p.add_argument("--plane-min-points",type=int,default=10)
    p.add_argument("--raw64-root",type=Path,help="Optional directory containing SEQ/velodyne/*.bin; independent anchor reference only")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:self_test();return
    if not a.kitti or not a.out:p.error("--kitti and --out required")
    if min(a.half_windows)<1 or a.anchor_stride<1 or a.max_range<=.5 or a.coverage_voxel<=0 or a.plane_voxel<=0 or a.plane_min_points<3:
        p.error("Invalid settings")
    if len(set(a.half_windows))!=len(a.half_windows) or len(set(a.sequences))!=len(a.sequences):
        p.error("Duplicate settings")
    w=read(a.weighting/"summary.json")
    if (w["tau_pct"],w["window"],w["stride"])!=(TAU,WIDTH,STRIDE):
        raise ValueError("Expected frozen EXP073 settings")
    a.out.mkdir(parents=True,exist_ok=False)
    ps=[];ins=[];gs=[];fs=[];summary=[]
    for seq in a.sequences:
        pp,ii,gg,ff,ss=run(a,seq,w)
        ps.extend(pp);ins.extend(ii);gs.extend(gg);fs.extend(ff);summary.append(ss)
        pr,gr=aggregate(ps,gs)
        for name,rows in (("pose_pairs",ps),("intervals",ins),("geometry_windows",gs),
                          ("geometry_frames",fs),("pose_summary",pr),("geometry_summary",gr)):
            csv_write(a.out/(name+".csv"),rows)
        dump(a.out/"summary.json",dict(sequences=summary,settings=dict(half_windows=a.half_windows,
             anchor_stride=a.anchor_stride,max_range_m=a.max_range,coverage_voxel_m=a.coverage_voxel,
             plane_voxel_m=a.plane_voxel,plane_min_points=a.plane_min_points,raw64_root=str(a.raw64_root) if a.raw64_root else None),
             warning="Evaluation only. Retained = inclusive union of HARD_T retained pair intervals; flagged = supported bad-window union; other excluded. Windows/lag pairs must stay entirely in same region and segment, contiguous raw frames. Same lag/count not matched scene or motion: report GT displacement/rotation and compare within segments. Camera baseline scale primary, HARD scale secondary only when present. Same-return GLIM vs GT displacement excludes anchor; rigid GT not perfect static map. Voxel count not density/accuracy guarantee. Finite anchor PCA planes, GT selects common nonanchor support; conditional diagnostic, no independent static labels, anchor reference self-fit especially synthetic16. No GT in calibration or selection. No calibration fit. Geometry summary arithmetic means over windows; overlapping windows/pairs correlated."))
    print(a.out,flush=True)


if __name__=="__main__":
    main()
