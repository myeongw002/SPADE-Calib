#!/usr/bin/env python3
"""Compare the same raw LiDAR returns accumulated using GT, SfM+HE and GLIM.
All clouds in their common physical anchor-LiDAR coordinate convention.
No registration, fitted alignment, pose correction or GT scale fitting.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from spade_calib.io.colmap import resolve_colmap_images
from spade_calib.io.kitti import load_kitti_trajectory_data, frame_id_from_name
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar
from evaluate_a1_poses import find_run, read, validate


def poses(R,t):
    T=np.broadcast_to(np.eye(4),(len(R),4,4)).copy()
    T[:,:3,:3]=R
    T[:,:3,3]=t
    return validate(T,len(T))


def relative(T,k):
    return np.linalg.inv(T[k])@T


def induced(C,k,s,X):
    if not np.isfinite(s) or s<=0:
        raise ValueError("Invalid archived metric scale")
    C=relative(C,k)
    C[:,:3,3]*=s
    return validate(np.linalg.inv(X)@C@X,len(C))


def transform(p,T):
    return p@T[:3,:3].T+T[:3,3]


def write_ply(path,p,rgb):
    p=np.asarray(p,dtype=np.float32)
    rgb=np.broadcast_to(np.asarray(rgb,dtype=np.uint8),p.shape)
    v=np.empty(len(p),dtype=[("x","<f4"),("y","<f4"),("z","<f4"),
                            ("red","u1"),("green","u1"),("blue","u1")])
    for j,key in enumerate(("x","y","z")):v[key]=p[:,j]
    for j,key in enumerate(("red","green","blue")):v[key]=rgb[:,j]
    with path.open("wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {len(p)}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode("ascii"))
        v.tofile(f)


def stats(e):
    return dict(rmse_m=float(np.sqrt(np.mean(e**2))),
                mean_m=float(e.mean()),p50_p90_p99_max_m=np.percentile(e,[50,90,99,100]).tolist())


def self_test():
    L=poses(Rotation.from_euler("z",[10,25,40],degrees=True).as_matrix(),
            np.array([[4,5,6],[5,7,6],[8,9,7]],float))
    X=np.eye(4)
    X[:3,:3]=Rotation.from_euler("xyz",[23,19,37],degrees=True).as_matrix()
    X[:3,3]=[.3,-.5,.8]
    C=L@np.linalg.inv(X)
    C[:,:3,3]/=23
    T=induced(C,1,23,X)
    assert np.allclose(T,relative(L,1),atol=1e-12)
    assert np.allclose(T[1],np.eye(4))
    print("Synthetic noncommuting hand-eye conjugation check passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kitti",type=Path)
    p.add_argument("--outputs",type=Path,default=Path("outputs"))
    p.add_argument("--sequence",default="07")
    p.add_argument("--segment",type=int,default=0)
    p.add_argument("--run",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--half-window",type=int,help="Optional +/- frames about original anchor; default all common segment scans")
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--max-points-per-scan",type=int,default=0,help="0 = all returns; otherwise reproducible common subsample")
    p.add_argument("--error-color-max",type=float,default=.5)
    p.add_argument("--plot-max-points",type=int,default=180000)
    p.add_argument("--zoom-m",type=float,default=25.)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.kitti or not a.out:p.error("--kitti and --out required")
    if (a.stride<1 or a.max_points_per_scan<0 or a.plot_max_points<1 or a.zoom_m<=0
        or a.error_color_max<=0 or (a.half_window is not None and a.half_window<1)):
        p.error("Invalid sampling/plot settings")
    if a.out.exists():raise FileExistsError(a.out)
    run=a.run or find_run(a.outputs,a.sequence)
    cfg=read(run/"config.json")
    fit=read(run/"segmented_handeye.json")["fit"]
    hs=next(x for x in fit["segments"] if int(x["segment_id"])==a.segment)
    entry=next(x for x in read(run/"summary.json")["segments"] if int(x["segment_id"])==a.segment)
    if int(cfg.get("camera_index",2))!=2:raise ValueError("Expected Camera2")
    X=validate(np.asarray(fit["T_camera_lidar"],float)[None],1)[0]
    scale=float(hs["sfm_scale_to_metric"])
    if not np.isclose(scale,entry["scale"],rtol=1e-9,atol=0):
        raise ValueError("Archived scale mismatch")
    anchor=int(entry["anchor_frame"])
    samples=load_kitti_trajectory_data(Path(cfg["glim"]),resolve_colmap_images(Path(cfg["sfm"])),
                                      Path(cfg["sequence"])/"times.txt",
                                      glim_first_frame=int(cfg.get("glim_first_frame",0)))
    lookup={frame_id_from_name(n):i for i,n in enumerate(samples.image_names)}
    if len(lookup)!=len(samples.image_names):raise ValueError("Duplicate camera frame")
    names=set(hs["image_names"])
    base=[int(f) for f in entry["scan_frames"]]
    common=[f for f in base if f in lookup and samples.image_names[lookup[f]] in names]
    missing=sorted(set(base)-set(common))
    if anchor not in common:raise ValueError("No common anchor")
    if a.half_window is not None:common=[f for f in common if abs(f-anchor)<=a.half_window]
    frames=sorted(set(common[::a.stride])|{anchor})
    if len(frames)<2:raise ValueError("Insufficient common scans")
    k=frames.index(anchor)
    idx=np.asarray([lookup[f] for f in frames])
    C=poses(samples.camera_R_world_sfm[idx],samples.camera_t_world_sfm[idx])
    L=poses(samples.lidar_R_world[idx],samples.lidar_t_world_m[idx])
    raw=np.loadtxt(a.kitti/"data_odometry_poses"/"poses"/f"{a.sequence}.txt",ndmin=2)
    if raw.shape[1]!=12 or not np.isfinite(raw).all():raise ValueError("Invalid GT pose file")
    G=np.broadcast_to(np.eye(4),(len(raw),4,4)).copy()
    G[:,:3,:]=raw.reshape(-1,3,4)
    calib=a.kitti/"data_odometry_calib"/"sequences"/a.sequence/"calib.txt"
    X0gt=kitti_gt_camera_lidar(calib,0)
    X2gt=kitti_gt_camera_lidar(calib,2)
    G=validate(G@X0gt,len(G))
    if min(frames)<0 or max(frames)>=len(G):raise ValueError("GT coverage mismatch")
    T=dict(GT=relative(G[frames],k),SFM_HE=induced(C,k,scale,X),GLIM=relative(L,k),
           SFM_GTX=induced(C,k,scale,X2gt))
    for name,t in T.items():
        if not np.allclose(t[k],np.eye(4),atol=1e-8):raise ValueError(f"{name} anchor mismatch")
    rng=np.random.default_rng(20261202)
    clouds={name:[] for name in T}
    frame_stats=[]
    frame_ids=[];return_ids=[]
    max_range=float(cfg["max_range"])
    for i,f in enumerate(frames):
        path=Path(cfg["lidar_dir"])/f"{f:06d}.bin"
        raw=np.fromfile(path,dtype="<f4")
        if len(raw)%4 or len(raw)==0:raise ValueError(f"Invalid scan {path}")
        xyz=raw.reshape(-1,4)[:,:3].astype(float)
        d=np.linalg.norm(xyz,axis=1)
        ids=np.flatnonzero(np.isfinite(xyz).all(1)&(d>=.5)&(d<=max_range))
        if a.max_points_per_scan and len(ids)>a.max_points_per_scan:
            ids=np.sort(rng.choice(ids,a.max_points_per_scan,replace=False))
        if not len(ids):raise ValueError(f"No usable points {path}")
        points={name:transform(xyz[ids],t[i]) for name,t in T.items()}
        for name,pts in points.items():clouds[name].append(pts.astype(np.float32))
        frame_ids.append(np.full(len(ids),f,dtype=np.int32));return_ids.append(ids.astype(np.int32))
        frame_stats.append(dict(frame=f,offset=f-anchor,n=len(ids),
            **{name:stats(np.linalg.norm(points[name]-points["GT"],axis=1)) for name in T if name!="GT"}))
    clouds={name:np.concatenate(pts) for name,pts in clouds.items()}
    ids=np.concatenate(frame_ids);ret=np.concatenate(return_ids)
    err={name:np.linalg.norm(pts-clouds["GT"],axis=1) for name,pts in clouds.items() if name!="GT"}
    if any(np.max(e[ids==anchor])>1e-5 for e in err.values()):raise ValueError("Anchor scan must coincide")
    a.out.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    cmap=colormaps["turbo"]
    rgb=lambda e:(255*cmap(np.clip(e/a.error_color_max,0,1))[:,:3]).astype(np.uint8)
    colors={"GT":[45,180,110],"SFM_HE":[245,95,65],"GLIM":[65,140,240],"SFM_GTX":[190,110,240]}
    for name,pts in clouds.items():
        write_ply(a.out/f"{name}.ply",pts,colors[name])
        if name!="GT":
            write_ply(a.out/f"{name}_error.ply",pts,rgb(err[name]))
            write_ply(a.out/f"GT_vs_{name}.ply",np.concatenate([clouds["GT"],pts]),
                      np.concatenate([np.tile(colors["GT"],(len(pts),1)),np.tile(colors[name],(len(pts),1))]))
    np.savez_compressed(a.out/"paired_returns.npz",frame_ids=ids,return_ids=ret,**clouds,
                        **{f"{n}_error_m":e for n,e in err.items()})
    np.savez_compressed(a.out/"poses.npz",frames=frames,anchor_frame=anchor,scale=scale,X_HE=X,X_GT=X2gt,**T)
    n=len(ids)
    # Identical random return IDs for every plotted arm; no geometric fit.
    sel=np.sort(rng.choice(n,min(n,a.plot_max_points),replace=False))
    near=np.flatnonzero((np.abs(clouds["GT"][:,0])<=a.zoom_m)&(np.abs(clouds["GT"][:,1])<=a.zoom_m))
    if len(near):
        near=np.sort(rng.choice(near,min(len(near),a.plot_max_points),replace=False))
    for label,ii in (("full",sel),("anchor_zoom",near)):
        if not len(ii):continue
        for x,y,axes in ((0,1,"XY"),(0,2,"XZ"),(1,2,"YZ")):
            fig,ax=plt.subplots(figsize=(12,9))
            for name in ("GT","SFM_HE"):
                pts=clouds[name][ii]
                ax.scatter(pts[:,x],pts[:,y],s=.8,c=np.array(colors[name])[None]/255,
                           alpha=.65,linewidths=0,label=name,rasterized=True)
            ax.set_aspect("equal",adjustable="box")
            ax.set_xlabel("XYZ"[x]+" (m)");ax.set_ylabel("XYZ"[y]+" (m)")
            ax.set_title(f"KITTI {a.sequence} segment {a.segment:02d} | {axes} | {label} | anchor {anchor}")
            ax.legend(markerscale=6);ax.grid(alpha=.15)
            fig.tight_layout();fig.savefig(a.out/f"overlay_{label}_{axes}.png",dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5))
    for name in err:
        ax.plot([s["offset"] for s in frame_stats],[100*s[name]["rmse_m"] for s in frame_stats],label=name)
    ax.axvline(0,color="gray",ls="--");ax.set(xlabel="Frame offset from anchor",ylabel="Same-return displacement RMSE (cm)")
    ax.legend();ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(a.out/"error_by_frame.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,9))
    sc=ax.scatter(clouds["GT"][sel,0],clouds["GT"][sel,1],c=err["SFM_HE"][sel],
                  cmap="turbo",vmin=0,vmax=a.error_color_max,s=1,linewidths=0)
    ax.set_aspect("equal",adjustable="box");ax.set(xlabel="X (m)",ylabel="Y (m)",title="SfM+HE same-return displacement, shown at GT coordinates")
    fig.colorbar(sc,ax=ax,label="Displacement (m; clipped colors)")
    fig.tight_layout();fig.savefig(a.out/"error_map_XY.png",dpi=200);plt.close(fig)
    result=dict(sequence=a.sequence,segment=a.segment,anchor_frame=anchor,frames=frames,
                archived_scans=len(base),missing_camera_frames=missing,scale=scale,points_per_arm=n,
                max_range_m=max_range,error_color_max_m=a.error_color_max,subsample_per_scan=a.max_points_per_scan,
                errors={name:stats(e) for name,e in err.items()},per_frame=frame_stats,
                warning="GT accumulation is rigid and not a perfect physical map. Same-return displacement isolates pose transforms on identical raw points; not nearest-neighbor scene accuracy. SFM_GTX is oracle only; archived HE scale unchanged. All relative poses anchor-aligned by identity, no fitted alignment. KITTI frame association as archived.")
    (a.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("per_frame","frames")},indent=2))
    print(a.out)


if __name__=="__main__":
    main()
