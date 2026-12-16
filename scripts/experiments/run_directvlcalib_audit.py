#!/usr/bin/env python3
"""Unmodified DirectVLCalib NID backend, KITTI synthetic16 accumulation audit.

Prepare binary XYZI PCDs + rectified images, run upstream preprocess_map per
pair, combine its outputs and inject HARD_T (inverse convention), run upstream
calibrate. No learned matcher, no manual correspondence, no GT initial guess.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from run_scale_partition_sweep import read,dump,csv_write,find_run
from run_segment_pose_audit import glim_array
from spade_calib.evaluation.kitti import parse_kitti_odom_calib,kitti_gt_camera_lidar,evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import validate_extrinsic

PKG="direct_visual_lidar_calibration"
IMAGE="koide3/direct_visual_lidar_calibration:jazzy"
ARMS={"RAW64":(0,"raw"),"SINGLE16":(0,"syn"),"GLIM5":(2,"glim"),
      "GLIM11":(5,"glim"),"GT5":(2,"gt"),"GT11":(5,"gt")}


def pack(X):
    T=np.linalg.inv(validate_extrinsic(np.asarray(X,float)))
    return np.r_[T[:3,3],Rotation.from_matrix(T[:3,:3]).as_quat()].tolist()


def unpack(v):
    v=np.asarray(v,float)
    if v.shape!=(7,) or not np.isfinite(v).all() or abs(np.linalg.norm(v[3:])-1)>1e-3:
        raise ValueError("Invalid upstream SE3 result")
    T=np.eye(4);T[:3,3]=v[:3];T[:3,:3]=Rotation.from_quat(v[3:]).as_matrix()
    return validate_extrinsic(np.linalg.inv(T))


def scan(path):
    x=np.fromfile(path,dtype="<f4")
    if not len(x) or len(x)%4:raise ValueError(f"Invalid XYZI scan {path}")
    x=x.reshape(-1,4)
    if not np.isfinite(x).all():raise ValueError(f"Nonfinite XYZI scan {path}")
    if np.ptp(x[:,3])<=1e-8:raise ValueError(f"Constant intensity: {path}")
    return x


def subset_check(raw,syn):
    # Allow float round-off but not a rewritten intensity channel.
    d,i=cKDTree(raw[:,:3]).query(syn[:,:3],k=1)
    close=d<=.001
    intensity=np.abs(raw[i,3]-syn[:,3])<=1e-5
    return dict(raw_points=len(raw),synthetic_points=len(syn),
                xyz_match_fraction=float(close.mean()),
                xyzi_match_fraction=float((close&intensity).mean()),
                intensity_min=float(syn[:,3].min()),intensity_max=float(syn[:,3].max()))


def pcd(path,x):
    x=np.asarray(x,dtype="<f4",order="C")
    if x.ndim!=2 or x.shape[1]!=4 or not len(x) or not np.isfinite(x).all() or np.ptp(x[:,3])<=1e-8:
        raise ValueError("Invalid XYZI cloud")
    header=("# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\n"
            "SIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
            f"WIDTH {len(x)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(x)}\nDATA binary\n")
    with path.open("wb") as f:
        f.write(header.encode("ascii"));x.tofile(f)


def transform(x,T):
    y=x.copy();y[:,:3]=x[:,:3]@T[:3,:3].T+T[:3,3]
    return y


def load_inputs(a):
    run=find_run(a.outputs,a.sequence);cfg=read(run/"config.json")
    if int(cfg.get("camera_index",2))!=2:raise ValueError("Expected rectified KITTI Camera2")
    doc=read(a.weighting/"summary.json")
    if (doc["tau_pct"],doc["window"],doc["stride"])!=(1.,40,10):raise ValueError("Expected frozen EXP073")
    seq=next(s for s in doc["sequences"] if s["sequence"]==a.sequence)
    hard=next(s for s in seq["arms"] if s["arm"]=="HARD_T" and s["status"]=="ok")
    base=next(s for s in seq["arms"] if s["arm"]=="BASE" and s["status"]=="ok")
    old=read(run/"segmented_handeye.json")["fit"]
    if not np.allclose(base["T_camera_lidar"],old["T_camera_lidar"],rtol=1e-7,atol=1e-7):
        raise ValueError("Weighting archive mismatch")
    with (a.weighting/"pair_weights.csv").open(newline="") as f:
        pairs=[r for r in csv.DictReader(f) if r["sequence"]==a.sequence and r["hard_keep"].lower()=="true"]
    if len(pairs)!=hard["n_translation"]:raise ValueError("HARD_T pair count mismatch")
    m={}
    for r in pairs:
        k=int(r["segment"])
        for i in range(int(r["frame_i"]),int(r["frame_j"])+1):
            if i in m and m[i]!=k:raise ValueError("Overlapping segments")
            m[i]=k
    with (a.audit/"intervals.csv").open(newline="") as f:
        ints=[r for r in csv.DictReader(f) if r["sequence"]==a.sequence and r["region"]=="RETAINED"]
    check={i:int(r["segment"]) for r in ints for i in range(int(r["first_frame"]),int(r["last_frame"])+1)}
    if m!=check:raise ValueError("Retained interval archive mismatch")
    eligible={i:k for i,k in m.items() if all(m.get(j)==k for j in range(i-5,i+6))}
    if a.frames:
        anchors=sorted(set(a.frames))
        if any(f not in eligible for f in anchors):raise ValueError("Anchor outside retained +/-5 frames")
    else:
        # Fixed choices before looking at GT, intensities or NID scores.
        anchors=[]
        for r in ints:
            lo=int(r["first_frame"])+5;hi=int(r["last_frame"])-5
            if lo<=hi:
                n=min(a.anchors_per_interval,1+(hi-lo)//30)
                anchors.extend(np.rint(np.linspace(lo,hi,n+2)[1:-1]).astype(int).tolist())
        anchors=sorted(set(anchors))
    if not anchors:raise ValueError("No eligible anchor")
    return run,cfg,validate_extrinsic(np.asarray(hard["T_camera_lidar"])),anchors,eligible


def prepare(a):
    run,cfg,X,anchors,eligible=load_inputs(a)
    import cv2
    calib=a.kitti/"data_odometry_calib"/"sequences"/a.sequence/"calib.txt"
    K=parse_kitti_odom_calib(calib,require_tr=False)["P2"][:,:3]
    if not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0 or not np.allclose(K[2],[0,0,1]):
        raise ValueError("Invalid camera intrinsics")
    syn_dir=Path(cfg["lidar_dir"]);raw_dir=a.raw64_dir
    if syn_dir.resolve()==raw_dir.resolve():raise ValueError("Need distinct original64 and synthetic16 paths")
    _,L=glim_array(Path(cfg["glim"]));first=int(cfg.get("glim_first_frame",0))
    G=None
    if any(ARMS[n][1]=="gt" for n in a.arms):
        raw=np.loadtxt(a.kitti/"data_odometry_poses"/"poses"/f"{a.sequence}.txt",ndmin=2)
        if raw.shape[1]!=12 or not np.isfinite(raw).all():raise ValueError("Invalid GT poses")
        G=np.repeat(np.eye(4)[None],len(raw),axis=0);G[:,:3,:]=raw.reshape(-1,3,4)
        G=G@kitti_gt_camera_lidar(calib,0)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"images").mkdir()
    for name in a.arms:(a.out/"input"/name).mkdir(parents=True)
    hmax=max(ARMS[n][0] for n in a.arms)
    provenance=[];rows=[];shape=None
    # Read original and synthetic returns before any transform/downsampling.
    # Do not recover missing intensity or silently relabel a different sensor.
    for f in anchors:
        ids=np.arange(f-hmax,f+hmax+1)
        if ids[0]-first<0 or ids[-1]-first>=len(L):raise ValueError("GLIM row coverage mismatch")
        if G is not None and (ids[0]<0 or ids[-1]>=len(G)):raise ValueError("GT coverage mismatch")
        raw_clouds={};syn_clouds={}
        for i in ids:
            r=scan(raw_dir/f"{i:06d}.bin");s=scan(syn_dir/f"{i:06d}.bin")
            chk=subset_check(r,s)
            if len(r)<1.5*len(s) or chk["xyzi_match_fraction"]<.99:
                raise ValueError(f"Original/synthetic XYZI provenance failed at {i}: {chk}")
            provenance.append(dict(anchor=f,source_frame=int(i),**chk))
            def cut(x):
                d=np.linalg.norm(x[:,:3],axis=1)
                return x[(d>=1.)&(d<=a.max_range)]
            raw_clouds[int(i)]=cut(r);syn_clouds[int(i)]=cut(s)
        # Use already rectified image_2, not raw distorted camera input.
        src=a.image_dir/f"{f:06d}.png"
        img=cv2.imread(str(src),cv2.IMREAD_UNCHANGED)
        if img is None:raise ValueError(f"Missing rectified image {src}")
        if shape is None:shape=img.shape[:2]
        if img.shape[:2]!=shape:raise ValueError("All images must have same size")
        shutil.copyfile(src,a.out/"images"/src.name)
        for arm in a.arms:
            h,kind=ARMS[arm];ii=np.arange(f-h,f+h+1)
            if kind=="raw":x=raw_clouds[f]
            elif kind=="syn":x=syn_clouds[f]
            else:
                T=L[ii-first] if kind=="glim" else G[ii]
                rel=np.linalg.inv(T[h])@T
                x=np.concatenate([transform(syn_clouds[int(i)],t) for i,t in zip(ii,rel)])
            pcd(a.out/"input"/arm/f"{f:06d}.pcd",x)
            rows.append(dict(arm=arm,anchor=f,segment=eligible[f],n_scans=2*h+1,n_points=len(x),
                             intensity_min=float(x[:,3].min()),intensity_max=float(x[:,3].max())))
        print(f"prepared {a.sequence}/{f:06d} seg={eligible[f]}",flush=True)
    csv_write(a.out/"intensity_audit.csv",provenance);csv_write(a.out/"input_points.csv",rows)
    dump(a.out/"manifest.json",dict(sequence=a.sequence,anchors=anchors,arms=a.arms,
        T_camera_lidar=X.tolist(),init_T_lidar_camera=pack(X),
        camera=dict(camera_model="plumb_bob",intrinsics=[float(K[0,0]),float(K[1,1]),float(K[0,2]),float(K[1,2])],
                    distortion_coeffs=[0.]*5),image_shape=list(shape),run=str(run.resolve()),
        source=dict(raw64=str(raw_dir.resolve()),synthetic16=str(syn_dir.resolve()),
                    weighting=str(a.weighting.resolve()),audit=str(a.audit.resolve())),
        settings=dict(max_range_m=a.max_range,min_raw_range_m=1.,voxel_resolution_m=.002,nid_bins=16,
                      registration_type="nid_bfgs"),
        warning="GT only in explicitly named oracle accumulation arms and evaluation. Rectified Camera2; no deskew or dynamic masking. Fixed anchors in retained intervals, same images for all arms. Original intensity preserved. Upstream preprocessing independently equalizes each cloud and voxelizes it; paired raw returns same for GLIM/GT, but postprocessed supports may differ. No learned matcher."))


def execute(cmd,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("w") as f:
        f.write("COMMAND "+json.dumps(cmd)+"\n");f.flush()
        subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)


def prefix(a,root,gui):
    if a.backend=="ros2":return ["ros2","run",PKG]
    cmd=["docker","run","--rm","-v",str(root)+":/work"]
    # Official calibrate always constructs an OpenGL viewer, even --background.
    if gui:
        if not os.environ.get("DISPLAY"):raise ValueError("DISPLAY required; use desktop X11/Xwayland")
        cmd+=["-e","DISPLAY="+os.environ["DISPLAY"],"-v","/tmp/.X11-unix:/tmp/.X11-unix:ro"]
        auth=a.xauthority or (Path(os.environ["XAUTHORITY"]) if os.environ.get("XAUTHORITY") else Path.home()/".Xauthority")
        if auth.is_file():
            cmd+=["-v",str(auth.resolve())+":/tmp/vlcal.xauth:ro","-e","XAUTHORITY=/tmp/vlcal.xauth"]
        if a.gpu:cmd+=["--gpus","all","-e","NVIDIA_DRIVER_CAPABILITIES=all"]
        else:cmd+=["-e","LIBGL_ALWAYS_SOFTWARE=1"]
    return cmd+[a.image_id,"ros2","run",PKG]


def inside(a,root,path):
    return str(path) if a.backend=="ros2" else "/work/"+path.relative_to(root).as_posix()


def run(a):
    root=a.data.resolve();m=read(root/"manifest.json")
    if any(n not in m["arms"] for n in a.arms):raise ValueError("Arm not prepared")
    if a.backend=="docker":
        a.image_id=subprocess.check_output(["docker","image","inspect","--format","{{.Id}}",a.image],text=True).strip()
        if not a.image_id.startswith("sha256:"):raise ValueError("Docker image not resolved")
    else:
        a.image_id=None
        if not shutil.which("ros2"):raise ValueError("Source ROS2 workspace first")
    seq=m["sequence"];calib=a.kitti/"data_odometry_calib"/"sequences"/seq/"calib.txt"
    Xgt=kitti_gt_camera_lidar(calib,2);X0=validate_extrinsic(np.asarray(m["T_camera_lidar"]))
    np.testing.assert_allclose(unpack(m["init_T_lidar_camera"]),X0,atol=1e-10)
    cam=m["camera"];intr=",".join(map(str,cam["intrinsics"]))
    dst=root/"runs"/a.run_id;dst.mkdir(parents=True,exist_ok=False)
    results=[];detail=[]
    for arm in a.arms:
        start=time.monotonic()
        row=dict(sequence=seq,arm=arm,n_anchors=len(m["anchors"]),status="failed")
        try:
            arm_dir=dst/arm;arm_dir.mkdir()
            joint=arm_dir/"joint";joint.mkdir()
            names=[];config=None
            for f in m["anchors"]:
                name=f"{f:06d}";scratch=arm_dir/name;scratch.mkdir()
                execute(prefix(a,root,False)+["preprocess_map",
                    "--map_path",inside(a,root,root/"input"/arm/(name+".pcd")),
                    "--image_path",inside(a,root,root/"images"/(name+".png")),
                    "--dst_path",inside(a,root,scratch),
                    "--camera_model","plumb_bob","--camera_intrinsics",intr,
                    "--camera_distortion_coeffs","0,0,0,0,0",
                    "--voxel_resolution","0.002","--min_distance","1.0"],
                    arm_dir/"logs"/(name+"_preprocess.log"))
                c=read(scratch/"calib.json")
                if c["meta"]["bag_names"]!=["000000"] or c["camera"]!=cam:
                    raise ValueError("Unexpected upstream preprocess schema/intrinsics")
                if config is None:config=c
                for ext in (".png",".ply","_lidar_intensities.png","_lidar_indices.png"):
                    p=scratch/("000000"+ext)
                    if not p.is_file() or p.stat().st_size==0:raise ValueError(f"Missing preprocess output: {p}")
                    shutil.copyfile(p,joint/(name+ext))
                names.append(name)
            config["meta"]["bag_names"]=names
            config["meta"]["data_path"]=inside(a,root,root/"input"/arm)
            config["results"]={"init_T_lidar_camera":pack(X0)}
            dump(joint/"calib.json",config)
            # Identical upstream NID algorithm/options for every arm.
            execute(prefix(a,root,True)+["calibrate",inside(a,root,joint),
                    "--registration_type","nid_bfgs","--nid_bins","16","--auto_quit","--background"],
                    arm_dir/"logs"/"calibrate.log")
            final=read(joint/"calib.json")
            if final["meta"]["bag_names"]!=names:raise ValueError("Unexpected bag list changed")
            np.testing.assert_allclose(unpack(final["results"]["init_T_lidar_camera"]),X0,atol=1e-10)
            Y=unpack(final["results"]["T_lidar_camera"])
            e0=evaluate_camera_lidar(X0,Xgt);e=evaluate_camera_lidar(Y,Xgt)
            row.update(status="returned_transform",initial_t_error_m=e0["translation_error_total_m"],
                       initial_r_error_deg=e0["rotation_error_total_deg"],t_error_m=e["translation_error_total_m"],
                       r_error_deg=e["rotation_error_total_deg"],
                       **{f"t_error_{ax}_m":float(v) for ax,v in zip("xyz",e["translation_error_vector_camera_m"])},
                       correction_t_m=float(np.linalg.norm(Y[:3,3]-X0[:3,3])),
                       correction_r_deg=float(np.rad2deg(Rotation.from_matrix(Y[:3,:3]@X0[:3,:3].T).magnitude())))
            rec=dict(T_camera_lidar=Y.tolist(),extrinsic=e,initial=e0)
        except (OSError,ValueError,KeyError,RuntimeError,AssertionError,subprocess.CalledProcessError) as exc:
            row["reason"]=str(exc);rec={}
        row["seconds"]=time.monotonic()-start
        results.append(row);detail.append(dict(**row,**rec))
        csv_write(dst/"results.csv",results)
        dump(dst/"summary.json",dict(sequence=seq,anchors=m["anchors"],image_id=a.image_id,
            backend=a.backend,image_tag=a.image if a.backend=="docker" else None,results=detail,
            warning="Returned transform is not proof of convergence; inspect upstream logs. Native ROS2 version is user-managed; record source commit separately. Upstream NID unchanged, same anchors and HARD_T initializer. GT oracle arms are not deployable; no GT-based tuning. Compare signed axis errors and repeat across sequences before conclusions."))
        print(arm,row["status"],row.get("t_error_m",row.get("reason")),flush=True)
    return int(any(r["status"]!="returned_transform" for r in results))


def self_test():
    import tempfile
    X=np.eye(4);X[:3,:3]=Rotation.from_euler("xyz",[22,-33,71],degrees=True).as_matrix()
    X[:3,3]=[.1,.2,-.3]
    np.testing.assert_allclose(unpack(pack(X)),X,atol=1e-12)
    p=np.array([[1,2,3,.3],[4,5,6,.8],[7,8,9,.5]],dtype=np.float32)
    np.testing.assert_array_equal(transform(p,X)[:,3],p[:,3])
    assert subset_check(p,p[:2])["xyzi_match_fraction"]==1
    q=p[:2].copy();q[:,3]=0
    assert subset_check(p,q)["xyzi_match_fraction"]==0
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"test.pcd";pcd(path,p)
        h,b=path.read_bytes().split(b"DATA binary\n",1)
        assert b"FIELDS x y z intensity" in h
        np.testing.assert_array_equal(np.frombuffer(b,dtype="<f4").reshape(-1,4),p)
    print("Inverse SE3, XYZI preservation, subset and PCD format checks passed")


def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="command",required=True)
    q=s.add_parser("prepare")
    q.add_argument("--kitti",type=Path,required=True);q.add_argument("--sequence",default="07")
    q.add_argument("--raw64-dir",type=Path,required=True);q.add_argument("--image-dir",type=Path,required=True)
    q.add_argument("--outputs",type=Path,default=Path("outputs"))
    q.add_argument("--weighting",type=Path,default=Path("outputs/handeye/scale_weighting_final"))
    q.add_argument("--audit",type=Path,default=Path("outputs/trajectory/retained_geometry_audit"))
    q.add_argument("--out",type=Path,required=True);q.add_argument("--frames",nargs="+",type=int)
    q.add_argument("--anchors-per-interval",type=int,default=2);q.add_argument("--max-range",type=float,default=40.)
    q.add_argument("--arms",nargs="+",choices=list(ARMS),default=list(ARMS));q.set_defaults(func=prepare)
    q=s.add_parser("run")
    q.add_argument("--data",type=Path,required=True);q.add_argument("--kitti",type=Path,required=True)
    q.add_argument("--arms",nargs="+",choices=list(ARMS),default=["RAW64"])
    q.add_argument("--run-id",required=True);q.add_argument("--backend",choices=["docker","ros2"],default="docker")
    q.add_argument("--image",default=IMAGE);q.add_argument("--gpu",action="store_true")
    q.add_argument("--xauthority",type=Path);q.set_defaults(func=run)
    q=s.add_parser("self-test");q.set_defaults(func=lambda a:self_test())
    a=p.parse_args()
    if a.command=="prepare" and (a.anchors_per_interval<1 or a.max_range<=1.):p.error("Invalid settings")
    if a.command=="run" and (not a.run_id or Path(a.run_id).name!=a.run_id or a.run_id in (".","..")):p.error("Invalid run ID")
    if hasattr(a,"arms") and len(set(a.arms))!=len(a.arms):p.error("Duplicate arms")
    return a.func(a) or 0


if __name__=="__main__":
    raise SystemExit(main())
