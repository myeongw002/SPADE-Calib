#!/usr/bin/env python3
"""Paired local accumulation calibration diagnostic with manual physical lines.

Prepare only GLIM11 and RGB for annotation. Freeze identical raw return IDs
for both walls, then reconstruct each arm with GLIM/GT poses and 1/5/11 scans.
GT is used only in oracle arms and evaluation, never to select labels.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial import cKDTree
from run_scale_partition_sweep import read,dump,csv_write,find_run
from run_segment_pose_audit import glim_array
from visualize_pose_accumulation import relative,transform
from run_crossmodal_lines import sha,frame_data,load_data,save_image,draw
from spade_calib.evaluation.segment_projection import project_xyz,render_overlay,_numbered_file
from spade_calib.evaluation.kitti import parse_kitti_odom_calib,kitti_gt_camera_lidar,evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import validate_extrinsic
from spade_calib.calibration.crossmodal_lines import finite_intersection,fit_lines,metrics,information,image_line,sample_line

ARMS={"SINGLE":(0,False),"GLIM5":(2,False),"GLIM11":(5,False),"GT5":(2,True),"GT11":(5,True)}


def prepare(a):
    run=find_run(a.outputs,a.sequence);cfg=read(run/"config.json")
    if int(cfg.get("camera_index",2))!=2:raise ValueError("Expected camera2")
    w=read(a.weighting/"summary.json")
    if (w["tau_pct"],w["window"],w["stride"])!=(1.,40,10):raise ValueError("Expected EXP073")
    seq=next(v for v in w["sequences"] if v["sequence"]==a.sequence)
    hard=next(v for v in seq["arms"] if v["arm"]=="HARD_T" and v["status"]=="ok")
    base=next(v for v in seq["arms"] if v["arm"]=="BASE" and v["status"]=="ok")
    old=read(run/"segmented_handeye.json")["fit"]
    if not np.allclose(base["T_camera_lidar"],old["T_camera_lidar"],atol=1e-7,rtol=1e-7):
        raise ValueError("HARD_T provenance mismatch")
    X=validate_extrinsic(np.asarray(hard["T_camera_lidar"],float))
    with (a.weighting/"pair_weights.csv").open(newline="") as f:
        pairs=[r for r in csv.DictReader(f) if r["sequence"]==a.sequence and r["hard_keep"].lower()=="true"]
    if len(pairs)!=hard["n_translation"]:raise ValueError("HARD_T pair count mismatch")
    membership={}
    for row in pairs:
        for f in range(int(row["frame_i"]),int(row["frame_j"])+1):
            k=int(row["segment"])
            if f in membership and membership[f]!=k:raise ValueError("Cross-segment mask")
            membership[f]=k
    with (a.audit/"intervals.csv").open(newline="") as f:
        ints=[r for r in csv.DictReader(f) if r["sequence"]==a.sequence and r["region"]=="RETAINED"]
    from_intervals={f:int(r["segment"]) for r in ints for f in range(int(r["first_frame"]),int(r["last_frame"])+1)}
    if from_intervals!=membership:raise ValueError("Audit retained intervals mismatch")
    eligible={f:k for f,k in membership.items() if all(membership.get(j)==k for j in range(f-5,f+6))}
    if not eligible:raise ValueError("No retained 11-scan windows")
    if a.frames:
        anchors=sorted(set(a.frames))
        if any(f not in eligible for f in anchors):raise ValueError("Explicit frame not in retained 11-scan support")
    else:
        anchors=[]
        for r in ints:
            lo=int(r["first_frame"])+5;hi=int(r["last_frame"])-5
            if lo>hi:continue
            n=min(a.anchors_per_interval,max(1,1+(hi-lo)//30))
            anchors.extend(np.rint(np.linspace(lo,hi,n+2)[1:-1]).astype(int).tolist())
        anchors=sorted(set(anchors))
    segs=sorted({eligible[f] for f in anchors})
    if len(segs)<3:raise ValueError("Need anchors across >=3 retained segments")
    # Fixed segment-level split before annotation; users may specify test groups.
    test=set(a.test_segments if a.test_segments is not None else segs[2::3])
    if not test or not test<set(segs):raise ValueError("Need train and held-out segments")
    _,L=glim_array(Path(cfg["glim"]))
    first=int(cfg.get("glim_first_frame",0))
    K=parse_kitti_odom_calib(a.intrinsics_calib,require_tr=False)["P2"][:,:3]
    if not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:raise ValueError("Invalid intrinsics")
    a.out.mkdir(parents=True,exist_ok=False)
    manifest=dict(sequence=a.sequence,run=str(run.resolve()),camera_index=2,K=K.tolist(),
                  T_camera_lidar=X.tolist(),window=11,voxel_m=a.voxel,max_range_m=a.max_range,
                  first_glim_frame=first,frames=[],test_segments=sorted(test),
                  sources=dict(weighting=str(a.weighting.resolve()),weighting_sha256=sha(a.weighting/"summary.json"),
                               pair_weights_sha256=sha(a.weighting/"pair_weights.csv"),
                               intervals_sha256=sha(a.audit/"intervals.csv")),
                  warning="Annotation uses GLIM11 only, no GT pose/extrinsic. Per-source-scan voxel sampling in local coordinates, no cross-scan deduplication. No ghost filter; annotate only static physical corners. Labels are conditional on GLIM11 discovery.")
    for f in anchors:
        ids=np.arange(f-5,f+6)
        idx=ids-first
        if idx.min()<0 or idx.max()>=len(L):raise ValueError("GLIM coverage mismatch")
        A=relative(L[idx],5)
        xyz=[];local=[];scans=[];ret=[]
        for j,frame in enumerate(ids):
            path=Path(cfg["lidar_dir"])/f"{frame:06d}.bin"
            raw=np.fromfile(path,dtype="<f4")
            if raw.size==0 or raw.size%4:raise ValueError(f"Invalid raw scan {path}")
            p=raw.reshape(-1,4)[:,:3].astype(float);d=np.linalg.norm(p,axis=1)
            ii=np.flatnonzero(np.isfinite(p).all(1)&(d>=.5)&(d<=a.max_range))
            if not len(ii):raise ValueError("No scan returns")
            _,jj=np.unique(np.floor(p[ii]/a.voxel).astype(np.int64),axis=0,return_index=True)
            ii=ii[np.sort(jj)];q=p[ii]
            xyz.append(transform(q,A[j]));local.append(q)
            scans.append(np.full(len(q),frame,np.int32));ret.append(ii.astype(np.int32))
        xyz=np.concatenate(xyz);local=np.concatenate(local);scans=np.concatenate(scans);ret=np.concatenate(ret)
        folder=a.out/f"frame_{f:06d}";folder.mkdir()
        np.savez_compressed(folder/"cloud.npz",xyz=xyz,scan_frames=scans,local_xyz=local,return_ids=ret,
                            source_frames=ids,glim_rel=A)
        img=cv2.imread(str(_numbered_file(a.image_dir,f,(".png",".jpg",".jpeg"))))
        if img is None:raise ValueError(f"Missing image {f}")
        save_image(folder/"image.png",img)
        _,uv,z=project_xyz(xyz,X,K,img.shape[1],img.shape[0],max_depth_m=a.max_range)
        overlay,_=render_overlay(img,uv,z,a.max_range);save_image(folder/"initial_overlay.png",overlay)
        k=eligible[f];split="test" if k in test else "train"
        manifest["frames"].append(dict(frame=f,segment=k,split=split,source_frames=ids.tolist(),
            points=len(xyz),image_shape=list(img.shape[:2]),cloud_sha256=sha(folder/"cloud.npz"),
            image_sha256=sha(folder/"image.png")))
        print(f"frame={f} segment={k} split={split} points={len(xyz)}",flush=True)
    dump(a.out/"manifest.json",manifest)
    csv_write(a.out/"anchors.csv",manifest["frames"])
    print("Use run_crossmodal_lines.py annotate on this directory; follow anchors.csv split.",flush=True)


def pca_wall(p,min_points):
    # Do not rerun RANSAC or change memberships by arm.
    if len(p)<min_points:raise ValueError("Insufficient frozen wall support")
    c=p.mean(0);v=p-c
    eig,V=np.linalg.eigh(v.T@v/len(v));n=V[:,0];d=-n@c
    if eig[1]<.10**2 or abs(n[2])>np.sin(np.deg2rad(25)):
        raise ValueError("Frozen wall support degenerate")
    rms=float(np.sqrt(max(eig[0],0)))
    if rms>.12:raise ValueError("Frozen wall thickness exceeds .12m")
    return n,float(d),dict(n=len(p),rmse_m=rms,extent2_m=float(np.sqrt(eig[1])))


def recover_ids(cloud,points):
    tree=cKDTree(cloud);d,ii=tree.query(points,k=2)
    if np.any(d[:,0]>1e-8) or np.any(d[:,1]<=1e-8) or len(np.unique(ii[:,0]))!=len(points):
        raise ValueError("Annotation support does not map uniquely to frozen raw IDs")
    return ii[:,0]


def span_clip(line,lo,hi):
    p=np.asarray(line,float);v=p[1]-p[0]
    if v[2]<=1e-8:raise ValueError("Invalid vertical segment")
    return (p[0]+((np.array([lo,hi])-p[0,2])/v[2])[:,None]*v).tolist()


def common_records(records,arms,min_length):
    """Same physical features and common vertical interval for all arms."""
    shared=set.intersection(*(set(records[n]) for n in arms))
    out={n:[] for n in arms}
    for rid in sorted(shared):
        rr=[records[n][rid] for n in arms]
        lo=max(r["xyz_lidar"][0][2] for r in rr);hi=min(r["xyz_lidar"][1][2] for r in rr)
        if hi-lo<min_length:continue
        for n,r in zip(arms,rr):out[n].append(dict(r,xyz_lidar=span_clip(r["xyz_lidar"],lo,hi)))
    return out


def selected_info(X,records,K,mode):
    H=np.asarray(information(X,records,K)["information_matrix"])
    cols=[3,5] if mode=="xz" else list(range(6))
    eig=np.maximum(np.linalg.eigvalsh(H[np.ix_(cols,cols)]),0.)
    sv=np.sqrt(eig)
    rank=int(np.sum(sv>max(1e-8*sv[-1],1e-10)))
    return dict(rank=rank,n_parameters=len(cols),sv=sv.tolist(),
                condition=float(sv[-1]/sv[0]) if sv[0]>1e-10 else None)


def fit(a):
    manifest,X,K,digest=load_data(a.data);seq=manifest["sequence"]
    doc=read(a.data/"annotations.json")
    if doc["manifest_sha256"]!=digest:raise ValueError("Annotation manifest mismatch")
    frames={int(r["frame"]):r for r in manifest["frames"]}
    raw=np.loadtxt(a.kitti/"data_odometry_poses"/"poses"/f"{seq}.txt",ndmin=2)
    if raw.shape[1]!=12 or not np.isfinite(raw).all():raise ValueError("Bad GT poses")
    G=np.repeat(np.eye(4)[None],len(raw),axis=0);G[:,:3,:]=raw.reshape(-1,3,4)
    calib=a.kitti/"data_odometry_calib"/"sequences"/seq/"calib.txt"
    Xgt=kitti_gt_camera_lidar(calib,2);G=G@kitti_gt_camera_lidar(calib,0)
    if not np.allclose(K,parse_kitti_odom_calib(calib)["P2"][:,:3]):
        raise ValueError("Camera intrinsic mismatch")
    records={n:{} for n in ARMS};reports=[];ids=set();features={}
    cache={}
    for r in doc["records"]:
        rid=r["id"];f=int(r["frame"]);split=r["split"]
        if rid in ids or not r["manual_identity_confirmed"] or split!=frames[f]["split"]:
            raise ValueError("Invalid or split-inconsistent annotation")
        ids.add(rid)
        if r["feature"] in features and features[r["feature"]]!=split:raise ValueError("Feature leakage")
        features[r["feature"]]=split;image_line(r["uv_image"])
        if f not in cache:
            xyz,scans,_=frame_data(a.data,manifest,f)
            with np.load(a.data/f"frame_{f:06d}"/"cloud.npz",allow_pickle=False) as z:
                local=z["local_xyz"];src=z["source_frames"];A=z["glim_rel"];rawids=z["return_ids"]
            if not np.array_equal(src,np.arange(f-5,f+6)) or src.min()<0 or src.max()>=len(G):
                raise ValueError("Invalid source frames")
            if len(np.unique(np.c_[scans,rawids],axis=0))!=len(xyz):raise ValueError("Duplicate raw IDs")
            si=scans-src[0];B=relative(G[src],5)
            def apply(T):return np.einsum("nij,nj->ni",T[si,:3,:3],local)+T[si,:3,3]
            gl=apply(A);gt=apply(B)
            np.testing.assert_allclose(gl,xyz,rtol=0,atol=1e-8)
            np.testing.assert_allclose(gl[scans==f],gt[scans==f],rtol=0,atol=1e-8)
            cache[f]=(xyz,scans,gl,gt)
        xyz,scans,gl,gt=cache[f]
        with np.load(a.data/"line_support"/f"{rid}.npz",allow_pickle=False) as z:
            support=[recover_ids(xyz,z[k]) for k in ("plane1","plane2")]
        if np.intersect1d(*support).size:raise ValueError(f"Overlapping wall IDs for {rid}; annotate non-overlapping wall interiors")
        for name,(h,oracle) in ARMS.items():
            cloud=gt if oracle else gl
            subsets=[s[np.abs(scans[s]-f)<=h] for s in support]
            row=dict(id=rid,frame=f,split=split,feature=r["feature"],arm=name,
                     plane1_points=len(subsets[0]),plane2_points=len(subsets[1]))
            try:
                p,q=(cloud[s] for s in subsets)
                n1,d1,p1=pca_wall(p,a.min_points);n2,d2,p2=pca_wall(q,a.min_points)
                line,geom=finite_intersection(n1,d1,p,n2,d2,q,near=.7,min_length=a.min_length,min_near=5)
                records[name][rid]=dict(id=rid,frame=f,feature=r["feature"],split=split,
                                         xyz_lidar=line.tolist(),uv_image=r["uv_image"])
                row.update(status="ok",length_m=geom["length_m"],plane1_rmse_m=p1["rmse_m"],plane2_rmse_m=p2["rmse_m"])
            except (ValueError,np.linalg.LinAlgError) as e:
                row.update(status="unsupported",reason=str(e))
            reports.append(row)
    a.out.mkdir(parents=True,exist_ok=False)
    csv_write(a.out/"feature_support.csv",reports)
    scopes={"native":{n:list(records[n].values()) for n in ARMS},
            "common4":common_records(records,["GLIM5","GLIM11","GT5","GT11"],a.min_length),
            "common5":common_records(records,list(ARMS),a.min_length)}
    results=[];detail=[]
    for scope,arms in scopes.items():
        for name,rr in arms.items():
            tr=[r for r in rr if r["split"]=="train"];te=[r for r in rr if r["split"]=="test"]
            # Fixed test geometry per scope for direct comparison of fitted X.
            # Native may differ in train support, but fixed GLIM11 test always the same.
            ref= scopes["native"]["GLIM11"] if scope=="native" else arms["GLIM11"]
            fixedtest=[r for r in ref if r["split"]=="test"]
            gtref= scopes["native"]["GT11"] if scope=="native" else arms["GT11"]
            fixedgt=[r for r in gtref if r["split"]=="test"]
            for mode in a.modes:
                row=dict(sequence=seq,scope=scope,arm=name,mode=mode,train_lines=len(tr),test_lines=len(te),
                         train_frames=len({r["frame"] for r in tr}),fixed_test_lines=len(fixedtest))
                info=None
                try:
                    if len(tr)<3 or row["train_frames"]<2 or not te or not fixedtest:
                        raise ValueError("Insufficient training or held-out line support")
                    info=selected_info(X,tr,K,mode)
                    if info["rank"]<info["n_parameters"]:
                        raise ValueError("Rank deficient at initial state")
                    Y,diag=fit_lines(tr,X,K,mode=mode,sigma_px=2.,max_rotation_deg=2.,max_translation_m=.5)
                    if not diag["success"]:raise ValueError("Solver failed: "+diag["message"])
                    ev=evaluate_camera_lidar(Y,Xgt);e0=evaluate_camera_lidar(X,Xgt)
                    t=np.asarray(ev["translation_error_vector_camera_m"]);t0=np.asarray(e0["translation_error_vector_camera_m"])
                    ini=metrics(X,tr,K);gtm=metrics(Xgt,tr,K)
                    post=selected_info(Y,tr,K,mode)
                    row.update(status="ok",initial_t_error_m=e0["translation_error_total_m"],
                        t_error_m=ev["translation_error_total_m"],r_error_deg=ev["rotation_error_total_deg"],
                        initial_xz_error_m=float(np.linalg.norm(t0[[0,2]])),xz_error_m=float(np.linalg.norm(t[[0,2]])),
                        **{f"t_error_{ax}_m":float(v) for ax,v in zip("xyz",t)},
                        initial_train_px=ini["rmse_px"],gt_train_px=gtm["rmse_px"],final_train_px=diag["train"]["rmse_px"],
                        own_test_px=metrics(Y,te,K)["rmse_px"],
                        fixed_glim11_test_initial_px=metrics(X,fixedtest,K)["rmse_px"],
                        fixed_glim11_test_final_px=metrics(Y,fixedtest,K)["rmse_px"],
                        fixed_gt11_test_initial_px=metrics(X,fixedgt,K)["rmse_px"] if fixedgt else None,
                        fixed_gt11_test_final_px=metrics(Y,fixedgt,K)["rmse_px"] if fixedgt else None,
                        bound_hit=diag["bound_hit"],rank=post["rank"],condition=post["condition"])
                    detail.append(dict(**row,T_camera_lidar=Y.tolist(),initial_information=info,
                                        final_information=post,diagnostics=diag,extrinsic=ev,
                                        train_ids=[r["id"] for r in tr],test_ids=[r["id"] for r in te]))
                except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:
                    row.update(status="failed_or_unsupported",reason=str(e))
                    detail.append(dict(**row,initial_information=info))
                results.append(row);print(scope,name,mode,row["status"],row.get("xz_error_m"),flush=True)
    csv_write(a.out/"results.csv",results)
    dump(a.out/"summary.json",dict(sequence=seq,manifest_sha256=digest,annotation_sha256=sha(a.data/"annotations.json"),
         initial=evaluate_camera_lidar(X,Xgt),feature_support=reports,records=records,results=detail,
         warning="Diagnostic manual physical line matching; not an automatic method. Same GLIM11-selected raw wall IDs, per-scan voxel sampling; GT arms transform those IDs only. Conditional on GLIM11 label discovery; single scan may lack two-wall support. Native uses different feature sets, common4/common5 compare same IDs and common vertical span. Held-out segments and feature IDs fixed before fit. XZ mode freezes R and y; full only if numerically full rank, weak modes still possible. No HE/ground refit or trajectory refinement. GT pose oracle is rigid, no deskew/static ground truth."))


def self_test():
    rng=np.random.default_rng(13)
    y=rng.uniform(.1,.6,100);z=rng.uniform(.1,1.5,100)
    p=np.c_[np.full(100,3.),y,z];q=np.c_[rng.uniform(3.,3.5,100),np.zeros(100),z]
    n1,d1,_=pca_wall(p,10);n2,d2,_=pca_wall(q,10)
    line,_=finite_intersection(n1,d1,p,n2,d2,q,near=.7,min_length=.75,min_near=5)
    np.testing.assert_allclose(line[:,:2],[[3,0],[3,0]],atol=1e-10)
    xyz=np.r_[p,q];np.testing.assert_array_equal(recover_ids(xyz,p[::2]),np.arange(0,100,2))
    a=dict(id="a",xyz_lidar=[[3,0,.1],[3,0,1.5]])
    b=dict(id="a",xyz_lidar=[[3,.1,.3],[3,.1,1.3]])
    r=common_records({"A":{"a":a},"B":{"a":b}},["A","B"],.75)
    np.testing.assert_allclose(np.asarray(r["A"][0]["xyz_lidar"])[:,2],[.3,1.3])
    print("Frozen support, line reconstruction and shared span checks passed")


def main():
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest="command",required=True)
    q=sp.add_parser("prepare")
    q.add_argument("--sequence",default="07");q.add_argument("--outputs",type=Path,default=Path("outputs"))
    q.add_argument("--weighting",type=Path,default=Path("outputs/handeye/scale_weighting_final"))
    q.add_argument("--audit",type=Path,default=Path("outputs/trajectory/retained_geometry_audit"))
    q.add_argument("--image-dir",type=Path,required=True);q.add_argument("--intrinsics-calib",type=Path,required=True)
    q.add_argument("--out",type=Path,required=True);q.add_argument("--frames",nargs="+",type=int)
    q.add_argument("--test-segments",nargs="+",type=int);q.add_argument("--anchors-per-interval",type=int,default=2)
    q.add_argument("--max-range",type=float,default=40.);q.add_argument("--voxel",type=float,default=.05)
    q.set_defaults(func=prepare)
    q=sp.add_parser("fit");q.add_argument("--data",type=Path,required=True);q.add_argument("--kitti",type=Path,required=True)
    q.add_argument("--out",type=Path,required=True);q.add_argument("--min-points",type=int,default=10)
    q.add_argument("--min-length",type=float,default=.75)
    q.add_argument("--modes",nargs="+",choices=["xz","full"],default=["xz","full"]);q.set_defaults(func=fit)
    q=sp.add_parser("self-test");q.set_defaults(func=lambda a:self_test())
    a=p.parse_args()
    if a.command=="prepare" and (a.anchors_per_interval<1 or a.voxel<=0 or a.max_range<=.5):p.error("Invalid preparation settings")
    if a.command=="fit" and (a.min_points<3 or a.min_length<=0):p.error("Invalid fit settings")
    a.func(a)


if __name__=="__main__":
    main()
