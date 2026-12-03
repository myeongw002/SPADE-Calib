#!/usr/bin/env python3
"""Scale partition sweep: original DP/HE, native and common-pair fits.
GT is evaluation-only. No point clouds, MVS, BA, or pose refinement.
"""
from __future__ import annotations
import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from spade_calib.io.colmap import resolve_colmap_images
from spade_calib.io.kitti import load_kitti_trajectory_data, frame_id_from_name
from spade_calib.selection.trajectory import MotionPairs
from spade_calib.selection.scale_segmentation import (
    ScalePartition, ScaleSegmentationSettings, adaptive_partition,
    build_frame_lag_pairs, estimate_pair_scales, validate_extrinsic,
)
from spade_calib.handeye.multiscale import fit_segmented_motion_pairs
from spade_calib.handeye.solver import HandEyeSettings
from spade_calib.handeye.residuals import residuals
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar, evaluate_camera_lidar


def read(p):
    return json.loads(p.read_text())


def dump(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def csv_write(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        if keys:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


def find_run(root, seq):
    paths = [root/"handeye"/seq/f"segment{seq}_trial1", root/f"segment{seq}_trial1"]
    found = [p for p in paths if (p/"segmented_handeye.json").is_file() and (p/"config.json").is_file()]
    if len({p.resolve() for p in found}) != 1:
        raise ValueError(f"Expected exactly one archive for {seq}: {found}")
    return found[0]


def subset(p, m):
    return MotionPairs(p.Ra[m], p.ta[m], p.Rb[m], p.tb[m], p.indices[m], p.starts_ns[m])


def rmse(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))


def quant(x, q):
    return float(np.percentile(x, q))


def info(pairs, partition, mask, X, scales, settings):
    """Project each group's normalized Jacobian off its single log-scale column.
    Unrobustified and assumption-weighted; not a statistical covariance.
    """
    groups = partition.groups(pairs)
    R, t = X[:3,:3], X[:3,3]
    units = np.r_[np.full(3,np.deg2rad(settings.reference_rotation_deg)),
                  np.full(3,settings.reference_translation_m)]
    sigma = np.r_[np.full(3,np.deg2rad(settings.sigma_relative_rotation_deg)),
                  np.full(3,settings.sigma_relative_translation_m)]
    chunks = []
    for k,s in enumerate(scales):
        p = subset(pairs, mask & (groups==k))
        if not p.count:
            continue
        def fun(x):
            return (residuals(p, Rotation.from_rotvec(x[:3]*units[:3]).as_matrix()@R,
                              t+x[3:]*units[3:], float(s))/sigma).ravel()
        J = np.empty((6*p.count,6))
        for i in range(6):
            dx=np.zeros(6);dx[i]=1e-5
            J[:,i]=(fun(dx)-fun(-dx))/2e-5
        q=np.zeros((p.count,6))
        q[:,3:]=s*p.tb/settings.sigma_relative_translation_m*settings.reference_log_scale
        q=q.ravel()
        norm=np.linalg.norm(q)
        if norm>1e-12:
            q=q/norm
            J=J-np.outer(q,q@J)
        chunks.append(J)
    if not chunks:
        return {}
    J=np.vstack(chunks)
    _,sv,vh=np.linalg.svd(J,full_matrices=False)
    rank=int(np.sum(sv>sv[0]*settings.rank_sv_ratio))
    return dict(reduced_rank=rank, reduced_sv=sv.tolist(),
                reduced_lambda_min=float(sv[-1]**2),
                reduced_lambda_min_per_pair=float(sv[-1]**2/mask.sum()),
                reduced_condition=float(sv[0]/sv[-1]) if sv[-1]>0 else None,
                weak_direction_normalized=vh[-1].tolist())


def evaluate(pairs, partition, mask, fit, d_gt, settings):
    groups=partition.groups(pairs)
    X,s=fit.T_camera_lidar,fit.scales
    errors=[]; length=[]; oracle=[]; scale_err=[]; oracle_err=[]; segs=[]
    for k,sk in enumerate(s):
        m=mask & (groups==k)
        if not m.any():
            continue
        p=subset(pairs,m)
        d=np.linalg.norm(p.tb,axis=1); g=d_gt[m]
        # Gate already guarantees positive d.
        so=float(d@g/(d@d))
        r=residuals(p,X[:3,:3],X[:3,3],float(sk))
        errors.append(r)
        length.extend(sk*d-g)
        oracle.extend(so*d-g)
        scale_err.extend(100*(g/d/sk-1))
        oracle_err.extend(100*(g/d/so-1))
        segs.append(dict(segment=k,n_pairs=int(m.sum()),scale=float(sk),oracle_scale=so,
                         gt_scale_abs_p90_pct=quant(np.abs(100*(g/d/sk-1)),90),
                         oracle_scale_abs_p90_pct=quant(np.abs(100*(g/d/so-1)),90),
                         gt_length_rmse_m=rmse(sk*d-g),oracle_length_rmse_m=rmse(so*d-g)))
    if not errors:
        return {"n_pairs":0}
    r=np.vstack(errors)
    return dict(n_pairs=int(mask.sum()),motion_t_rmse_m=rmse(np.linalg.norm(r[:,3:],axis=1)),
                motion_r_rmse_deg=rmse(np.rad2deg(np.linalg.norm(r[:,:3],axis=1))),
                gt_length_rmse_m=rmse(length),oracle_length_rmse_m=rmse(oracle),
                gt_scale_abs_p90_pct=quant(np.abs(scale_err),90),
                oracle_scale_abs_p90_pct=quant(np.abs(oracle_err),90),
                segments=segs,**info(pairs,partition,mask,X,s,settings))


def prepare(root,kitti,seq):
    run=find_run(root,seq)
    cfg=read(run/"config.json")
    archive=read(run/"segmented_handeye.json")["fit"]
    ss=ScaleSegmentationSettings(**archive["segmentation_settings"])
    hs=HandEyeSettings(**archive["settings"])
    X0=validate_extrinsic(np.asarray(read(Path(cfg["handeye"]))["handeye"]["T_camera_lidar"],float))
    samples=load_kitti_trajectory_data(Path(cfg["glim"]),resolve_colmap_images(Path(cfg["sfm"])),
                                       Path(cfg["sequence"])/"times.txt",
                                       glim_first_frame=int(cfg.get("glim_first_frame",0)))
    frames=np.array([frame_id_from_name(n) for n in samples.image_names],int)
    if np.any(np.diff(frames)<=0):
        raise ValueError("Frame indices must increase")
    names=[n for seg in archive["segments"] for n in seg["image_names"]]
    if names!=list(samples.image_names):
        raise ValueError("Archived and current registered image membership mismatch")
    bounds=tuple([int(seg["start_index"]) for seg in archive["segments"]]+
                 [int(archive["segments"][-1]["stop_index_exclusive"])])
    old=ScalePartition(bounds)
    if old.n_frames!=len(frames):
        raise ValueError("Archive length mismatch")
    pairs=build_frame_lag_pairs(samples,int(cfg["lag"]))
    ev=estimate_pair_scales(pairs,X0,ss)
    replay=ev.valid & (old.groups(pairs)>=0)
    if np.flatnonzero(replay).tolist()!=archive["selected_pair_rows"]:
        raise ValueError("Archived pair gate mismatch; check original inputs and code")
    calib=kitti/"data_odometry_calib"/"sequences"/seq/"calib.txt"
    Xgt=kitti_gt_camera_lidar(calib,int(cfg.get("camera_index",2)))
    Xcam0=kitti_gt_camera_lidar(calib,0)
    raw=np.loadtxt(kitti/"data_odometry_poses"/"poses"/f"{seq}.txt",ndmin=2)
    if raw.shape[1]!=12 or frames.min()<0 or frames.max()>=len(raw) or not np.isfinite(raw).all():
        raise ValueError("Invalid GT pose coverage")
    G=np.repeat(np.eye(4)[None],len(frames),axis=0)
    G[:,:3,:]=raw[frames].reshape(-1,3,4)
    G=G@Xcam0@np.linalg.inv(Xgt)
    i,j=pairs.indices.T
    dgt=np.linalg.norm(G[j,:3,3]-G[i,:3,3],axis=1)
    return run,archive,ss,hs,X0,frames,pairs,ev,old,Xgt,dgt


def run_sequence(a,seq):
    run,archive,ss,hs,X0,frames,pairs,ev,old,Xgt,dgt=prepare(a.outputs,a.kitti,seq)
    n=len(frames)
    trials=[("GLOBAL",ScalePartition((0,n)),ss,[]),("ARCHIVE",old,ss,[])]
    failures=[]
    for m in a.min_lengths:
        for k in a.max_segments:
            label=f"M{m:03d}_K{k:02d}"
            cfg=replace(ss,min_segment_frames=m,max_segments=k)
            try:
                part,candidates=adaptive_partition(pairs,n,X0,cfg)
                trials.append((label,part,cfg,candidates))
            except (ValueError,RuntimeError) as e:
                failures.append(dict(sequence=seq,trial=label,status="partition_failed",error=str(e)))
    common=ev.valid.copy()
    for _,part,_,_ in trials:
        common &= part.groups(pairs)>=0
    print(f"[{seq}] frames={n} gated={ev.valid.sum()} common={common.sum()} trials={len(trials)}",flush=True)
    if a.dry_run:
        for label,part,cfg,candidates in trials:
            counts=np.bincount(part.groups(pairs)[common],minlength=part.count)
            print(label,part.count,"common minimum",counts.min(),flush=True)
        return [],[],[],[]
    out=a.out/seq
    out.mkdir()
    pair_rows=[]
    for h,(i,j) in enumerate(pairs.indices):
        d=float(ev.baseline_sfm[h])
        gs=float(dgt[h]/d) if d>1e-12 else None
        es=float(ev.scale[h]) if np.isfinite(ev.scale[h]) else None
        pair_rows.append(dict(sequence=seq,row=h,first_frame=int(frames[i]),last_frame=int(frames[j]),
                              valid=bool(ev.valid[h]),common=bool(common[h]),baseline_sfm=d,
                              gt_baseline_m=float(dgt[h]),gt_scale=gs,initial_he_pair_scale=es,
                              cosine=float(ev.cosine[h]) if np.isfinite(ev.cosine[h]) else None))
    results=[]; segments=[]; detail=[]; cache={}
    for label,part,cfg,candidates in trials:
        rec=dict(sequence=seq,trial=label,min_segment_frames=cfg.min_segment_frames,
                 max_segments=cfg.max_segments,K=part.count,matched_frames=n,
                 boundaries=list(part.boundaries),
                 frame_intervals=[[int(frames[i]),int(frames[j-1])] for i,j in part.intervals],
                 candidates=candidates,n_gated=int(ev.valid.sum()),n_common=int(common.sum()))
        for mode,mask in (("native",ev.valid & (part.groups(pairs)>=0)),("common",common)):
            row=dict(sequence=seq,trial=label,mode=mode,K=part.count,
                     min_segment_frames=cfg.min_segment_frames,max_segments=cfg.max_segments,
                     n_pairs=int(mask.sum()),n_gated=int(ev.valid.sum()),n_common=int(common.sum()),
                     selected_pseudo_bic=min((c["pseudo_bic"] for c in candidates),default=None))
            counts=np.bincount(part.groups(pairs)[mask],minlength=part.count)
            row["min_segment_pairs"]=int(counts.min())
            try:
                if counts.min()<cfg.min_pairs or mask.sum()<7:
                    raise ValueError("Insufficient pairs in at least one segment")
                # Settings that affect fitting (gates, min_pairs) are unchanged across sweep.
                key=(part.boundaries,mask.tobytes())
                if key not in cache:
                    cache[key]=fit_segmented_motion_pairs(pairs,part,X0,hs,
                                                          segmentation_settings=cfg,pair_mask=mask)
                fit=cache[key]
                if not np.array_equal(mask,fit.pair_mask):
                    raise ValueError("Fit changed requested mask")
                if label=="ARCHIVE" and mode=="native":
                    oldX=np.asarray(archive["T_camera_lidar"])
                    olds=np.array([v["sfm_scale_to_metric"] for v in archive["segments"]])
                    replay_t=float(np.linalg.norm(fit.T_camera_lidar[:3,3]-oldX[:3,3]))
                    replay_r=float(np.rad2deg(Rotation.from_matrix(fit.T_camera_lidar[:3,:3]@oldX[:3,:3].T).magnitude()))
                    row.update(replay_t_m=replay_t,replay_r_deg=replay_r,
                               replay_scale_max_relative=float(np.max(np.abs(fit.scales/olds-1))))
                    if replay_t>0.001 or replay_r>0.01 or row["replay_scale_max_relative"]>1e-4:
                        row["archive_replay_warning"]=True
                e=evaluate_camera_lidar(fit.T_camera_lidar,Xgt)
                own=evaluate(pairs,part,mask,fit,dgt,hs)
                shared=own if np.array_equal(mask,common) else evaluate(pairs,part,common,fit,dgt,hs)
                row.update(status="ok",t_error_m=e["translation_error_total_m"],r_error_deg=e["rotation_error_total_deg"],
                           **{f"t_error_{axis}_m":v for axis,v in zip("xyz",e["translation_error_vector_camera_m"])},
                           cost=fit.diagnostics["cost_whitened_robust"],full_rank=fit.diagnostics["full_rank"])
                for prefix,metric in (("fit",own),("common_eval",shared)):
                    row.update({f"{prefix}_{k}":v for k,v in metric.items()
                                if not isinstance(v,(list,dict))})
                    for s in metric.get("segments",[]):
                        segments.append(dict(sequence=seq,trial=label,mode=mode,eval_set=prefix,**s))
                rec[mode]=dict(status="ok",extrinsic=e,T_camera_lidar=fit.T_camera_lidar.tolist(),
                               scales=fit.scales.tolist(),fit_diagnostics=fit.diagnostics,
                               fit_eval=own,common_eval=shared)
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                row.update(status="fit_failed",error=str(exc))
                rec[mode]=dict(status="fit_failed",error=str(exc))
            results.append(row)
            print(f"[{seq}] {label} {mode} K={part.count} {row['status']}",flush=True)
        detail.append(rec)
        dump(out/f"{label}.json",rec)
    results.extend(failures)
    csv_write(out/"results.csv",results)
    csv_write(out/"segments.csv",segments)
    csv_write(out/"pair_evidence.csv",pair_rows)
    dump(out/"summary.json",dict(sequence=seq,archive=str(run),settings=asdict(ss),
                                 handeye_settings=asdict(hs),trials=detail,partition_failures=failures))
    return results,segments,pair_rows,detail


def self_test():
    # Check nuisance-column projection against explicit Schur complement.
    rng=np.random.default_rng(42)
    J=rng.normal(size=(60,6)); q=rng.normal(size=60)
    P=J-np.outer(q,q@J/(q@q))
    H=J.T@J-np.outer(J.T@q,J.T@q)/(q@q)
    np.testing.assert_allclose(P.T@P,H,atol=1e-10)
    print("Projection identity test passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kitti",type=Path)
    p.add_argument("--outputs",type=Path,default=Path("outputs"))
    p.add_argument("--sequences",nargs="+",default=["07","09","10"])
    p.add_argument("--min-lengths",nargs="+",type=int,default=[20,40,60,100])
    p.add_argument("--max-segments",nargs="+",type=int,default=[4,8,16,32])
    p.add_argument("--out",type=Path)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test();return
    if not a.kitti or not a.out:
        p.error("--kitti and --out required")
    if len(set(a.sequences))!=len(a.sequences) or any(v<1 for v in a.min_lengths+a.max_segments):
        p.error("Invalid sweep settings")
    if len(set(a.min_lengths))!=len(a.min_lengths) or len(set(a.max_segments))!=len(a.max_segments):
        p.error("Duplicate sweep settings")
    if not a.dry_run:
        a.out.mkdir(parents=True,exist_ok=False)
    results=[];segments=[];pairs=[];detail=[]
    for seq in a.sequences:
        r,s,e,d=run_sequence(a,seq)
        results.extend(r);segments.extend(s);pairs.extend(e);detail.extend(d)
        if not a.dry_run:
            csv_write(a.out/"results.csv",results)
            csv_write(a.out/"segments.csv",segments)
            csv_write(a.out/"pair_evidence.csv",pairs)
            dump(a.out/"summary.json",dict(settings=dict(min_lengths=a.min_lengths,max_segments=a.max_segments,
                 sequences=a.sequences),trials=detail,results=results,
                 warning="GT only evaluated after fitting; oracle scale is in-sample GT displacement-length fit. Common masks are intersection over all feasible partitions. Common fits may be infeasible. Information is unrobustified, normalized, and assumes residual scales; overlapping pairs are correlated. No calibration guarantee."))
    print("Dry-run completed" if a.dry_run else f"Results: {a.out}",flush=True)


if __name__=="__main__":
    main()
