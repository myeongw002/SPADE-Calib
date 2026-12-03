#!/usr/bin/env python3
"""Fixed-boundary scale-consistent motion selection audit.
GT oracle selection is deliberately separate from deployable HE selection.
No new scales, pose correction, point clouds or MVS.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from run_scale_partition_sweep import prepare, dump, csv_write, evaluate, info
from spade_calib.selection.scale_segmentation import ScalePartition
from spade_calib.handeye.multiscale import fit_segmented_motion_pairs
from spade_calib.evaluation.kitti import evaluate_camera_lidar


def projection_target(pairs, X):
    return (pairs.ta @ X[:3, :3].T
            - np.einsum("nij,j->ni", pairs.Rb-np.eye(3), X[:3,3]))


def ls_scale(d2, dot, m):
    if not m.any():
        return None
    w = float(d2[m].sum())
    v = float(dot[m].sum())
    return v/w if w>1e-12 and v>0 else None


def disjoint_count(ij):
    # Closed frame intervals: endpoints are not shared.
    end=-1
    n=0
    for i,j in ij[np.argsort(ij[:,1],kind="stable")]:
        if i>end:
            n+=1
            end=j
    return n


def window_profile(part, pairs, eligible, frames, d2, dot, width, stride, min_pairs):
    groups=part.groups(pairs)
    i,j=pairs.indices.T
    rows=[]
    for k,(a,b) in enumerate(part.intervals):
        base=eligible & (groups==k)
        ref=ls_scale(d2,dot,base)
        w=min(width,b-a)
        starts=sorted(set(range(a,b-w+1,stride))|{b-w})
        for lo in starts:
            hi=lo+w
            m=base & (i>=lo) & (j<hi)
            n=int(m.sum())
            independent=disjoint_count(pairs.indices[m])
            scale=ls_scale(d2,dot,m) if n>=min_pairs and independent>=2 else None
            delta=100*(scale/ref-1) if scale is not None and ref is not None else None
            rows.append(dict(segment=k,start_index=lo,stop_index_exclusive=hi,
                             first_frame=int(frames[lo]),last_frame=int(frames[hi-1]),
                             n_pairs=n,disjoint_pairs=independent,reference_scale=ref,
                             local_scale=scale,deviation_pct=delta,supported=delta is not None))
    return rows


def trim_mask(part,pairs,base,windows,threshold):
    groups=part.groups(pairs)
    bad=np.zeros(part.n_frames,dtype=bool)
    for w in windows:
        if w["supported"] and abs(w["deviation_pct"])>threshold:
            bad[w["start_index"]:w["stop_index_exclusive"]]=True
    prefix=np.r_[0,np.cumsum(bad,dtype=np.int64)]
    i,j=pairs.indices.T
    # Reject a motion if ANY matched pose in its closed interval is removed.
    overlap=prefix[j+1]-prefix[i]>0
    return base & ~overlap, bad


def compact_partition(part,pairs,mask,min_pairs):
    """Remove unidentifiable scale variables, not add any.
    Original retained pair groups are preserved exactly, with gaps assigned
    to adjacent active groups solely to satisfy contiguous solver interface.
    No observation from a dropped original segment is ever used.
    """
    groups=part.groups(pairs)
    counts=np.bincount(groups[mask],minlength=part.count)
    active=np.flatnonzero(counts>=min_pairs)
    keep=mask & np.isin(groups,active)
    if not len(active) or keep.sum()<7:
        return None,keep,active
    bounds=(0,)+tuple(part.boundaries[k] for k in active[1:])+(part.n_frames,)
    compact=ScalePartition(bounds)
    new=compact.groups(pairs)
    for q,k in enumerate(active):
        if not np.array_equal(keep & (groups==k),keep & (new==q)):
            raise ValueError("Active segment remapping changed pair membership")
    return compact,keep,active


def random_mask(part,pairs,base,target,rng):
    groups=part.groups(pairs)
    mask=np.zeros_like(base)
    for k in range(part.count):
        rows=np.flatnonzero(base & (groups==k))
        n=int(np.count_nonzero(target & (groups==k)))
        if n:
            mask[rng.choice(rows,n,replace=False)]=True
    return mask


def finite_metrics(metrics):
    return {k:v for k,v in metrics.items() if not isinstance(v,(list,dict))}


def run(a,seq):
    run_path,archive,ss,hs,X0,frames,pairs,ev,part,Xgt,dgt=prepare(a.outputs,a.kitti,seq)
    groups=part.groups(pairs)
    base=ev.valid & (groups>=0)
    Xbase=np.asarray(archive["T_camera_lidar"],float)
    sbase=np.array([x["sfm_scale_to_metric"] for x in archive["segments"]],float)
    baseline=fit_segmented_motion_pairs(pairs,part,X0,hs,segmentation_settings=ss,pair_mask=base)
    t_replay=float(np.linalg.norm(baseline.T_camera_lidar[:3,3]-Xbase[:3,3]))
    r_replay=float(np.rad2deg(Rotation.from_matrix(baseline.T_camera_lidar[:3,:3]@Xbase[:3,:3].T).magnitude()))
    s_replay=float(np.max(np.abs(baseline.scales/sbase-1)))
    if t_replay>0.001 or r_replay>0.01 or s_replay>1e-4:
        raise ValueError(f"Archive replay mismatch: {t_replay} m, {r_replay} deg, scale {s_replay}")
    Xbase=baseline.T_camera_lidar
    sbase=baseline.scales
    d2=np.sum(pairs.tb**2,axis=1)
    d=np.sqrt(d2)
    # Same detection evidence mask for all selectors, subset of original fit.
    # Metric baseline is determined using archived HE scales (no GT gating).
    metric_d=d*sbase[np.maximum(groups,0)]
    eligible=base & (metric_d>=a.min_motion_m)
    dots={"GT_ORACLE":d*dgt,
          "HE_INITIAL":np.einsum("ni,ni->n",pairs.tb,ev.target_m),
          "HE_REFINED":np.einsum("ni,ni->n",pairs.tb,projection_target(pairs,Xbase))}
    profiles={k:window_profile(part,pairs,eligible,frames,d2,v,a.window,a.stride,a.min_window_pairs)
              for k,v in dots.items()}
    windows=[dict(sequence=seq,selector=k,**w) for k,v in profiles.items() for w in v]
    trials=[("T0","BASELINE",None,None,base,np.zeros(part.n_frames,bool))]
    rng=np.random.default_rng(np.random.SeedSequence([a.seed,int(seq)]))
    for selector,profile in profiles.items():
        for threshold in a.thresholds:
            mask,bad=trim_mask(part,pairs,base,profile,threshold)
            label=f"{selector}_T{threshold:g}"
            _,keep,_=compact_partition(part,pairs,mask,ss.min_pairs)
            trials.append((label,selector,threshold,None,mask,bad))
            for seed in range(a.random_seeds):
                m=random_mask(part,pairs,base,keep,rng)
                trials.append((f"{label}_R{seed:02d}","RANDOM_"+selector,threshold,seed,m,None))
    print(f"[{seq}] original pairs={base.sum()}, detection pairs={eligible.sum()}, trials={len(trials)}",flush=True)
    if a.dry_run:
        for label,selector,threshold,seed,mask,bad in trials:
            if seed is None:
                p,keep,active=compact_partition(part,pairs,mask,ss.min_pairs)
                print(label,"kept",keep.sum(),"active",active.tolist(),"feasible",p is not None,flush=True)
        return [],[],[],[]
    out=a.out/seq
    out.mkdir()
    results=[]; details=[]; selections=[]; cache={}
    original_info=info(pairs,part,base,Xbase,sbase,hs)
    full_eval=evaluate(pairs,part,base,baseline,dgt,hs)
    for label,selector,threshold,seed,mask,bad in trials:
        compact,keep,active=compact_partition(part,pairs,mask,ss.min_pairs)
        full_active=base & np.isin(groups,active)
        counts=np.bincount(groups[keep],minlength=part.count)
        original_counts=np.bincount(groups[base],minlength=part.count)
        rec=dict(sequence=seq,trial=label,selector=selector,threshold_pct=threshold,random_repeat=seed,
                 original_K=part.count,active_K=len(active),active_segments=active.tolist(),
                 dropped_segments=sorted(set(range(part.count))-set(active.tolist())),
                 n_original_pairs=int(base.sum()),n_kept_pairs=int(keep.sum()),
                 n_removed_pairs=int(base.sum()-keep.sum()),retained_fraction=float(keep.sum()/base.sum()),
                 n_flagged_poses=int(bad.sum()) if bad is not None else None,
                 gt_used_for_selection=selector=="GT_ORACLE",
                 gt_informed_control_count=selector=="RANDOM_GT_ORACLE",
                 original_segment_pair_counts=original_counts.tolist(),kept_segment_pair_counts=counts.tolist())
        row={k:v for k,v in rec.items() if not isinstance(v,list)}
        row["dropped_segments"]=",".join(map(str,rec["dropped_segments"]))
        rec["selected_pair_rows"]=np.flatnonzero(keep).tolist()
        if bad is not None:
            rec["flagged_frames"]=frames[bad].tolist()
        if seed is None:
            for k,(lo,hi) in enumerate(part.intervals):
                selections.append(dict(sequence=seq,trial=label,segment=k,original_pairs=int(original_counts[k]),
                                       kept_pairs=int(counts[k]),active=bool(k in active),
                                       flagged_poses=int(bad[lo:hi].sum()) if bad is not None else None))
        try:
            if compact is None:
                raise ValueError("Insufficient active segments or total pairs")
            key=keep.tobytes()
            if key not in cache:
                if np.array_equal(keep,base):
                    fit=baseline
                else:
                    fit=fit_segmented_motion_pairs(pairs,compact,X0,hs,segmentation_settings=ss,pair_mask=keep)
                if not np.array_equal(fit.pair_mask,keep):
                    raise ValueError("Solver changed selection")
                cache[key]=fit
            fit=cache[key]
            e=evaluate_camera_lidar(fit.T_camera_lidar,Xgt)
            train=evaluate(pairs,compact,keep,fit,dgt,hs)
            # Full original pairs from active original segments, never remap
            # excluded original segments into neighboring scale parameters.
            full=evaluate(pairs,compact,full_active,fit,dgt,hs)
            dropped=full_active & ~keep
            held=evaluate(pairs,compact,dropped,fit,dgt,hs)
            reference=info(pairs,compact,keep,Xbase,sbase[active],hs)
            base_kept=evaluate(pairs,part,keep,baseline,dgt,hs)
            base_full=evaluate(pairs,part,full_active,baseline,dgt,hs)
            row.update(status="ok",t_error_m=e["translation_error_total_m"],
                       r_error_deg=e["rotation_error_total_deg"],
                       **{f"t_error_{axis}_m":v for axis,v in zip("xyz",e["translation_error_vector_camera_m"])},
                       reference_lambda_min_ratio=reference["reduced_lambda_min"]/max(original_info["reduced_lambda_min"],1e-30),
                       full_eval_coverage=float(full_active.sum()/base.sum()),
                       full_rank=fit.diagnostics["full_rank"])
            for name,v in (("fit",train),("active_full",full),("excluded_eval",held),
                           ("baseline_same_kept",base_kept),("baseline_active_full",base_full),("fixed_reference_info",reference)):
                row.update({f"{name}_{k}":x for k,x in finite_metrics(v).items()})
            rec.update(status="ok",extrinsic=e,T_camera_lidar=fit.T_camera_lidar.tolist(),
                       scales_by_original_segment={str(k):float(s) for k,s in zip(active,fit.scales)},
                       fit_diagnostics=fit.diagnostics,fit_eval=train,active_full_eval=full,
                       excluded_eval=held,baseline_same_kept=base_kept,baseline_active_full=base_full,
                       fixed_reference_info=reference)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            row.update(status="failed",error=str(exc))
            rec.update(status="failed",error=str(exc))
        results.append(row)
        details.append(rec)
        if seed is None:
            print(f"[{seq}] {label}: {row['status']} kept={keep.sum()} K={len(active)} t={row.get('t_error_m')}",flush=True)
    csv_write(out/"results.csv",results)
    csv_write(out/"windows.csv",windows)
    csv_write(out/"selections.csv",selections)
    dump(out/"summary.json",dict(sequence=seq,archive=str(run_path),baseline_replay=dict(t_m=t_replay,r_deg=r_replay,scale_relative=s_replay),
                                 original_boundaries=list(part.boundaries),baseline_full_eval=full_eval,
                                 baseline_fixed_reference_info=original_info,trials=details))
    return results,windows,selections,details


def self_test():
    from types import SimpleNamespace
    p=ScalePartition((0,40,80,120))
    ij=np.column_stack((np.arange(110),np.arange(110)+10))
    pairs=SimpleNamespace(indices=ij,count=len(ij),Ra=np.zeros((len(ij),3,3)),
                          Rb=np.zeros((len(ij),3,3)),ta=np.zeros((len(ij),3)),tb=np.zeros((len(ij),3)))
    g=p.groups(pairs)
    base=g>=0
    w=[dict(supported=True,deviation_pct=5.,start_index=40,stop_index_exclusive=80)]
    mask,bad=trim_mask(p,pairs,base,w,3.)
    assert bad.sum()==40 and not np.any(mask & (g==1))
    compact,keep,active=compact_partition(p,pairs,mask,3)
    assert active.tolist()==[0,2] and compact.boundaries==(0,80,120)
    np.testing.assert_array_equal(keep,mask)
    rnd=random_mask(p,pairs,base,keep,np.random.default_rng(42))
    np.testing.assert_array_equal(np.bincount(g[rnd],minlength=3),np.bincount(g[keep],minlength=3))
    d2=np.ones(len(ij));dot=np.full(len(ij),20.)
    profile=window_profile(p,pairs,base,np.arange(120),d2,dot,40,10,5)
    assert len(profile)==3 and all(x["supported"] and abs(x["deviation_pct"])<1e-10 for x in profile)
    print("Window scale, trimming, inactive-group remap and matched random count tests passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kitti",type=Path)
    p.add_argument("--outputs",type=Path,default=Path("outputs"))
    p.add_argument("--sequences",nargs="+",default=["07","09","10"])
    p.add_argument("--out",type=Path)
    p.add_argument("--thresholds",nargs="+",type=float,default=[10,5,3,2,1])
    p.add_argument("--window",type=int,default=40)
    p.add_argument("--stride",type=int,default=10)
    p.add_argument("--min-window-pairs",type=int,default=5)
    p.add_argument("--min-motion-m",type=float,default=1.)
    p.add_argument("--random-seeds",type=int,default=10)
    p.add_argument("--seed",type=int,default=20261202)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test();return
    if not a.kitti or not a.out:
        p.error("--kitti and --out required")
    if (a.window<2 or a.stride<1 or a.min_window_pairs<2 or a.random_seeds<1 or a.seed<0
        or not np.isfinite(a.min_motion_m) or a.min_motion_m<=0
        or not np.isfinite(a.thresholds).all() or min(a.thresholds)<=0
        or len(set(a.thresholds))!=len(a.thresholds) or len(set(a.sequences))!=len(a.sequences)):
        p.error("Invalid selection settings")
    if not a.dry_run:
        a.out.mkdir(parents=True,exist_ok=False)
    results=[];windows=[];selections=[];details=[]
    for seq in a.sequences:
        r,w,s,d=run(a,seq)
        results.extend(r);windows.extend(w);selections.extend(s);details.extend(d)
        if not a.dry_run:
            csv_write(a.out/"results.csv",results)
            csv_write(a.out/"windows.csv",windows)
            csv_write(a.out/"selections.csv",selections)
            dump(a.out/"summary.json",dict(settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                 results=results,trials=details,
                 warning="GT_ORACLE uses GT lengths for selection only. RANDOM_GT_ORACLE uses oracle retention counts, not GT identities. HE_INITIAL uses original X0, HE_REFINED uses archived multi-scale HE X. Window deviations are weighted LS relative to each selector's full-segment fit on the same eligible pairs. Unsupported windows are not declared stable. Overlapping flagged windows are unioned; pair spans intersecting flagged poses are rejected. Inactive original segments contribute no observations or free scales. Random controls match retained counts per original segment, not temporal correlation or excitation. active_full evaluation excludes inactive segments; coverage recorded. excluded_eval is diagnostic, not independent test data. Fixed-reference information is a local normalized unrobustified proxy, not covariance. No GT is passed to HE optimizer."))
    print("Dry-run completed" if a.dry_run else f"Results: {a.out}",flush=True)


if __name__=="__main__":
    main()
