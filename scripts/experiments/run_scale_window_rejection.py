#!/usr/bin/env python3
"""Fixed-partition scale-window rejection with oracle, HE and random controls."""
from __future__ import annotations
import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from run_scale_partition_sweep import prepare, evaluate, info, dump, csv_write
from spade_calib.handeye.multiscale import fit_segmented_motion_pairs
from spade_calib.selection.scale_segmentation import ScalePartition, estimate_pair_scales
from spade_calib.evaluation.kitti import evaluate_camera_lidar


def windows(part, pairs, base, d, target, width, stride):
    """Fit local/segment scale on identical eligible pairs; no GT in HE arm."""
    out=[]
    i,j=pairs.indices.T
    for k,(a,b) in enumerate(part.intervals):
        m=base & (i>=a) & (j<b)
        s=float(d[m]@target[m]/(d[m]@d[m]))
        starts=list(range(a,b-width+1,stride)) if b-a>=width else [a]
        if starts[-1]!=max(a,b-width):starts.append(max(a,b-width))
        for l in starts:
            r=min(l+width,b)
            v=m & (i>=l) & (j<r)
            # Require >=3 nonoverlapping endpoint intervals.
            end=-1; independent=0
            for h in np.flatnonzero(v):
                if i[h]>end:
                    independent+=1;end=j[h]
            # At lag10 a 40-frame window can contain 3 disjoint pairs.
            ok=independent>=3 and v.sum()>=10 and s>0
            local=float(d[v]@target[v]/(d[v]@d[v])) if ok else None
            out.append(dict(segment=k,start=l,stop=r,n_pairs=int(v.sum()),
                            disjoint=independent,supported=bool(ok),scale=local,
                            reference=s,delta_pct=100*(local/s-1) if ok else None))
    return out


def reject(part,pairs,base,ws,threshold):
    bad=np.zeros(part.n_frames,bool)
    for w in ws:
        if w["supported"] and abs(w["delta_pct"])>threshold:
            bad[w["start"]:w["stop"]]=True
    pref=np.r_[0,np.cumsum(bad)]
    i,j=pairs.indices.T
    return base & ((pref[j+1]-pref[i])==0),bad


def random_mask(part,pairs,base,keep,rng):
    """Stratified random pair removal, exactly matched count per original segment."""
    g=part.groups(pairs);mask=np.zeros(len(base),bool)
    for k in range(part.count):
        candidates=np.flatnonzero(base & (g==k))
        count=int(np.sum(keep & (g==k)))
        mask[rng.choice(candidates,count,replace=False)]=True
    return mask


def run(a,seq):
    run,archive,ss,hs,X0,frames,pairs,ev,part,Xgt,dgt=prepare(a.outputs,a.kitti,seq)
    base=ev.valid & (part.groups(pairs)>=0)
    scales=np.array([v["sfm_scale_to_metric"] for v in archive["segments"]])
    Xref=np.asarray(archive["T_camera_lidar"])
    d=np.linalg.norm(pairs.tb,axis=1)
    # GT uses length fit; HE uses projection with archived baseline extrinsic.
    # Preserve initial archived pair gate, no new gate based on GT or fitted X.
    he=estimate_pair_scales(pairs,Xref,ss)
    targets={"HE":np.einsum("ni,ni->n",pairs.tb,he.target_m)/np.maximum(d,1e-15),
             "GT_ORACLE":dgt}
    profiles={name:windows(part,pairs,base,d,c,a.window,a.stride) for name,c in targets.items()}
    rows=[];details=[];wrows=[]
    for name,ws in profiles.items():
        for w in ws:
            wrows.append(dict(sequence=seq,source=name,**w,
                              first_frame=int(frames[w["start"]]),last_frame=int(frames[w["stop"]-1])))
    g=part.groups(pairs)
    rot=np.rad2deg(Rotation.from_matrix(pairs.Rb).magnitude())
    rng=np.random.default_rng(a.seed)
    # Same-state information isolates data removal from solution changes.
    refinfo=info(pairs,part,base,Xref,scales,hs)
    def fit_one(source,threshold,mask,rep,bad=None):
        counts=np.bincount(g[mask],minlength=part.count)
        active=np.flatnonzero(counts>=ss.min_pairs)
        # Preserve original boundaries; inactive groups have no free scale.
        # Solver requires all groups >=min_pairs, so merge empty intervals into
        # adjacent active groups ONLY for indexing; no additional pairs admitted.
        keep=mask & np.isin(g,active)
        row=dict(sequence=seq,source=source,threshold_pct=threshold,replicate=rep,
                 n_base=int(base.sum()),n_selected=int(mask.sum()),n_used=int(keep.sum()),
                 n_active=len(active),removed_frames=int(bad.sum()) if bad is not None else None,
                 rotation_energy_retained=float(np.sum(rot[keep]**2)/max(np.sum(rot[base]**2),1e-15)))
        rec=dict(**row,selected_rows=np.flatnonzero(mask).tolist(),
                 used_rows=np.flatnonzero(keep).tolist(),active_segments=active.tolist(),
                 counts_original=counts.tolist())
        if bad is not None:rec["removed_frame_ids"]=frames[bad].tolist()
        try:
            if len(active)==0 or keep.sum()<7:raise ValueError("Insufficient retained pairs")
            bounds=(0,)+tuple(part.boundaries[k] for k in active[1:])+(part.n_frames,)
            p=ScalePartition(bounds)
            # The remapped intervals only contain selected pairs from one original segment.
            assert np.array_equal(p.groups(pairs)[keep],np.searchsorted(active,g[keep]))
            fit=fit_segmented_motion_pairs(pairs,p,X0,hs,segmentation_settings=ss,pair_mask=keep)
            if not np.array_equal(fit.pair_mask,keep):raise ValueError("Unexpected mask change")
            e=evaluate_camera_lidar(fit.T_camera_lidar,Xgt)
            met=evaluate(pairs,p,keep,fit,dgt,hs)
            same=info(pairs,p,keep,Xref,scales[active],hs)
            # Evaluate on full ORIGINAL baseline only if all original scales estimated.
            full=evaluate(pairs,part,base,fit,dgt,hs) if len(active)==part.count else None
            row.update(status="ok",t_error_m=e["translation_error_total_m"],
                       r_error_deg=e["rotation_error_total_deg"],
                       **{f"t_error_{ax}_m":v for ax,v in zip("xyz",e["translation_error_vector_camera_m"])},
                       same_state_lambda_ratio=same["reduced_lambda_min"]/max(refinfo["reduced_lambda_min"],1e-30),
                       **{f"fit_{k}":v for k,v in met.items() if not isinstance(v,(dict,list))})
            if full:row.update({f"full_{k}":v for k,v in full.items() if not isinstance(v,(dict,list))})
            rec.update(extrinsic=e,scales=fit.scales.tolist(),T_camera_lidar=fit.T_camera_lidar.tolist(),
                       fit_eval=met,full_eval=full,same_state_info=same)
            if source=="BASE":
                row["replay_t_m"]=float(np.linalg.norm(fit.T_camera_lidar[:3,3]-Xref[:3,3]))
                row["replay_r_deg"]=float(np.rad2deg(Rotation.from_matrix(fit.T_camera_lidar[:3,:3]@Xref[:3,:3].T).magnitude()))
                row["replay_scale_max_relative"]=float(np.max(np.abs(fit.scales/scales-1)))
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            row.update(status="failed",error=str(exc))
        rec.update(row);rows.append(row);details.append(rec)
        print(seq,source,threshold,rep,row["status"],row["n_used"],flush=True)
    fit_one("BASE",None,base,0)
    for name,ws in profiles.items():
        for threshold in a.thresholds:
            keep,bad=reject(part,pairs,base,ws,threshold)
            fit_one(name,threshold,keep,0,bad)
            for rep in range(a.random_repeats):
                fit_one(name+"_RANDOM",threshold,random_mask(part,pairs,base,keep,rng),rep)
    return rows,details,wrows


def self_test():
    from spade_calib.selection.trajectory import MotionPairs
    n=100;i=np.arange(n-10);j=i+10;R=np.repeat(np.eye(3)[None],len(i),axis=0)
    t=np.ones((len(i),3))
    p=MotionPairs(R,t,R,t,np.c_[i,j],i.astype(np.int64))
    part=ScalePartition((0,50,100));base=part.groups(p)>=0
    d=np.ones(len(i));target=np.ones(len(i))*20
    ws=windows(part,p,base,d,target,40,10)
    assert all(w["supported"] and abs(w["delta_pct"])<1e-12 for w in ws)
    m,bad=reject(part,p,base,ws,2)
    assert np.array_equal(m,base)
    ws[0]["delta_pct"]=10
    m,bad=reject(part,p,base,ws,2)
    assert not np.any(m & (i<40))
    r=random_mask(part,p,base,m,np.random.default_rng(1))
    assert np.array_equal(np.bincount(part.groups(p)[r],minlength=2),
                          np.bincount(part.groups(p)[m],minlength=2))
    print("Window, interval rejection and random count checks passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kitti",type=Path)
    p.add_argument("--outputs",type=Path,default=Path("outputs"))
    p.add_argument("--out",type=Path)
    p.add_argument("--sequences",nargs="+",default=["07","09","10"])
    p.add_argument("--window",type=int,default=40)
    p.add_argument("--stride",type=int,default=10)
    p.add_argument("--thresholds",nargs="+",type=float,default=[10,5,3,2,1])
    p.add_argument("--random-repeats",type=int,default=5)
    p.add_argument("--seed",type=int,default=20261202)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:self_test();return
    if not a.kitti or not a.out:p.error("--kitti and --out required")
    if a.window<1 or a.stride<1 or a.random_repeats<1 or any(not np.isfinite(t) or t<=0 for t in a.thresholds):
        p.error("Invalid settings")
    a.out.mkdir(parents=True,exist_ok=False)
    rows=[];details=[];ws=[]
    for seq in a.sequences:
        r,d,w=run(a,seq);rows.extend(r);details.extend(d);ws.extend(w)
        csv_write(a.out/"results.csv",rows)
        csv_write(a.out/"windows.csv",ws)
        dump(a.out/"summary.json",dict(settings=dict(window=a.window,stride=a.stride,
             thresholds=a.thresholds,random_repeats=a.random_repeats,seed=a.seed),
             results=details,warning="GT_ORACLE selects using GT; HE uses archived fitted X and original gate. Random controls match pair counts per original segment, not temporal structure. Unsupported windows are not rejected. Same-state information is a normalized unrobustified proxy. Full evaluation unavailable when groups dropped. No pose refinement."))
    print(a.out)


if __name__=="__main__":
    main()
