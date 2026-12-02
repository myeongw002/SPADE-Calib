#!/usr/bin/env python3
"""Final scale-selection ablation: frozen 1% hard/soft, all vs translation.
No GT in partition, selection, initialization or optimization.
Additional sequences require same-protocol GLIM and Camera2 SfM trajectories.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from run_scale_partition_sweep import prepare, subset, evaluate, dump, csv_write
from run_scale_window_rejection import windows, reject
from spade_calib.selection.scale_segmentation import (
    ScalePartition, ScaleSegmentationSettings, adaptive_partition,
    build_frame_lag_pairs, estimate_pair_scales,
)
from spade_calib.handeye.multiscale import fit_segmented_motion_pairs
from spade_calib.handeye.solver import HandEyeSettings, fit_full_trajectory
from spade_calib.handeye.residuals import residuals
from spade_calib.io.kitti import load_kitti_trajectory_data, frame_id_from_name
from spade_calib.io.colmap import resolve_colmap_images
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar, evaluate_camera_lidar

TAU=1.0
WIDTH=40
STRIDE=10


def profile_scores(part,pairs,ws):
    # Maximum absolute deviation of supported windows intersecting pair interval.
    # Precisely the overlap rule of the earlier hard rejection.
    f=np.zeros(part.n_frames)
    supported=np.zeros(part.n_frames,bool)
    for w in ws:
        if w["supported"]:
            sl=slice(w["start"],w["stop"])
            f[sl]=np.maximum(f[sl],abs(w["delta_pct"]))
            supported[sl]=True
    i,j=pairs.indices.T
    return (np.array([f[l:r+1].max() for l,r in zip(i,j)]),
            np.array([supported[l:r+1].any() for l,r in zip(i,j)]))


def soft_l1_loss(weights):
    # Exact outer weight: sum w_j rho(r_j^2), NOT rho(w_j r_j^2).
    w=np.asarray(weights,float).ravel()
    def loss(z):
        root=np.sqrt(1+z)
        return np.array([w*2*z/(root+1),w/root,-0.5*w/root**3])
    return loss


def model(pairs,part,base,wr,wt,X0,ev,ss,hs):
    """Shared X; positive log-scales for translation-supported segments only.
    Keep rotation constraints in groups with no retained translation for HARD_T.
    """
    if hs.robust_loss!="soft_l1":
        raise ValueError("This comparison requires archived soft_l1 loss")
    g=part.groups(pairs)
    wr=np.asarray(wr,float).copy();wt=np.asarray(wt,float).copy()
    wr[~base]=0;wt[~base]=0
    counts=np.bincount(g[wt>0],minlength=part.count)
    active=np.flatnonzero(counts>=ss.min_pairs)
    wt[~np.isin(g,active)]=0
    if len(active)==0 or np.sum(wt>0)<7:
        raise ValueError("Too few translation observations")
    used=(wr>0)|(wt>0)
    p=subset(pairs,used);groups=g[used]
    weights=np.repeat(np.c_[wr[used],wt[used]],3,axis=1)
    sigma=np.r_[np.full(3,np.deg2rad(hs.sigma_relative_rotation_deg)),
                np.full(3,hs.sigma_relative_translation_m)]
    R0,t0=X0[:3,:3],X0[:3,3]
    # Same unweighted local/global starts on translation support as original HE.
    def ols(m):
        t=pairs.tb[m]
        val=float(np.sum(t*ev.target_m[m])/np.sum(t*t))
        if not np.isfinite(val) or val<=0:raise ValueError("Invalid OLS start")
        return val
    tm=wt>0
    starts=[np.array([ols(tm & (g==k)) for k in active]),
            np.full(len(active),ols(tm))]
    def unpack(x):
        X=np.eye(4)
        X[:3,:3]=Rotation.from_rotvec(x[:3]).as_matrix()@R0
        X[:3,3]=t0+x[3:6]
        s=np.full(part.count,np.nan);s[active]=np.exp(x[6:])
        return X,s
    def raw(X,s):
        R,t=X[:3,:3],X[:3,3]
        left=p.Rb@R;right=R@p.Ra
        rr=Rotation.from_matrix(np.swapaxes(left,1,2)@right).as_rotvec()
        # Missing scales belong to zero-weight translation rows only.
        scale=np.nan_to_num(s[groups],nan=0.0)
        rt=np.einsum("nij,j->ni",p.Rb-np.eye(3),t)+scale[:,None]*p.tb-p.ta@R.T
        return np.c_[rr,rt]/sigma
    def fun(x):
        X,s=unpack(x)
        return raw(X,s).ravel()
    lower=np.r_[np.full(6,-np.inf),np.full(len(active),-30.)]
    upper=np.r_[np.full(6,np.inf),np.full(len(active),30.)]
    sols=[]
    for s in starts:
        sols.append(least_squares(fun,np.r_[np.zeros(6),np.log(s)],bounds=(lower,upper),
                                 method="trf",loss=soft_l1_loss(weights),x_scale="jac",
                                 max_nfev=hs.max_nfev,ftol=1e-9,xtol=1e-9,gtol=1e-9))
    good=[v for v in sols if v.success and np.isfinite(v.cost)]
    if not good:raise RuntimeError("; ".join(v.message for v in sols))
    sol=min(good,key=lambda v:v.cost)
    X,s=unpack(sol.x)
    return SimpleNamespace(T_camera_lidar=X,scales=s),wr,wt,active,dict(
        cost=float(sol.cost),nfev=int(sol.nfev),
        attempts=[dict(success=bool(v.success),cost=float(v.cost)) for v in sols])


def weighted_info(pairs,part,X,s,wr,wt,hs):
    """Same-state normalized unrobustified Schur information; no covariance claim."""
    g=part.groups(pairs);m=(wr>0)|(wt>0)
    p=subset(pairs,m);g=g[m]
    R,t=X[:3,:3],X[:3,3]
    scale=np.nan_to_num(s[g],nan=0.0)
    sw=np.sqrt(np.repeat(np.c_[wr[m],wt[m]],3,axis=1))
    sigma=np.r_[np.full(3,np.deg2rad(hs.sigma_relative_rotation_deg)),
                np.full(3,hs.sigma_relative_translation_m)]
    units=np.r_[np.full(3,np.deg2rad(hs.reference_rotation_deg)),
                np.full(3,hs.reference_translation_m)]
    def f(x):
        Q=Rotation.from_rotvec(x[:3]*units[:3]).as_matrix()@R
        q=t+x[3:]*units[3:]
        rr=Rotation.from_matrix(np.swapaxes(p.Rb@Q,1,2)@(Q@p.Ra)).as_rotvec()
        rt=np.einsum("nij,j->ni",p.Rb-np.eye(3),q)+scale[:,None]*p.tb-p.ta@Q.T
        return (np.c_[rr,rt]/sigma*sw).ravel()
    J=np.empty((6*p.count,6))
    for i in range(6):
        dx=np.zeros(6);dx[i]=1e-5
        J[:,i]=(f(dx)-f(-dx))/2e-5
    for k in np.unique(g):
        q=np.zeros((p.count,6));v=g==k
        q[v,3:]=scale[v,None]*p.tb[v]/sigma[3:]*sw[v,3:]*hs.reference_log_scale
        q=q.ravel();n=np.linalg.norm(q)
        if n>1e-12:
            q/=n;J-=np.outer(q,q@J)
    _,sv,vh=np.linalg.svd(J,full_matrices=False)
    return dict(eigenvalues=(sv**2).tolist(),rank=int(np.sum(sv>sv[0]*hs.rank_sv_ratio)),
                weak_direction=vh[-1].tolist(),lambda_min=float(sv[-1]**2))


def new_input(a,entry):
    seq,times,glim,sfm=entry
    ss=ScaleSegmentationSettings();hs=HandEyeSettings()
    samples=load_kitti_trajectory_data(Path(glim),resolve_colmap_images(Path(sfm)),Path(times))
    frames=np.array([frame_id_from_name(n) for n in samples.image_names],int)
    # Same default full-trajectory HE initialization; no GT here.
    init=fit_full_trajectory(samples,hs)
    X0=np.array(init.to_dict()["T_camera_lidar"])
    pairs=build_frame_lag_pairs(samples,10)
    ev=estimate_pair_scales(pairs,X0,ss)
    part,candidates=adaptive_partition(pairs,len(frames),X0,ss)
    baseline=fit_segmented_motion_pairs(pairs,part,X0,hs,segmentation_settings=ss)
    # Evaluation-only camera2 GT displacement and extrinsic.
    calib=a.kitti/"data_odometry_calib"/"sequences"/seq/"calib.txt"
    Xgt=kitti_gt_camera_lidar(calib,2);Xcam0=kitti_gt_camera_lidar(calib,0)
    raw=np.loadtxt(a.kitti/"data_odometry_poses"/"poses"/f"{seq}.txt",ndmin=2)
    if raw.shape[1]!=12 or frames.min()<0 or frames.max()>=len(raw) or not np.isfinite(raw).all():
        raise ValueError("GT coverage mismatch")
    G=np.repeat(np.eye(4)[None],len(frames),axis=0);G[:,:3,:]=raw[frames].reshape(-1,3,4)
    G=G@Xcam0@np.linalg.inv(Xgt)
    i,j=pairs.indices.T;dgt=np.linalg.norm(G[j,:3,3]-G[i,:3,3],axis=1)
    return ss,hs,X0,frames,pairs,ev,part,Xgt,dgt,baseline,None,dict(
        times=times,glim=glim,sfm=sfm,glim_first_frame=0,partition_candidates=candidates)


def old_input(a,seq):
    run,archive,ss,hs,X0,frames,pairs,ev,part,Xgt,dgt=prepare(a.outputs,a.kitti,seq)
    base=ev.valid & (part.groups(pairs)>=0)
    baseline=fit_segmented_motion_pairs(pairs,part,X0,hs,segmentation_settings=ss,pair_mask=base)
    X=np.array(archive["T_camera_lidar"]);s=np.array([v["sfm_scale_to_metric"] for v in archive["segments"]])
    if not np.allclose(X,baseline.T_camera_lidar,atol=1e-7,rtol=1e-7) or not np.allclose(s,baseline.scales,atol=1e-7,rtol=1e-7):
        raise ValueError("Archive baseline replay mismatch")
    return ss,hs,X0,frames,pairs,ev,part,Xgt,dgt,baseline,archive,dict(archive=str(run))


def run(a,seq,entry=None):
    ss,hs,X0,frames,pairs,ev,part,Xgt,dgt,basefit,archive,inputs=(
        new_input(a,entry) if entry else old_input(a,seq))
    g=part.groups(pairs);base=ev.valid&(g>=0);b=base.astype(float)
    Xref=basefit.T_camera_lidar;sref=basefit.scales
    he=estimate_pair_scales(pairs,Xref,ss);d=np.linalg.norm(pairs.tb,axis=1)
    target=np.einsum("ni,ni->n",pairs.tb,he.target_m)/np.maximum(d,1e-15)
    ws=windows(part,pairs,base,d,target,WIDTH,STRIDE)
    delta,supported=profile_scores(part,pairs,ws)
    hard,_=reject(part,pairs,base,ws,TAU)
    if not np.array_equal(hard,base&(delta<=TAU)):
        raise RuntimeError("Hard overlap replay mismatch")
    counts=np.bincount(g[hard],minlength=part.count)
    active=np.flatnonzero(counts>=ss.min_pairs)
    keep=hard & np.isin(g,active)
    h=keep.astype(float);soft=b/(1+(delta/TAU)**2)
    arms=[("BASE",b,b),("HARD_ALL",h,h),("HARD_T",b,h),
          ("SOFT_ALL",soft,soft),("SOFT_T",b,soft)]
    ref=weighted_info(pairs,part,Xref,sref,b,b,hs)
    rot=Rotation.from_matrix(pairs.Rb).magnitude()**2
    rows=[];details=[]
    for name,wr,wt in arms:
        row=dict(sequence=seq,split="unseen" if entry else "development",arm=name,
                 n_base=int(base.sum()),K=part.count,unsupported_pairs=int(np.sum(base&~supported)))
        try:
            if name=="BASE":
                fit=basefit;act=np.arange(part.count);diag=basefit.diagnostics
            elif name=="HARD_ALL":
                # Exact original rejection solver, with empty groups omitted.
                if len(active)==0:raise ValueError("No hard-retained segments")
                p=ScalePartition((0,)+tuple(part.boundaries[k] for k in active[1:])+(part.n_frames,))
                if not np.array_equal(p.groups(pairs)[keep],np.searchsorted(active,g[keep])):
                    raise RuntimeError("Hard group remap mismatch")
                old=fit_segmented_motion_pairs(pairs,p,X0,hs,segmentation_settings=ss,pair_mask=keep)
                s=np.full(part.count,np.nan);s[active]=old.scales
                fit=SimpleNamespace(T_camera_lidar=old.T_camera_lidar,scales=s)
                act=active;diag=old.diagnostics
            else:
                fit,wr,wt,act,diag=model(pairs,part,base,wr,wt,X0,ev,ss,hs)
            e=evaluate_camera_lidar(fit.T_camera_lidar,Xgt)
            inf=weighted_info(pairs,part,Xref,sref,wr,wt,hs)
            common=evaluate(pairs,part,keep,fit,dgt,hs)
            # Same full pair set only for methods estimating every original scale.
            full=evaluate(pairs,part,base,fit,dgt,hs) if len(act)==part.count else None
            row.update(status="ok",t_error_m=e["translation_error_total_m"],r_error_deg=e["rotation_error_total_deg"],
                       **{f"t_error_{ax}_m":v for ax,v in zip("xyz",e["translation_error_vector_camera_m"])},
                       n_active=int(len(act)),n_rotation=int(np.sum(wr>0)),n_translation=int(np.sum(wt>0)),
                       rotation_weight_mean=float(wr.sum()/base.sum()),translation_weight_mean=float(wt.sum()/base.sum()),
                       rotation_energy_retained=float(wr@rot/max(b@rot,1e-30)),
                       same_state_lambda_ratio=inf["lambda_min"]/max(ref["lambda_min"],1e-30),
                       same_state_rank=inf["rank"])
            for prefix,met in (("common",common),("full",full)):
                if met:row.update({prefix+"_"+k:v for k,v in met.items() if not isinstance(v,(list,dict))})
            details.append(dict(**row,extrinsic=e,T_camera_lidar=fit.T_camera_lidar.tolist(),
                scales=[float(x) if np.isfinite(x) else None for x in fit.scales],
                active_segments=act.tolist(),optimization=diag,same_state_info=inf,
                common_eval=common,full_eval=full))
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            row.update(status="failed",error=str(exc));details.append(dict(row))
        rows.append(row)
        print(seq,name,row["status"],row.get("t_error_m"),flush=True)
    wrows=[dict(sequence=seq,**w) for w in ws]
    prows=[dict(sequence=seq,row=int(k),frame_i=int(frames[i]),frame_j=int(frames[j]),
                segment=int(g[k]),eligible=bool(base[k]),supported=bool(supported[k]),
                delta_pct=float(delta[k]),hard_keep=bool(keep[k]),soft_weight=float(soft[k]))
           for k,(i,j) in enumerate(pairs.indices)]
    return rows,dict(sequence=seq,inputs=inputs,boundaries=list(part.boundaries),
                     settings=asdict(ss),handeye_settings=asdict(hs),
                     baseline_info=ref,arms=details),wrows,prows


def self_test():
    # SciPy loss accepts exact per-component weights and analytic derivatives.
    from scipy.optimize import least_squares
    w=np.array([1.,.2,0.])
    z=np.array([.1,2.,4.]);loss=soft_l1_loss(w)
    np.testing.assert_allclose(loss(z)[0],w*2*(np.sqrt(1+z)-1))
    eps=1e-5
    np.testing.assert_allclose((loss(z+eps)[0]-loss(z-eps)[0])/(2*eps),loss(z)[1],atol=1e-8)
    np.testing.assert_allclose((loss(z+eps)[1]-loss(z-eps)[1])/(2*eps),loss(z)[2],atol=1e-8)
    f=lambda x: np.array([x[0]-1,x[0]-5,x[0]-100])
    a=least_squares(f,[0.],loss=soft_l1_loss(w))
    b=least_squares(lambda x:f(x)[:2],[0.],loss=soft_l1_loss(w[:2]))
    np.testing.assert_allclose(a.x,b.x,atol=1e-6)
    print("Weighted robust loss checks passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kitti",type=Path)
    p.add_argument("--outputs",type=Path,default=Path("outputs"))
    p.add_argument("--sequences",nargs="*",default=["07","09","10"])
    p.add_argument("--new-input",nargs=4,action="append",default=[],metavar=("SEQ","TIMES","GLIM","SFM"))
    p.add_argument("--out",type=Path)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:self_test();return
    if not a.kitti or not a.out:p.error("--kitti and --out required")
    if any(e[0] in {"07","09","10"} for e in a.new_input):
        p.error("New-input must not be a development sequence")
    jobs=[(s,None) for s in a.sequences]+[(e[0],e) for e in a.new_input]
    if not jobs or len({s for s,e in jobs})!=len(jobs):p.error("No jobs or duplicate sequence")
    a.out.mkdir(parents=True,exist_ok=False)
    rows=[];details=[];ws=[];ps=[]
    for seq,entry in jobs:
        try:
            r,d,w,q=run(a,seq,entry);rows.extend(r);details.append(d);ws.extend(w);ps.extend(q)
        except (ValueError,RuntimeError,OSError,np.linalg.LinAlgError) as exc:
            rows.append(dict(sequence=seq,status="input_failed",error=str(exc)))
            print(seq,"input_failed",str(exc),flush=True)
        csv_write(a.out/"results.csv",rows);csv_write(a.out/"windows.csv",ws)
        csv_write(a.out/"pair_weights.csv",ps)
        dump(a.out/"summary.json",dict(tau_pct=TAU,window=WIDTH,stride=STRIDE,
             results=rows,sequences=details,
             warning="Frozen HE-derived weights; unsupported windows not flagged; max intersecting supported deviation. Outer weighted soft_l1. Same-state information unrobustified proxy. New sequence uses default HE+DP and assumes contiguous GLIM rows starting at 0, Camera2 SfM. GT only evaluation. Common evaluation uses hard-retained pairs, full only if every scale estimated. No threshold retuning."))
    if not any(r.get("status")=="ok" for r in rows):
        raise RuntimeError("No successful fit; inspect results.csv")


if __name__=="__main__":
    main()
