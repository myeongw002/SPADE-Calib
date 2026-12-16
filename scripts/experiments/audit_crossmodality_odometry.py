#!/usr/bin/env python3
"""KITTI07 cross-modality audit. Oracle results are diagnostic only.

Host: numpy, scipy, cv2; Docker only for actual H0/H1 replay (default).
No SLAM rerun, no global calibration, no mutation of source workspace.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import cv2


def load_pose(p: Path) -> np.ndarray:
    a = np.loadtxt(p, ndmin=2)
    if a.shape[1] != 12 or not np.isfinite(a).all():
        raise ValueError(f'invalid pose format: {p}')
    T = np.repeat(np.eye(4)[None], len(a), axis=0)
    T[:, :3] = a.reshape(-1, 3, 4)
    R = T[:, :3, :3]
    if np.max(np.abs(R @ R.transpose(0,2,1) - np.eye(3))) > 1e-3 or np.max(np.abs(np.linalg.det(R)-1)) > 1e-3:
        raise ValueError(f'nonrigid pose: {p}')
    return T


def inv(T):
    # Match Eigen::Isometry3d::inverse() for upstream replay.
    U = np.zeros_like(T)
    U[..., :3, :3] = np.swapaxes(T[..., :3, :3], -1, -2)
    U[..., :3, 3] = -(U[..., :3, :3] @ T[..., :3, 3, None])[..., 0]
    U[..., 3, 3] = 1
    return U


def rigid(T):
    T = T.copy()
    T[..., :3, :3] = Rotation.from_matrix(T[..., :3, :3]).as_matrix()
    return T


def anchor(T):
    return inv(T[0]) @ T


def scaled(T, s):
    U = T.copy(); U[..., :3, 3] *= s
    return U


def save_pose(p, T):
    np.savetxt(p, T[:, :3].reshape(-1,12), fmt='%.16g')


def rmse(a):
    return float(np.sqrt(np.mean(np.square(a))))


def angle(R):
    return np.rad2deg(Rotation.from_matrix(R).magnitude())


def fit_alignment(P, G, sim3):
    x, y = P[:, :3, 3], G[:, :3, 3]
    xc, yc = x-x.mean(0), y-y.mean(0)
    U, S, Vt = np.linalg.svd(yc.T @ xc)
    D = np.diag([1.,1.,np.linalg.det(U@Vt)])
    R = U @ D @ Vt
    denom = np.sum(xc*xc)
    if denom <= 1e-12: raise ValueError('degenerate trajectory alignment')
    s = float(np.sum(S*np.diag(D))/denom) if sim3 else 1.
    if s <= 0: raise ValueError('nonpositive alignment scale')
    t = y.mean(0)-s*R@x.mean(0)
    return s, R, t


def pairs(ids, lag):
    index = {int(f):i for i,f in enumerate(ids)}
    ij = [(i,index[int(f)+lag]) for i,f in enumerate(ids) if int(f)+lag in index]
    if not ij: return np.array([],int),np.array([],int)
    return np.asarray(ij).T


def motions(T, kind):
    if kind == 'spatial': return T[1:] @ inv(T[:-1])
    if kind == 'body': return inv(T[:-1]) @ T[1:]
    raise ValueError(kind)


def metrics(X, G):
    d = (X[:3,3]-G[:3,3])*100
    return dict(t_error_cm=float(np.linalg.norm(d)), t_x_cm=float(d[0]), t_y_cm=float(d[1]), t_z_cm=float(d[2]), r_error_deg=float(angle(X[:3,:3] @ G[:3,:3].T)))


def ordinary(A, B):
    # Source: HECalib.h. Same centered rotation-vector SVD; stable LS
    # instead of normal equations for independent diagnostic.
    aa, bb = (Rotation.from_matrix(T[:,:3,:3]).as_rotvec() for T in (A,B))
    U,S,Vt = np.linalg.svd((bb-bb.mean(0)).T @ (aa-aa.mean(0)))
    R = Vt.T @ np.diag([1.,1.,np.linalg.det(Vt.T@U.T)]) @ U.T
    M = np.concatenate((A[:,:3,:3]-np.eye(3),A[:,:3,3,None]),axis=2).reshape(-1,4)
    b = (B[:,:3,3] @ R.T).reshape(-1)
    z,_,rank,sv = np.linalg.lstsq(M,b,rcond=None)
    X=np.eye(4);X[:3,:3]=R;X[:3,3]=z[:3]
    # Column normalization distinguishes geometry from scaling of units.
    norms=np.linalg.norm(M,axis=0); Mn=M/np.maximum(norms,1e-15)
    sn=np.linalg.svd(Mn,compute_uv=False)
    # Translation information after eliminating the unknown scale.
    T=M[:,:3]; q=M[:,3]; T=T-np.outer(q,q@T)/max(q@q,1e-30)
    _,st,vt=np.linalg.svd(T,full_matrices=False)
    return X,float(z[3]),dict(rank=int(rank),singular_values=sv.tolist(),normalized_singular_values=sn.tolist(),condition=float(sv[0]/max(sv[-1],1e-30)),normalized_condition=float(sn[0]/max(sn[-1],1e-30)),rotation_cov_singular=S.tolist(),translation_after_scale_singular=st.tolist(),weak_translation_direction=vt[-1].tolist(),motion_residual_rmse_cm=100*rmse(np.linalg.norm((M@z-b).reshape(-1,3),axis=1)))


def audit_traj(name, P, G, ids, mono, rows, local):
    s,R,t=fit_alignment(P,G,mono)
    pred=s*(P[:,:3,3] @ R.T)+t
    pe=np.linalg.norm(pred-G[:,:3,3],axis=1)
    re=angle((R@P[:,:3,:3])@G[:,:3,:3].transpose(0,2,1))
    print(f'{name}: scale={s:.6f}, ATE={rmse(pe):.3f} m, aligned rot={rmse(re):.3f} deg')
    Pm=scaled(P,s)
    for lag in (1,5,10,20):
        i,j=pairs(ids,lag)
        if len(i)==0: continue
        A=inv(Pm[i])@Pm[j]; B=inv(G[i])@G[j]; E=inv(B)@A
        le=np.linalg.norm(A[:,:3,3],axis=1)-np.linalg.norm(B[:,:3,3],axis=1)
        rows.append(dict(source=name,lag=lag,n=len(i),alignment_scale=s,ate_rmse_m=rmse(pe),aligned_rotation_rmse_deg=rmse(re),rpe_t_rmse_cm=100*rmse(np.linalg.norm(E[:,:3,3],axis=1)),rpe_r_rmse_deg=rmse(angle(E[:,:3,:3])),length_rmse_cm=100*rmse(le)))
        if lag not in (5,10): continue
        U=inv(P[i])@P[j]; x=np.linalg.norm(U[:,:3,3],axis=1); y=np.linalg.norm(B[:,:3,3],axis=1)
        for lo in range(int(ids[0]),int(ids[-1])+1,10):
            keep=(ids[i]>=lo)&(ids[j]<lo+40)&(x>1e-6)
            if keep.sum()<5: continue
            ls=float(x[keep]@y[keep]/(x[keep]@x[keep]))
            local.append(dict(source=name,lag=lag,start=lo,end=lo+39,n=int(keep.sum()),scale_ls=ls,relative_to_alignment_pct=100*(ls/s-1)))


def write_csv(p, rows):
    if not rows: return
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def read_ids(path):
    fs=cv2.FileStorage(str(path),cv2.FILE_STORAGE_READ)
    if not fs.isOpened(): raise ValueError(f'cannot open {path}')
    try:
        n=fs.getNode('mnFrameId'); ids=np.array([int(n.at(i).real()) for i in range(n.size())])
    finally:fs.release()
    if len(ids)<3 or len(np.unique(ids))!=len(ids) or np.any(np.diff(ids)<=0):
        raise ValueError('KeyFrame IDs are not strictly increasing; inspect source alignment')
    return ids


def run_cpp(out, case, variant, image, C, Lfull, ids, config, Xgt):
    d=out/'cpp'/case/variant
    for n in ('slam_res','calib_res'): (d/n).mkdir(parents=True,exist_ok=False)
    save_pose(d/'slam_res/Twc.txt',C);save_pose(d/'slam_res/floam_isam_07.txt',Lfull)
    # HE reads only mnFrameId; preserve exact ID order, no reindexing.
    (d/'FrameId.yml').write_text('%YAML:1.0\n---\nmnFrameId: [ '+', '.join(map(str,ids))+' ]\n')
    base='/audit/'+d.relative_to(out).as_posix()+'/'
    cfg,n=re.subn(r'(?m)^(\s*BaseDir:\s*).+$',lambda m:m[1]+base,config)
    if n!=1: raise ValueError('BaseDir mismatch')
    (d/'he.yml').write_text(cfg)
    cmd=['docker','run','--rm','--network','none','--user',f'{os.getuid()}:{os.getgid()}','--mount',f'type=bind,source={out},target=/audit','--entrypoint','/opt/crossmodality/build/he_calib',image,base+'he.yml']
    with (d/'he_calib.log').open('w') as f:
        r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    rows=[]
    for method in ('he_calib_07','he_rb_calib_07','he_lp_calib_07'):
        p=d/'calib_res'/f'{method}.txt'
        row=dict(case=case,variant=variant,method=method,status='ok' if r.returncode==0 else f'exit_{r.returncode}',scale=None,t_error_cm=None,t_x_cm=None,t_y_cm=None,t_z_cm=None,r_error_deg=None)
        if r.returncode==0 and p.is_file():
            a=np.loadtxt(p).ravel()
            if a.shape==(13,) and np.isfinite(a).all() and a[-1]>0:
                X=np.eye(4);X[:3]=a[:12].reshape(3,4)
                row.update(scale=float(a[-1]),**metrics(X,Xgt))
            else:row['status']='invalid_output'
        elif r.returncode==0:row['status']='missing_output'
        rows.append(row)
    print(case,variant,[(x['method'],x['status'],x['t_error_cm'],x['r_error_deg']) for x in rows],flush=True)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--gt',type=Path,required=True);p.add_argument('--calib',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--oracle-scale',type=float,default=11.536392993065114)
    p.add_argument('--h0-image',default='crossmodality-calib:jammy-restore');p.add_argument('--h1-image',default='crossmodality-calib:jammy-he-fd');p.add_argument('--skip-cpp',action='store_true')
    a=p.parse_args();src=a.source.resolve();out=a.out.resolve()
    if not np.isfinite(a.oracle_scale) or a.oracle_scale<=0:raise ValueError('oracle scale must be positive')
    ids=read_ids(src/'FrameId.yml'); C=load_pose(src/'slam_res/Twc.txt'); Lr=load_pose(src/'slam_res/floam_raw_07.txt'); Lb=load_pose(src/'slam_res/floam_isam_07.txt'); G=rigid(load_pose(a.gt))
    if not(len(G)==len(Lr)==len(Lb)==1101 and len(C)==len(ids) and ids.min()>=0 and ids.max()<len(G)): raise ValueError('frame count or ID mismatch')
    tr=[l for l in a.calib.read_text().splitlines() if l.startswith('Tr:')]
    if len(tr)!=1:raise ValueError('expected one KITTI Tr')
    Xgt=np.eye(4);Xgt[:3]=np.fromstring(tr[0].split(':',1)[1],sep=' ').reshape(3,4);Xgt=rigid(Xgt)
    GL=inv(Xgt)@G@Xgt
    # Camera GT is expressed at first retained KeyFrame, in arbitrary units.
    CG=scaled(anchor(G[ids]),1/a.oracle_scale)
    # Full GT LiDAR trajectory starts at original frame 0, like F-LOAM.
    LG=anchor(GL)
    cases={'A0_GT_GT':(CG,LG),'A1_ORB_GT':(C,LG),'A2_GT_RAW':(CG,Lr),'A3_GT_BACKEND':(CG,Lb),'A4_ORB_RAW':(C,Lr),'A5_ORB_BACKEND':(C,Lb)}
    out.mkdir(parents=True,exist_ok=False)
    config=(src/'config/he.yml').read_text()
    (out/'manifest.json').write_text(json.dumps(dict(source=str(src),gt=str(a.gt.resolve()),calib=str(a.calib.resolve()),keyframes=ids.tolist(),oracle_scale=a.oracle_scale,oracle_only=True,h0_image=a.h0_image,h1_image=a.h1_image,notes='GT only in oracle inputs and metrics. Exact frame lags; global similarity alignment for camera, rigid alignment for LiDAR. C++ uses original spatial motion. Python ordinary uses SVD/lstsq.'),indent=2))
    rows=[];local=[]
    for name,P,ref,mono in [('ORB',C,G[ids],True),('FLOAM_RAW',Lr[ids],GL[ids],False),('FLOAM_BACKEND',Lb[ids],GL[ids],False)]:audit_traj(name,P,ref,ids,mono,rows,local)
    for name,P in [('FLOAM_RAW_FULL',Lr),('FLOAM_BACKEND_FULL',Lb)]:audit_traj(name,P,GL,np.arange(len(G)),False,rows,local)
    write_csv(out/'trajectory.csv',rows);write_csv(out/'local_scale.csv',local)
    ordinary_rows=[];details=[]
    for case,(c,l) in cases.items():
        # Match upstream's first-frame branch exactly for raw spatial replay.
        lsel=l[ids] if ids[0]==0 else inv(l[ids[0]])@l[ids]
        for mode,ca,li in [('spatial_original',c,lsel),('spatial_anchored',anchor(c),anchor(lsel)),('body',c,lsel)]:
            A=motions(ca,'body' if mode=='body' else 'spatial');B=motions(li,'body' if mode=='body' else 'spatial')
            X,s,diag=ordinary(A,B)
            row=dict(case=case,mode=mode,n=len(A),scale=s,**metrics(X,Xgt),condition=diag['condition'],normalized_condition=diag['normalized_condition'],rank=diag['rank'])
            ordinary_rows.append(row);details.append(dict(**row,diagnostics=diag,X=X.tolist()))
            print(case,mode,f't={row["t_error_cm"]:.3f}cm R={row["r_error_deg"]:.4f}deg scale={s:.6f}')
    write_csv(out/'ordinary.csv',ordinary_rows);(out/'ordinary_details.json').write_text(json.dumps(details,indent=2,allow_nan=False))
    if not a.skip_cpp:
        cpp=[]
        for case,(c,l) in cases.items():
            for variant,image in [('H0',a.h0_image),('H1',a.h1_image)]:
                cpp.extend(run_cpp(out,case,variant,image,c,l,ids,config,Xgt));write_csv(out/'cpp_he.csv',cpp)
    print('Results:',out)

if __name__=='__main__':main()
