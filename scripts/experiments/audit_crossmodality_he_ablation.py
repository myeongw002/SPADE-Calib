#!/usr/bin/env python3
"""KITTI07 B-series HE sensitivity audit; no SLAM or C++ rebuild.
Oracle cases are diagnostics only; never use synthetic poses for global calibration.
Host dependencies: numpy, scipy, opencv-python; existing H1 Docker image.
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
            if a.shape==(13,) and np.isfinite(a).all() and a[-1]>0 and np.max(np.abs(a[:12].reshape(3,4)[:,:3].T @ a[:12].reshape(3,4)[:,:3]-np.eye(3))) < 1e-3 and abs(np.linalg.det(a[:12].reshape(3,4)[:,:3])-1)<1e-3:
                X=np.eye(4);X[:3]=a[:12].reshape(3,4)
                row.update(scale=float(a[-1]),**metrics(X,Xgt))
            else:row['status']='invalid_output'
        elif r.returncode==0:row['status']='missing_output'
        rows.append(row)
    print(case,variant,[(x['method'],x['status'],x['t_error_cm'],x['r_error_deg']) for x in rows],flush=True)
    return rows



def encode_body_as_spatial(M, ids, full_n=None):
    """Synthetic Q: Q[k+1] = M[k] Q[k]. Upstream spatial increments are M.
    Q is NOT a physical trajectory. Used only with he_calib.
    """
    Q=np.repeat(np.eye(4)[None],len(ids),axis=0)
    for k,m in enumerate(M):
        Q[k+1]=m@Q[k]
    err=float(np.max(np.abs(motions(Q,'spatial')-M)))
    if err>1e-8: raise ValueError(f'motion encoding error {err:.3g}')
    if full_n is None: return Q,err
    L=np.repeat(np.eye(4)[None],full_n,axis=0)
    L[ids]=Q  # upstream uses only these rows; others are placeholders
    return L,err


def oracle_scale(A, G, ids, window=40):
    """Estimate effective local scale from GT camera motion lengths only.
    Centered 40-frame windows on each consecutive KF-pair midpoint.
    Normalize by global length-LS scale so camera units remain arbitrary.
    No GT direction/rotation substitution; positive scalar per translation.
    """
    x=np.linalg.norm(A[:,:3,3],axis=1);y=np.linalg.norm(G[:,:3,3],axis=1)
    mid=(ids[:-1]+ids[1:])/2.
    use=(x>1e-6)&(y>0.02)
    if use.sum()<5: raise ValueError('insufficient GT scale support')
    s0=float(x[use]@y[use]/(x[use]@x[use]))
    if not np.isfinite(s0) or s0<=0: raise ValueError('invalid global scale')
    B=A.copy();rows=[]
    for k,m in enumerate(mid):
        keep=use & (ids[:-1]>=m-window/2)&(ids[1:]<=m+window/2)
        supported=bool(keep.sum()>=5)
        s=float(x[keep]@y[keep]/(x[keep]@x[keep])) if supported else s0
        if not np.isfinite(s) or s<=0: raise ValueError('invalid local scale')
        B[k,:3,3]*=s/s0
        rows.append(dict(i=int(ids[k]),j=int(ids[k+1]),support=int(keep.sum()),supported=supported,local_scale=s,global_scale=s0,scale_multiplier=s/s0,gt_length_m=float(y[k]),original_length_m=float(s0*x[k]),corrected_length_m=float(s*x[k])))
    return B,rows


def set_reg(config, enabled):
    s,n=re.subn(r'(?m)^(\s*regulation:\s*)[^\n]+$',lambda m:m[1]+('true' if enabled else 'false'),config)
    if n!=1:raise ValueError('expected one regulation config field')
    return s


def check_config(config):
    for key,value in [('regulation','true'),('zero_translation','true')]:
        v=re.findall(r'(?m)^\s*'+key+r':\s*(\w+)',config)
        if v!=[value]:raise ValueError(f'Expected original {key}: {value}, found {v}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','gt','calib','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--h1-image',default='crossmodality-calib:jammy-he-fd')
    p.add_argument('--skip-cpp',action='store_true',help='Only independent ordinary HE and motion audit')
    p.add_argument('--oracle-scale',type=float,default=11.536392993065114)
    a=p.parse_args();src=a.source.resolve();out=a.out.resolve()
    if a.oracle_scale<=0 or not np.isfinite(a.oracle_scale):raise ValueError('invalid oracle scale')
    ids=read_ids(src/'FrameId.yml'); C=load_pose(src/'slam_res/Twc.txt'); L=load_pose(src/'slam_res/floam_isam_07.txt');G=rigid(load_pose(a.gt))
    if len(G)!=1101 or len(L)!=1101 or len(C)!=len(ids) or ids.min()<0 or ids.max()>=len(G):raise ValueError('frame count/ID mismatch')
    tr=[l for l in a.calib.read_text().splitlines() if l.startswith('Tr:')]
    if len(tr)!=1:raise ValueError('expected KITTI Tr')
    Xgt=np.eye(4);Xgt[:3]=np.fromstring(tr[0].split(':',1)[1],sep=' ').reshape(3,4);Xgt=rigid(Xgt)
    GL=inv(Xgt)@G@Xgt
    # Project exported rotations to SO(3) before body-motion encoding; retain translations.
    A=motions(rigid(C),'body');B=motions(rigid(L[ids]),'body')
    GA=motions(G[ids],'body');GB=motions(GL[ids],'body')
    S,scale_rows=oracle_scale(A,GA,ids)
    RC=A.copy();RC[:,:3,:3]=GA[:,:3,:3]
    RL=B.copy();RL[:,:3,:3]=GB[:,:3,:3]
    config=(src/'config/he.yml').read_text();check_config(config)
    # (id, A, B, regularization, oracle). Every B2-B4 modifies B1 alone.
    cases=[('B1_BODY',A,B,True,False),('B2_NO_REG',A,B,False,False),
           ('B3_SCALE_ORACLE',S,B,True,True),('B4C_CAM_ROT_GT',RC,B,True,True),
           ('B4L_LIDAR_ROT_GT',A,RL,True,True),('B4CL_BOTH_ROT_GT',RC,RL,True,True),
           ('CHECK_GT_REG',scaled(GA,1/a.oracle_scale),GB,True,True),
           ('CHECK_GT_NO_REG',scaled(GA,1/a.oracle_scale),GB,False,True)]
    if not a.skip_cpp:
        image_id=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',a.h1_image],text=True).strip()
        if not image_id.startswith('sha256:'):raise ValueError('invalid Docker image ID')
    else:image_id=None
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'oracle_scale.csv',scale_rows)
    from hashlib import sha256
    def digest(p):
        return sha256(p.read_bytes()).hexdigest()
    inputs=[src/'FrameId.yml',src/'slam_res/Twc.txt',src/'slam_res/floam_isam_07.txt',src/'config/he.yml',a.gt,a.calib]
    manifest=dict(source=str(src),inputs_sha256={str(x.resolve()):digest(x) for x in inputs},image=a.h1_image,image_id=image_id,keyframes=ids.tolist(),n_pairs=len(A),oracle_scale=a.oracle_scale,notes='B0 original spatial; B1-B4 body motions re-encoded as synthetic spatial poses for unmodified H1 executable. Never use synthetic poses for Global. B2 removes regularization only, retaining zero translation initialization. B3 uses centered 40-frame GT camera length LS, >=5 moving pairs, global fallback. B4 replaces rotations only in individual body motions, retaining sensor-frame translation components. CHECK_GT cases isolate regularization on ideal motions. B1+ rotations projected to SO(3) before encoding.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    rows=[];details=[];cpp=[];encoding=[]
    def analyze(case,U,V,reg,oracle):
        X,s,d=ordinary(U,V)
        row=dict(case=case,regulation=reg,oracle=oracle,n=len(U),scale=s,**metrics(X,Xgt),condition=d['condition'],normalized_condition=d['normalized_condition'],rank=d['rank'])
        rows.append(row);details.append(dict(**row,diagnostics=d,X=X.tolist()))
        print(f'{case} ordinary: t={row["t_error_cm"]:.4f} cm R={row["r_error_deg"]:.6f} deg',flush=True)
        # Every variant has same residual count. Compare before/after local length error.
        lengths=np.linalg.norm(U[:,:3,3],axis=1)
        return row
    Lsel=L[ids] if ids[0]==0 else inv(L[ids[0]])@L[ids]
    analyze('B0_SPATIAL',motions(C,'spatial'),motions(Lsel,'spatial'),True,False)
    if not a.skip_cpp:
        cpp.extend(run_cpp(out,'B0_SPATIAL','H1',image_id,C,L,ids,config,Xgt));write_csv(out/'cpp_he.csv',cpp)
    for case,U,V,reg,oracle in cases:
        row=analyze(case,U,V,reg,oracle)
        Q,ec=encode_body_as_spatial(U,ids);Z,el=encode_body_as_spatial(V,ids,len(L))
        encoding.append(dict(case=case,max_camera_motion_error=ec,max_lidar_motion_error=el))
        # Check synthetic data roundtrip, including upstream first-frame anchor.
        if case.startswith('CHECK_GT') and (row['t_error_cm']>0.01 or row['r_error_deg']>0.001 or abs(row['scale']-a.oracle_scale)>1e-5):
            raise RuntimeError(f'GT ordinary self-check failed: {row}')
        if not a.skip_cpp:
            cpp.extend(run_cpp(out,case,'H1',image_id,Q,Z,ids,set_reg(config,reg),Xgt));write_csv(out/'cpp_he.csv',cpp)
        write_csv(out/'ordinary.csv',rows);write_csv(out/'encoding.csv',encoding)
        (out/'ordinary_details.json').write_text(json.dumps(details,indent=2,allow_nan=False))
    if cpp:
        bad=[r for r in cpp if r['status']!='ok']
        if bad:raise RuntimeError(f'{len(bad)} C++ result(s) failed; inspect logs in {out}')
    print('Results:',out)

if __name__=='__main__':main()
