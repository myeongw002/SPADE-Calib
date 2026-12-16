#!/usr/bin/env python3
"""KITTI07 GT-only diagnostic for existing COLMAP IBA adapter; no original file changes.
Uses NumPy/SciPy. All cases keep source observations, scan set and runtime thresholds.
GT camera poses are metric but encoded in a gauge with scale s0, not scale 1.
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def load_poses(p):
    a=np.loadtxt(p,ndmin=2)
    if a.shape[1]!=12 or len(a)<2 or not np.isfinite(a).all(): raise ValueError(f'Invalid poses: {p}')
    T=np.tile(np.eye(4),(len(a),1,1)); T[:,:3]=a.reshape(-1,3,4)
    R=T[:,:3,:3]
    if np.max(np.abs(R.transpose(0,2,1)@R-np.eye(3)))>1e-4 or np.any(np.linalg.det(R)<=0): raise ValueError(f'Nonrigid poses: {p}')
    T[:,:3,:3]=Rotation.from_matrix(R).as_matrix()
    return T


def gt_calib(p):
    d={k:np.array(v.split(),float).reshape(3,4) for line in p.read_text().splitlines() for k,sep,v in [line.partition(':')] if k in ('P0','P2','Tr')}
    X0=np.eye(4); X0[:3]=d['Tr']; X0[:3,:3]=Rotation.from_matrix(X0[:3,:3]).as_matrix()
    H=np.eye(4); H[:3,3]=np.linalg.solve(d['P2'][:,:3],d['P2'][:,3])-np.linalg.solve(d['P0'][:,:3],d['P0'][:,3])
    return H@X0,H,X0


def write_sim(p,X,s):
    np.savetxt(p,np.r_[X[:3].ravel(),s][None],fmt='%.17g')


def read_sim(p):
    a=np.loadtxt(p).ravel()
    if len(a)!=13 or not np.isfinite(a).all() or a[-1]<=0: raise ValueError(f'Bad Sim3: {p}')
    X=np.eye(4); X[:3]=a[:12].reshape(3,4)
    return X,float(a[-1])


def read_map(p,ids):
    with p.open() as f:
        magic,np_,nf=f.readline().split(); n=int(np_)
        if magic!='COLMAP_IBA_V1' or int(nf)!=len(ids) or n<=0: raise ValueError('Bad map header')
        P=np.loadtxt(f,max_rows=n,ndmin=2)
        if P.shape!=(n,3) or not np.isfinite(P).all(): raise ValueError('Bad map points')
        frames=[]
        for frame in ids:
            h=f.readline().split()
            if len(h)!=8 or int(h[0])!=frame: raise ValueError('Map/frame mismatch')
            K=np.array(h[1:7],float); nk=int(h[7]); T=np.eye(4)
            T[:3]=np.array(f.readline().split(),float).reshape(3,4)
            o=np.loadtxt(f,max_rows=nk,ndmin=2) if nk else np.empty((0,3))
            if o.shape!=(nk,3) or not np.isfinite(o).all(): raise ValueError('Bad observations')
            j=o[:,2].astype(np.int64)
            if not np.array_equal(j,o[:,2]) or np.any(j<-1) or np.any(j>=n): raise ValueError('Bad point IDs')
            v=j[j>=0]
            if len(np.unique(v))!=len(v): raise ValueError('Duplicate landmark in frame')
            frames.append((int(frame),K,T,o[:,:2].copy(),j))
        if f.read().strip(): raise ValueError('Trailing map data')
    return P,frames


def write_map(p,P,frames,C,s,valid=None):
    with p.open('w') as f:
        f.write(f'COLMAP_IBA_V1 {len(P)} {len(frames)}\n'); np.savetxt(f,P/s,fmt='%.17g')
        for (i,K,_,uv,j),T in zip(frames,np.linalg.inv(C)):
            T=T.copy();T[:3,3]/=s
            f.write(str(i)+' '+' '.join(f'{x:.17g}' for x in K)+f' {len(j)}\n')
            np.savetxt(f,T[:3].reshape(1,12),fmt='%.17g')
            j=j.copy()
            if valid is not None:
                linked=j>=0; j[linked & ~valid[np.maximum(j,0)]]=-1
            np.savetxt(f,np.c_[uv,j],fmt=['%.17g','%.17g','%d'])


def align_similarity(src,dst):
    x=src-src.mean(0); y=dst-dst.mean(0)
    u,d,vh=np.linalg.svd(y.T@x)
    sign=np.ones(3); sign[-1]=np.sign(np.linalg.det(u@vh))
    R=(u*sign)@vh; s=float(d@sign/np.sum(x*x)); t=dst.mean(0)-s*R@src.mean(0)
    if not np.isfinite(s) or s<=0: raise ValueError('Invalid similarity alignment')
    return R,t,s


def triangulate(P,frames,C):
    """Multi-view linear ray intersection with fixed GT poses; no new matching.
    Keep original 2D features. Unlink points with degenerate rays or any negative depth.
    No reprojection error threshold (avoid optimizing support using GT residual).
    """
    n=len(P); M=np.zeros((n,3,3)); b=np.zeros((n,3)); count=np.zeros(n,int)
    for (_,K,_,uv,j),T in zip(frames,C):
        ok=j>=0; p=j[ok]; fx,fy,cx,cy=K[:4]
        v=np.c_[(uv[ok,0]-cx)/fx,(uv[ok,1]-cy)/fy,np.ones(len(p))]@T[:3,:3].T
        v/=np.linalg.norm(v,axis=1)[:,None]
        A=np.eye(3)-v[:,:,None]*v[:,None,:]
        # Unique p within each image: indexed addition is safe.
        M[p]+=A; b[p]+=A@T[:3,3]; count[p]+=1
    eig=np.linalg.eigvalsh(M); valid=(count>=2)&(eig[:,0]>1e-8*np.maximum(eig[:,-1],1e-12))
    Q=P.copy(); Q[valid]=np.linalg.solve(M[valid],b[valid,:,None])[:,:,0]
    valid &= np.isfinite(Q).all(1)
    for (_,K,_,uv,j),T in zip(frames,C):
        mask=j>=0; p=j[mask]; z=(Q[p]-T[:3,3])@T[:3,2]
        valid[p[z<=1e-8]]=False
    return Q,valid,count


def reproj(P,frames,C,valid=None):
    chunks=[]; behind=0; total=0
    for (_,K,_,uv,j),T in zip(frames,C):
        m=j>=0
        if valid is not None: m &= valid[np.maximum(j,0)]
        xyz=(P[j[m]]-T[:3,3])@T[:3,:3]; z=xyz[:,2]; ok=z>1e-8
        total+=len(z); behind+=int((~ok).sum()); fx,fy,cx,cy=K[:4]
        xy=xyz[ok,:2]/z[ok,None]*[fx,fy]+[cx,cy]
        chunks.append(np.linalg.norm(xy-uv[m][ok],axis=1))
    a=np.concatenate(chunks)
    return dict(linked=total,behind=behind,median_px=float(np.median(a)) if len(a) else None,p95_px=float(np.percentile(a,95)) if len(a) else None,rmse_px=float(np.sqrt(np.mean(a*a))) if len(a) else None)


def field(text,key,value):
    s,n=re.subn(r'(?m)^([ \t]*'+re.escape(key)+r':[ \t]*).*$',lambda m:m[1]+str(value),text)
    if n!=1: raise ValueError(f'Expected one {key}, got {n}')
    return s


def prepare(out,gt,calib=None):
    out=out.resolve(); m=json.loads((out/'manifest.json').read_text()); ids=np.array(m['frame_ids'],int)
    if m['camera_index']!=2 or str(m['sequence']).zfill(2)!='07' or len(ids)<5 or np.any(np.diff(ids)<=0): raise ValueError('Expected KITTI07 Camera2 map')
    cfg=(out/'config/audit.yml').read_text()
    if not re.search(r'(?m)^\s+audit_only:\s*true\s*$',cfg): raise ValueError('audit_only unavailable')
    X0,s0=read_sim(out/'calib_res/init.txt'); Xf,sf=read_sim(out/'calib_res/final.txt')
    if s0<=1: raise ValueError('Need positive scale even at lower search bound')
    G0=load_poses(gt); X,H,Xc0=gt_calib(calib or Path(m['calib']))
    if ids[0]<0 or ids[-1]>=len(G0): raise ValueError('GT coverage mismatch')
    G=G0[ids]@np.linalg.inv(H); L=G0@Xc0
    # Check exact relative motion conjugacy with KITTI-derived LiDAR GT.
    B=np.linalg.inv(G[:-1])@G[1:]; A=np.linalg.inv(L[ids[:-1]])@L[ids[1:]]
    err=float(np.max(np.abs(B@X-X@A)))
    if err>1e-8: raise ValueError(f'GT convention failure {err}')
    P,frames=read_map(out/'colmap_map.txt',ids)
    C=np.linalg.inv(np.stack([v[2] for v in frames])); Cfile=load_poses(out/'slam_res/Twc.txt')
    if not np.allclose(C,Cfile,atol=1e-7): raise ValueError('Map pose mismatch')
    R,t,sa=align_similarity(C[:,:3,3],G[:,:3,3]); Pa=sa*P@R.T+t
    Q,valid,count=triangulate(Pa,frames,G)
    if not np.any(valid): raise ValueError('No valid triangulation')
    diag=dict(gt_handeye_max_matrix_error=err,scale_alignment=sa,gt_gauge_scale=s0,
              aligned_camera_ate_rmse_m=float(np.sqrt(np.mean(np.sum((sa*C[:,:3,3]@R.T+t-G[:,:3,3])**2,axis=1)))),
              aligned_map=reproj(Pa,frames,G),retriangulated_map=reproj(Q,frames,G,valid),
              valid_points=int(valid.sum()),total_points=len(P),invalid_linked_observations=int(count[~valid].sum()))
    Cs=C.copy();Cs[:,:3,3]*=sa;diag['original_map']=reproj(sa*P,frames,Cs)
    dest=out/'gt_oracle'; dest.mkdir(exist_ok=False)
    np.savetxt(dest/'gt_lidar.txt',L[:,:3].reshape(-1,12),fmt='%.17g')
    Gs=G.copy();Gs[:,:3,3]/=s0;np.savetxt(dest/'gt_camera.txt',Gs[:,:3].reshape(-1,12),fmt='%.17g')
    write_map(dest/'aligned_map.txt',Pa,frames,G,s0)
    write_map(dest/'retriangulated_map.txt',Q,frames,G,s0,valid)
    # Original SfM map must use its own similarity scale. GT-camera maps use s0.
    for name,mapfile,camera,scale in [('O1','/work/colmap_map.txt','slam_res/Twc.txt',sa),('O2','/work/gt_oracle/aligned_map.txt','gt_oracle/gt_camera.txt',s0),('O3','/work/gt_oracle/retriangulated_map.txt','gt_oracle/gt_camera.txt',s0)]:
        if scale<=1: raise ValueError('Scale lower bound may be nonpositive')
        write_sim(dest/f'{name}_gt.txt',X,scale);write_sim(dest/f'{name}_previous.txt',Xf,scale)
        text=cfg
        for k,v in [('File',mapfile),('VOFile',camera),('LOFile','gt_oracle/gt_lidar.txt'),('init_sim3',f'gt_oracle/{name}_gt.txt'),('gt_sim3',f'gt_oracle/{name}_previous.txt'),('ResFile',f'gt_oracle/{name}_final.txt'),('cacheFile',f'/work/gt_oracle/{name}_cache.txt')]: text=field(text,k,v)
        (dest/f'{name}.yml').write_text(text)
        if name=='O3': (dest/'O3_optimize.yml').write_text(field(text,'audit_only','false'))
    diag.update(cases={'O1':'GT LiDAR, original COLMAP camera/map, aligned scale','O2':'GT LiDAR/camera, globally aligned original map','O3':'GT LiDAR/camera, fixed-GT-pose ray triangulated map'},
                special_points={'x0':'GT extrinsic','gt':'previous estimated extrinsic at SAME scale (not GT)','lb/ub':'optimizer bounds; not used for inference'},
                limitations='KITTI LiDAR GT is derived from Camera0 GT and reference extrinsic; not independent. Actual 2D tracks, intrinsics, RAW64 scans, dynamic objects, timing, correspondence thresholds remain. Linear ray triangulation is not GT geometry or optimal reprojection BA. Invalid tracks unlinked only in O3; all 2D features preserved. O2 vs O3 support may differ. GT is diagnostic only.')
    (dest/'manifest.json').write_text(json.dumps(diag,indent=2,allow_nan=False)+'\n'); print(json.dumps(diag,indent=2,allow_nan=False));return diag


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);p.add_argument('--gt',required=True,type=Path);p.add_argument('--calib',type=Path);a=p.parse_args();prepare(a.out,a.gt,a.calib)
