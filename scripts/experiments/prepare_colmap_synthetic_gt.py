#!/usr/bin/env python3
"""Noise-free synthetic audit of the existing jammy-colmap IBA executable.
Requires NumPy/SciPy, no KITTI measurements or GT files. Reuses user's audit.yml.
The Python reference checks exported float32 scan/keypoint quantization and
nearest-neighbor correspondences; it is NOT a run of the C++ executable.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree


def rigid(R, t):
    T = np.eye(4); T[:3,:3] = R; T[:3,3] = t
    return T


def transform(T, p):
    return p @ T[:3,:3].T + T[:3,3]


def project(p, K):
    return p[:,:2] / p[:,2,None] * K[:2] + K[2:4]


def inside(p, uv, K):
    return (p[:,2] > 0) & np.all(uv >= 0, axis=1) & np.all(uv < K[4:6], axis=1)


def field(text, key, value):
    text,n = re.subn(r'(?m)^([ \t]*'+re.escape(key)+r':[ \t]*).*$', lambda m: m[1]+str(value),text)
    if n != 1: raise ValueError(f'Expected one {key} in template, got {n}')
    return text


def sim(path, X, s):
    np.savetxt(path, np.r_[X[:3].ravel(),s][None], fmt='%.17g')


def gen(seed=20261204, planar=False):
    rng = np.random.default_rng(seed)
    # Deliberately unequal focal lengths test both projection axes.
    K = np.array([720.,690.,620.,185.,1240.,370.])
    Rcl = Rotation.from_rotvec([.018,-.012,.009]).as_matrix() @ np.array([[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]])
    X = rigid(Rcl,[.06,-.075,-.33]); s = 10.
    # Independent 3-axis excitation, modest motion to keep all points visible.
    C = np.stack([rigid(Rotation.from_euler('xyz',[.025*np.sin(.53*i),.045*np.sin(.41*i),.020*np.sin(.71*i)]).as_matrix(),
                       [.40*np.sin(.39*i),.13*np.sin(.83*i),.20*i]) for i in range(12)])
    L = C @ X
    # Points drawn in front of camera 0, then retained only if separated in all images.
    uv0 = rng.uniform([120,65],[1120,305],size=(1800,2)); z = rng.uniform(8,24,len(uv0))
    P = np.c_[(uv0-K[2:4])/K[:2]*z[:,None],z]
    if planar:
        # Explicit nonparallel planar patches, dense enough to exercise the
        # original 0.6 m neighborhood and >=5-point plane test.
        q=np.arange(-3,4)*.17; a,b=np.meshgrid(q,q); a=a.ravel();b=b.ravel()
        patches=[]
        for u,v,d,sx,sy in [(400,125,10,.2,.1),(800,125,12,-.15,.2),(400,245,14,.1,-.25),(800,245,16,-.22,-.12)]:
            center=np.array([(u-K[2])/K[0]*d,(v-K[3])/K[1]*d,d])
            patches.append(center+np.c_[a,b,sx*a+sy*b])
        patch=np.concatenate(patches)
        P=np.r_[patch,P[cKDTree(patch).query(P)[0]>.75]]
    Tcw = np.linalg.inv(C)
    pc = np.stack([transform(T,P) for T in Tcw]); uv = np.stack([project(p,K) for p in pc])
    good = np.all(np.stack([inside(p,u,K) for p,u in zip(pc,uv)]),axis=0)
    ids=[]
    for j in np.flatnonzero(good):
        if ids and np.min(np.linalg.norm(uv[:,ids,:]-uv[:,j:j+1,:],axis=2)) < 3.: continue
        ids.append(int(j))
        if len(ids)==320: break
    if len(ids)<100: raise RuntimeError('Too few distinct synthetic features')
    P=P[ids]; uv=uv[:,ids]; scans=np.stack([transform(np.linalg.inv(T),P) for T in L]).astype('<f4')
    B=np.linalg.inv(C[:-1])@C[1:]; A=np.linalg.inv(L[:-1])@L[1:]
    he=float(np.max(np.abs(B@X-X@A)))
    if he>1e-12: raise RuntimeError('GT motion convention error')
    return X,s,K,C,L,P,uv,scans,he


def reference(X,s_ratio,K,C,P,uv,scans,pixel=1.5):
    """Independent point-only equivalent for synthetic all-to-all tracks.
    Reproduces source's candidate-dependent image nearest neighbor, top-3
    covisibility ties by frame ID, 30 match gate and distance thresholds.
    Uses float32 keypoints like cv::KeyPoint, and float32 XYZ like KITTI .bin.
    """
    uv=uv.astype(np.float32).astype(float); n=len(C)
    e2=[]; e3=[]; valid2=0; total2=0; wrong=0; matched=0; frames=0
    for i in range(n):
        pc=transform(X,scans[i].astype(float)); proj=project(pc,K)
        vis=inside(pc,proj,K); ix=np.flatnonzero(vis)
        if not len(ix): continue
        dist,k=cKDTree(proj[vis]).query(uv[i]); q=np.flatnonzero(dist<=pixel); p=ix[k[q]]
        if len(q)<30: continue
        frames+=1; matched+=len(q); wrong+=int(np.sum(q!=p))
        mpc=s_ratio*transform(np.linalg.inv(C[i]),P[q]); ml=transform(np.linalg.inv(X),mpc)
        d,_=cKDTree(scans[i].astype(float)).query(ml); e3.extend(d[d<10.])
        for j in [j for j in range(n) if j!=i][:3]:
            T=np.linalg.inv(C[j])@C[i]; T[:3,3]*=s_ratio
            p1=transform(T,pc[p]); u=project(p1,K)
            # Upstream cross-view code checks image bounds but not positive depth.
            ok=np.all(u>=0,axis=1)&np.all(u<K[4:6],axis=1)
            d=np.linalg.norm(u[ok]-uv[j,q[ok]],axis=1); total2+=len(d)
            valid2+=int(np.sum(d<40.)); e2.extend(d[d<40.])
    return dict(f1_px=float(np.mean(e2)) if e2 else None,f2_point_m=float(np.mean(e3)) if e3 else None,
                matched=matched,wrong_landmark=wrong,frames=frames,edge=total2,valid=valid2,point_count=len(e3))


def prepare(template,out,scene="random"):
    cfg=template.read_text(); out=out.resolve()
    if not re.search(r'(?m)^\s*audit_only:\s*true\s*$',cfg): raise ValueError('Use existing COLMAP config/audit.yml with audit_only: true')
    X,s,K,C,L,P,uv,scans,he=gen(planar=scene=="planar")
    Y=X.copy(); Y[:3,:3]=Rotation.from_euler('xyz',[.06,-.08,.05],degrees=True).as_matrix()@X[:3,:3]; Y[:3,3]+=[.018,-.010,.014]
    refs={k:reference(T,ratio,K,C,P,uv,scans) for k,T,ratio in [('GT',X,1.),('EXTRINSIC',Y,1.),('SCALE',X,1.02)]}
    g=refs['GT']
    if g['wrong_landmark'] or g['matched']!=len(C)*len(P) or g['frames']!=len(C) or g['valid']!=g['edge'] or g['f1_px']>1e-4 or g['f2_point_m']>1e-5:
        raise RuntimeError(f'GT reference failed: {g}')
    # Count likely plane-eligible neighborhoods using independent PCA (not
    # the author's FastEigen3x3_EV implementation). Rigid motion preserves
    # neighborhood geometry. This prevents a vacuous plane-path test.
    pts=scans[0].astype(float);tree=cKDTree(pts);plane_candidates=0
    for p in pts:
        d,j=tree.query(p,k=30); mask=d<.6; q=pts[j[mask]]
        if len(q)<5 or d[mask].max()<.2:continue
        _,_,vh=np.linalg.svd(q-q.mean(0),full_matrices=False)
        if np.abs((q-p)@vh[-1]).sum()/(len(q)-1)<=.01:plane_candidates+=1
    if scene=="planar" and plane_candidates<50:raise RuntimeError("Insufficient plane neighborhoods")
    # Validate every config before making output directory.
    configs={}
    for name,plane,alt,run in [('S0_point',False,'perturbed',False),('S1_plane',True,'perturbed',False),('S2_scale',True,'scale_perturbed',False),('S3_optimize',True,'gt',True)]:
        text=cfg
        fields=dict(BaseDir='/work/',PointCloudDir='/scans/',VOFile='camera.txt',LOFile='lidar.txt',VOIdFile='FrameId.yml',File='/work/map.txt',
                    ResFile=f'{name}_result.txt',init_sim3='perturbed.txt' if run else 'gt.txt',gt_sim3=f'{alt}.txt',cacheFile=f'/work/{name}_cache.txt',
                    audit_only='false' if run else 'true',use_plane=str(plane).lower(),use_cache='false',
                    num_best_covis=3,max_pixel_dist=1.5,corr_3d_2d_threshold=40.,corr_3d_3d_threshold=10.,err_weight='[1., 1.]')
        for key,val in fields.items(): text=field(text,key,val)
        configs[name]=text
    out.mkdir(parents=True,exist_ok=False); (out/'scans').mkdir();(out/'logs').mkdir()
    for i,scan in enumerate(scans): np.c_[scan,np.ones(len(scan),dtype='<f4')].astype('<f4').tofile(out/'scans'/f'{i:06d}.bin')
    Cs=C.copy();Cs[:,:3,3]/=s
    np.savetxt(out/'camera.txt',Cs[:,:3].reshape(-1,12),fmt='%.17g');np.savetxt(out/'lidar.txt',L[:,:3].reshape(-1,12),fmt='%.17g')
    (out/'FrameId.yml').write_text('mnFrameId: ['+', '.join(map(str,range(len(C))))+']\n')
    with (out/'map.txt').open('w') as f:
        f.write(f'COLMAP_IBA_V1 {len(P)} {len(C)}\n');np.savetxt(f,P/s,fmt='%.17g')
        for i,T in enumerate(np.linalg.inv(Cs)):
            f.write(f'{i} '+' '.join(map(str,K))+f' {len(P)}\n');np.savetxt(f,T[:3].reshape(1,12),fmt='%.17g');np.savetxt(f,np.c_[uv[i],np.arange(len(P))],fmt=['%.17g','%.17g','%d'])
    sim(out/'gt.txt',X,s);sim(out/'perturbed.txt',Y,s);sim(out/'scale_perturbed.txt',X,s*1.02)
    for k,v in configs.items(): (out/f'{k}.yml').write_text(v)
    m=dict(scene=scene,plane_candidates_first_scan=plane_candidates,seed=20261204,frames=len(C),landmarks=len(P),observations=len(C)*len(P),scale=s,gt_extrinsic=X.tolist(),perturbed_extrinsic=Y.tolist(),
           gt_handeye_max_matrix_error=he,reference=refs,expected_gt={'f1_px_max':1e-4,'f2_m_max':1e-5,'C_max':1e-6,'edge':len(C)*len(P)*3},
           note='Synthetic exact static geometry with every point visible in every frame; no occlusion simulation or sensor noise. C++ uses its ordinary nearest-neighbor matching, not injected IDs. Python point-only reference is independent, does not execute C++ or replicate its plane estimator. GT precision includes float32 serialization. S3 starts at perturbed extrinsic; run only after audit passes.')
    (out/'manifest.json').write_text(json.dumps(m,indent=2,allow_nan=False)+'\n');print(json.dumps(m,indent=2,allow_nan=False))


def report(out):
    m=json.loads((out/'manifest.json').read_text()); results=[]
    pat=r'Special Point\s+(\S+)\s*:\s*f1val:\s*([^,]+),\s*f2val:\s*([^,]+),\s*Cval:\s*([^,]+),\s*edge:\s*(\d+),\s*valid:\s*(\d+)'
    for name in ['S0_point','S1_plane','S2_scale']:
        p=out/'logs'/f'{name}.log'
        if not p.is_file(): raise FileNotFoundError(p)
        log=p.read_text(); vals={}
        for tag,f1,f2,c,e,v in re.findall(pat,log):
            vals[tag]=dict(f1_px=float(f1),f2_m=float(f2),C=float(c),edge=int(e),valid=int(v),cost=float(f1)+float(f2))
        if not {'x0','gt'}<=vals.keys(): raise ValueError(f'Missing special points: {p}')
        if 'NOMAD Start' in log: raise ValueError(f'Unexpected optimization: {p}')
        plane_counts=re.findall(r'plane:\s*(\d+),\s*point:\s*(\d+)\s*3d-2d:\s*(\d+)',log)
        x=vals['x0']; expected=m['expected_gt']; ok=all(np.isfinite(x[k]) and 0<=x[k]<=expected[lim] for k,lim in [('f1_px','f1_px_max'),('f2_m','f2_m_max'),('C','C_max')]) and x['edge']==expected['edge'] and x['valid']==x['edge']
        pc=int(plane_counts[0][0]) if plane_counts else None
        if m.get('scene')=='planar' and name!='S0_point':ok=ok and pc is not None and pc>0
        results.append(dict(case=name,gt_pass=bool(ok),actual_gt=x,gt_plane_count=pc,perturbed=vals['gt'],gt_cost_lower=bool(x['cost']<vals['gt']['cost'])))
    p=out/'S3_optimize_result.txt'
    if p.is_file():
        a=np.loadtxt(p).ravel(); T=np.array(m['gt_extrinsic']); Q=a[:12].reshape(3,4)
        results.append(dict(case='S3_optimize',t_error_cm=float(np.linalg.norm(Q[:,3]-T[:3,3])*100),r_error_deg=float(np.rad2deg(Rotation.from_matrix(Q[:,:3]@T[:3,:3].T).magnitude())),scale=float(a[12])))
    (out/'audit_report.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n');print(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('prepare');q.add_argument('--template',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--scene',choices=['random','planar'],default='random')
    q=sub.add_parser('report');q.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.cmd=='prepare':prepare(a.template,a.out,a.scene)
    else:report(a.out)
