#!/usr/bin/env python3
"""Prepare COLMAP + GLIM + frozen HARD_T for the author's global objective.
Reads standard COLMAP binary sparse model; no GT during preparation or fitting.
Only evaluate subcommand reads KITTI Tr. Original files remain untouched.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import struct
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

MODELS={0:('SIMPLE_PINHOLE',3),1:('PINHOLE',4),2:('SIMPLE_RADIAL',4),3:('RADIAL',5),4:('OPENCV',8),5:('OPENCV_FISHEYE',8),6:('FULL_OPENCV',12),7:('FOV',5),8:('SIMPLE_RADIAL_FISHEYE',4),9:('RADIAL_FISHEYE',5),10:('THIN_PRISM_FISHEYE',12)}
OBS=np.dtype([('xy','<f8',(2,)),('pid','<i8')])
TRACK=np.dtype([('image','<i4'),('index','<i4')])

def unpack(f,fmt):
    st=struct.Struct('<'+fmt); b=f.read(st.size)
    if len(b)!=st.size: raise ValueError('Truncated COLMAP binary')
    return st.unpack(b)

def end(f):
    if f.read(1): raise ValueError('Unexpected trailing bytes in COLMAP file')

def read_array(f,dtype,n):
    v=np.fromfile(f,dtype=dtype,count=n)
    if len(v)!=n: raise ValueError('Truncated COLMAP array')
    return v

def cameras(path):
    out={}
    with path.open('rb') as f:
        n,=unpack(f,'Q')
        for _ in range(n):
            cid,mid,w,h=unpack(f,'iiQQ')
            if mid not in MODELS: raise ValueError(f'Unsupported COLMAP camera model id {mid}')
            name,d=MODELS[mid]; p=np.array(unpack(f,'d'*d))
            if cid in out: raise ValueError('Duplicate camera id')
            if name=='SIMPLE_PINHOLE': fx=fy=p[0];cx,cy=p[1:3]
            elif name=='PINHOLE': fx,fy,cx,cy=p
            elif name in ('SIMPLE_RADIAL','RADIAL') and np.max(np.abs(p[3:]))<1e-10:
                fx=fy=p[0];cx,cy=p[1:3]
            elif name in ('OPENCV','FULL_OPENCV') and np.max(np.abs(p[4:]))<1e-10:
                fx,fy,cx,cy=p[:4]
            else: raise ValueError(f'{name}: non-pinhole projection; undistorted model required, refusing to silently ignore distortion')
            k=np.array([fx,fy,cx,cy,w,h],float)
            if not np.isfinite(k).all() or min(fx,fy,w,h)<=0: raise ValueError('Invalid camera')
            out[cid]=k
        end(f)
    return out

def images(path):
    out=[]; ids=set(); frames=set()
    with path.open('rb') as f:
        n,=unpack(f,'Q')
        for _ in range(n):
            iid,*v=unpack(f,'i7di'); q=np.array(v[:4]); t=np.array(v[4:7]); cid=v[7]
            name=bytearray()
            while True:
                b=f.read(1)
                if not b or len(name)>4096: raise ValueError('Invalid image filename')
                if b==b'\0':break
                name.extend(b)
            name=name.decode(); stem=Path(name).stem
            if not stem.isdigit():raise ValueError(f'Expected KITTI numeric frame: {name}')
            frame=int(stem)
            if frame in frames or iid in ids:raise ValueError('Duplicate image/frame ID')
            ids.add(iid);frames.add(frame)
            if not np.isfinite(np.r_[q,t]).all() or abs(np.linalg.norm(q)-1)>1e-5:raise ValueError('Invalid image pose')
            R=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
            T=np.eye(4); T[:3,:3]=R;T[:3,3]=t
            num,=unpack(f,'Q'); obs=read_array(f,OBS,num)
            if not np.isfinite(obs['xy']).all() or np.any(obs['pid']<-1):raise ValueError('Invalid features')
            out.append(dict(iid=iid,frame=frame,name=name,cid=cid,tcw=T,obs=obs))
        end(f)
    return sorted(out,key=lambda x:x['frame'])

def points(path, selected):
    by_id={im['iid']:im for im in selected}
    need=set(int(p) for im in selected for p in im['obs']['pid'] if p>=0)
    out={}; seen=set(); ntrack=0
    with path.open('rb') as f:
        n,=unpack(f,'Q')
        for _ in range(n):
            pid,x,y,z,*_=unpack(f,'Q3d3Bd'); length,=unpack(f,'Q')
            track=read_array(f,TRACK,length)
            if pid not in need:continue
            if pid in out or not np.isfinite([x,y,z]).all():raise ValueError('Invalid point ID/coordinates')
            out[pid]=(x,y,z)
            for iid,idx in zip(track['image'],track['index']):
                im=by_id.get(int(iid))
                if im is None:continue
                idx=int(idx)
                if idx<0 or idx>=len(im['obs']) or im['obs']['pid'][idx]!=pid or (int(iid),idx) in seen:
                    raise ValueError('Inconsistent COLMAP track/image observation')
                seen.add((int(iid),idx));ntrack+=1
        end(f)
    if need!=set(out) or ntrack!=sum(int(np.sum(im['obs']['pid']>=0)) for im in selected):
        raise ValueError('Missing COLMAP point or track observation')
    return out,ntrack

def deduplicate_observations(selected, pts, cam):
    """After verifying ORIGINAL track indices, export one feature per image/point.

    Choose lowest pinhole reprojection error, breaking ties by original index.
    Drop only duplicate linked features, preserving unlinked features and order.
    Original COLMAP files and pose/point coordinates are never changed.
    """
    removed=0; affected=0; groups=0; behind=0
    for im in selected:
        obs=im['obs']; linked=np.flatnonzero(obs['pid']>=0)
        if not len(linked):continue
        ids=obs['pid'][linked]; unique,counts=np.unique(ids,return_counts=True)
        dup=unique[counts>1]
        if not len(dup):continue
        affected+=1; groups+=len(dup)
        keep=np.ones(len(obs),bool)
        fx,fy,cx,cy,_,_=cam[im['cid']]; T=im['tcw']
        for pid in dup:
            idx=linked[ids==pid]
            pc=T[:3,:3]@np.asarray(pts[int(pid)])+T[:3,3]
            if not np.isfinite(pc).all() or pc[2]<=1e-12:
                # No valid projection: cannot rank by reprojection error.
                # Deterministic original-index fallback; count for audit.
                best=idx[0];behind+=1
            else:
                uv=np.array([fx*pc[0]/pc[2]+cx,fy*pc[1]/pc[2]+cy])
                err=np.sum((obs['xy'][idx]-uv)**2,axis=1)
                best=idx[np.argmin(err)]
            keep[idx]=False;keep[best]=True
        removed+=int((~keep).sum());im['obs']=obs[keep]
    return dict(duplicate_groups=int(groups),affected_images=int(affected),
                removed_observations=int(removed),invalid_projection_fallback_groups=int(behind))


def read_glim(path):
    v=np.loadtxt(path,ndmin=2)
    if v.shape[1]!=8 or not np.isfinite(v).all() or np.any(np.diff(v[:,0])<=0) or np.any(np.linalg.norm(v[:,4:8],axis=1)<1e-10):
        raise ValueError('Expected GLIM TUM timestamp xyz qxyzw')
    T=np.repeat(np.eye(4)[None],len(v),axis=0);T[:,:3,:3]=Rotation.from_quat(v[:,4:8]).as_matrix();T[:,:3,3]=v[:,1:4]
    return T

def rigid(X):
    X=np.asarray(X,float)
    if X.shape!=(4,4) or not np.isfinite(X).all() or not np.allclose(X[3],[0,0,0,1]) or not np.allclose(X[:3,:3].T@X[:3,:3],np.eye(3),atol=1e-6) or abs(np.linalg.det(X[:3,:3])-1)>1e-6:raise ValueError('Nonrigid initializer')
    return X

def sim3(p):
    v=np.loadtxt(p).reshape(-1)
    if len(v)!=13 or not np.isfinite(v).all() or v[-1]<=0:raise ValueError(f'Invalid Sim3 {p}')
    X=np.eye(4);X[:3]=v[:12].reshape(3,4);return rigid(X),float(v[-1])

def write_sim3(path,X,s):np.savetxt(path,np.r_[X[:3].ravel(),s][None],fmt='%.17g')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(path,data):Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def set_field(s,key,val):
    s,n=re.subn(r'(?m)^(\s*'+re.escape(key)+r':\s*).*$' ,lambda m:m.group(1)+str(val),s)
    if n!=1:raise ValueError(f'Config field {key}: {n} occurrences')
    return s

def prepare(a):
    source=a.source.resolve();arc=a.archive.resolve();out=a.out.resolve();kitti=a.kitti.resolve()
    if out.exists():raise FileExistsError(out)
    cfg=json.loads((arc/'config.json').read_text());arch=json.loads((arc/'segmented_handeye.json').read_text())['fit']
    if int(cfg.get('camera_index',2))!=2 or int(cfg['lag'])!=10:raise ValueError('Expected archived Camera2 KITTI07 lag10')
    if int(cfg.get('glim_first_frame',0))!=0:raise ValueError('This adapter requires full GLIM starting at raw frame 0')
    model=Path(cfg['sfm']); model=model.parent if model.is_file() else model
    if not all((model/x).is_file() for x in ('cameras.bin','images.bin','points3D.bin')):
        # Reuse repository path resolver if archive points to a higher-level folder.
        from spade_calib.io.colmap import resolve_colmap_images
        model=Path(resolve_colmap_images(Path(cfg['sfm']))).parent
    model=model.resolve()
    cam=cameras(model/'cameras.bin'); allims=images(model/'images.bin'); L=read_glim(Path(cfg['glim']))
    seq=kitti/'data_odometry_calib/sequences/07'; times=np.loadtxt(seq/'times.txt'); scans=kitti/'data_odometry_velodyne/sequences/07/velodyne'
    if len(times)!=1101 or not 15<=len(L)<=len(times):raise ValueError(f'Invalid GLIM/TIMES coverage: {len(L)}, {len(times)}')
    if sorted(x.name for x in scans.iterdir() if x.is_file())!=[f'{i:06d}.bin' for i in range(len(times))]:raise ValueError('Expected full raw64 scan directory, no extra files')
    sizes=np.array([(scans/f'{i:06d}.bin').stat().st_size for i in range(len(times))]);
    if np.any(sizes<=0) or np.any(sizes%16) or np.median(sizes/16)<60000:raise ValueError('Expected RAW64 XYZI scans')
    names=[n for seg in arch['segments'] for n in seg['image_names']]
    ids=[int(Path(n).stem) for n in names]; archived_ids=set(ids); selected=[im for im in allims if im['frame'] in archived_ids]
    if [im['frame'] for im in selected]!=ids or len(ids)<5:raise ValueError('Archive and COLMAP registered frame membership mismatch')
    if a.frames=='common':
        raw=(source/'FrameId.yml').read_text(); m=re.search(r'mnFrameId:\s*\[(.*?)\]',raw,re.S)
        if m is None:raise ValueError('Expected OpenCV FrameId.yml vector')
        common=set(map(int,re.findall(r'\d+',m.group(1))));selected=[im for im in selected if im['frame'] in common]
    ids=np.array([im['frame'] for im in selected],int)
    if len(ids)<15 or np.any(np.diff(ids)<=0) or ids.min()<0 or ids.max()>=len(L):raise ValueError('Invalid selected frames')
    K=cam[selected[0]['cid']]
    if any(not np.allclose(cam[im['cid']],K,rtol=0,atol=1e-8) for im in selected):raise ValueError('Author cross-view projection requires shared camera intrinsics')
    h=json.loads(a.hard_summary.read_text()); arms=[v for ss in h['sequences'] if str(ss['sequence']).zfill(2)=='07' for v in ss['arms'] if v['arm']=='HARD_T' and v['status']=='ok']
    if len(arms)!=1:raise ValueError('Expected one successful HARD_T result')
    X=rigid(arms[0]['T_camera_lidar']); _,sref=sim3(source/'calib_res/he_rb_calib_07.txt')
    C=np.linalg.inv(np.stack([im['tcw'] for im in selected])); A=np.linalg.inv(L[ids[:-10]])@L[ids[10:]]; B=np.linalg.inv(C[:-10])@C[10:]
    tb=B[:,:3,3]; target=A[:,:3,3]@X[:3,:3].T-np.einsum('nij,j->ni',B[:,:3,:3]-np.eye(3),X[:3,3])
    den=float(np.sum(tb*tb)); s=float(np.sum(tb*target)/den) if den>1e-12 else np.nan
    if not np.isfinite(s) or s<=0:raise ValueError('Invalid GT-free single-scale initialization')
    # Reparameterize the SfM gauge so identical +/-1 NOMAD offsets have the same relative scale span as baseline.
    gauge=s/sref
    print(f'Frames {len(ids)}; native global scale {s:.9g}; gauge multiplier {gauge:.9g}; NOMAD scale {sref:.9g}',flush=True)
    pts,nobs_original=points(model/'points3D.bin',selected)
    dedup=deduplicate_observations(selected,pts,cam)
    nobs=nobs_original-dedup['removed_observations']
    if nobs!=sum(int(np.sum(im['obs']['pid']>=0)) for im in selected):raise RuntimeError('Deduplication count mismatch')
    print(f'Observation deduplication: {dedup}',flush=True)
    dense={pid:i for i,pid in enumerate(pts)}
    out.mkdir(parents=True); (out/'config').mkdir(); (out/'logs').mkdir(); (out/'calib_res').mkdir(); (out/'slam_res').mkdir(); (out/'cache').mkdir()
    with (out/'colmap_map.txt').open('w') as f:
        f.write(f'COLMAP_IBA_V1 {len(pts)} {len(ids)}\n'); np.savetxt(f,np.asarray(list(pts.values()))*gauge,fmt='%.17g')
        for im in selected:
            obs=im['obs']; T=im['tcw'].copy();T[:3,3]*=gauge
            f.write(f"{im['frame']} "+' '.join(f'{x:.17g}' for x in K)+f' {len(obs)}\n')
            np.savetxt(f,T[:3].reshape(1,12),fmt='%.17g')
            p=np.array([dense[int(pid)] if pid>=0 else -1 for pid in obs['pid']],dtype=np.int64)
            np.savetxt(f,np.c_[obs['xy'],p],fmt=['%.17g','%.17g','%d'])
    C[:,:3,3]*=gauge
    np.savetxt(out/'slam_res/Twc.txt',C[:,:3].reshape(-1,12),fmt='%.17g')
    np.savetxt(out/'slam_res/glim_07.txt',L[:,:3].reshape(-1,12),fmt='%.17g')
    (out/'FrameId.yml').write_text('mnFrameId: ['+', '.join(map(str,ids))+']\n')
    write_sim3(out/'calib_res/init.txt',X,sref);write_sim3(out/'calib_res/diagnostic_placeholder.txt',X,sref)
    glob=(source/'config/global.yml').read_text()
    for key,val in [('BaseDir','/work/'),('PointCloudDir','/scans/'),('VOFile','slam_res/Twc.txt'),('LOFile','slam_res/glim_07.txt'),('VOIdFile','FrameId.yml'),('ResFile','calib_res/final.txt'),('init_sim3','calib_res/init.txt'),('gt_sim3','calib_res/diagnostic_placeholder.txt'),('cacheFile','/work/cache/nomad.txt')]:glob=set_field(glob,key,val)
    glob,n=re.subn(r'(?ms)^orb:\s*\n.*?(?=^runtime:)', 'colmap:\n  File: /work/colmap_map.txt\n\n',glob)
    if n!=1:raise ValueError('Unexpected original config layout')
    if sref<=1:raise ValueError('Scale range may contain nonpositive values')
    (out/'config/global.yml').write_text(glob);(out/'config/audit.yml').write_text(glob+'\n  audit_only: true\n')
    inputs=[arc/'config.json',arc/'segmented_handeye.json',a.hard_summary,Path(cfg['glim']),model/'images.bin',model/'cameras.bin',model/'points3D.bin',source/'config/global.yml',source/'calib_res/he_rb_calib_07.txt']
    dump(out/'manifest.json',dict(sequence='07',camera_index=2,frame_set=a.frames,frame_ids=ids.tolist(),registered=len(ids),points=len(pts),observations=nobs,original_observations=nobs_original,deduplication=dedup,K=K.tolist(),native_scale=s,gauge_multiplier=gauge,scale_init=sref,T_camera_lidar=X.tolist(),scans=str(scans),calib=str(seq/'calib.txt'),hashes={str(p.resolve()):sha(p) for p in inputs},notes='HARD_T frozen Camera2; COLMAP SfM gauge normalized to baseline ORB scale; GLIM16 poses and RAW64 geometry; track covisibility >=15 or best fallback; GT not read during preparation. Diagnostic GT file duplicates initializer. Same author runtime settings.'))
    print(f'Prepared {out}: {len(pts)} landmarks, {nobs} tracked observations',flush=True)

def evaluate(a):
    out=a.out.resolve();m=json.loads((out/'manifest.json').read_text()); tables={}
    for line in Path(m['calib']).read_text().splitlines():
        k,_,v=line.partition(':')
        if k in ('P0','P2','Tr'):tables[k]=np.array(v.split(),float).reshape(3,4)
    G=np.eye(4);G[:3]=tables['Tr'];G[:3,3]+=np.linalg.solve(tables['P2'][:,:3],tables['P2'][:,3])-np.linalg.solve(tables['P0'][:,:3],tables['P0'][:,3])
    rows=[]
    for name in ('init','final'):
        f=out/f'calib_res/{name}.txt'
        if not f.is_file():continue
        X,s=sim3(f);e=X[:3,3]-G[:3,3]
        rows.append(dict(name=name,t_error_cm=float(np.linalg.norm(e)*100),xyz_cm=(e*100).tolist(),r_error_deg=float(np.rad2deg(Rotation.from_matrix(X[:3,:3]@G[:3,:3].T).magnitude())),scale=s,native_scale=s*m['gauge_multiplier'],T_camera2_lidar=X.tolist()))
    dump(out/'evaluation.json',rows);print(json.dumps(rows,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True);q=sub.add_parser('prepare')
    for n in ('source','archive','hard-summary','kitti','out'):q.add_argument('--'+n,type=Path,required=True)
    q.add_argument('--frames',choices=['native','common'],default='native');q.set_defaults(func=prepare)
    q=sub.add_parser('evaluate');q.add_argument('--out',type=Path,required=True);q.set_defaults(func=evaluate)
    a=p.parse_args();a.func(a)
if __name__=='__main__':main()

