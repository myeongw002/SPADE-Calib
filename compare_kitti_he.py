#!/usr/bin/env python3
"""Compare KITTI GLIM trajectories and Camera2 HE. Launch from SPADE-Calib."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import argparse, hashlib, json, sys, traceback, zipfile
from pathlib import Path
from dataclasses import replace, asdict
from types import SimpleNamespace as NS
import numpy as np
from scipy.spatial.transform import Rotation
root=Path.cwd()
sys.path[:0]=[str(root/'src'),str(root/'scripts/experiments')]
if not (root/'scripts/experiments/run_scale_weighting_final.py').is_file():
    sys.exit('Run from SPADE-Calib root (feat/cmsc-multiscale-07).')
import run_scale_weighting_final as w
from run_scale_partition_sweep import find_run

def require(test,msg):
    if not test:
        raise ValueError(msg)

def read(p):
    return json.loads(p.read_text())

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):
            h.update(chunk)
    return h.hexdigest()

def path(pattern,s):
    return Path(str(pattern).format(seq=s)).expanduser().resolve()

def lidar(p,t):
    a=np.loadtxt(p,ndmin=2)
    n=len(a)
    require(a.shape==(n,8) and 10<n<=len(t) and np.isfinite(a).all(),f'Invalid TUM {p}')
    require(np.max(abs(np.linalg.norm(a[:,4:],axis=1)-1))<.01 and np.all(np.diff(a[:,0])>0),f'Pose order/quaternions: {p}')
    clocks={'0.1s':np.arange(n)*.1,'KITTI':t[:n]}
    clock=next((k for k,x in clocks.items() if np.allclose(a[:,0],1+x,atol=.0001,rtol=0)),None)
    require(clock,f'{p}: frame 0 and contiguous rows expected (1s offset, 10Hz or times.txt)')
    T=np.tile(np.eye(4),(n,1,1))
    T[:,:3,:3]=Rotation.from_quat(a[:,4:]).as_matrix()
    T[:,:3,3]=a[:,1:4]
    return T,clock

def inputs(a,s):
    arc=path(a.archive,s)/f'segment{s}_trial1'
    cfg=read(arc/'config.json') if (arc/'config.json').exists() else {}
    require(int(cfg.get('camera_index',2))==2 and int(cfg.get('glim_first_frame',0))==0,'Require Camera 2, first frame 0')
    seq=a.kitti/'data_odometry_calib/sequences'/s
    tm=seq/'times.txt';cal=seq/'calib.txt';gt=a.kitti/'data_odometry_poses/poses'/f'{s}.txt'
    t=np.loadtxt(tm)
    require(t.ndim==1 and np.all(np.diff(t)>0),'Invalid times.txt')
    model=a.sfm or cfg.get('sfm') or '~/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0'
    images=w.resolve_colmap_images(path(model,s))
    files={'64':path(a.g64 or cfg.get('glim') or '~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt',s)}
    if not a.only64:
        prev=Path(cfg.get('previous_archive') or 'outputs/handeye/'+s+'/segment'+s+'_trial1')
        if not a.g16 and not (prev/'config.json').is_file() and not cfg.get('previous_archive'):
            try:prev=find_run(Path('outputs'),s)
            except ValueError:pass
        old=read(prev/'config.json') if not a.g16 and (prev/'config.json').exists() else {}
        require(int(old.get('glim_first_frame',0))==0,'16ch first frame must be 0')
        files['16']=path(a.g16 or old.get('glim') or '~/PROJECT/glim/result_kitti{seq}_16/odom_lidar.txt',s)
    L={};clocks={};hashes={}
    for k,p in files.items():
        print(f'[{s}] {k}ch {p}',flush=True)
        L[k],clocks[k]=lidar(p,t)
        hashes[k]=sha(p)
        meta=p.parent/'batch.json'
        if meta.is_file():
            m=read(meta)
            require(m['checksums'][p.name]==hashes[k] and Path(m['signature']['input']['path']).parent.name==s,'Batch metadata mismatch')
    require(len(set(hashes.values()))==len(files),'Identical GLIM inputs; verify 16/64 paths')
    require(len(set(clocks.values()))==1 or a.allow_clock_difference,'Different GLIM clocks. Use matching inputs or --allow-clock-difference')
    poses=np.loadtxt(gt,ndmin=2)
    require(poses.shape==(len(t),12) and np.isfinite(poses).all(),'GT and times.txt mismatch')
    G=np.tile(np.eye(4),(len(t),1,1));G[:,:3]=poses.reshape(-1,3,4)
    L['GT']=G@w.kitti_gt_camera_lidar(cal,0)
    L['GT'][:,:3,:3]=Rotation.from_matrix(L['GT'][:,:3,:3]).as_matrix()
    xgt=w.kitti_gt_camera_lidar(cal,2)
    for key,value in L.items():
        if len(t)-len(value)>15:
            print(f'WARNING: {key} lacks {len(t)-len(value)} trailing frames. Check input coverage.')
    shortest=min(files,key=lambda k:len(L[k]))
    sample=w.load_kitti_trajectory_data(files[shortest],images,tm,glim_first_frame=0)
    ids=np.array([w.frame_id_from_name(x) for x in sample.image_names],int)
    require(len(ids)>a.lag and np.all(np.diff(ids)>0) and ids[-1]<min(map(len,L.values())),'Invalid intersection')
    samples={k:replace(sample,lidar_R_world=T[ids,:3,:3],lidar_t_world_m=T[ids,:3,3]) for k,T in L.items()}
    pairs={k:w.build_frame_lag_pairs(v,a.lag) for k,v in samples.items()}
    require(all(np.array_equal(v.indices,pairs['GT'].indices) for v in pairs.values()),'Pair mismatch')
    ss=w.ScaleSegmentationSettings(**cfg.get('settings',{}))
    he=arc/'initial_handeye.json'
    hs=w.HandEyeSettings(**(read(he)['handeye']['settings'] if he.exists() else {}))
    meta=dict(sequence=s,images=str(images),glim={k:str(v) for k,v in files.items()},clocks=clocks,
              sha256={**hashes,'images':sha(images),'calib':sha(cal),'times':sha(tm),'gt':sha(gt)},
              counts={k:len(v) for k,v in L.items()},frame_ids=ids.tolist(),settings=asdict(ss),he=asdict(hs),
              lag=a.lag,threshold_pct=w.TAU,width=w.WIDTH,stride=w.STRIDE,oracle='GT uses known Camera0 <- LiDAR')
    print(f'[{s}] Camera2 {images}, matched {len(ids)}, pairs {len(ids)-a.lag}, clocks {clocks}, counts {meta["counts"]}',flush=True)
    return NS(s=s,ids=ids,samples=samples,pairs=pairs,ss=ss,hs=hs,xgt=xgt,meta=meta,arc=arc)

def ate(est,gt):
    x=est-est.mean(0);y=gt-gt.mean(0)
    u,_,vt=np.linalg.svd(x.T@y)
    R=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    return float(np.sqrt(np.mean(np.sum((x@R-y)**2,axis=1))))

def errors(p,g):
    t=np.linalg.norm(p.ta,axis=1);d=np.linalg.norm(g.ta,axis=1)
    ok=(t>=.1)&(d>=.1)
    ang=np.full(len(t),np.nan)
    ang[ok]=np.degrees(np.arctan2(np.linalg.norm(np.cross(p.ta[ok],g.ta[ok]),axis=1),
                                   np.sum(p.ta[ok]*g.ta[ok],axis=1)))
    return dict(rpe_t_m=np.linalg.norm(p.ta-g.ta,axis=1),
        rpe_r_deg=np.degrees(Rotation.from_matrix(g.Ra.transpose(0,2,1)@p.Ra).magnitude()),
        direction_deg=ang,length_signed_m=t-d)

def metrics(e,mask):
    row={'pairs':int(mask.sum())}
    for key,v in e.items():
        x=v[mask & np.isfinite(v)]
        row[key+'_n']=len(x)
        if len(x):
            row[key+'_rmse']=float(np.sqrt(np.mean(x*x)))
            row[key+'_abs_p95']=float(np.percentile(abs(x),95))
            if key=='length_signed_m':row['length_bias_m']=float(x.mean())
    return row

def native(d,k):
    p=d.pairs[k]
    init=w.fit_full_trajectory(d.samples[k],d.hs)
    X=np.array(init.to_dict()['T_camera_lidar'])
    part,_=w.adaptive_partition(p,len(d.ids),X,d.ss)
    ev=w.estimate_pair_scales(p,X,d.ss)
    base=w.fit_segmented_motion_pairs(p,part,X,d.hs,segmentation_settings=d.ss)
    groups=part.groups(p)
    mask=ev.valid & (groups>=0)
    require(np.array_equal(base.pair_mask,mask),'BASE masks differ')
    he=w.estimate_pair_scales(p,base.T_camera_lidar,d.ss)
    dist=np.linalg.norm(p.tb,axis=1)
    target=np.sum(p.tb*he.target_m,axis=1)/np.maximum(dist,1e-15)
    windows=w.windows(part,p,mask,dist,target,w.WIDTH,w.STRIDE)
    hard,_=w.reject(part,p,mask,windows,w.TAU)
    counts=np.bincount(groups[hard],minlength=part.count)
    hard &= np.isin(groups,np.flatnonzero(counts>=d.ss.min_pairs))
    return NS(X=X,init=init,base=base,part=part,mask=mask,hard=hard,groups=groups)

def score(d,k,mode,arm,X,scales,nr,nt):
    e=w.evaluate_camera_lidar(X,d.xgt)
    return dict(sequence=d.s,source=k,protocol=mode,arm=arm,
                t_error_m=e['translation_error_total_m'],r_error_deg=e['rotation_error_total_deg'],
                **dict(zip(('tx_m','ty_m','tz_m'),e['translation_error_vector_camera_m'])),
                n_rot=int(nr),n_trans=int(nt),active_scales=int(np.isfinite(scales).sum()),
                scales=json.dumps([float(x) if np.isfinite(x) else None for x in scales]),
                T_camera_lidar=json.dumps(X.tolist()))

def run(d,out):
    out.mkdir()
    w.dump(out/'inputs.json',d.meta)
    segment_errors=[];he=[];traj=[];segs=[];pairrows=[];rpes=[];fail=[]
    def record(k,mode,arm,x,sc,nr,nt):
        row=score(d,k,mode,arm,x,sc,nr,nt)
        he.append(row)
        print(f"{d.s} {k:>2} {mode:>9} {arm:>12}  {row['t_error_m']:.5f} m  {row['r_error_deg']:.5f} deg",flush=True)
    g=d.pairs['GT'];i,j=g.indices.T
    err={}
    for k,p in d.pairs.items():
        if k=='GT':continue
        err[k]=errors(p,g)
        traj.append(dict(sequence=d.s,source=k,ate_se3_m=ate(d.samples[k].lidar_t_world_m,d.samples['GT'].lidar_t_world_m),
                         **metrics(err[k],np.ones(p.count,bool))))
        for h in range(p.count):
            rpes.append(dict(source=k,frame_i=d.ids[i[h]],frame_j=d.ids[j[h]],
                             **{n:v[h] for n,v in err[k].items()}))
    w.csv_write(out/'pair_errors.csv',rpes)
    w.csv_write(out/'trajectory.csv',traj)
    fits={}
    for k in d.pairs:
        try:
            f=native(d,k);fits[k]=f
            record(k,'native','GLOBAL_INIT',f.X,[f.init.sfm_scale_to_metric],f.init.pairs.count,f.init.pairs.count)
            record(k,'native','BASE',f.base.T_camera_lidar,f.base.scales,f.mask.sum(),f.mask.sum())
        except Exception as exc:
            fail.append(f'{k} native: {exc}');traceback.print_exc()
    one=w.ScalePartition((0,len(d.ids)))
    for ref,f in fits.items():
        mode='fixed_'+ref
        if ref=='GT':mode='native_GT'
        part=f.part
        for h,(l,r) in enumerate(part.intervals):
            segs.append(dict(sequence=d.s,reference=ref,segment=h,first_frame=d.ids[l],last_frame=d.ids[r-1],
                             matched=r-l,base_scale=f.base.scales[h],base_n=int(((f.groups==h)&f.mask).sum()),
                             hard_n=int(((f.groups==h)&f.hard).sum())))
        for h in range(g.count):
            pairrows.append(dict(reference=ref,frame_i=d.ids[i[h]],frame_j=d.ids[j[h]],segment=f.groups[h],
                                 base=int(f.mask[h]),hard_t=int(f.hard[h])))
        for k,p in d.pairs.items():
            if ref=='GT' and k!='GT':continue
            if k!='GT':
                for seg in [-1,*range(part.count)]:
                    for flag,mask in [('BASE',f.mask),('HARD_T',f.hard)]:
                        m=mask if seg==-1 else mask&(f.groups==seg)
                        r=dict(sequence=d.s,source=k,reference=ref,segment=seg,mask=flag,**metrics(err[k],m))
                        segment_errors.append(r)
            ev=w.estimate_pair_scales(p,f.X,d.ss)
            for arm,partition,wt in [('GLOBAL',one,f.mask),('MULTI',part,f.mask),
                                     ('GLOBAL_HARD',one,f.hard),('HARD_T',part,f.hard)]:
                try:
                    fit,wr,used,_,_=w.model(p,partition,f.mask,f.mask,wt,f.X,ev,d.ss,d.hs)
                    require(np.array_equal(wr>0,f.mask) and np.array_equal(used>0,wt),'Solver changed mask')
                    record(k,mode,arm,fit.T_camera_lidar,fit.scales,wr.sum(),used.sum())
                    if k==ref and arm=='HARD_T':
                        record(k,'native',arm,fit.T_camera_lidar,fit.scales,wr.sum(),used.sum())
                except Exception as exc:
                    fail.append(f'{k} {mode} {arm}: {exc}')
    for name,rows in [('he',he),('segments',segs),('masks',pairrows),('segment_errors',segment_errors)]:
        w.csv_write(out/(name+'.csv'),rows)
    if fail:(out/'failures.txt').write_text('\n'.join(fail))
    return he,traj,fail

def deltas(rows):
    by={(r['sequence'],r['source'],r['protocol'],r['arm']):r for r in rows}
    out=[]
    for (seq,k,mode,arm),single in by.items():
        if arm not in ('GLOBAL','GLOBAL_HARD'):
            continue
        other='MULTI' if arm=='GLOBAL' else 'HARD_T'
        multi=by.get((seq,k,mode,other))
        if multi is None:
            continue
        require(all(single[m]==multi[m] for m in ('n_rot','n_trans')),'Unpaired comparison')
        row=dict(sequence=seq,source=k,protocol=mode,global_arm=arm,multi_arm=other,
                 n_rot=single['n_rot'],n_trans=single['n_trans'],K=multi['active_scales'])
        for m in ('t_error_m','r_error_deg'):
            row['single_'+m]=single[m]
            row['multi_'+m]=multi[m]
            row['reduction_'+m]=single[m]-multi[m]
        out.append(row)
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seq',nargs='+',default=['07','09','10'])
    parser.add_argument('--archive',default='outputs/scale_glim64_all')
    parser.add_argument('--kitti',type=Path,default=Path('/media/myungw00/256GB_SSD/kitti'))
    for opt in ['sfm','g16','g64']:
        parser.add_argument('--'+opt,help='Input path, use {seq} for each sequence')
    parser.add_argument('--only64',action='store_true',help='Compare GLIM64 and GT only')
    parser.add_argument('--allow-clock-difference',action='store_true')
    parser.add_argument('--lag',type=int,default=10)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--out',type=Path)
    a=parser.parse_args()
    a.kitti=a.kitti.expanduser().resolve()
    seq=list(dict.fromkeys(f'{int(s):02d}' for s in a.seq))
    require(all(0<=int(s)<=10 for s in seq),'KITTI GT requires 00 through 10')
    if len(seq)>1:
        for p in (a.sfm,a.g16,a.g64):
            require(not p or '{seq}' in p,'Provide {seq} in multi-sequence paths')
    require(not (a.only64 and a.g16),'Remove --g16 or --only64')
    if a.out is None:
        from datetime import datetime
        a.out=Path('outputs')/datetime.now().strftime('he_compare_%Y%m%d_%H%M%S')
    a.out=a.out.expanduser().resolve()
    if not a.dry_run:
        require(not a.out.with_name(a.out.name+'.zip').exists(),'Output ZIP exists; choose new --out')
        a.out.mkdir(exist_ok=False,parents=True)
        w.dump(a.out/'run.json',dict(command=sys.argv,solver_sha256=sha(Path(w.__file__)),script_sha256=sha(Path(__file__))))
    H=[];T=[];failed=[]
    for s in seq:
        try:
            d=inputs(a,s)
            if not a.dry_run:
                he,traj,issues=run(d,a.out/s)
                H+=he;T+=traj
                failed.extend(f'{s} {v}' for v in issues)
        except Exception as exc:
            failed.append(f'{s}: {exc}')
            traceback.print_exc()
    if not a.dry_run:
        w.csv_write(a.out/'he.csv',H)
        w.csv_write(a.out/'trajectory.csv',T)
        w.csv_write(a.out/'scale_comparison.csv',deltas(H))
        if failed:(a.out/'failures.txt').write_text('\n'.join(failed))
        bundle=a.out.with_name(a.out.name+'.zip')
        with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(a.out.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(a.out))
        print('Results:',bundle)
    if failed:sys.exit('\n'.join(failed))

if __name__=='__main__':
    main()
