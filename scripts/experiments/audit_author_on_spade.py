#!/usr/bin/env python3
"""KITTI07 HE crossover. Actual SPADE modules + existing author H0/H1 binaries.
Run from SPADE-Calib root. No SLAM, no Global, no GT input to either solver.
Native and common frame sets; common comparisons use identical body pairs.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, re, subprocess, sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def load_pose(path):
    x = np.loadtxt(path, ndmin=2)
    if x.shape[1] != 12 or not np.isfinite(x).all():
        raise ValueError(f'Invalid poses: {path}')
    T = np.repeat(np.eye(4)[None], len(x), axis=0)
    T[:, :3] = x.reshape(-1, 3, 4)
    R = T[:, :3, :3]
    if np.max(np.abs(R @ R.transpose(0,2,1)-np.eye(3))) > 1e-3 or np.max(np.abs(np.linalg.det(R)-1)) > 1e-3:
        raise ValueError(f'Nonrigid poses: {path}')
    T[:, :3, :3] = Rotation.from_matrix(R).as_matrix()
    return T


def inv(T):
    U = np.zeros_like(T)
    U[..., :3, :3] = np.swapaxes(T[..., :3, :3], -1, -2)
    U[..., :3, 3] = -(U[..., :3, :3] @ T[..., :3, 3, None])[..., 0]
    U[..., 3, 3] = 1
    return U


def pose(R,t):
    T = np.repeat(np.eye(4)[None], len(R), axis=0)
    T[:, :3, :3], T[:, :3, 3] = R,t
    return T


def encode(M):
    # Synthetic poses only for the upstream spatial-increment reader.
    Q = np.repeat(np.eye(4)[None], len(M)+1, axis=0)
    for k, m in enumerate(M): Q[k+1] = m @ Q[k]
    err = float(np.max(np.abs(Q[1:] @ inv(Q[:-1])-M)))
    if err > 1e-8: raise ValueError(f'Encoding error: {err}')
    return Q,err


def metrics(X,G):
    e = (X[:3,3]-G[:3,3])*100
    return dict(t_error_cm=float(np.linalg.norm(e)), r_error_deg=float(np.rad2deg(Rotation.from_matrix(X[:3,:3]@G[:3,:3].T).magnitude())), t_x_cm=float(e[0]),t_y_cm=float(e[1]),t_z_cm=float(e[2]))


def dump(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')


def csv_write(p,rows):
    if not rows: return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)


def set_field(s,k,v):
    s,n=re.subn(r'(?m)^(\s*'+re.escape(k)+r':\s*)[^\n]*$',lambda m:m[1]+str(v),s)
    if n!=1:raise ValueError(f'Expected one field {k}, found {n}')
    return s


def read_ids(p):
    import cv2
    f=cv2.FileStorage(str(p),cv2.FILE_STORAGE_READ)
    if not f.isOpened():raise ValueError(f'Cannot read {p}')
    try:
        q=f.getNode('mnFrameId'); ids=np.array([int(q.at(i).real()) for i in range(q.size())])
    finally:f.release()
    if len(ids)<5 or np.any(np.diff(ids)<=0):raise ValueError('Frame IDs not strictly increasing')
    return ids


def fit_cpp(out, key, mode, image, config, C, L, G, meta):
    d=out/'cpp'/key/mode
    for n in ('slam_res','calib_res'): (d/n).mkdir(parents=True,exist_ok=False)
    if len(C)!=len(L):raise ValueError('C/L length mismatch')
    for name,T in [('Twc.txt',C),('floam_isam_07.txt',L)]:
        np.savetxt(d/'slam_res'/name,T[:,:3].reshape(-1,12),fmt='%.17g')
    (d/'FrameId.yml').write_text('%YAML:1.0\n---\nmnFrameId: [ '+', '.join(map(str,range(len(C))))+' ]\n')
    base='/audit/'+d.relative_to(out).as_posix()+'/'
    cfg=set_field(config,'BaseDir',base)
    cfg=set_field(cfg,'regulation','false' if mode.endswith('NO_REG') else 'true')
    (d/'he.yml').write_text(cfg)
    cmd=['docker','run','--rm','--network','none','--user',f'{os.getuid()}:{os.getgid()}',
         '--mount',f'type=bind,source={out},target=/audit','--entrypoint','/opt/crossmodality/build/he_calib',image,base+'he.yml']
    with (d/'he_calib.log').open('w') as f:
        proc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    rows=[];details=[]
    for label,name in [('ORDINARY','he_calib_07'),('ROBUST','he_rb_calib_07'),('LINE_PROCESS','he_lp_calib_07')]:
        row=dict(**meta,algorithm='AUTHOR_'+mode+'_'+label,status='ok',n_pairs=len(C)-1)
        try:
            if proc.returncode:raise ValueError(f'C++ exit {proc.returncode}')
            a=np.loadtxt(d/'calib_res'/f'{name}.txt').ravel()
            if a.shape!=(13,) or not np.isfinite(a).all() or a[-1]<=0:raise ValueError('Invalid Sim3 output')
            X=np.eye(4);X[:3]=a[:12].reshape(3,4)
            if np.max(np.abs(X[:3,:3].T@X[:3,:3]-np.eye(3)))>1e-3 or abs(np.linalg.det(X[:3,:3])-1)>1e-3:raise ValueError('Invalid extrinsic rotation')
            row.update(scale=float(a[-1]),**metrics(X,G));details.append(dict(**row,T_camera_lidar=X.tolist()))
        except (ValueError,OSError) as exc:
            row.update(status='failed',error=str(exc));details.append(dict(row))
        rows.append(row)
    return rows,details


def self_test():
    rng=np.random.default_rng(42)
    M=pose(Rotation.from_rotvec(rng.normal(0,.03,(100,3))).as_matrix(),rng.normal(0,.2,(100,3)))
    Q,e=encode(M)
    np.testing.assert_allclose(Q[1:]@inv(Q[:-1]),M,atol=1e-10)
    print('Synthetic encoding check passed; max error',e)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('outputs/calibration/crossmodality07_restore'))
    p.add_argument('--archive',type=Path,default=Path('outputs/handeye/07/segment07_trial1'))
    p.add_argument('--kitti',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--h0-image',default='crossmodality-calib:jammy-restore')
    p.add_argument('--h1-image',default='crossmodality-calib:jammy-he-fd')
    p.add_argument('--skip-cpp',action='store_true')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test();return
    if not a.kitti or not a.out:p.error('--kitti and --out required')
    # Import the actual repository solver; no numerical reimplementation.
    repo=Path.cwd();sys.path.insert(0,str(repo/'src'));sys.path.insert(0,str(repo/'scripts/experiments'))
    from spade_calib.io.kitti import load_kitti_trajectory_data,read_kitti_times_ns,frame_id_from_name
    from spade_calib.io.colmap import resolve_colmap_images
    from spade_calib.selection.trajectory import MatchedTrajectories
    from spade_calib.selection.scale_segmentation import ScaleSegmentationSettings,ScalePartition,build_frame_lag_pairs,adaptive_partition,estimate_pair_scales
    from spade_calib.handeye.solver import HandEyeSettings,fit_motion_pairs,fit_full_trajectory
    from spade_calib.handeye.multiscale import fit_segmented_motion_pairs
    from spade_calib.evaluation.kitti import kitti_gt_camera_lidar
    from run_scale_weighting_final import model,profile_scores,weighted_info,TAU,WIDTH,STRIDE
    from run_scale_window_rejection import windows,reject
    from run_scale_partition_sweep import subset
    if (TAU,WIDTH,STRIDE)!=(1.,40,10):raise ValueError('Frozen HARD_T settings changed')
    src=a.source.resolve();arc=a.archive.resolve();out=a.out.resolve();kitti=a.kitti.resolve()
    cfg=json.loads((arc/'config.json').read_text());arch=json.loads((arc/'segmented_handeye.json').read_text())['fit']
    hs=HandEyeSettings(**arch['settings']);ss=ScaleSegmentationSettings(**arch['segmentation_settings'])
    if int(cfg['lag'])!=10 or int(cfg.get('camera_index',2))!=2:raise ValueError('Expected archived KITTI07 Camera2 lag10')
    times=kitti/'data_odometry_calib/sequences/07/times.txt';calib=times.with_name('calib.txt');ts=read_kitti_times_ns(times)
    if len(ts)!=1101:raise ValueError('Expected KITTI07 timestamps')
    # Read exactly the archived PyCOLMAP + GLIM source (not a metric-scaled MVS export).
    sfm=resolve_colmap_images(Path(cfg['sfm']));glim=Path(cfg['glim'])
    pc=load_kitti_trajectory_data(glim,sfm,times,glim_first_frame=int(cfg.get('glim_first_frame',0)))
    ids_pc=np.array([frame_id_from_name(n) for n in pc.image_names]);names=[n for seg in arch['segments'] for n in seg['image_names']]
    if list(pc.image_names)!=names:raise ValueError('Archive image membership mismatch')
    if np.any(np.diff(ids_pc)<=0):raise ValueError('COLMAP IDs not increasing')
    ids_orb=read_ids(src/'FrameId.yml');C=load_pose(src/'slam_res/Twc.txt');L=load_pose(src/'slam_res/floam_isam_07.txt')
    if len(C)!=len(ids_orb) or len(L)!=len(ts) or ids_orb[0]<0 or ids_orb[-1]>=len(ts):raise ValueError('ORB/FLOAM frame join invalid')
    orb=MatchedTrajectories(ts[ids_orb],tuple(f'{i:06d}.png' for i in ids_orb),L[ids_orb,:3,:3],L[ids_orb,:3,3],C[:,:3,:3],C[:,:3,3],len(ids_orb),0)
    common=np.intersect1d(ids_pc,ids_orb)
    if len(common)<100:raise ValueError('Too few common frames')
    def select(s,ids):
        ix=np.searchsorted(ids,common)
        return MatchedTrajectories(s.timestamps_ns[ix],tuple(s.image_names[i] for i in ix),s.lidar_R_world[ix],s.lidar_t_world_m[ix],s.camera_R_world_sfm[ix],s.camera_t_world_sfm[ix],len(ix),0)
    config=(src/'config/he.yml').read_text()
    for k,v in [('zero_translation','true'),('regulation','true'),('robust_kernel_size','0.15'),('regulation_weight','1.0E-3')]:
        m=re.findall(r'(?m)^\s*'+k+r':\s*([^\s#]+)',config)
        if len(m)!=1 or (m[0]!=v if v=='true' else float(m[0])!=float(v)):raise ValueError(f'Unexpected author config {k}: {m}')
    imgs={}
    if not a.skip_cpp:
        for label,tag in [('H0',a.h0_image),('H1',a.h1_image)]:imgs[label]=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',tag],text=True).strip()
    # GT used only for reporting. No GT paths mounted into C++ containers.
    Gs={0:kitti_gt_camera_lidar(calib,0),2:kitti_gt_camera_lidar(calib,2)}
    inputs=[arc/'config.json',arc/'segmented_handeye.json',Path(cfg['handeye']),glim,Path(sfm),times,calib,src/'FrameId.yml',src/'slam_res/Twc.txt',src/'slam_res/floam_isam_07.txt',src/'config/he.yml']
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'manifest.json',dict(sequence='07',source=str(src),archive=str(arc),hashes={str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs},images=imgs,settings=asdict(hs),segmentation=asdict(ss),hard_t=dict(tau_pct=TAU,width=WIDTH,stride=STRIDE),native_orb_ids=ids_orb.tolist(),native_colmap_ids=ids_pc.tolist(),common_ids=common.tolist(),notes='Native comparisons preserve respective registered frame sets; common comparisons use exact same frame endpoints but Camera0 vs Camera2 and different LiDAR resolution. Spatial diagnostic anchors both worlds to their own first pose. Body motion encoding synthetic, HE only. C++ H0/H1 use same author config except explicit no-reg. GT evaluation only. Existing SPADE archived init reused for native COLMAP; other sets fit full trajectory GT-free. Segmentation widths in matched poses, not raw frames.'))
    rows=[];details=[];pairrows=[];wrows=[]
    def flush():
        csv_write(out/'results.csv',rows);csv_write(out/'pairs.csv',pairrows);csv_write(out/'windows.csv',wrows);dump(out/'details.json',details)
    def record(meta,label,X,scales,nr,nt,diag=None):
        s=np.asarray(scales,float).ravel();row=dict(**meta,algorithm=label,status='ok',n_pairs=nr,n_translation=nt,scale=float(s[0]) if len(s)==1 and np.isfinite(s[0]) else None,**metrics(X,Gs[meta['camera']]))
        rows.append(row);details.append(dict(**row,T_camera_lidar=np.asarray(X).tolist(),scales=[float(v) if np.isfinite(v) else None for v in s],diagnostics=diag));print(meta['input'],meta['set'],meta['lag'],label,round(row['t_error_cm'],3),round(row['r_error_deg'],4),flush=True)
    def failed(meta,label,exc):
        row=dict(**meta,algorithm=label,status='failed',error=str(exc));rows.append(row);details.append(row);print(meta,label,str(exc),flush=True)
    for setname,name,S,ids,camera in [('native','COLMAP_GLIM',pc,ids_pc,2),('native','ORB_FLOAM',orb,ids_orb,0),('common','COLMAP_GLIM',select(pc,ids_pc),common,2),('common','ORB_FLOAM',select(orb,ids_orb),common,0)]:
        G=Gs[camera];stem=f'{setname}_{name}'
        # The original author formulation uses spatial motion. Anchor both independent gauges.
        if setname=='native' and not a.skip_cpp:
            CP=pose(S.camera_R_world_sfm,S.camera_t_world_sfm);LP=pose(S.lidar_R_world,S.lidar_t_world_m)
            CP=inv(CP[0])@CP;LP=inv(LP[0])@LP
            meta=dict(input=name,set=setname,camera=camera,lag=1,motion='spatial_anchored',mask='all')
            for mode in ('H0_REG','H1_REG'):
                r,d=fit_cpp(out,stem+'_spatial',mode,imgs[mode[:2]],config,CP,LP,G,meta);rows+=r;details+=d;flush()
        for lag in (1,10):
            pairs=build_frame_lag_pairs(S,lag);meta=dict(input=name,set=setname,camera=camera,lag=lag,motion='body',mask='all')
            key=stem+f'_lag{lag}'
            i,j=pairs.indices.T
            pairrows.extend(dict(input=name,set=setname,lag=lag,row=k,frame_i=int(ids[l]),frame_j=int(ids[r])) for k,(l,r) in enumerate(pairs.indices))
            try:
                fit=fit_motion_pairs(pairs,hs);d=fit.to_dict();record(meta,'SPADE_GLOBAL',np.asarray(d['T_camera_lidar']),[fit.sfm_scale_to_metric],pairs.count,pairs.count,fit.diagnostics)
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:failed(meta,'SPADE_GLOBAL',exc)
            if not a.skip_cpp:
                CP,ec=encode(pose(pairs.Rb,pairs.tb));LP,el=encode(pose(pairs.Ra,pairs.ta))
                for mode in ('H1_REG','H1_NO_REG'):
                    r,d=fit_cpp(out,key,mode,imgs['H1'],config,CP,LP,G,dict(**meta,encoding_error=max(ec,el)));rows+=r;details+=d
            flush()
            if lag!=10:continue
            try:
                native_pc=setname=='native' and name=='COLMAP_GLIM'
                if native_pc:
                    X0=np.array(json.loads(Path(cfg['handeye']).read_text())['handeye']['T_camera_lidar'])
                    part=ScalePartition(tuple([int(x['start_index']) for x in arch['segments']]+[int(arch['segments'][-1]['stop_index_exclusive'])]));candidates=[]
                else:
                    X0=np.array(fit_full_trajectory(S,hs).to_dict()['T_camera_lidar']);part,candidates=adaptive_partition(pairs,len(ids),X0,ss)
                ev=estimate_pair_scales(pairs,X0,ss);g=part.groups(pairs);base=ev.valid&(g>=0)
                fit=fit_segmented_motion_pairs(pairs,part,X0,hs,segmentation_settings=ss,pair_mask=base)
                if native_pc:
                    if np.flatnonzero(base).tolist()!=arch['selected_pair_rows']:raise ValueError('Archived pair gate replay mismatch')
                    if not np.allclose(fit.T_camera_lidar,arch['T_camera_lidar'],atol=1e-7,rtol=1e-7):raise ValueError('Archived BASE extrinsic replay mismatch')
                    if not np.allclose(fit.scales,[x['sfm_scale_to_metric'] for x in arch['segments']],atol=1e-7,rtol=1e-7):raise ValueError('Archived BASE scale replay mismatch')
                m=dict(meta,mask='within_segment_gated');record(m,'SPADE_SEGMENT',fit.T_camera_lidar,fit.scales,int(base.sum()),int(base.sum()),dict(**fit.diagnostics,boundaries=list(part.boundaries),candidates=candidates))
                gf=fit_motion_pairs(subset(pairs,base),hs);record(m,'SPADE_GLOBAL_GATED',np.array(gf.to_dict()['T_camera_lidar']),[gf.sfm_scale_to_metric],int(base.sum()),int(base.sum()),gf.diagnostics)
                he=estimate_pair_scales(pairs,fit.T_camera_lidar,ss);d=np.linalg.norm(pairs.tb,axis=1);target=np.einsum('ni,ni->n',pairs.tb,he.target_m)/np.maximum(d,1e-15)
                ws=windows(part,pairs,base,d,target,WIDTH,STRIDE);delta,support=profile_scores(part,pairs,ws);hard,_=reject(part,pairs,base,ws,TAU)
                if not np.array_equal(hard,base&(delta<=TAU)):raise ValueError('Hard overlap mismatch')
                active=np.flatnonzero(np.bincount(g[hard],minlength=part.count)>=ss.min_pairs);keep=hard&np.isin(g,active)
                for w in ws:wrows.append(dict(input=name,set=setname,first_frame=int(ids[w['start']]),last_frame=int(ids[w['stop']-1]),**w))
                hardmeta=dict(meta,mask='HARD_T',n_base=int(base.sum()),n_kept=int(keep.sum()),K=part.count,n_active=len(active),n_supported_windows=sum(w['supported'] for w in ws),n_flagged_windows=sum(w['supported'] and abs(w['delta_pct'])>TAU for w in ws))
                try:
                    hf,wr,wt,act,diag=model(pairs,part,base,base.astype(float),keep.astype(float),X0,ev,ss,hs)
                    record(hardmeta,'SPADE_HARD_T',hf.T_camera_lidar,hf.scales,int(np.sum(wr>0)),int(np.sum(wt>0)),dict(**diag,information=weighted_info(pairs,part,hf.T_camera_lidar,hf.scales,wr,wt,hs)))
                except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:failed(hardmeta,'SPADE_HARD_T',exc)
                # Author on EXACT same gated pair set as segmented baseline; single-scale control.
                if not a.skip_cpp:
                    q=subset(pairs,base);CP,ec=encode(pose(q.Rb,q.tb));LP,el=encode(pose(q.Ra,q.ta))
                    for mode in ('H1_REG','H1_NO_REG'):
                        r,d=fit_cpp(out,key+'_gated',mode,imgs['H1'],config,CP,LP,G,dict(**m,encoding_error=max(ec,el)));rows+=r;details+=d
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:failed(meta,'SEGMENT_PIPELINE',exc)
            flush()
    print('Results:',out,flush=True)
    if not any(r.get('status')=='ok' for r in rows):raise RuntimeError('No successful fits')


if __name__=='__main__':main()
