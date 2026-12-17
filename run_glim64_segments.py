"""Run from SPADE-Calib root with the SPADE Python environment."""
import argparse, hashlib, json, sys, traceback
from pathlib import Path
from dataclasses import asdict
import numpy as np

repo=Path.cwd()
sys.path[:0]=[str(repo/'src'),str(repo/'scripts/experiments')]
if not (repo/'scripts/experiments/run_scale_weighting_final.py').is_file():
    sys.exit('Run at SPADE-Calib root with run_scale_weighting_final.py (feat/cmsc-multiscale-07).')
import run_scale_weighting_final as w
from run_scale_partition_sweep import find_run

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def read(p):
    return json.loads(p.read_text())

def source(a,s):
    try:
        old=find_run(a.previous,s)
    except ValueError:
        if any((folder/f'segment{s}_trial1/segmented_handeye.json').exists() for folder in [a.previous,a.previous/'handeye'/s]):
            raise
        old=None
        if not a.sfm:
            raise ValueError(f'{s}: cannot identify old archive. Specify --sfm /path/to/Camera2/sparse/0')
    cfg=read(old/'config.json') if old else {}
    prev=read(old/'segmented_handeye.json')['fit'] if old else None
    model=Path(a.sfm.format(seq=s) if a.sfm else cfg['sfm']).expanduser()
    if not a.sfm:
        check(int(cfg.get('camera_index',2))==2,'Expected camera 2')
    images=w.resolve_colmap_images(model)
    lidar=Path(a.glim.format(seq=s)).expanduser().resolve()
    if not a.custom_glim and not lidar.exists():
        manual=Path.home()/f'PROJECT/glim/result_kitti{s}_64/odom_lidar.txt'
        if manual.exists():
            lidar=manual
    seq=a.kitti/'data_odometry_calib/sequences'/s
    times=seq/'times.txt'
    print(f'[{s}] GLIM={lidar}\n  SfM={images}\n  times={times}',flush=True)
    t=np.loadtxt(times)
    v=np.loadtxt(lidar,ndmin=2)
    n=len(v)
    check(v.shape[1]==8 and n<=len(t) and np.isfinite(v).all(),'Invalid GLIM TUM data')
    check(np.all(np.diff(v[:,0])>0) and np.max(abs(np.linalg.norm(v[:,4:],axis=1)-1))<.01,'Invalid timestamps/quaternions')
    check(any(np.allclose(v[:,0],1+x,atol=1e-4,rtol=0) for x in (np.arange(n)*.1,t[:n])),
          'Expected contiguous KITTI timestamps or 0.1 s clock, with +1 s offset and frame 0 start')
    if len(t)-n>15:
        print('WARNING: more than 15 trailing scans missing; inspect coverage.')
    meta=lidar.parent/'batch.json'
    if meta.exists():
        m=read(meta)
        check(m['checksums'][lidar.name]==hashlib.sha256(lidar.read_bytes()).hexdigest(),'Odometry hash mismatch')
        check(Path(m['signature']['input']['path']).parent.name==s,'Sequence mismatch in batch.json')
    samples=w.load_kitti_trajectory_data(lidar,images,times,glim_first_frame=0)
    names=list(samples.image_names)
    same=None
    if prev:
        same=names==[x for seg in prev['segments'] for x in seg['image_names']]
        if not same:
            print('WARNING: different frame membership; avoid unpaired channel comparisons.')
    print(f'  poses={n}/{len(t)}, matched={len(names)}, same frames as old archive={same}')
    ss=w.ScaleSegmentationSettings(**(prev['segmentation_settings'] if prev else {}))
    hs=w.HandEyeSettings(**(prev['settings'] if prev else {}))
    lag=int(cfg.get('lag',10))
    check(cfg.get('partition','adaptive')=='adaptive','Expected previous adaptive partition')
    print('  lag=',lag,'settings=',ss)
    if not a.fit_only:
        for p in [seq/'calib.txt',a.kitti/'data_odometry_poses/poses'/f'{s}.txt']:
            check(p.is_file(),f'Missing evaluation input {p}. Use --fit-only for segmentation only.')
    if a.dry_run:
        return
    arc=a.outputs/f'segment{s}_trial1'
    arc.mkdir()
    init=w.fit_full_trajectory(samples,hs).to_dict()
    he=arc/'initial_handeye.json'
    w.dump(he,dict(handeye=init))
    X=np.array(init['T_camera_lidar'])
    pairs=w.build_frame_lag_pairs(samples,lag)
    part,candidates=w.adaptive_partition(pairs,len(names),X,ss)
    fit=w.fit_segmented_motion_pairs(pairs,part,X,hs,segmentation_settings=ss)
    report=fit.to_dict(samples)
    w.dump(arc/'segmented_handeye.json',dict(fit=report,candidates=candidates))
    w.dump(arc/'config.json',dict(sequence=str(seq),glim=str(lidar),sfm=str(images.parent if images.name.startswith('images.') else images),
          handeye=str(he),glim_first_frame=0,camera_index=2,partition='adaptive',lag=lag,
          lidar_dir=str(a.kitti/'data_odometry_velodyne/sequences'/s/'velodyne'),
          previous_archive=str(old) if old else None,same_frame_membership=same,
          initial_scale=init['sfm_scale_to_metric'],registered=len(names),settings=asdict(ss)))
    rows=[]
    for seg in report['segments']:
        ids=[w.frame_id_from_name(x) for x in seg['image_names']]
        rows.append(dict(sequence=s,segment=seg['segment_id'],first_frame=ids[0],last_frame=ids[-1],
                 registered=len(ids),pairs=seg['motion_pair_count'],global_scale=init['sfm_scale_to_metric'],
                 base_scale=seg['sfm_scale_to_metric']))
    w.csv_write(arc/'segments.csv',rows)
    print('  matched-index boundaries:',part.boundaries,'scales:',fit.scales,flush=True)
    if a.fit_only:
        return
    results,detail,windows,weights=w.run(a,s)
    for line in results+detail['arms']:
        line['split']='development' if s in ('07','09','10') else 'additional'
    ev=arc/'weighting'
    ev.mkdir()
    w.csv_write(ev/'results.csv',results)
    w.csv_write(ev/'windows.csv',windows)
    w.csv_write(ev/'pair_weights.csv',weights)
    w.dump(ev/'summary.json',dict(tau_pct=w.TAU,window=w.WIDTH,stride=w.STRIDE,results=results,sequences=[detail]))
    h=next(r for r in detail['arms'] if r['arm']=='HARD_T')
    check(h['status']=='ok',h.get('error','HARD_T failed'))
    for row,value in zip(rows,h['scales'],strict=True):
        row['hard_t_scale']=value
    w.csv_write(arc/'segments.csv',rows)
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seq',nargs='+',default=['07'])
    p.add_argument('--previous',type=Path,default=Path('outputs'))
    p.add_argument('--glim',default='~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt')
    p.add_argument('--sfm',help='Camera 2 model path, optionally containing {seq}')
    p.add_argument('--kitti',type=Path,default=Path('/media/myungw00/256GB_SSD/kitti'))
    p.add_argument('--out',type=Path,default=Path('outputs/scale_glim64'))
    p.add_argument('--fit-only',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    a.custom_glim=a.glim!=p.get_default('glim')
    a.kitti=a.kitti.expanduser().resolve()
    a.previous=a.previous.expanduser().resolve()
    a.outputs=a.out.expanduser().resolve()
    seq=list(dict.fromkeys(f'{int(i):02d}' for i in a.seq))
    check(all(0<=int(i)<=21 for i in seq),'Sequence out of range')
    if len(seq)>1:
        check('{seq}' in a.glim and (not a.sfm or '{seq}' in a.sfm),'Use {seq} in multi-sequence paths')
    if not a.dry_run:
        a.outputs.mkdir(parents=True,exist_ok=False)
    failed=[];allrows=[]
    for s in seq:
        try:
            allrows.extend(source(a,s) or [])
        except Exception:
            traceback.print_exc()
            failed.append(s)
    if allrows:
        w.csv_write(a.outputs/'results.csv',allrows)
    if failed:
        sys.exit('Failed sequences: '+','.join(failed))

if __name__=='__main__':
    main()
