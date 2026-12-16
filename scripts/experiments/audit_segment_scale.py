#!/usr/bin/env python3
"""Audit within-segment effective scale using existing MVS7 pose archives.
No fitting of extrinsics, no raw scans, no MVS, no global alignment.
GT is evaluation-only. Requires numpy and matplotlib.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def write_csv(path, rows):
    if not rows:
        return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def validate(frames,C,G,scale):
    if frames.ndim!=1 or frames.dtype.kind not in 'iu' or len(frames)<3 or np.any(np.diff(frames)<=0):
        raise ValueError('Invalid frame IDs')
    for T in (C,G):
        R=T[:,:3,:3]
        if (T.shape!=(len(frames),4,4) or not np.isfinite(T).all()
            or not np.allclose(T[:,3],[0,0,0,1],atol=1e-8,rtol=0)
            or not np.allclose(R@R.transpose(0,2,1),np.eye(3),atol=1e-5,rtol=0)
            or not np.allclose(np.linalg.det(R),1,atol=1e-5,rtol=0)):
            raise ValueError('Invalid pose matrices')
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid archived scale')


def read_segment(path):
    report=json.loads((path.parent/'summary.json').read_text())
    with np.load(path,allow_pickle=False) as z:
        frames=z['frames'].copy(); C=z['C0'].copy(); G=z['C3'].copy()
    scale=float(report['archived_he_scale'])
    expected=np.array([int(Path(n).stem) for n in report['selected_images']])
    if not np.array_equal(frames,expected):raise ValueError(f'Frame membership mismatch: {path}')
    anchor=int(report['anchor_frame']); ix=np.flatnonzero(frames==anchor)
    if len(ix)!=1 or not all(np.allclose(T[ix[0]],np.eye(4),atol=1e-7,rtol=0) for T in (C,G)):
        raise ValueError(f'Anchor mismatch: {path}')
    validate(frames,C,G,scale)
    return frames,C,G,scale,anchor


def pairs(frames,C,G,lag,min_motion):
    lookup={int(f):i for i,f in enumerate(frames)}
    i=np.array([i for i,f in enumerate(frames) if int(f)+lag in lookup],int)
    j=np.array([lookup[int(frames[k])+lag] for k in i],int)
    # Relative translation vectors in each starting camera's local axes.
    A=np.einsum('nij,nj->ni',C[i,:3,:3].transpose(0,2,1),C[j,:3,3]-C[i,:3,3])
    B=np.einsum('nij,nj->ni',G[i,:3,:3].transpose(0,2,1),G[j,:3,3]-G[i,:3,3])
    a=np.linalg.norm(A,axis=1);b=np.linalg.norm(B,axis=1)
    ok=(a>=min_motion)&(b>=min_motion)
    angle=np.full(len(i),np.nan);ratio=np.full(len(i),np.nan)
    angle[ok]=np.rad2deg(np.arccos(np.clip(np.sum(A[ok]*B[ok],axis=1)/(a[ok]*b[ok]),-1,1)))
    ratio[ok]=b[ok]/a[ok]
    return dict(start=frames[i],end=frames[j],a=a,b=b,ok=ok,ratio=ratio,angle=angle)


def stats(p,mask,scale):
    n_total=int(mask.sum()); mask=mask&p['ok'];n=int(mask.sum())
    result=dict(n_pairs_total=n_total,n_pairs_valid=n)
    if not n:return result
    a,b=p['a'][mask],p['b'][mask];rat=p['ratio'][mask]
    s=float(a@b/(a@a))
    # Maximum number of disjoint pair intervals; count is support, not independent trials.
    last=-np.inf;disjoint=0
    for i,j in zip(p['start'][mask],p['end'][mask]):
        if i>last:disjoint+=1;last=j
    e=b-a;res=b-s*a
    result.update(disjoint_pairs=disjoint,sfm_baseline_min_m=float(a.min()),sfm_baseline_median_m=float(np.median(a)),
        gt_baseline_median_m=float(np.median(b)),scale_ls=scale*s,scale_multiplier=s,
        deviation_he_pct=100*(s-1),scale_ratio_p10_pct=float(100*(np.percentile(rat,10)-1)),
        scale_ratio_p50_pct=float(100*(np.median(rat)-1)),scale_ratio_p90_pct=float(100*(np.percentile(rat,90)-1)),
        length_rmse_archived_m=float(np.sqrt(np.mean(e*e))),length_rmse_localfit_m=float(np.sqrt(np.mean(res*res))),
        direction_median_deg=float(np.median(p['angle'][mask])))
    return result


def windows(frames,width,stride):
    lo,hi=int(frames[0]),int(frames[-1]); last=max(lo,hi-width+1)
    return [(a,min(hi,a+width-1)) for a in sorted(set(range(lo,last+1,stride))|{last})]


def analyze(seq,seg,frames,C,G,scale,anchor,lags,width,stride,min_motion,threshold):
    validate(frames,C,G,scale)
    pair_rows=[];win_rows=[];seg_rows=[]
    for lag in lags:
        p=pairs(frames,C,G,lag,min_motion)
        all_stats=stats(p,np.ones(len(p['start']),bool),scale)
        base=dict(sequence=seq,segment=seg,lag=lag,archived_he_scale=scale,anchor_frame=anchor)
        sref=all_stats.get('scale_ls')
        seg_rows.append(dict(base,first_frame=int(frames[0]),last_frame=int(frames[-1]),n_frames=len(frames),**all_stats))
        for i,j,a,b,ok,r,ang in zip(p['start'],p['end'],p['a'],p['b'],p['ok'],p['ratio'],p['angle']):
            pair_rows.append(dict(base,start_frame=int(i),end_frame=int(j),sfm_metric_length_m=float(a),gt_length_m=float(b),valid=bool(ok),
                ratio_to_he=float(r) if ok else None,direction_deg=float(ang) if ok else None))
        for lo,hi in windows(frames,width,stride):
            st=stats(p,(p['start']>=lo)&(p['end']<=hi),scale)
            delta=(100*(st['scale_ls']/sref-1)) if 'scale_ls' in st and sref else None
            supported=st['n_pairs_valid']>=5 and st.get('disjoint_pairs',0)>=2
            win_rows.append(dict(base,start_frame=lo,end_frame=hi,**st,deviation_segment_gt_pct=delta,
                supported=supported,material_deviation=bool(supported and delta is not None and abs(delta)>=threshold)))
    # Cross-lag persistence is a practical diagnostic, NOT a hypothesis test.
    for sr in seg_rows:
        ws=[w for w in win_rows if w['lag']==sr['lag'] and w['supported']]
        ds=[w['deviation_segment_gt_pct'] for w in ws]
        sr.update(n_supported_windows=len(ws),n_material_windows=sum(w['material_deviation'] for w in ws),
            min_window_delta_pct=min(ds) if ds else None,max_window_delta_pct=max(ds) if ds else None,
            window_range_pct_points=max(ds)-min(ds) if ds else None)
    for w in win_rows:
        other=[v for v in win_rows if v['start_frame']==w['start_frame'] and v['end_frame']==w['end_frame'] and v['material_deviation']]
        sign=w['deviation_segment_gt_pct']
        w['same_sign_material_lags']=sum(np.sign(v['deviation_segment_gt_pct'])==np.sign(sign) for v in other) if sign is not None else 0
        w['persistent_material']=bool(w['material_deviation'] and w['same_sign_material_lags']>=2)
    return seg_rows,win_rows,pair_rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mvs-root',type=Path,default=Path('outputs/mvs'))
    p.add_argument('--sequences',nargs='+',default=['07','09','10'])
    p.add_argument('--poses-npz',type=Path,help='Optional single prior accumulation-audit archive (GT/SFM_GTX/X_GT)')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--lags',nargs='+',type=int,default=[5,10,20])
    p.add_argument('--window',type=int,default=40)
    p.add_argument('--stride',type=int,default=10)
    p.add_argument('--min-motion-m',type=float,default=1.)
    p.add_argument('--threshold-pct',type=float,default=2.)
    a=p.parse_args()
    if min(a.lags)<1 or len(set(a.lags))!=len(a.lags) or a.window<=max(a.lags) or a.stride<1 or a.min_motion_m<=0 or a.threshold_pct<=0:p.error('Invalid settings')
    if a.out.exists():raise FileExistsError(a.out)
    data=[]
    if a.poses_npz:
        with np.load(a.poses_npz,allow_pickle=False) as z:
            X=z['X_GT']; Xi=np.linalg.inv(X)
            data.append(('pilot',0,z['frames'],X@z['SFM_GTX']@Xi,X@z['GT']@Xi,float(z['scale']),int(z['anchor_frame'])))
    else:
        for seq in a.sequences:
            paths=sorted((a.mvs_root/seq/'pose').glob('seg*/poses_metric.npz'))
            if not paths:raise FileNotFoundError(f'No MVS7 pose archives for sequence {seq}')
            segs=[int(x.parent.name.removeprefix('seg')) for x in paths]
            if segs!=list(range(8)):raise ValueError(f'Expected all 8 archived segments for {seq}; found {segs}')
            for seg,path in zip(segs,paths):data.append((seq,seg,*read_segment(path)))
    a.out.mkdir(parents=True)
    segments=[];win=[];pair=[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for seq,seg,frames,C,G,scale,anchor in data:
        ss,ww,pp=analyze(seq,seg,frames,C,G,scale,anchor,a.lags,a.window,a.stride,a.min_motion_m,a.threshold_pct)
        segments.extend(ss);win.extend(ww);pair.extend(pp)
        fig,ax=plt.subplots(figsize=(10,4.6))
        for lag in a.lags:
            w=[v for v in ww if v['lag']==lag]
            ax.plot([(v['start_frame']+v['end_frame'])/2 for v in w],
                    [v.get('deviation_segment_gt_pct') if v['supported'] else np.nan for v in w],marker='o',label=f'lag {lag}')
        ax.axhline(0,ls='--',c='gray');ax.axhspan(-a.threshold_pct,a.threshold_pct,alpha=.10,color='gray')
        ax.axvline(anchor,ls=':',c='gray');ax.set(xlabel='Window center frame',ylabel='Local scale vs segment GT fit (%)',title=f'{seq} / seg{seg:02d} | {a.window}-frame windows')
        ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(a.out/f'{seq}_seg{seg:02d}.png',dpi=160);plt.close(fig)
        print(seq,seg,'scale',scale,'persistent windows',len({(w['start_frame'],w['end_frame']) for w in ww if w['persistent_material']}),flush=True)
    write_csv(a.out/'segments.csv',segments);write_csv(a.out/'windows.csv',win);write_csv(a.out/'pairs.csv',pair)
    summary=dict(n_segments=len(data),settings=dict(lags=a.lags,window=a.window,stride=a.stride,min_motion_m=a.min_motion_m,threshold_pct=a.threshold_pct),
        segments_with_persistent_deviation=[dict(sequence=seq,segment=seg) for seq,seg,*_ in data if any(w['sequence']==seq and w['segment']==seg and w['persistent_material'] for w in win)],
        segments=segments,warning='GT scale is an effective displacement-length fit, not physical scale ground truth. Overlapping windows/pairs are correlated. Threshold and cross-lag agreement are practical diagnostics, not statistical significance. Local fits are in-sample. Low-motion pairs are excluded equally in each arm; no pose or extrinsic fitting.')
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(f'Completed {len(data)} segments: {a.out}')

if __name__=='__main__':main()
