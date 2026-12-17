"""KITTI 07 G2 multi-scale ablation. Reuse the frozen native COLMAP export."""
import argparse
import csv
import re
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossmodality_colmap_adapter import prepare as base

ARMS = ('M1','M2','M3','M4','M5')


def read(path):
    return json.loads(path.read_text())


def load_plan(src):
    m = read(src/'manifest.json')
    if (m['sequence'], m['camera_index'], m['frame_set']) != ('07', 2, 'native'):
        raise ValueError('Use the native KITTI07 G2 export')
    paths = [Path(p) for p in m['hashes']]
    archive, = [p for p in paths if p.name == 'segmented_handeye.json']
    summary, = [p for p in paths if p.suffix == '.json' and p != archive and p != archive.with_name('config.json')]
    for p in (archive, summary):
        if base.sha(p) != m['hashes'][str(p)]:
            raise ValueError(f'Changed input {p}')
    seq, = [r for r in read(summary)['sequences'] if str(r['sequence']).zfill(2)=='07']
    arm, = [r for r in seq['arms'] if r['arm']=='HARD_T' and r['status']=='ok']
    X = base.rigid(arm['T_camera_lidar'])
    if not np.allclose(X, m['T_camera_lidar'], atol=1e-9, rtol=0):
        raise ValueError('HARD_T initialization changed')
    segments = read(archive)['fit']['segments']
    ids = np.array([int(Path(n).stem) for seg in segments for n in seg['image_names']])
    bounds = np.cumsum([0]+[len(seg['image_names']) for seg in segments])
    if (ids.tolist()!=m['frame_ids'] or np.any(np.diff(ids)<=0) or
            bounds.tolist()!=seq['boundaries'] or np.any(np.diff(bounds)<=0)):
        raise ValueError('Archive, frame IDs or HARD_T boundaries disagree')
    s = np.asarray(arm['scales'], float)
    active = np.asarray(arm['active_segments'], int)
    if (s.shape!=(len(segments),) or not len(active) or
            not np.array_equal(np.flatnonzero(~np.isnan(s)), active) or
            not np.all(np.isfinite(s[active]) & (s[active]>0))):
        raise ValueError('Invalid HARD_T scales or active IDs')
    gauge = float(m['gauge_multiplier'])
    if not np.isfinite(gauge) or gauge<=0:
        raise ValueError('Invalid gauge')
    group = np.repeat(np.arange(len(s)), np.diff(bounds))
    group[np.isnan(s[group])] = -1
    local = np.zeros(len(ids))
    valid = group>=0
    local[valid] = s[group[valid]]/gauge
    # Refit one common scale using only active, within-segment lag-10 pairs.
    # Twc has already been multiplied by gauge in the original export.
    def poses(name):
        rows = np.loadtxt(src/'slam_res'/name).reshape(-1,3,4)
        T = np.tile(np.eye(4), (len(rows),1,1))
        T[:,:3] = rows
        return T
    C, L = poses('Twc.txt'), poses('glim_07.txt')[ids]
    if len(C)!=len(ids):
        raise ValueError('Wrong number of exported camera poses')
    i = np.flatnonzero(valid[:-10] & (group[:-10]==group[10:]))
    if not len(i):
        raise ValueError('No within-segment lag-10 pairs')
    A = np.linalg.inv(L[i]) @ L[i+10]
    B = np.linalg.inv(C[i]) @ C[i+10]
    target = A[:,:3,3] @ X[:3,:3].T - (B[:,:3,:3]-np.eye(3)) @ X[:3,3]
    t = B[:,:3,3]
    den = np.sum(t*t)
    single = float(np.sum(t*target)/den) if den>1e-12 else np.nan
    if not np.isfinite(single) or single<=0:
        raise ValueError('Invalid control scale')
    return m, X, ids, group, local, single


def oracle(path):
    mats = {}
    for line in path.read_text().splitlines():
        k, _, v = line.partition(':')
        if k in ('P0','P2','Tr'):
            mats[k] = np.fromstring(v, sep=' ').reshape(3,4)
    X = np.eye(4)
    X[:3] = mats['Tr']
    for k, sign in [('P2',1), ('P0',-1)]:
        X[:3,3] += sign*np.linalg.solve(mats[k][:,:3], mats[k][:,3])
    return base.rigid(X)


def prepare(src, out, plan, arm, start, audit):
    m, X, ids, group, local, single = plan
    if start=='gt':
        X = oracle(Path(m['calib']))
    scale = np.where(group>=0,single,0.) if arm in ('M1','M2') else local
    out.mkdir(parents=True, exist_ok=False)
    for name in ('logs','config','cache','calib_res'):
        (out/name).mkdir()
    np.savetxt(out/'segments.txt', np.c_[ids,group,scale], fmt=['%d','%d','%.17g'])
    # Last entry is only a compatibility placeholder for a multi-scale run.
    base.write_sim3(out/'calib_res/init.txt', X, single if arm in ('M1','M2') else 1.)
    cfg = (src/'config/global.yml').read_text()
    cfg = base.set_field(cfg, 'gt_sim3', 'calib_res/init.txt')
    cfg = base.set_field(cfg, 'use_cache', 'false')
    if cfg.count('runtime:')!=1 or 'audit_only:' in cfg:
        raise ValueError('Unexpected runtime configuration')
    cfg = cfg.replace('runtime:', f'runtime:\n  arm: {arm[1]}\n  audit_only: {str(audit).lower()}',1)
    (out/'config/global.yml').write_text(cfg)
    meta = dict(arm=arm,start=start,audit=audit,source=str(src),calib=m['calib'],
                gauge_multiplier=m['gauge_multiplier'],single_exported=single,
                native_scales={str(k):float(scale[group==k][0]*m['gauge_multiplier'])
                               for k in np.unique(group) if k>=0},
                active_frames=int(sum(group>=0)),dimension=7 if arm=='M1' else 6,
                source_manifest_sha256=base.sha(src/'manifest.json'))
    base.dump(out/'manifest.json',meta)


def discover():
    hits = []
    for p in Path('outputs').rglob('manifest.json'):
        try:
            if (p.parent/'colmap_map.txt').is_file() and read(p).get('frame_set')=='native':
                load_plan(p.parent)
                hits.append(p.parent.resolve())
        except (ValueError, KeyError, OSError, TypeError, IndexError):
            continue
    if len(hits)!=1:
        raise ValueError(f'Pass --base with the G2 export directory. Valid candidates: {hits}')
    return hits[0]


def launch(src, out, image, scans):
    cmd = ['docker','run','--rm','--user',f'{os.getuid()}:{os.getgid()}',
           '-v',f'{out}:/work','-v',f'{scans}:/scans:ro']
    for name in ('FrameId.yml','slam_res','colmap_map.txt'):
        if not (src/name).exists():
            raise FileNotFoundError(src/name)
        cmd += ['-v',f'{src/name}:/work/{name}:ro']
    cmd += [image,'/work/config/global.yml']
    with (out/'logs/run.log').open('w') as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    for line in (out/'logs/run.log').read_text(errors='replace').splitlines():
        if line.startswith(('SUPPORT','Special Point','MSCORE')):
            print(line)
    if result.returncode:
        raise RuntimeError(f'Exit {result.returncode}, see {log.name}')


def audit_rows(out):
    records = []
    for line in (out/'logs/run.log').read_text(errors='replace').splitlines():
        if line.startswith('SUPPORT '):
            support = list(map(int, re.findall(r'\d+',line)))
        if line.startswith('MSCORE '):
            _, point, score, ok = line.split()
            records.append([out.name,point,score,ok,*support])
    if len(records)!=13 or any(len(row)!=9 for row in records):
        raise ValueError('Incomplete audit output')
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--starts',nargs='+',choices=('he','gt'),default=['he','gt'])
    p.add_argument('--image',default='crossmodality-calib:jammy-multiscale')
    p.add_argument('--mode',choices=('prepare','audit','fit'),default='audit')
    a = p.parse_args()
    src = a.base.resolve() if a.base else discover()
    plan = load_plan(src)
    print('G2',src,'active frames',sum(plan[3]>=0),'single scale',plan[5],flush=True)
    root = a.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    failures, rows = [], []
    for arm in a.arms:
        for start in a.starts:
            out = root/f'{arm}_{start}'
            print(out,flush=True)
            prepare(src,out,plan,arm,start,a.mode=='audit')
            if a.mode=='prepare':
                continue
            try:
                launch(src,out,a.image,Path(plan[0]['scans']).resolve(strict=True))
                if a.mode=='audit':
                    table = root/'audit.csv'
                    with table.open('a',newline='') as f:
                        writer = csv.writer(f)
                        if f.tell()==0:
                            writer.writerow(['case','point','loss','feasible','ca_valid','ca_total',
                                             'cba_valid','cba_total','he_pairs'])
                        writer.writerows(audit_rows(out))
                if a.mode=='fit':
                    if not (out/'calib_res/final.txt').is_file():
                        raise RuntimeError('No final result')
                    base.evaluate(SimpleNamespace(out=out))
                    data = read(out/'evaluation.json')
                    if arm not in ('M1','M2'):
                        for row in data:
                            del row['scale'], row['native_scale']
                        base.dump(out/'evaluation.json',data)
                    rows.extend(dict(arm=arm,start=start,**r) for r in data)
                    base.dump(root/'results.json',rows)
            except (RuntimeError,ValueError,OSError) as exc:
                failures.append(f'{out}: {exc}')
                print(failures[-1],file=sys.stderr)
    if failures:
        raise SystemExit('\n'.join(failures))


if __name__=='__main__':
    main()
