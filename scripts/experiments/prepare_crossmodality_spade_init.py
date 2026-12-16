#!/usr/bin/env python3
"""Prepare a separate Cross-modality global-calibration arm using frozen HARD_T.
Only Camera0/Camera2 projection matrices (P0, P2) are used for initialization.
The original ORB map, F-LOAM poses, ORB scale and global runtime settings stay fixed.
Run only the global stage in the new workspace with the baseline Docker image.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
import numpy as np


def sha256(p: Path) -> str:
    with p.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
        return h.hexdigest()


def rigid(X):
    X = np.asarray(X, dtype=float)
    if (X.shape != (4, 4) or not np.isfinite(X).all()
        or not np.allclose(X[3], [0,0,0,1], atol=1e-8)
        or not np.allclose(X[:3,:3].T @ X[:3,:3], np.eye(3), atol=1e-6)
        or abs(np.linalg.det(X[:3,:3])-1)>1e-6):
        raise ValueError('Invalid rigid transform')
    return X


def camera0_from_camera2(path: Path):
    # Rectified KITTI Odometry cameras share axes. Ignore Tr entirely.
    p = {}
    for line in path.read_text().splitlines():
        key, _, val = line.partition(':')
        if key.strip() in ('P0','P2'):
            if key.strip() in p:
                raise ValueError('Duplicate camera projection')
            p[key.strip()] = np.asarray(val.split(),float).reshape(3,4)
    if set(p) != {'P0','P2'} or not all(np.isfinite(m).all() for m in p.values()):
        raise ValueError('Need finite rectified KITTI P0 and P2')
    E = np.eye(4)
    E[:3,3] = (np.linalg.solve(p['P0'][:,:3],p['P0'][:,3])
              - np.linalg.solve(p['P2'][:,:3],p['P2'][:,3]))
    return E


def load_hard(path: Path):
    d = json.loads(path.read_text())
    arms = [a for s in d['sequences'] if str(s['sequence']).zfill(2)=='07'
            for a in s['arms'] if a['arm']=='HARD_T' and a['status']=='ok']
    if len(arms)!=1:
        raise ValueError('Expected exactly one successful KITTI07 HARD_T arm')
    return rigid(arms[0]['T_camera_lidar'])


def prepare(source: Path, summary: Path, calib: Path, out: Path):
    source, summary, calib, out = (p.resolve() for p in (source,summary,calib,out))
    if out.exists() or out.parent != source.parent or not re.fullmatch(r'[A-Za-z0-9_-]+',out.name):
        raise ValueError('Use a new sibling workspace with a simple name')
    manifest = json.loads((source/'manifest.json').read_text())
    if str(manifest['sequence']).zfill(2)!='07' or manifest['camera_index']!=0:
        raise ValueError('Expected KITTI07 Camera0 source workspace')
    X2 = load_hard(summary)
    E = camera0_from_camera2(calib)
    X0 = rigid(E@X2)
    old = np.loadtxt(source/'calib_res/he_rb_calib_07.txt').reshape(-1)
    if old.size!=13 or not np.isfinite(old).all() or old[-1]<=0:
        raise ValueError('Invalid original ORB initializer')
    scale = float(old[-1])
    original = '/work/'+source.name+'/'
    target = '/work/'+out.name+'/'
    glob = (source/'config/global.yml').read_text()
    if not re.search(r'(?m)^\s*BaseDir:\s*'+re.escape(original)+r'\s*$',glob):
        raise ValueError('Unexpected original global BaseDir')
    for key, rel in [('init_sim3','calib_res/he_rb_calib_07.txt'),
                     ('ResFile','calib_res/iba_global_pl_07.txt')]:
        if not re.search(r'(?m)^\s*'+key+r':\s*'+re.escape(rel)+r'\s*$',glob):
            raise ValueError(f'Unexpected {key}')
    required = ['KeyFrames','Map.yml','FrameId.yml','slam_res/Twc.txt',
                'slam_res/floam_isam_07.txt','source.diff','config/orb.yaml']
    for rel in required:
        if not (source/rel).exists(): raise FileNotFoundError(source/rel)
    if not (source/'calib_res/iba_global_pl_07.txt').is_file():
        raise ValueError('Source must contain completed global baseline')
    # Create a new workspace; no writes to baseline.
    out.mkdir()
    for name in ('config','logs','cache','slam_res','calib_res'):
        (out/name).mkdir()
    for rel in ('KeyFrames','Map.yml'):
        (out/rel).symlink_to(os.path.relpath(source/rel,out),target_is_directory=(rel=='KeyFrames'))
    for rel in ('FrameId.yml','slam_res/Twc.txt','slam_res/floam_isam_07.txt','source.diff','manifest.json','config/orb.yaml'):
        shutil.copyfile(source/rel,out/rel)
    (out/'config/global.yml').write_text(glob.replace(original,target))
    # The existing wrapper expects this exact name. This is HARD_T, not HE-RB.
    np.savetxt(out/'calib_res/he_rb_calib_07.txt', np.r_[X0[:3].ravel(),scale][None],fmt='%.17g')
    provenance = dict(arm='SPADE_HARD_T_INIT', sequence='07', source=str(source),
        hard_summary=str(summary),hard_summary_sha256=sha256(summary),
        camera_calib=str(calib),camera0_from_camera2=E.tolist(),
        T_camera2_lidar=X2.tolist(),T_camera0_lidar=X0.tolist(),scale=scale,
        scale_source='Original baseline ORB HE-RB, not SPADE segmented scale',
        initializer_filename='calib_res/he_rb_calib_07.txt (wrapper alias for HARD_T)',
        fixed='ORB Map/KeyFrames, F-LOAM backend, global hyperparameters and original Docker image',
        bounds='Original relative offsets unchanged; absolute bounds recentered by upstream code',
        gt_lidar_extrinsic_used=False, linked_read_only_inputs=['KeyFrames','Map.yml'],
        note='Run only global and evaluate; never run orb or he in this workspace.')
    (out/'initialization.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(provenance,indent=2))
    return X0,scale


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','hard-summary','camera-calib','out'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    prepare(a.source,a.hard_summary,a.camera_calib,a.out)

if __name__=='__main__': main()
