#!/usr/bin/env python3
"""Export MVS4 sampled geometry colored by extracted plane, optionally view in Open3D."""
import argparse
import json
from pathlib import Path
import numpy as np

PALETTE = np.array([[230,159,0],[86,180,233],[0,114,178],[213,94,0],
                    [240,228,66],[204,121,167],[130,95,220],[65,210,205],
                    [240,135,100],[165,180,70],[110,160,250],[240,190,220]], dtype=np.uint8)

def export_ply(path, points, normals, colors):
    data = np.empty(len(points), dtype=[(k,'<f4') for k in ('x','y','z','nx','ny','nz')]+[(k,'u1') for k in ('red','green','blue')])
    for i,k in enumerate(('x','y','z')): data[k] = points[:,i]
    for i,k in enumerate(('nx','ny','nz')): data[k] = normals[:,i]
    for i,k in enumerate(('red','green','blue')): data[k] = colors[:,i]
    header = ('ply\nformat binary_little_endian 1.0\n'+f'element vertex {len(data)}\n'+
              ''.join(f'property float {k}\n' for k in ('x','y','z','nx','ny','nz'))+
              ''.join(f'property uchar {k}\n' for k in ('red','green','blue'))+'end_header\n')
    with path.open('wb') as f:
        f.write(header.encode('ascii')); data.tofile(f)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--arms',nargs='+',choices=['P1','P2','P3','P4'],default=['P1','P2','P3','P4'])
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--plane',type=int,help='Highlight only this non-ground patch ID; requires one arm')
    ap.add_argument('--view',action='store_true',help='Open each exported cloud in Open3D')
    a=ap.parse_args()
    if a.plane is not None and (len(a.arms)!=1 or a.plane<0): ap.error('--plane requires one arm and nonnegative ID')
    a.out.mkdir(parents=True,exist_ok=True)
    for arm in a.arms:
        folder=a.root/arm
        with np.load(folder/'sampled.npz') as f:
            p=f['xyz_m']; n=f['normals']
        c=np.tile(np.array([105,105,105],dtype=np.uint8),(len(p),1))
        rows=json.loads((folder/'P1'/'planes.json').read_text())
        if a.plane is None: c[np.load(folder/'G1_indices.npy')]=[42,175,90]
        else:
            rows=[r for r in rows if r['patch_id']==a.plane]
            if not rows: raise ValueError(f'No plane {a.plane} in {arm}')
        with np.load(folder/'P1'/'indices.npz') as f:
            for r in rows:
                k=r['patch_id']; ids=f[f'plane_{k:02d}']; normal=np.asarray(r['normal'])
                c[ids]=[255,30,220] if abs(normal[2])>=.5 or a.plane is not None else PALETTE[k%len(PALETTE)]
                print(f'{arm} plane_{k:02d}: {len(ids)} points; normal={normal.round(3)}')
        path=a.out/(f'{arm}_colored.ply' if a.plane is None else f'{arm}_plane_{a.plane:02d}.ply')
        export_ply(path,p,n,c)
        print(path)
        if a.view:
            import open3d as o3d
            pc=o3d.io.read_point_cloud(str(path))
            o3d.visualization.draw_geometries([pc],window_name=path.stem)
if __name__=='__main__': main()
