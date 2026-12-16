#!/usr/bin/env python3
"""Visualize every SfM-to-LiDAR plane patch for SPADE-Calib.

Example (run in SPADE-Calib editable environment):
  python visualize_sfm_planes.py \
    --cloud outputs/kitti07_ground/accumulated_000105.npz \
    --matches outputs/kitti07_ground/sfm_plane_matches_105_v2.npz \
    --image /media/myungw00/256GB_SSD/kitti/data_odometry_color/sequences/07/image_2/000105.png \
    --output-dir outputs/kitti07_ground/visualization_105_v2

Replays extraction using the *exact settings* stored alongside the matching NPZ,
then renders per-patch LiDAR 3D, per-patch camera 2D correspondence, and PLY.
No GT calibration input is needed.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import warnings

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm


def _normal_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(a, b)), 0.0, 1.0))))


def _write_ply(path: Path, xyz: np.ndarray, rgb: tuple[int, int, int]) -> None:
    """Binary little-endian PLY with per-point colors, no Open3D dependency."""
    arr = np.empty(len(xyz), dtype=[('x','<f4'),('y','<f4'),('z','<f4'),
                                    ('red','u1'),('green','u1'),('blue','u1')])
    for k, i in zip(('x', 'y', 'z'), range(3)):
        arr[k] = xyz[:,i].astype(np.float32)
    for key, value in zip(('red','green','blue'), rgb):
        arr[key] = value
    header = (f"ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(arr)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with path.open('wb') as f:
        f.write(header.encode('ascii'))
        arr.tofile(f)


def _load_image(path: Path | None, wh: tuple[int, int]) -> np.ndarray:
    if path is None:
        return np.full((wh[1],wh[0],3), 245, dtype=np.uint8)
    import matplotlib.image as mpimg
    im = mpimg.imread(path)
    if np.issubdtype(im.dtype, np.floating):
        im = np.clip(im * 255, 0, 255).astype(np.uint8)
    if im.ndim == 2:
        im = np.repeat(im[:,:,None], 3, axis=2)
    return im[:,:,:3]


def _reconstruction_patch_settings(document: dict):
    from spade_calib.correspondence.sfm_lidar_planes import PatchSettings
    data = document['patch_settings']
    # Reject unknown options instead of silently changing the replay settings.
    return PatchSettings(**data)


def _create_3d_plot(target: Path, support: np.ndarray, context: np.ndarray,
                    idx: int, normal: np.ndarray, d: float, nmatch: int,
                    color: np.ndarray, tight_margin: float = 3.0) -> None:
    c = support.mean(axis=0)
    radius = float(max(np.percentile(np.linalg.norm(support-c,axis=1),97), 1.0) + tight_margin)
    close = np.all(np.abs(context - c) <= radius*1.1,axis=1)
    surrounding = context[close]
    fig=plt.figure(figsize=(8.7,7.4))
    ax=fig.add_subplot(111,projection='3d')
    if len(surrounding):
        ax.scatter(surrounding[:,0], surrounding[:,1], surrounding[:,2],
                   s=0.5, c='#8f969e', alpha=.14, depthshade=False, rasterized=True)
    ax.scatter(support[:,0],support[:,1],support[:,2],
               s=3, color=color, alpha=.98, depthshade=False, rasterized=True)
    arrow_length=max(radius*.25,1.0)
    ax.quiver(*c,*normal,length=arrow_length,color='black', linewidth=2,
              normalize=True)
    ax.set(xlabel='LiDAR X [m]',ylabel='LiDAR Y [m]',zlabel='LiDAR Z [m]',
           title=f'Plane {idx:02d} | LiDAR support={len(support)} | SfM matches={nmatch}\n'
                 f'normal={np.round(normal,3)}   offset={d:+.2f}m')
    ax.set_xlim(c[0]-radius,c[0]+radius)
    ax.set_ylim(c[1]-radius,c[1]+radius)
    ax.set_zlim(c[2]-radius,c[2]+radius)
    ax.set_box_aspect([1,1,1])
    ax.view_init(elev=18,azim=-68)
    fig.tight_layout()
    fig.savefig(target,dpi=145)
    plt.close(fig)


def _create_2d_plot(target: Path, im: np.ndarray, xy: np.ndarray,
                    idx: int, color: np.ndarray) -> None:
    fig,ax=plt.subplots(figsize=(14,5.4))
    ax.imshow(im)
    if len(xy):
        ax.scatter(xy[:,0],xy[:,1],s=26,color=color,edgecolors='black',
                   linewidths=.32,alpha=.9)
    ax.set_xlim(0,im.shape[1]); ax.set_ylim(im.shape[0],0)
    ax.set(title=f'Plane {idx:02d}: {len(xy)} provisional SfM correspondences',
           xlabel='Pixel u',ylabel='Pixel v')
    fig.tight_layout();fig.savefig(target,dpi=145);plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cloud', type=Path, required=True,
                        help='Original accumulate-kitti NPZ used to build the matches')
    parser.add_argument('--matches', type=Path, required=True,
                        help='sfm_plane_matches_105_v2.npz (requires same-stem .json)')
    parser.add_argument('--image', type=Path, default=None,
                        help='Original corresponding RGB image, e.g. 000105.png (optional)')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--context-points',type=int,default=35000)
    parser.add_argument('--max-plot-points', type=int, default=12000,
                        help='Max support points in each PNG; PLY retains all original points')
    parser.add_argument('--image-width',type=int,default=1242)
    parser.add_argument('--image-height',type=int,default=375)
    args=parser.parse_args(argv)
    for path in (args.cloud,args.matches,args.matches.with_suffix('.json')):
        if not path.is_file(): parser.error(f'Missing input: {path}')
    if args.image is not None and not args.image.is_file():
        parser.error(f'Image is missing: {args.image}')
    if args.context_points < 1000: parser.error('--context-points must be >= 1000')
    if args.max_plot_points < 100: parser.error('--max-plot-points must be >= 100')
    out=args.output_dir.expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    report=json.loads(args.matches.with_suffix('.json').read_text(encoding='utf-8'))
    with np.load(args.cloud,allow_pickle=False) as f:
        xyz=np.asarray(f['xyz'],dtype=np.float64)
        scan_id=np.asarray(f['scan_id'],dtype=np.int64)
        if 'frame_ids' in f and 'frame_index' in report:
            if report['frame_index'] not in f['frame_ids']:
                raise ValueError('Matches frame is not present in the accumulation')
    if xyz.shape[0] != report['cloud']['point_count']:
        raise ValueError('Input cloud differs from match-report cloud point count')
    with np.load(args.matches,allow_pickle=False) as f:
        xy=np.asarray(f['feature_xy'],dtype=np.float64)
        ids=np.asarray(f['patch_id'],dtype=int)
    if len(ids)!=len(xy): raise ValueError('Feature and patch ID count mismatch')
    from spade_calib.correspondence.sfm_lidar_planes import extract_lidar_patches
    patches,diag=extract_lidar_patches(xyz,scan_id,
                                     settings=_reconstruction_patch_settings(report))
    if len(patches)!=len(report['patches']):
        raise RuntimeError(f"Extraction mismatch: recomputed {len(patches)} patches vs "
                           f"stored {len(report['patches'])}. Check SPADE-Calib version, "
                           "random seed and input cloud.")
    # Guard against swapped patch IDs: a matching NPZ contains no explicit
    # LiDAR support points, so the replay must reconstruct compatible patches.
    rows=[]
    for p in patches:
        expected=report['patches'][p.patch_id]
        en=np.asarray(expected['normal_lidar'],dtype=float)
        angle=_normal_angle_deg(p.normal,en)
        aligned_offset=p.offset_m if p.normal@en>=0 else -p.offset_m
        error=abs(aligned_offset-float(expected['offset_m']))
        count_difference=abs(len(p.support_xyz_lidar)-int(expected['point_count']))
        if angle>2.0 or error>0.15 or count_difference>max(5,.05*expected['point_count']):
            raise RuntimeError(f'Plane ID {p.patch_id} is not reproducible: '
                               f'normal angle={angle:.3f}deg, offset diff={error:.3f}m, '
                               f'point count diff={count_difference}; do NOT label a '
                               'different extracted patch as the stored correspondence')
    rng=np.random.default_rng(105)
    context=xyz[rng.choice(len(xyz),min(args.context_points,len(xyz)),replace=False)]
    im=_load_image(args.image,(args.image_width,args.image_height))
    colors = matplotlib.colormaps['tab20']
    combined_support=[]; combined_colors=[]
    for p in patches:
        pid=int(p.patch_id)
        c=np.asarray(colors(pid%20)[:3]);color_int=tuple(np.round(c*255).astype(int).tolist())
        support=np.asarray(p.support_xyz_lidar,dtype=np.float64)
        selected=xy[ids==pid]
        # Rendering cap only: PLY and fitted plane keep ALL original support points.
        if len(support) > args.max_plot_points:
            plotted = support[rng.choice(len(support), args.max_plot_points, replace=False)]
        else:
            plotted = support
        _create_3d_plot(out/f'plane_{pid:02d}_lidar.png',plotted,context,
                        pid,p.normal,p.offset_m,len(selected),c)
        _create_2d_plot(out/f'plane_{pid:02d}_image.png',im,selected,pid,c)
        _write_ply(out/f'plane_{pid:02d}_support.ply',support,color_int)
        combined_support.append(support.astype(np.float32))
        combined_colors.append(np.tile(color_int,(len(support),1)).astype(np.uint8))
        rows.append({'plane_id':pid,'lidar_support_points':len(support),
                     'matched_sfm_points':len(selected),
                     'normal_x':p.normal[0],'normal_y':p.normal[1],
                     'normal_z':p.normal[2], 'offset_m':p.offset_m,
                     'rmse_m':p.rmse_m,'num_contributing_scans':len(p.scan_ids)})
        print(f'Plane {pid:02d}: LiDAR {len(support):5d} points, '
              f'SfM {len(selected):3d} matches, RMSE {p.rmse_m:.3f} m',flush=True)
    pts=np.concatenate(combined_support);rgb=np.concatenate(combined_colors)
    dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')]
    arr=np.empty(len(pts),dtype=dtype)
    for i,k in enumerate(['x','y','z']):arr[k]=pts[:,i]
    for i,k in enumerate(['red','green','blue']):arr[k]=rgb[:,i]
    with (out/'all_planes_colored.ply').open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\n'
                 f'element vertex {len(arr)}\nproperty float x\nproperty float y\n'
                 'property float z\nproperty uchar red\nproperty uchar green\n'
                 'property uchar blue\nend_header\n').encode('ascii'))
        arr.tofile(f)
    fig,ax=plt.subplots(figsize=(14,5.4));ax.imshow(im)
    for p in patches:
        pid=p.patch_id;selected=xy[ids==pid]
        if len(selected):
            c=colors(pid%20)[:3]
            ax.scatter(selected[:,0],selected[:,1],s=16,color=c,
                       edgecolors='black',linewidths=.2,label=f'{pid:02d} ({len(selected)})')
    ax.set_xlim(0,im.shape[1]);ax.set_ylim(im.shape[0],0)
    ax.set_title('All provisional SfM-to-LiDAR plane matches')
    ax.legend(fontsize=9,loc='upper right',ncol=2)
    fig.tight_layout();fig.savefig(out/'all_image_matches.png',dpi=145);plt.close(fig)
    with (out/'plane_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'\nDone. {len(patches)} planes, {len(ids)} matches. Output directory: {out}')
    print('View all_planes_colored.ply in CloudCompare, or plane_XX_lidar.png and plane_XX_image.png')
    return 0


if __name__=='__main__':
    sys.exit(main())
