#!/usr/bin/env python3
"""KITTI Odometry 07 frame 546: DA2 vs KITTI-LiDAR *diagnostic*, not calibration.

Projects a single raw KITTI Velodyne scan through KITTI odometry calib P2 @ Tr
into rectified Camera 2. Within selected precomputed camera-plane patch masks,
compares measured LiDAR Camera-Z and DA2 aligned Camera-Z at the same pixels,
and compares 3-D planes fitted to *same projected LiDAR support*.

DO NOT use GT KITTI extrinsics or the GT-pose-aligned depth produced for this
experiment as the input to a GT-free calibration or adaptive scan selection.

Plane-patch masks are geometric hypotheses; pixel overlap + RANSAC do not
prove the points came from the same physical wall (e.g., foreground occluder).
Inspect the overlay and inlier distribution before attributing errors to DA2.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

LOG = logging.getLogger('spade.gt_lidar_diagnostic')


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--lidar', type=Path, required=True, help='KITTI Odometry sequence 07 velodyne/000546.bin')
    p.add_argument('--calib', type=Path, required=True, help='KITTI Odometry sequence 07 calib.txt, with P2 and Tr')
    p.add_argument('--depth', type=Path, required=True, help='DA2 metric Camera-Z .npy; user data used GT-pose SfM diagnostic')
    p.add_argument('--camera-json', type=Path, required=True, help='camera2_intrinsics.json')
    p.add_argument('--plane-masks', type=Path, required=True, help='plane_masks.npz from 546')
    p.add_argument('--plane-summary', type=Path, required=True, help='plane_summary.json from 546')
    p.add_argument('--rgb', type=Path, default=None, help='Optional original KITTI image_2/000546.png')
    p.add_argument('--plane-ids', nargs='+', default=['12','23','2','4'],
                   help='Candidate IDs, short (12, P12) or full (camera_plane_12)')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--mask-erode-proc-px', type=int, default=1,
                   help='Erode mask on original 320x180 processing grid to avoid boundaries')
    p.add_argument('--min-lidar-support', type=int, default=12,
                   help='Minimum points to estimate a LiDAR plane (64-beam KITTI); no forced result')
    p.add_argument('--ransac-threshold-m', type=float, default=0.12,
                   help='RANSAC orthogonal plane distance threshold (diagnostic heuristic)')
    p.add_argument('--ransac-iters', type=int, default=750)
    p.add_argument('--min-inlier-ratio', type=float, default=0.55,
                   help='Reject ROI if no dominant LiDAR plane')
    p.add_argument('--min-width-ratio', type=float, default=0.08,
                   help='Require substantial spread along both plane axes')
    p.add_argument('--seed', type=int, default=20261118)
    p.add_argument('--log-level', default='INFO', choices=['DEBUG','INFO','WARNING'])
    return p


def read_calib(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows: dict[str, np.ndarray] = {}
    for raw_line in path.read_text(encoding='utf-8').splitlines():
        if ':' not in raw_line:
            continue
        key, values = raw_line.split(':', 1)
        try:
            rows[key.strip()] = np.asarray([float(x) for x in values.split()], dtype=np.float64)
        except ValueError:
            continue
    if 'P2' not in rows:
        raise ValueError(f'{path}: missing P2 (KITTI Odometry calib required)')
    if not any(k in rows for k in ['Tr','Tr_velo_to_cam']):
        raise ValueError(f'{path}: missing Tr (KITTI Odometry velodyne-to-rectified-cam0)')
    P2 = rows['P2'].reshape(3, 4)
    tr = rows.get('Tr', rows.get('Tr_velo_to_cam'))
    if tr is None or tr.size != 12:
        raise ValueError('Tr must contain 12 numbers')
    T_c0_l = np.eye(4, dtype=np.float64)
    T_c0_l[:3, :4] = tr.reshape(3, 4)
    R = T_c0_l[:3, :3]
    if np.linalg.det(R) < .98 or np.linalg.det(R) > 1.02 or np.linalg.norm(R.T@R-np.eye(3)) > .02:
        raise ValueError('Invalid LiDAR-to-Cam0 Tr rotation (possibly wrong KITTI calibration format)')
    return P2, T_c0_l


def parse_id(s: str) -> str:
    if s.startswith('camera_plane_'):
        return s
    return f'camera_plane_{s.removeprefix("P")}'


def backproject(u: np.ndarray, v: np.ndarray, z: np.ndarray, Kinv: np.ndarray) -> np.ndarray:
    pix = np.column_stack((u, v, np.ones_like(u)))
    return (pix @ Kinv.T) * z[:, None]


def fit_plane_tls(points: np.ndarray) -> dict[str, Any] | None:
    points = np.asarray(points, dtype=np.float64)
    if points.shape[0] < 3 or not np.isfinite(points).all():
        return None
    ctr = np.mean(points, axis=0)
    X = points - ctr
    eigenvalues, eigenvectors = np.linalg.eigh((X.T@X)/len(points))
    if eigenvalues[1] < 1e-10:
        return None
    normal = eigenvectors[:, 0]
    if normal[2] > 0:
        normal *= -1
    offset = -float(normal @ ctr)
    residual = points@normal + offset
    return {
        'normal': normal, 'offset_m': offset, 'centroid_m': ctr,
        'rmse_m': float(np.sqrt(np.mean(residual**2))),
        'median_absolute_residual_m': float(np.median(np.abs(residual))),
        'extent_plane_axis_std_m': [float(np.sqrt(max(eigenvalues[1],0))),
                                    float(np.sqrt(max(eigenvalues[2],0)))],
        'width_ratio': float(np.sqrt(max(eigenvalues[1],0)/max(eigenvalues[2],1e-12))),
        'inlier_count': int(len(points)),
    }


def ransac_plane(points: np.ndarray, threshold: float, iterations: int,
                 seed: int) -> tuple[np.ndarray, dict[str, Any] | None]:
    pts = np.asarray(points, dtype=np.float64)
    mask = np.zeros(len(pts), dtype=bool)
    if len(pts) < 3:
        return mask, None
    rng = np.random.default_rng(seed)
    best = 0
    best_error = np.inf
    for _ in range(iterations):
        a,b,c = pts[rng.choice(len(pts), size=3, replace=False)]
        n = np.cross(b-a, c-a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        d = np.abs((pts-a)@(n/norm))
        candidate = d < threshold
        count = int(candidate.sum())
        score = float(np.median(d[candidate])) if count else np.inf
        if count > best or count == best and score < best_error:
            best, best_error, mask = count,score,candidate
    if best < 3:
        return mask, None
    for _ in range(3):
        fit = fit_plane_tls(pts[mask])
        if fit is None:
            return mask, None
        new_mask = np.abs(pts@fit['normal']+fit['offset_m']) < threshold
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
        if mask.sum() < 3:
            return mask, None
    fit = fit_plane_tls(pts[mask]); return mask, fit


def floatsafe(x: float | None) -> float | None:
    if x is None or not np.isfinite(float(x)):
        return None
    return float(x)


def fit_json(fit: dict[str, Any] | None) -> dict[str, Any] | None:
    if fit is None:
        return None
    result = dict(fit)
    for k in ('normal','centroid_m'):
        result[k] = [float(x) for x in result[k]]
    return result


def angle_deg(n1: np.ndarray, n2: np.ndarray) -> float:
    n1=np.asarray(n1);n2=np.asarray(n2)
    c=float(np.clip(abs(n1@n2)/(np.linalg.norm(n1)*np.linalg.norm(n2)),0,1))
    return float(np.degrees(np.arccos(c)))


def project(P2: np.ndarray, T_c0_l: np.ndarray, xyz_lidar: np.ndarray,
            K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # P2 projects to actual rectified Camera2 pixels; no further R0_rect on Odometry Tr.
    X = np.concatenate((xyz_lidar, np.ones((len(xyz_lidar),1))),axis=1)
    h = X @ T_c0_l.T
    projected = h @ P2.T
    good = projected[:,2] > .2
    uv = np.full((len(xyz_lidar),2), np.nan, dtype=np.float64)
    uv[good] = projected[good,:2] / projected[good,2,None]
    # Recover the consistent metric Camera2 frame from P2 = K[I | b].
    cam2 = projected@np.linalg.inv(K).T
    return cam2, uv, good, projected[:,2]


def draw_overlays(background: np.ndarray, mask: np.ndarray, uv: np.ndarray,
                  is_inlier: np.ndarray, filename: Path, label: str) -> None:
    img = background.copy()
    colored = img.copy()
    colored[mask] = (200,130,80)
    img = cv2.addWeighted(img,.78,colored,.22,0)
    # LiDAR ROI candidate points: red=outlier, green=plane inlier.
    for p, is_ok in zip(uv, is_inlier):
        x,y = np.rint(p).astype(int)
        cv2.circle(img,(int(x),int(y)), 3, (70,225,70) if is_ok else (55,75,235), -1,cv2.LINE_AA)
    cv2.putText(img, f'{label}: green=LiDAR RANSAC plane, red=other ROI LiDAR',
                (10,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),3,cv2.LINE_AA)
    cv2.putText(img, f'{label}: green=LiDAR RANSAC plane, red=other ROI LiDAR',
                (10,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(245,245,245),1,cv2.LINE_AA)
    if not cv2.imwrite(str(filename),img):
        raise OSError(f'Cannot write {filename}')


def median_and_p90_abs(vals: np.ndarray) -> dict[str, float | None]:
    vals=vals[np.isfinite(vals)]
    return {
        'count': int(len(vals)),
        'signed_median_m': floatsafe(np.median(vals)) if len(vals) else None,
        'median_abs_m': floatsafe(np.median(np.abs(vals))) if len(vals) else None,
        'p90_abs_m': floatsafe(np.percentile(np.abs(vals),90)) if len(vals) else None,
    }


def main() -> int:
    a=parser().parse_args()
    logging.basicConfig(level=getattr(logging,a.log_level),format='%(levelname)s: %(message)s')
    if not 0 <= a.mask_erode_proc_px <= 10 or a.min_lidar_support < 3:
        raise ValueError('Invalid erosion/min LiDAR support settings')
    if a.ransac_threshold_m <= 0 or a.ransac_iters < 1 or not 0 < a.min_inlier_ratio <=1:
        raise ValueError('Invalid RANSAC settings')
    for p in [a.lidar,a.calib,a.depth,a.camera_json,a.plane_masks,a.plane_summary]:
        if not p.is_file(): raise FileNotFoundError(str(p))
    geom=json.loads(a.camera_json.read_text(encoding='utf-8'))
    depth=np.load(a.depth,allow_pickle=False)
    H,W=depth.shape
    if depth.ndim!=2 or H!=geom['height'] or W!=geom['width'] or geom.get('depth_type')!='camera_z_m':
        raise ValueError('Expected metric Camera optical-Z depth matching camera intrinsics image size')
    K=np.asarray(geom['K'],dtype=np.float64)
    Kinv=np.linalg.inv(K)
    if len(geom.get('distortion',[])) and np.any(np.abs(geom['distortion'])>1e-8):
        raise ValueError('KITTI Odometry camera2 images are rectified; nonzero distortion unsupported')
    P2, T_c0_l=read_calib(a.calib)
    if np.max(np.abs(P2[:,:3]-K))>2:
        raise ValueError('KITTI P2 intrinsics and camera-json differ: wrong sequence/calib or rectification')
    b=Kinv@P2[:,3]
    T_c2_l=T_c0_l.copy()
    T_c2_l[:3,3]+=b
    raw=np.fromfile(a.lidar,dtype='<f4')
    if raw.size==0 or raw.size%4!=0:
        raise ValueError('KITTI Velodyne bin should be nonempty float32 Nx4, xyzi')
    xyz=raw.reshape(-1,4)[:,:3].astype(np.float64)
    if not np.isfinite(xyz).all(): raise ValueError('NaN/inf in raw LiDAR')
    cam,uv,good,_=project(P2,T_c0_l,xyz,K)
    valid = good & np.isfinite(uv).all(axis=1) & (uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=0)&(uv[:,1]<H)
    cam,uv=cam[valid],uv[valid]
    # KITTI-LiDAR raster visibility proxy: one nearest measurement per Camera pixel.
    pix=np.rint(uv).astype(int)
    pix[:,0]=np.clip(pix[:,0],0,W-1);pix[:,1]=np.clip(pix[:,1],0,H-1)
    linear=pix[:,1].astype(np.int64)*W+pix[:,0]
    order=np.lexsort((cam[:,2],linear))
    _,first=np.unique(linear[order],return_index=True)
    keep=order[first]
    cam,uv,pix=cam[keep],uv[keep],pix[keep]
    mask_data=np.load(a.plane_masks,allow_pickle=False)
    summary=json.loads(a.plane_summary.read_text(encoding='utf-8'))
    by_id={r['id']:r for r in summary['planes']}
    ids=[parse_id(s) for s in a.plane_ids]
    for plane_id in ids:
        if plane_id not in by_id or plane_id not in mask_data.files:
            raise KeyError(f'{plane_id} missing in camera Plane summary or masks')
    if a.rgb is not None:
        base=cv2.imread(str(a.rgb),cv2.IMREAD_COLOR)
        if base is None or base.shape[:2]!=(H,W):
            raise ValueError('--rgb is unreadable or shape differs from metric depth')
    else:
        grey=np.zeros((H,W),np.uint8)
        ok=np.isfinite(depth)&(depth>0)
        if ok.any():
            lo,hi=np.percentile(depth[ok],[5,95]);hi=max(hi,lo+1e-5)
            grey[ok]=np.uint8(np.clip((depth[ok]-lo)/(hi-lo)*220+25,0,255))
        base=cv2.cvtColor(grey,cv2.COLOR_GRAY2BGR)
    out=a.output_dir.expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    report={
        'frame':546,
        'mode':'GT_KITTI_extrinsic_for_offline_diagnosis_ONLY',
        'warning':'This result uses KITTI GT extrinsic and possibly GT-fixed-pose SfM depth. Do NOT use it for calibration training or GT-free selection.',
        'inputs':{k:str(v.resolve()) if isinstance(v,Path) else v for k,v in {
            'lidar':a.lidar,'calib':a.calib,'camera_json':a.camera_json,'depth':a.depth,
            'plane_masks':a.plane_masks,'plane_summary':a.plane_summary,'rgb':a.rgb}.items()},
        'T_camera2_lidar_from_gt_calib':T_c2_l.tolist(),
        'lidar_points_raw':int(len(xyz)), 'lidar_points_projected_unique_pixels':int(len(cam)),
        'plane_results':[],
        'pair_results':[],
    }
    selected_scan_points = {}
    rows=[]
    for plane_id in ids:
        cfg=by_id[plane_id]
        small=mask_data[plane_id].astype(np.uint8)
        if small.ndim!=2:raise ValueError(f'{plane_id}: mask shape not 2-D')
        if a.mask_erode_proc_px:
            kw=2*a.mask_erode_proc_px+1
            small=cv2.erode(small,np.ones((kw,kw),np.uint8),iterations=1)
        native=cv2.resize(small,(W,H),interpolation=cv2.INTER_NEAREST).astype(bool)
        choose=native[pix[:,1],pix[:,0]]
        p=cam[choose];u=uv[choose];ip=pix[choose]
        item={'id':plane_id,'candidate_classification':cfg.get('classification'),
              'camera_patch_pixel_count_proc':int(cfg['pixel_count']),
              'projected_lidar_roi_points':int(len(p)),
              'mask_erode_proc_px':a.mask_erode_proc_px,
              'provisional_warning':'Mask only. LiDAR ROI membership does not prove identical physical wall.'}
        inliers=np.zeros(len(p),dtype=bool)
        selected_indexes=np.flatnonzero(choose)
        if len(p)>=a.min_lidar_support:
            inliers,lidar_fit=ransac_plane(p,a.ransac_threshold_m,a.ransac_iters,a.seed+int(cfg['index']))
            ratio=float(inliers.mean()) if len(inliers) else 0
            item['lidar_ransac_inlier_count']=int(inliers.sum())
            item['lidar_ransac_inlier_ratio']=ratio
            item['lidar_plane']=fit_json(lidar_fit)
            good_geometry=(lidar_fit is not None and inliers.sum()>=a.min_lidar_support
                           and ratio>=a.min_inlier_ratio and lidar_fit['width_ratio']>=a.min_width_ratio)
            if good_geometry:
                pix_in=ip[inliers];p_in=p[inliers]; uv_in=u[inliers]
                d=depth[pix_in[:,1],pix_in[:,0]].astype(np.float64)
                depth_ok=np.isfinite(d)&(d>.2)&(d<200)
                item['valid_depth_on_lidar_inliers']=int(depth_ok.sum())
                if int(depth_ok.sum())>=a.min_lidar_support:
                    p_measured=p_in[depth_ok];uv_measured=uv_in[depth_ok];d_good=d[depth_ok]
                    p_d=backproject(uv_measured[:,0],uv_measured[:,1],d_good,Kinv)
                    depth_errors=d_good-p_measured[:,2]
                    item['camera_z_minus_lidar_z_m']=median_and_p90_abs(depth_errors)
                    # Local camera-depth point estimate uses pixel-aligned support on the same surface.
                    cam_fit=fit_plane_tls(p_d)
                    item['camera_depth_plane_same_projected_support']=fit_json(cam_fit)
                    if cam_fit is not None:
                        item['lidar_to_da2_normal_angle_deg']=angle_deg(lidar_fit['normal'],cam_fit['normal'])
                        normal=cam_fit['normal']
                        offset=cam_fit['offset_m']
                        if float(normal@lidar_fit['normal'])<0:
                            normal=-normal;offset=-offset
                        item['lidar_to_da2_offset_difference_m']=abs(float(offset-lidar_fit['offset_m']))
                        item['lidar_points_to_da2_plane_m']=median_and_p90_abs(p_measured@normal+offset)
                        item['status']='COMPARISON_AVAILABLE_CHECK_PHYSICAL_MATCH_VISUALLY'
                    else:
                        item['status']='CAMERA_DEPTH_SAMPLES_DEGENERATE'
                else:
                    item['status']='TOO_FEW_VALID_DA2_DEPTH_SAMPLES'
            else:
                item['status']='NO_RELIABLE_DOMINANT_LIDAR_PLANE'
                reason=[]
                if lidar_fit is None:reason.append('insufficient 3D spread')
                if ratio<a.min_inlier_ratio:reason.append('low inlier ratio')
                if lidar_fit is not None and lidar_fit['width_ratio']<a.min_width_ratio:reason.append('near-collinear support')
                if inliers.sum()<a.min_lidar_support:reason.append('too few plane inliers')
                item['failure_reasons']=reason
        else:
            item['status']='INSUFFICIENT_LIDAR_ROI_POINTS'
            item['lidar_ransac_inlier_count']=0
        selected_scan_points[plane_id] = {
            'roi_indexes': selected_indexes,
            'inlier_indexes': selected_indexes[inliers],
        }
        draw_overlays(base,native,u,inliers,out/f'{plane_id}_overlay.png',plane_id)
        LOG.info('%s: ROI=%s; inliers=%s; %s',plane_id,len(p),int(inliers.sum()),item['status'])
        report['plane_results'].append(item)
        z_stats=item.get('camera_z_minus_lidar_z_m') or {}
        rows.append({
            'plane_id':plane_id,'status':item['status'],
            'lidar_roi_points':len(p),'lidar_inliers':int(inliers.sum()),
            'median_z_delta_m':z_stats.get('signed_median_m'),
            'median_abs_z_delta_m':z_stats.get('median_abs_m'),
            'normal_angle_deg':item.get('lidar_to_da2_normal_angle_deg'),
            'offset_abs_difference_m':item.get('lidar_to_da2_offset_difference_m'),
        })
    # Pairwise diagnostic: compare camera candidate normals with LiDAR normals
    # fitted independently on the corresponding projected support. Shared
    # LiDAR points are reported: agreement on overlapping support is not
    # independent physical-surface confirmation.
    result_map={r['id']:r for r in report['plane_results']}
    for name1, name2 in [('camera_plane_12','camera_plane_23'),
                         ('camera_plane_2','camera_plane_4')]:
        if name1 not in ids or name2 not in ids:
            continue
        r1,r2=result_map[name1],result_map[name2]
        cam_n1=np.array(by_id[name1]['normal_camera'])
        cam_n2=np.array(by_id[name2]['normal_camera'])
        lidar1=r1.get('lidar_plane');lidar2=r2.get('lidar_plane')
        idx1=selected_scan_points[name1]['inlier_indexes']
        idx2=selected_scan_points[name2]['inlier_indexes']
        shared=np.intersect1d(idx1,idx2)
        pair={
            'plane_ids':[name1,name2],
            'camera_candidate_normal_angle_deg':angle_deg(cam_n1,cam_n2),
            'lidar_fit_normal_angle_deg':None,
            'lidar_support_shared_point_count':int(len(shared)),
            'lidar_support_shared_fraction_smaller':float(len(shared)/max(1,min(len(idx1),len(idx2)))),
            'lidar_inlier_count_each':[int(len(idx1)),int(len(idx2))],
            'status':'INSUFFICIENT_INDEPENDENT_LIDAR_PLANES',
        }
        if (r1.get('status')=='COMPARISON_AVAILABLE_CHECK_PHYSICAL_MATCH_VISUALLY'
                and r2.get('status')=='COMPARISON_AVAILABLE_CHECK_PHYSICAL_MATCH_VISUALLY'
                and lidar1 and lidar2):
            n1=np.asarray(lidar1['normal'],dtype=np.float64)
            n2=np.asarray(lidar2['normal'],dtype=np.float64)
            d1,d2=float(lidar1['offset_m']),float(lidar2['offset_m'])
            if n1@n2 < 0:
                n2=-n2;d2=-d2
            pair['lidar_fit_normal_angle_deg']=angle_deg(n1,n2)
            pair['lidar_fit_offset_diff_m']=abs(d1-d2)
            pts1,pts2=cam[idx1],cam[idx2]
            pair['lidar_cross_plane_median_abs_distance_m']={
                f'{name1}_points_to_{name2}_plane':float(np.median(np.abs(pts1@n2+d2))),
                f'{name2}_points_to_{name1}_plane':float(np.median(np.abs(pts2@n1+d1))),
            }
            pair['status']='TWO_LIDAR_PLANES_AVAILABLE_VERIFY_SAME_WALL_AND_SHARED_SUPPORT'
        report['pair_results'].append(pair)
        LOG.info('%s+%s: Camera angle %.2f deg, LiDAR angle=%s, common LiDAR=%d',
                 name1,name2,pair['camera_candidate_normal_angle_deg'],
                 pair['lidar_fit_normal_angle_deg'],len(shared))
    with (out/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'output_dir':str(out),'lidar_projected_points':len(cam),
                      'plane_status':{r['id']:r['status'] for r in report['plane_results']}},
                     ensure_ascii=False,indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
