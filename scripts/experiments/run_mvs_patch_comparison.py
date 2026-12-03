#!/usr/bin/env python3
"""MVS4 pilot: P1 replay, P2 normal-stratified RANSAC, P3 3D regions,
P4 image-patch local RANSAC + multi-view support on the same fused sample.
No GT, LiDAR, extrinsic or scale fitting. Outputs MVS3-compatible arm folders.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import struct
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from spade_calib.camera.mvs_planes import (
    Settings, fit, describe, inliers, direction_ok, extract_one, normal_rank,
)
from spade_calib.correspondence.sfm_lidar_planes import _largest_connected
from spade_calib.io.colmap import load_registered_images


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def finalize(p, n, ids, cfg, min_fraction=0.5):
    ids = np.unique(ids)
    original = len(ids)
    if original < cfg.min_points:
        return None
    for _ in range(12):
        if len(ids) < cfg.min_points or len(ids) < min_fraction * original:
            return None
        ids = ids[_largest_connected(p[ids], cfg.connectivity_m)]
        if len(ids) < cfg.min_points or len(ids) < min_fraction * original:
            return None
        m, d, b, spread = fit(p[ids])
        keep = inliers(p[ids], n[ids], m, d, cfg, True)
        if keep.all():
            if not direction_ok(m, "nonground", cfg):
                return None
            row = describe(p, n, ids, m, d, b, spread)
            if min(row["inplane_extent_p05_p95_m"]) < cfg.min_extent_m:
                return None
            return ids, row
        ids = ids[keep]
    return None


def p2(p, n, ids, cfg):
    """Same triplet RANSAC as P1, independently within dominant normal bins."""
    rng = np.random.default_rng(cfg.seed + 1)
    bins = np.argmax(np.abs(n[ids]), axis=1)
    rows = []
    for axis in range(3):
        left = ids[bins == axis]
        for _ in range(cfg.max_planes):
            patch = extract_one(p, n, left, cfg, True, "nonground", rng)
            if patch is None:
                break
            support, row = patch
            rows.append((support, {**row, "proposal_axis": axis}))
            left = left[~np.isin(left, support)]
    return rows


def components(p, n, edges, cfg):
    """Undirected adjacency with symmetric local tangent residual and normal gate."""
    if len(edges):
        i, j = edges.T
        delta = p[j] - p[i]
        keep = ((np.abs(np.einsum("ij,ij->i", n[i], n[j])) >=
                 np.cos(np.deg2rad(cfg.normal_deg))) &
                (np.abs(np.einsum("ij,ij->i", n[i], delta)) <= cfg.distance_m) &
                (np.abs(np.einsum("ij,ij->i", n[j], delta)) <= cfg.distance_m) &
                (np.linalg.norm(delta, axis=1) <= cfg.connectivity_m))
        i, j = i[keep], j[keep]
    else:
        i = j = np.empty(0, dtype=int)
    graph = coo_matrix((np.ones(len(i), dtype=np.uint8), (i, j)),
                       shape=(len(p), len(p))).tocsr()
    _, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)


def p3(p, n, ids, cfg):
    if len(ids) < cfg.min_points:
        return []
    q = p[ids]
    _, nbr = cKDTree(q).query(q, k=min(13, len(q)), workers=1)
    edges = np.column_stack([np.repeat(np.arange(len(q)), nbr.shape[1]-1),
                             nbr[:, 1:].ravel()])
    result = []
    for g in components(q, n[ids], edges, cfg):
        patch = finalize(p, n, ids[g], cfg)
        if patch is not None:
            result.append(patch)
    return result


def read_dense(path, channels):
    with Path(path).open("rb") as f:
        fields = []
        for _ in range(3):
            token = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"&":
                    break
                if not ch or len(token) > 12 or not ch.isdigit():
                    raise ValueError(f"Invalid COLMAP map header: {path}")
                token.extend(ch)
            fields.append(int(token))
        w, h, c = fields
        if min(w, h) < 1 or c != channels:
            raise ValueError(f"Invalid COLMAP map shape: {path}")
        data = np.fromfile(f, dtype="<f4")
    if data.size != w*h*c:
        raise ValueError(f"Invalid COLMAP map payload: {path}")
    return data.reshape(c, h, w).transpose(1, 2, 0)


def cameras(folder):
    """Only undistorted SIMPLE_PINHOLE/PINHOLE accepted; fail closed."""
    result = {}
    binary = folder / "cameras.bin"
    if binary.exists():
        with binary.open("rb") as f:
            count, = struct.unpack("<Q", f.read(8))
            for _ in range(count):
                cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
                if model not in (0, 1):
                    raise ValueError(f"Unsupported undistorted camera model {model}")
                par = struct.unpack("<" + "d"*(3 if model == 0 else 4),
                                    f.read(24 if model == 0 else 32))
                result[cid] = (w, h, par)
    else:
        for line in (folder/"cameras.txt").read_text().splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            cid, model, w, h, *par = line.split()
            if model not in ("SIMPLE_PINHOLE", "PINHOLE"):
                raise ValueError(f"Unsupported undistorted camera model {model}")
            if len(par) != (3 if model == "SIMPLE_PINHOLE" else 4):
                raise ValueError("Invalid camera parameter count")
            result[int(cid)] = (int(w), int(h), tuple(map(float, par)))
    return result


def view_geometry(depth, normals, camera, R, t, Ra, ta, scale, step):
    """Backproject z-depth using COLMAP stereo fusion's integer row/col convention."""
    h, w = depth.shape
    W, H, par = camera
    fx, fy, cx, cy = (par[0], par[0], par[1], par[2]) if len(par)==3 else par
    # COLMAP MVS may resize an already-undistorted image.
    fx, cx = fx*w/W, cx*w/W
    fy, cy = fy*h/H, cy*h/H
    if min(fx, fy, scale) <= 0:
        raise ValueError("Invalid camera/scale")
    v, u = np.mgrid[0:h:step, 0:w:step]
    z = depth[::step, ::step]
    q = np.stack([(u-cx)*z/fx, (v-cy)*z/fy, z], axis=-1)
    m = normals[::step, ::step].astype(float)
    mag = np.linalg.norm(m, axis=-1)
    valid = (np.isfinite(q).all(-1) & np.isfinite(m).all(-1) &
             (z > 0) & (mag > 1e-8))
    m = m / np.where(valid, mag, 1)[..., None]
    # Row-vector equivalent of x_a = s*(Ra*R.T*(x_i-t)+ta).
    A = Ra @ R.T
    p = scale * ((q-t)@A.T+ta)
    n = m@A.T
    return p, n, valid


def local_patch(q, m, cfg, rng, trials=32):
    """One-point normal hypotheses followed by TLS and normal/distance trimming."""
    if len(q) < 24:
        return None
    best = None
    for k in rng.choice(len(q), min(trials, len(q)), replace=False):
        normal = m[k]
        if not direction_ok(normal, "nonground", cfg):
            continue
        hit = np.flatnonzero(inliers(q, m, normal, -float(normal@q[k]), cfg, True))
        if best is None or len(hit) > len(best):
            best = hit
    if best is None or len(best) < max(24, .6*len(q)):
        return None
    for _ in range(8):
        if len(best) < max(24, .6*len(q)):
            return None
        normal, d, _, _ = fit(q[best])
        keep = inliers(q[best], m[best], normal, d, cfg, True)
        if keep.all():
            return best, normal, d
        best = best[keep]
    return None


def p4(p, n, ids, cfg, segment, view_stride, pixel_step, patch_px):
    rep = read(segment/"report.json")
    dense = segment/"dense"
    records = load_registered_images(dense/"sparse")
    cams = cameras(dense/"sparse")
    Ra = np.array(rep["anchor_R_camera_world"])
    ta = np.array(rep["anchor_t_camera_world"])
    scale = float(rep["sfm_scale_to_metric"])
    if set(records) != set(rep["selected_images"]):
        raise ValueError("MVS image membership mismatch")
    anchor = records[rep["anchor_image"]]
    aq = np.asarray(anchor.qvec_wxyz)
    if (not np.allclose(Rotation.from_quat(aq[[1,2,3,0]]).as_matrix(), Ra, atol=1e-6)
            or not np.allclose(anchor.tvec, ta, atol=1e-7)):
        raise ValueError("Anchor pose mismatch")
    names = list(dict.fromkeys(rep["selected_images"][::view_stride] +
                               [rep["anchor_image"], rep["selected_images"][-1]]))
    if not len(ids):
        return [], {"views":0, "local_candidates":0}
    tree = cKDTree(p[ids])
    rng = np.random.default_rng(cfg.seed+2)
    groups = []
    raw_candidates = 0
    valid_pixels = 0
    size = max(6, patch_px//pixel_step)
    stride = max(1, size//2)
    cos = np.cos(np.deg2rad(cfg.normal_deg))
    # Store unique fused sample support; repeated views are not extra points.
    for view, name in enumerate(names):
        rec = records[name]
        d = read_dense(dense/"stereo"/"depth_maps"/(name+".geometric.bin"), 1)[..., 0]
        m = read_dense(dense/"stereo"/"normal_maps"/(name+".geometric.bin"), 3)
        if m.shape[:2] != d.shape:
            raise ValueError("Depth/normal dimensions mismatch")
        q = np.array(rec.qvec_wxyz)
        R = Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
        P, N, valid = view_geometry(d, m, cams[rec.camera_id], R, np.array(rec.tvec),
                                      Ra, ta, scale, pixel_step)
        valid &= (np.linalg.norm(P, axis=-1) >= 1) & (np.linalg.norm(P, axis=-1) <= cfg.max_range_m)
        valid_pixels += int(valid.sum())
        H, W = valid.shape
        for y in range(0, H, stride):
            for x in range(0, W, stride):
                mask = valid[y:y+size, x:x+size]
                if mask.sum() < 24:
                    continue
                a = P[y:y+size, x:x+size][mask]
                b = N[y:y+size, x:x+size][mask]
                hit = local_patch(a, b, cfg, rng)
                if hit is None:
                    continue
                chosen, normal, offset = hit
                # Match only nearby, normal/offset-consistent points of fixed sample.
                dist, jj = tree.query(a[chosen], k=1, workers=1)
                support = np.unique(ids[jj[dist <= .20]])
                support = support[inliers(p[support], n[support], normal, offset, cfg, True)]
                if len(support) < 8:
                    continue
                raw_candidates += 1
                # Merge only overlapping finite supports with compatible equations.
                matching = []
                for j, g in enumerate(groups):
                    sign = 1 if normal@g["n"] >= 0 else -1
                    if abs(normal@g["n"]) < cos or abs(offset-sign*g["d"]) > cfg.distance_m:
                        continue
                    overlap = len(np.intersect1d(support, g["ids"], assume_unique=True))
                    if overlap >= max(3, .2*min(len(support), len(g["ids"]))):
                        matching.append(j)
                if matching:
                    # Keep a stable representative plane until common-support TLS.
                    first = groups[matching[0]]
                    for j in reversed(matching[1:]):
                        other = groups.pop(j)
                        # Prevent incompatible transitive merges.
                        sign = 1 if first["n"]@other["n"] >= 0 else -1
                        if (abs(first["n"]@other["n"]) >= cos and
                                abs(first["d"]-sign*other["d"]) <= cfg.distance_m):
                            first["ids"] = np.union1d(first["ids"], other["ids"])
                            first["views"].update(other["views"])
                        else:
                            groups.append(other)
                    first["ids"] = np.union1d(first["ids"], support)
                    first["views"].add(view)
                else:
                    groups.append({"ids":support, "n":normal, "d":offset, "views":{view}})
        print(f"P4 view {view+1}/{len(names)}: {len(groups)} groups", flush=True)
    result = []
    for g in groups:
        if len(g["views"]) < 2:
            continue
        hit = finalize(p, n, g["ids"], cfg)
        if hit is not None:
            support, row = hit
            result.append((support, {**row, "proposal_view_count":len(g["views"]),
                                     "proposal_views":[names[i] for i in sorted(g["views"])]}))
    return result, {"views":len(names), "valid_sampled_pixels":valid_pixels,
                    "local_candidates":raw_candidates, "merged_groups":len(groups),
                    "view_count_note":"proposal views before final support trim; not independent observations"}


def select(rows, p, n, cfg, cap):
    """Common count-ranked, disjoint-support selection; no axis quota."""
    used = np.zeros(len(p), bool)
    result = []
    for ids, row in sorted(rows, key=lambda x: -len(x[0])):
        hit = finalize(p, n, ids[~used[ids]], cfg)
        if hit is None:
            continue
        ii, info = hit
        extra = {k:v for k,v in row.items() if k.startswith("proposal_")}
        result.append((ii, {**info, **extra}))
        used[ii] = True
        if len(result) == cap:
            break
    return result


def normal_audit(n, ids):
    a = np.abs(n[ids])
    return {"count":len(ids), "dominant_xyz_counts":np.bincount(
        np.argmax(a, axis=1), minlength=3).tolist(),
        "within_20deg_xyz_counts":(a >= np.cos(np.deg2rad(20))).sum(0).tolist()}


def export(folder, baseline, sample, ground, rows, arm, diag):
    folder.mkdir(parents=True, exist_ok=False)
    # P1 key is a compatibility adapter for the existing MVS3 validator.
    np.savez_compressed(folder/"sampled.npz", **sample)
    np.save(folder/"G1_indices.npy", ground)
    (folder/"P1").mkdir()
    np.savez_compressed(folder/"P1"/"indices.npz",
                        **{f"plane_{i:02d}":ids for i,(ids,_) in enumerate(rows)})
    rr = [{"patch_id":i, **r} for i,(_,r) in enumerate(rows)]
    write(folder/"P1"/"planes.json", rr)
    g = baseline["ground"]["G1"]
    out = {"method":arm, "input_ply":baseline["input_ply"], "ground":{"G1":g},
           "settings":baseline["settings"], "diagnostics":diag,
           "arms":{"P1":{"planes":rr, "plane_count":len(rr),
                         "translation_proxy_with_ground":normal_rank([g]+rr)}}}
    write(folder/"summary.json", out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True, help="Existing MVS2 segment folder")
    ap.add_argument("--segment", type=Path, help="MVS1 segment folder; required for P4")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--full-cloud", type=Path, help="Optional original metric fused PLY for pre-sampling normal audit")
    ap.add_argument("--arms", nargs="+", choices=["P1","P2","P3","P4"], default=["P1","P2","P3"])
    ap.add_argument("--view-stride", type=int, default=5)
    ap.add_argument("--pixel-step", type=int, default=4)
    ap.add_argument("--patch-px", type=int, default=64)
    a = ap.parse_args()
    if min(a.view_stride,a.pixel_step,a.patch_px) < 1 or len(set(a.arms)) != len(a.arms):
        ap.error("Positive settings and unique arms required")
    if "P4" in a.arms and a.segment is None:
        ap.error("--segment required for P4")
    if a.out.exists():
        raise FileExistsError("Use fresh output directory")
    base = read(a.baseline/"summary.json")
    if base["ground"]["G1"]["status"] != "ok":
        raise ValueError("Baseline G1 failed")
    if a.segment is not None and Path(base["input_ply"]).parts[-3] != a.segment.name:
        raise ValueError("Baseline and MVS segment mismatch")
    cfg = Settings(**base["settings"])
    with np.load(a.baseline/"sampled.npz") as f:
        sample = {k:f[k] for k in f.files}
    p, n, ids = sample["xyz_m"], sample["normals"], sample["remaining_indices"]
    ground = np.load(a.baseline/"G1_indices.npy")
    a.out.mkdir(parents=True)
    report = {"normal_audit_all":normal_audit(n, np.arange(len(n))),
              "normal_audit_nonground":normal_audit(n, ids), "arms":{},
              "warning":"Fixed sampled geometry. Candidate extraction budgets differ; no GT or calibration. P4 validates only support also present in fused sample."}
    if a.full_cloud is not None:
        import open3d as o3d
        pc = o3d.io.read_point_cloud(str(a.full_cloud))
        if not pc.has_normals():
            raise ValueError("Full cloud needs normals")
        xyz, ns = np.asarray(pc.points), np.asarray(pc.normals)
        mag = np.linalg.norm(ns, axis=1)
        rad = np.linalg.norm(xyz, axis=1)
        keep = np.flatnonzero(np.isfinite(xyz).all(1) & np.isfinite(ns).all(1) & (mag > 1e-8) & (rad >= 1) & (rad <= cfg.max_range_m))
        _, vi = np.unique(np.floor(xyz[keep]/cfg.voxel_m).astype(np.int64), axis=0, return_index=True)
        report["normal_audit_full_voxel"] = normal_audit(ns[keep]/mag[keep,None], vi)
    write(a.out/"summary.json",report)
    for arm in a.arms:
        start = time.monotonic()
        diag = {}
        if arm == "P1":
            with np.load(a.baseline/"P1"/"indices.npz") as f:
                selected = [(f[f"plane_{r['patch_id']:02d}"], r)
                            for r in base["arms"]["P1"]["planes"]]
            candidates = selected
        else:
            if arm == "P2":
                candidates = p2(p,n,ids,cfg)
            elif arm == "P3":
                candidates = p3(p,n,ids,cfg)
            else:
                candidates,diag = p4(p,n,ids,cfg,a.segment,a.view_stride,a.pixel_step,a.patch_px)
            selected = select(candidates,p,n,cfg,cfg.max_planes)
        diag.update(candidate_count=len(candidates), candidate_rank=normal_rank(
            [base["ground"]["G1"]]+[r for _,r in candidates]),
            candidate_normals=[r["normal"] for _,r in candidates],
            selected_count=len(selected), elapsed_seconds=time.monotonic()-start)
        # Save all valid candidate normals separately; top-12 cap may suppress rare directions.
        out = export(a.out/arm,base,sample,ground,selected,arm,diag)
        if arm != "P1":
            np.savez_compressed(a.out/arm/"all_candidate_indices.npz", **{f"plane_{i:02d}":ii for i,(ii,_) in enumerate(candidates)})
            write(a.out/arm/"all_candidates.json", [{"patch_id":i, **row} for i,(_,row) in enumerate(candidates)])
        report["arms"][arm] = {"diagnostics":diag, **out["arms"]["P1"]}
        write(a.out/"summary.json",report)
        print(f"{arm}: {len(candidates)} candidates, {len(selected)} selected",flush=True)


if __name__ == "__main__":
    main()
