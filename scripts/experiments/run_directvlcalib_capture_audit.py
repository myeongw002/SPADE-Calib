#!/usr/bin/env python3
"""DirectVLCalib RAW64 fixed-data capture-range and bias diagnostic.

Reuse exact upstream preprocessed files, same Docker image, same NID bins.
Only initial SE3 and official registration_type change. GT starts are oracle
diagnostics, never deployment results. No learned matcher or solver edits.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from scipy.spatial.transform import Rotation
from run_directvlcalib_audit import pack,unpack,prefix,inside,execute,IMAGE
from run_scale_partition_sweep import read,dump,csv_write
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar,evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import validate_extrinsic


def trials(X0,G):
    yield "D0_HARD_BFGS","nid_bfgs",X0.copy()
    yield "D1_GT_BFGS","nid_bfgs",G.copy()
    for group,mag in (("D2",.05),("D3",.10)):
        for j,ax in enumerate("xyz"):
            for sign,label in ((1,"p"),(-1,"m")):
                X=G.copy();X[j,3]+=sign*mag
                yield f"{group}_T{ax}_{label}","nid_bfgs",X
    for j,ax in enumerate("xyz"):
        for sign,label in ((1,"p"),(-1,"m")):
            d=np.zeros(3);d[j]=sign*np.deg2rad(.5)
            X=G.copy();X[:3,:3]=Rotation.from_rotvec(d).as_matrix()@G[:3,:3]
            yield f"D4_R{ax}_{label}","nid_bfgs",X
    yield "D5_HARD_NM","nid_nelder_mead",X0.copy()
    yield "D6_GT_NM","nid_nelder_mead",G.copy()


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()


def distance(A,B):
    return float(np.linalg.norm(A[:3,3]-B[:3,3])),float(np.rad2deg(
        Rotation.from_matrix(A[:3,:3]@B[:3,:3].T).magnitude()))


def flat(e,p):
    return {p+"t_error_m":e["translation_error_total_m"],
            p+"r_error_deg":e["rotation_error_total_deg"],
            **{p+"t_error_"+ax+"_m":float(v) for ax,v in zip("xyz",e["translation_error_vector_camera_m"])},
            **{p+"r_error_"+ax+"_deg":float(v) for ax,v in zip("xyz",e["rotation_error_vector_camera_deg"])}}


def run(a):
    root=a.data.resolve();manifest=read(root/"manifest.json")
    source=root/"runs"/a.baseline_id
    baseline=read(source/"summary.json")
    row=next(x for x in baseline["results"] if x["arm"]=="RAW64" and x["status"]=="returned_transform")
    joint=source/"RAW64"/"joint"
    config=read(joint/"calib.json")
    names=[f"{f:06d}" for f in manifest["anchors"]]
    if baseline["anchors"]!=manifest["anchors"] or config["meta"]["bag_names"]!=names:
        raise ValueError("Baseline anchor mismatch")
    if config["camera"]!=manifest["camera"] or baseline["sequence"]!=manifest["sequence"]:
        raise ValueError("Baseline camera/sequence mismatch")
    X0=validate_extrinsic(np.asarray(manifest["T_camera_lidar"],float))
    B=unpack(config["results"]["T_lidar_camera"])
    np.testing.assert_allclose(unpack(config["results"]["init_T_lidar_camera"]),X0,atol=1e-10)
    np.testing.assert_allclose(B,row["T_camera_lidar"],atol=1e-10)
    if a.backend!="docker" or baseline["backend"]!="docker":
        raise ValueError("This fixed-image replay requires the original Docker backend")
    a.image_id=subprocess.check_output(["docker","image","inspect","--format","{{.Id}}",baseline["image_id"]],text=True).strip()
    if a.image_id!=baseline["image_id"]:raise ValueError("Docker image differs from RAW64 baseline")
    G=kitti_gt_camera_lidar(a.kitti/"data_odometry_calib"/"sequences"/manifest["sequence"]/"calib.txt",2)
    np.testing.assert_allclose(G[:3,3],row["extrinsic"]["translation_gt_camera_m"],atol=1e-10)
    # Upstream calibration reads PNG/PLY. Copy all upstream pair artifacts
    # into isolated per-trial directories to prevent overwriting the baseline.
    files=[joint/(n+ext) for n in names for ext in
           (".png",".ply","_lidar_intensities.png","_lidar_indices.png")]
    fingerprints={p.name:sha(p) for p in files}
    dst=root/"runs"/a.run_id;dst.mkdir(parents=True,exist_ok=False)
    dump(dst/"input_fingerprints.json",dict(files=fingerprints,baseline_config_sha256=sha(joint/"calib.json"),
         baseline_summary_sha256=sha(source/"summary.json"),image_id=a.image_id))
    # All directions fixed before observing results. Rotation perturbations
    # are left-applied in camera axes, with translation held fixed.
    results=[];detail=[]
    for label,method,X in trials(X0,G):
        if a.groups and label.split("_")[0] not in a.groups:continue
        t0,r0=distance(X,G)
        rec=dict(trial=label,method=method,status="failed",n_anchors=len(names),
                 **flat(evaluate_camera_lidar(X,G),"initial_"))
        start=time.monotonic()
        trial=dst/label;trial.mkdir()
        c=dict(config);c["results"]={"init_T_lidar_camera":pack(X)}
        try:
            for p in files:shutil.copyfile(p,trial/p.name)
            dump(trial/"calib.json",c)
            execute(prefix(a,root,True)+["calibrate",inside(a,root,trial),
                   "--registration_type",method,"--nid_bins","16","--auto_quit","--background"],
                   trial/"calibrate.log")
            final=read(trial/"calib.json")
            if final["meta"]["bag_names"]!=names or final["camera"]!=config["camera"]:
                raise ValueError("Upstream config changed")
            np.testing.assert_allclose(unpack(final["results"]["init_T_lidar_camera"]),unpack(pack(X)),rtol=0,atol=1e-10)
            Y=unpack(final["results"]["T_lidar_camera"])
            ct,cr=distance(Y,X);bt,br=distance(Y,B)
            e=evaluate_camera_lidar(Y,G)
            rec.update(status="returned_transform",**flat(e,""),
                 correction_t_m=ct,correction_r_deg=cr,delta_from_baseline_t_m=bt,
                 delta_from_baseline_r_deg=br,
                 translation_change_m=e["translation_error_total_m"]-t0,
                 rotation_change_deg=e["rotation_error_total_deg"]-r0,
                 translation_error_ratio=e["translation_error_total_m"]/t0 if t0>1e-9 else None,
                 rotation_error_ratio=e["rotation_error_total_deg"]/r0 if r0>1e-9 else None)
            extra=dict(T_camera_lidar=Y.tolist(),initial_T_camera_lidar=X.tolist(),extrinsic=e)
        except (OSError,ValueError,KeyError,RuntimeError,AssertionError,subprocess.CalledProcessError) as exc:
            rec["reason"]=str(exc);extra=dict(initial_T_camera_lidar=X.tolist())
        rec["seconds"]=time.monotonic()-start
        results.append(rec);detail.append(dict(**rec,**extra))
        csv_write(dst/"results.csv",results)
        dump(dst/"summary.json",dict(sequence=manifest["sequence"],anchors=manifest["anchors"],
             image_id=a.image_id,baseline=label_baseline(row),results=detail,
             warning="Fixed upstream RAW64 preprocessed data. GT/perturbed GT are oracle starts only. D0 replay checks numerical reproducibility. D5/D6 use official default Nelder-Mead settings; BFGS and NM are different official cost implementations, not a pure optimizer-only ablation. Returned transform is not proof of convergence. Inspect each calibrate.log; no objective comparison across solvers asserted. No GT-based parameter selection or deployment claim."))
        print(label,rec["status"],rec.get("t_error_m"),rec.get("r_error_deg"),flush=True)
        # Do not retain duplicate large image/cloud files; baseline remains intact.
        for p in files:
            q=trial/p.name
            if q.exists():q.unlink()
    if any(sha(p)!=fingerprints[p.name] for p in files):
        raise RuntimeError("Baseline input files changed")
    return int(any(r["status"]!="returned_transform" for r in results))


def recover(a):
    """Recover previously rejected outputs without running the solver again."""
    root=a.data.resolve();src=root/"runs"/a.recover_run
    doc=read(src/"summary.json");manifest=read(root/"manifest.json")
    baseline=read(root/"runs"/a.baseline_id/"summary.json")
    source=root/"runs"/a.baseline_id/"RAW64"/"joint"
    original=read(source/"calib.json")
    fingerprints=read(src/"input_fingerprints.json")
    if (doc["sequence"]!=manifest["sequence"] or doc["anchors"]!=manifest["anchors"]
        or doc["image_id"]!=baseline["image_id"] or doc["image_id"]!=fingerprints["image_id"]
        or sha(source/"calib.json")!=fingerprints["baseline_config_sha256"]
        or sha(root/"runs"/a.baseline_id/"summary.json")!=fingerprints["baseline_summary_sha256"]):
        raise ValueError("Recovery provenance mismatch")
    for name,h in fingerprints["files"].items():
        if sha(source/name)!=h:raise ValueError("Baseline input changed: "+name)
    G=kitti_gt_camera_lidar(a.kitti/"data_odometry_calib"/"sequences"/manifest["sequence"]/"calib.txt",2)
    X0=validate_extrinsic(np.asarray(manifest["T_camera_lidar"],float))
    B=unpack(original["results"]["T_lidar_camera"])
    expected={n:(m,X) for n,m,X in trials(X0,G)}
    dst=root/"runs"/a.run_id;dst.mkdir(parents=True,exist_ok=False)
    results=[]
    for row in doc["results"]:
        label=row["trial"];method,X=expected[label]
        rec=dict(row)
        try:
            if row["method"]!=method:raise ValueError("Method mismatch")
            np.testing.assert_allclose(row["initial_T_camera_lidar"],X,rtol=0,atol=1e-10)
            if row["status"]!="returned_transform":
                if not row.get("reason","").strip().startswith("Not equal to tolerance"):
                    raise ValueError("Not the known post-run assertion failure")
            final=read(src/label/"calib.json")
            if final["meta"]["bag_names"]!=original["meta"]["bag_names"] or final["camera"]!=original["camera"]:
                raise ValueError("Calibration config mismatch")
            actual=unpack(final["results"]["init_T_lidar_camera"])
            np.testing.assert_allclose(actual,unpack(pack(X)),rtol=0,atol=1e-10)
            Y=unpack(final["results"]["T_lidar_camera"])
            if not (src/label/"calibrate.log").is_file():raise ValueError("Missing original execution log")
            if row["status"]=="returned_transform":
                np.testing.assert_allclose(Y,row["T_camera_lidar"],rtol=0,atol=1e-10)
            t0,r0=distance(X,G);ct,cr=distance(Y,X);bt,br=distance(Y,B)
            e=evaluate_camera_lidar(Y,G)
            rec.pop("reason",None)
            rec.update(status="returned_transform",recovered=row["status"]!="returned_transform",
                       **flat(e,""),correction_t_m=ct,correction_r_deg=cr,
                       delta_from_baseline_t_m=bt,delta_from_baseline_r_deg=br,
                       translation_change_m=e["translation_error_total_m"]-t0,
                       rotation_change_deg=e["rotation_error_total_deg"]-r0,
                       translation_error_ratio=e["translation_error_total_m"]/t0 if t0>1e-9 else None,
                       rotation_error_ratio=e["rotation_error_total_deg"]/r0 if r0>1e-9 else None,
                       T_camera_lidar=Y.tolist(),extrinsic=e,
                       serialized_initial_max_abs_diff=float(np.max(np.abs(actual-X))))
        except (OSError,ValueError,KeyError,AssertionError,RuntimeError) as exc:
            rec.update(status="failed",recovery_error=str(exc))
        results.append(rec)
        print(label,rec["status"],rec.get("t_error_m"),rec.get("r_error_deg"),flush=True)
    dump(dst/"summary.json",dict(doc,results=results,recovery_source=str(src),
        warning=doc["warning"]+" Recovery only: no optimization rerun; compare serialized initializer to its canonical quaternion round-trip. Original logs remain in recovery_source."))
    csv_write(dst/"results.csv",[{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in results])
    return int(any(r["status"]!="returned_transform" for r in results))


def label_baseline(row):
    return {k:row[k] for k in ("initial_t_error_m","initial_r_error_deg","t_error_m","r_error_deg","T_camera_lidar")}


def self_test():
    G=np.eye(4);G[:3,:3]=Rotation.from_euler("xyz",[20,-10,30],degrees=True).as_matrix()
    G[:3,3]=[.1,-.2,.3];X0=G.copy();X0[0,3]+=.16
    ts=list(trials(X0,G));assert len(ts)==22 and len({t[0] for t in ts})==22
    for label,_,X in ts:
        np.testing.assert_allclose(unpack(pack(X)),X,atol=1e-12)
        t,r=distance(X,G)
        if label.startswith(("D2","D3")):
            np.testing.assert_allclose([t,r],[.05 if label.startswith("D2") else .10,0],atol=1e-10)
        if label.startswith("D4"):
            np.testing.assert_allclose([t,r],[0,.5],atol=1e-10)
    # KITTI calibration rotations have finite decimal precision, so the
    # serialization invariant is against the quaternion-normalized matrix.
    noisy=G.copy();noisy[:3,:3]*=1+4e-8
    canonical=unpack(pack(noisy))
    np.testing.assert_allclose(unpack(pack(canonical)),canonical,rtol=0,atol=1e-10)
    print("22 fixed starts, camera-axis perturbations and inverse-SE3 checks passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path);p.add_argument("--kitti",type=Path)
    p.add_argument("--baseline-id",default="baseline64");p.add_argument("--run-id",default="raw64_capture_audit")
    p.add_argument("--recover-run",help="Recover previous post-run assertion failures without invoking Docker")
    p.add_argument("--groups",nargs="+",choices=[f"D{i}" for i in range(7)])
    p.add_argument("--gpu",action="store_true");p.add_argument("--xauthority",type=Path)
    p.add_argument("--self-test",action="store_true")
    p.set_defaults(backend="docker",image=IMAGE)
    a=p.parse_args()
    if a.self_test:self_test();return 0
    if not a.data or not a.kitti:p.error("--data and --kitti required")
    if any(Path(x).name!=x or x in ("",".","..") for x in (a.baseline_id,a.run_id)):
        p.error("Invalid run ID")
    if a.recover_run:
        if Path(a.recover_run).name!=a.recover_run or a.recover_run in ('.','..'):p.error('Invalid recovery source')
        return recover(a)
    return run(a)


if __name__=="__main__":
    raise SystemExit(main())
