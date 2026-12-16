#!/usr/bin/env python3
"""MVS8: input-extrinsic dependency pilot, reusing MVS7 fixed-pose reconstruction.

D0 = archived C2 oracle; D1/D2 = HE/B4c pose construction (GT only for
evaluation); optional controlled +/- 0.30m X/Z and +/- 1deg camera-Y rotation.
All arms use archived A0, original C0 fixed overlap ROI, R0/R1 SE3 P2P.
No BA, joint refinement, scale fitting, or GT-based parameter tuning.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from prepare_mvs_pose_ablation import (
    anchor_relative, pose_array, read, write, refit_tracks,
)
from spade_calib.camera.segment_mvs import read_text_model
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.lidar.trajectory import GlimTrajectory
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar, evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import validate_extrinsic

ARMS = ("D1", "D2", "D3_xp", "D3_xm", "D3_zp", "D3_zm", "D4_yp", "D4_ym")
HERE = Path(__file__).resolve().parent


def make_inputs(Xgt, Xhe, Xb):
    """Perturb translation in camera axes; rotate about fixed camera-frame t."""
    ans = {"D1": Xhe.copy(), "D2": Xb.copy()}
    for axis, key in ((0, "x"), (2, "z")):
        for sign, suffix in ((1, "p"), (-1, "m")):
            X = Xgt.copy()
            X[axis, 3] += sign * .30
            ans[f"D3_{key}{suffix}"] = X
    for sign, suffix in ((1, "p"), (-1, "m")):
        X = Xgt.copy()
        X[:3, :3] = Rotation.from_rotvec([0, np.deg2rad(sign), 0]).as_matrix() @ X[:3, :3]
        ans[f"D4_y{suffix}"] = X
    return ans


def error_summary(X, Y, Xgt):
    a = evaluate_camera_lidar(X, Xgt)
    b = evaluate_camera_lidar(Y, Xgt)
    result = {"input_gt_error": a, "output_gt_error": b,
              "output_T_camera_lidar": Y.tolist(),
              "input_to_output_translation_m": float(np.linalg.norm(Y[:3,3]-X[:3,3])),
              "input_to_output_rotation_deg": float(Rotation.from_matrix(Y[:3,:3] @ X[:3,:3].T).magnitude()*180/np.pi)}
    for label, unit in (("translation", "m"), ("rotation", "deg")):
        u = np.asarray(a[f"{label}_error_vector_camera_{unit}"])
        v = np.asarray(b[f"{label}_error_vector_camera_{unit}"])
        # Ratio <1 = contraction of norm; signed gain exposes identity reproduction.
        denom = float(u @ u)
        result[f"{label}_norm_ratio"] = float(np.linalg.norm(v)/np.sqrt(denom)) if denom>1e-16 else None
        result[f"{label}_retained_input_component"] = float(u @ v / denom) if denom>1e-16 else None
        result[f"{label}_orthogonal_output_error"] = float(np.linalg.norm(v-u*(u@v/denom))) if denom>1e-16 else None
    return result


def launch(args):
    print("+", " ".join(map(str,args)), flush=True)
    subprocess.run(list(map(str,args)), check=True)


def rows_from(reg, X, Xgt, starts):
    result = {}
    for direction in ("R0", "R1"):
        for label in starts:
            row = reg["source_results"]["A0"]["runs"][f"{direction}_{label}_o3d_point"]
            Y = validate_extrinsic(np.asarray(row["final_T_camera_lidar"],float))
            ans = error_summary(X,Y,Xgt)
            ans["registration_initial_T_camera_lidar"] = row["initial_T_camera_lidar"]
            ans["registration_initial_gt_error"] = row["initial_gt_error"]
            ans["final_metrics"] = row["final_metrics"]
            result[f"{direction}_{label}"] = ans
    return result


def cloud_ok(p):
    r = read(p/"report.json")
    if r["status"] != "ok" or r["backends"]["pycolmap"]["status"] != "ok" or not (p/"pycolmap/cloud_anchor_camera_m.ply").stat().st_size:
        raise ValueError(f"Incomplete MVS: {p}")
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--b4",type=Path,required=True)
    p.add_argument("--c0",type=Path,required=True,help="Original C0 segment_XX directory")
    p.add_argument("--c2",type=Path,required=True,help="Existing MVS7 C2 segment_XX directory")
    p.add_argument("--c2-reg",type=Path,required=True,help="Existing MVS7 C2 registration folder")
    p.add_argument("--calib",type=Path,required=True)
    p.add_argument("--image-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reg-python",default=sys.executable)
    p.add_argument("--gpu-index",default="0")
    p.add_argument("--arms",nargs="+",choices=ARMS,default=["D1","D2"])
    a=p.parse_args()
    if len(set(a.arms))!=len(a.arms):p.error("Duplicate arms")
    if a.out.exists():raise FileExistsError("Fresh output required; preserve previous partial results")
    rep=cloud_ok(a.c0); oracle=cloud_ok(a.c2)
    seg=int(a.c0.name.removeprefix("segment_"))
    names=rep["selected_images"]; anchor=names.index(rep["anchor_image"])
    scale=float(rep["sfm_scale_to_metric"])
    if (oracle["selected_images"]!=names or oracle["anchor_image"]!=rep["anchor_image"]
        or not np.isclose(oracle["sfm_scale_to_metric"],scale,rtol=1e-9,atol=0)
        or oracle.get("pose_ablation",{}).get("arm")!="C2"):
        raise ValueError("D0 must be matching MVS7 C2")
    baseline=read(a.c2_reg/"summary.json")
    if (baseline["segment"]!=seg or baseline["anchor"]!=rep["anchor_frame"]
        or baseline.get("pose_ablation",{}).get("arm")!="C2"
        or baseline["settings"]["iterations"]!=50 or baseline["settings"]["roi_distance_m"]!=3.
        or baseline["settings"]["stages"]!=[[.5,1.5],[.2,.6],[.1,.25]]):
        raise ValueError("D0 registration settings mismatch")
    cfg=read(a.run/"config.json")
    if int(cfg.get("camera_index",2))!=2:raise ValueError("Expected Camera2")
    he=read(a.run/"segmented_handeye.json")["fit"]
    hs=next(x for x in he["segments"] if int(x["segment_id"])==seg)
    if not np.isclose(scale,hs["sfm_scale_to_metric"],rtol=1e-9,atol=0) or set(names)!=set(hs["image_names"]):
        raise ValueError("Expected complete stride-1 archived HE segment")
    Xhe=validate_extrinsic(np.asarray(he["T_camera_lidar"],float))
    b=read(a.b4/"summary.json" if a.b4.is_dir() else a.b4)["experiments"]["B4c_w0.1"]
    if not b.get("success"):raise ValueError("B4c unsuccessful")
    Xb=validate_extrinsic(np.asarray(b["final"]["T_camera_lidar"],float))
    Xgt=kitti_gt_camera_lidar(a.calib,2)
    for key,X in (("HE",Xhe),("B4c",Xb),("GT_oracle",Xgt)):
        for direction in ("R0","R1"):
            row=baseline["source_results"]["A0"]["runs"][f"{direction}_{key}_o3d_point"]
            if not np.allclose(row["initial_T_camera_lidar"],X,rtol=0,atol=1e-8):
                raise ValueError("D0 start mismatch")
    model=read_text_model(a.c0/"sparse")
    if set(model[1])!=set(names):raise ValueError("C0 sparse membership mismatch")
    import pycolmap
    if not str(pycolmap.__version__).startswith("4.2."):
        raise RuntimeError("Use existing CUDA PyCOLMAP 4.2.x environment")
    rec=pycolmap.Reconstruction(str(a.c0/"sparse"))
    g=GlimTrajectory.from_array(np.loadtxt(cfg["glim"],ndmin=2))
    frames=np.array([frame_id_from_name(n) for n in names])
    idx=frames-int(cfg.get("glim_first_frame",0))
    if idx.min()<0 or idx.max()>=len(g.positions):raise ValueError("GLIM frame range")
    L=pose_array(Rotation.from_quat(g.quaternions_xyzw[idx]).as_matrix(),g.positions[idx])
    inputs=make_inputs(Xgt,Xhe,Xb)
    a.out.mkdir(parents=True)
    report={"status":"running","segment":seg,"anchor_frame":int(frames[anchor]),
            "settings":{"mvs":{"max_image_size":1600,"number_views":8,"fusion_views":3,"image_stride":1},
                        "track":{"max_reprojection_px":4.,"min_angle_deg":1.},
                        "registration":"A0 fixed C0 ROI, R0/R1 P2Point SE3, 50 iterations/stage"},
            "D0":{"source":str(a.c2_reg.resolve()),"oracle":True,"input_T_camera_lidar":Xgt.tolist(),
                  "runs":rows_from(baseline,Xgt,Xgt,("HE","B4c","GT_oracle"))},
            "arms":{},"warning":"D1/D2 pose inputs are GT-free assuming archived HE/B4c are GT-free. D0/D3/D4 are oracle. GT starts and scoring use GT. No independent held-out test. D0 reused, not recomputed."}
    write(a.out/"summary.json",report)
    for arm in a.arms:
        X=inputs[arm]
        T=anchor_relative(L @ np.linalg.inv(X),anchor)
        folder=a.out/arm
        sparse=folder/"sparse"
        stats=refit_tracks(model,names,T,scale,rec.cameras,sparse,4.,1.)
        checked=pycolmap.Reconstruction(str(sparse))
        if len(checked.images)!=len(names) or len(checked.points3D)!=stats["points"]:
            raise ValueError("Sparse round-trip mismatch")
        meta={"arm":arm,"experiment":"MVS8","oracle":arm not in ("D1","D2"),
              "anchor_image":rep["anchor_image"],"encoding_scale_to_metric":scale,
              "source_mvs":str(a.c0.resolve()),"track_settings":stats,
              "input_T_camera_lidar":X.tolist()}
        write(sparse/"pose_ablation.json",meta)
        np.savez(folder/"poses_metric.npz",frames=frames,poses=T)
        entry={"provenance":meta,"status":"prepared","input_gt_error":evaluate_camera_lidar(X,Xgt)}
        report["arms"][arm]=entry
        write(a.out/"summary.json",report)
        launch([sys.executable,HERE/"run_segment_mvs.py","--run",a.run,"--sfm",sparse,
                "--image-dir",a.image_dir,"--segment-id",seg,"--backend","pycolmap",
                "--image-stride",1,"--max-image-size",1600,"--number-views",8,
                "--fusion-views",3,"--gpu-index",a.gpu_index,"--out",folder/"mvs"])
        mvs=folder/"mvs"/f"segment_{seg:02d}"
        mrep=cloud_ok(mvs)
        if mrep.get("pose_ablation",{}).get("arm")!=arm:
            raise ValueError("Missing MVS8 provenance in report")
        entry["status"]="reconstructed"
        write(a.out/"summary.json",report)
        launch([a.reg_python,HERE/"run_mvs_registration.py","--run",a.run,"--mvs",mvs,
                "--roi-mvs",a.c0,"--b4",a.b4,"--calib",a.calib,
                "--sources","A0","--methods","o3d_point","--arms","R0","R1",
                "--pose-input-start","--out",folder/"registration"])
        reg=read(folder/"registration"/"summary.json")
        r=reg["source_results"]["A0"]; ref=baseline["source_results"]["A0"]
        for key in ("pre_roi_count","fixed_roi_count","source_frames"):
            if r[key]!=ref[key]:raise ValueError(f"A0 support mismatch vs D0: {key}")
        entry["runs"]=rows_from(reg,X,Xgt,("HE","B4c","GT_oracle","pose_input"))
        entry["status"]="ok"
        write(a.out/"summary.json",report)
        for direction in ("R0","R1"):
            row=entry["runs"][f"{direction}_pose_input"]
            print(arm,direction,"translation norm ratio",row["translation_norm_ratio"],
                  "rotation norm ratio",row["rotation_norm_ratio"],flush=True)
    report["status"]="ok"
    write(a.out/"summary.json",report)
    print(a.out/"summary.json",flush=True)


if __name__=="__main__":
    main()
