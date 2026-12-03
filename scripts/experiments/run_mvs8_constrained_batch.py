#!/usr/bin/env python3
"""MVS8-R multi-segment validation, no reconstruction or oracle fit."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys

KEYS = {f"C0_B4c_{d}_{c}" for d in ("R0","R1") for c in ("RA","RB","RC")}
HERE = Path(__file__).resolve().parent

def read(p):
    return json.loads(p.read_text())

def write(p,d):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False))
    tmp.replace(p)

def cloud_ok(p):
    try:
        r=read(p/"report.json")
        return (r["status"]=="ok" and r["backends"]["pycolmap"]["status"]=="ok"
                and r.get("pose_ablation") is None
                and (p/"pycolmap/cloud_anchor_camera_m.ply").stat().st_size>0)
    except (OSError,ValueError,KeyError,TypeError):
        return False

def select_dir(*paths):
    for p in paths:
        if p.is_dir():return p
    raise FileNotFoundError(str(paths))

def load_result(p,job):
    d=read(p/"summary.json")
    if (d["status"] not in ("ok","incomplete") or d["segment"]!=job["seg"]
        or set(d["runs"])!=KEYS or d["settings"]["starts"]!=["B4c"]
        or d["settings"]["iterations"]!=50 or d["settings"]["roi_distance_m"]!=3.
        or d["settings"]["stages"]!=[[.5,1.5],[.2,.6],[.1,.25]]
        or d["inputs"]["C0"]!=str(job["c0"].resolve())
        or d["baseline_reg"]!=str(job["baseline"].resolve())):
        raise ValueError(f"Incompatible/incomplete result: {p}")
    return d

def compact(d,seq):
    rows=[]
    for key,r in sorted(d["runs"].items()):
        e=r["final_gt_error"]; i=r["initial_gt_error"]; m=r["final_metrics"]
        x,y,z=e["translation_error_vector_camera_m"]
        rows.append(dict(sequence=seq,segment=d["segment"],direction=r["direction"],constraint=r["constraint"],
                         status=r["status"],initial_t_cm=100*i["translation_error_total_m"],
                         initial_r_deg=i["rotation_error_total_deg"],initial_y_cm=100*i["translation_error_vector_camera_m"][1],
                         t_cm=100*e["translation_error_total_m"],r_deg=e["rotation_error_total_deg"],
                         x_cm=100*x,y_cm=100*y,z_cm=100*z,xz_cm=100*r["final_xz_error_m"],
                         clipped_nn_cm=100*m["source_nn_clipped_rmse_m"],fitness=m["source_inlier_fraction"],
                         source_count=m["source_count"],target_count=m["target_count"],
                         stage_statuses=[s["status"] for s in r["trace"]],
                         baseline_replay=r.get("baseline_replay"),
                         initial_T_camera_lidar=r["initial_T_camera_lidar"],final_T_camera_lidar=r["final_T_camera_lidar"]))
    return rows

def summarize(rows):
    groups={}
    for seq in ["all"]+sorted({r["sequence"] for r in rows}):
        for direction in ("R0","R1"):
            rr=[r for r in rows if (seq=="all" or r["sequence"]==seq) and r["direction"]==direction]
            if not rr:continue
            by={c:{(r["sequence"],r["segment"]):r for r in rr if r["constraint"]==c} for c in ("RA","RB","RC")}
            complete=set.intersection(*(set(v) for v in by.values()))
            valid={k for k in complete if all(by[c][k]["status"]=="ok" for c in by)}
            result={"n_paired":len(complete),"n_all_ok":len(valid),
                    "n_excluded_incomplete":len(complete-valid),"arms":{}}
            for c in by:
                rs=[by[c][k] for k in sorted(valid)]
                if not rs:continue
                t=[r["t_cm"] for r in rs]
                result["arms"][c]=dict(mean_t_cm=st.mean(t),median_t_cm=st.median(t),max_t_cm=max(t),
                    mean_r_deg=st.mean(r["r_deg"] for r in rs),
                    mean_xz_cm=st.mean(r["xz_cm"] for r in rs),
                    axis_mae_cm=[st.mean(abs(r[f"{a}_cm"]) for r in rs) for a in "xyz"],
                    axis_signed_mean_cm=[st.mean(r[f"{a}_cm"] for r in rs) for a in "xyz"],
                    below_5cm=sum(x<5 for x in t),below_10cm=sum(x<10 for x in t),below_20cm=sum(x<20 for x in t),
                    better_than_RA=sum(by[c][k]["t_cm"]<by["RA"][k]["t_cm"] for k in valid),
                    better_than_B4c=sum(r["t_cm"]<r["initial_t_cm"] for r in rs),
                    mean_clipped_nn_cm=st.mean(r["clipped_nn_cm"] for r in rs),
                    max_iteration_stages=sum(r["stage_statuses"].count("max_iterations") for r in rs))
            if valid:
                result["RC_better_than_RB"]=sum(by["RC"][k]["t_cm"]<by["RB"][k]["t_cm"] for k in valid)
                result["RC_worse_than_RA"]=[dict(sequence=k[0],segment=k[1],RA_cm=by["RA"][k]["t_cm"],RC_cm=by["RC"][k]["t_cm"])
                                           for k in sorted(valid) if by["RC"][k]["t_cm"]>by["RA"][k]["t_cm"]]
                result["mean_RC_minus_RA_cm"]=st.mean(by["RC"][k]["t_cm"]-by["RA"][k]["t_cm"] for k in valid)
            groups[f"{seq}_{direction}"]=result
    return groups

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kitti",type=Path,required=True)
    p.add_argument("--repo",type=Path,default=HERE.parents[1])
    p.add_argument("--sequences",nargs="+",default=["07","09","10"])
    p.add_argument("--out",type=Path,default=Path("outputs/mvs/constrained_batch"))
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    os.chdir(a.repo.resolve())
    os.environ["PYTHONPATH"]=str(Path("src").resolve())+os.pathsep+os.environ.get("PYTHONPATH","")
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    if len(set(a.sequences))!=len(a.sequences):p.error("Duplicate sequences")
    jobs=[]
    for seq in a.sequences:
        if not (len(seq)==2 and seq.isdigit()):p.error("Expected two-digit sequence")
        base=Path("outputs/mvs")/seq
        run=select_dir(Path(f"outputs/handeye/{seq}/segment{seq}_trial1"),Path(f"outputs/segment{seq}_trial1"))
        b4=select_dir(Path(f"outputs/ground/{seq}/ground{seq}_B4c"),Path(f"outputs/ground{seq}_B4c"))
        calib=a.kitti/"data_odometry_calib/sequences"/seq/"calib.txt"
        ids=sorted(int(x["segment_id"]) for x in read(run/"segmented_handeye.json")["fit"]["segments"])
        if not ids or len(set(ids))!=len(ids):raise ValueError("Invalid segment IDs")
        for f in (run/"config.json",run/"summary.json",b4/"summary.json",calib):
            if not f.is_file():raise FileNotFoundError(f)
        for seg in ids:
            leaf=f"segment_{seg:02d}"
            c0=next((f for f in (base/"reconstruction/C0/all"/leaf,base/f"reconstruction/C0/seg{seg:02d}"/leaf) if cloud_ok(f)),None)
            if c0 is None:raise FileNotFoundError(f"No existing C0: {seq}/{seg}")
            baseline=base/f"registration/C0/seg{seg:02d}"
            old=read(baseline/"summary.json")
            if old["segment"]!=seg or not all(f"{d}_B4c_o3d_point" in old["source_results"]["A0"]["runs"] for d in ("R0","R1")):
                raise ValueError(f"Missing archived RA: {seq}/{seg}")
            if not (run/leaf/"A0/cloud_voxel.ply").is_file():raise FileNotFoundError(run/leaf/"A0/cloud_voxel.ply")
            job=dict(seq=seq,seg=seg,run=run,b4=b4,calib=calib,c0=c0,baseline=baseline,out=a.out/seq/f"seg{seg:02d}")
            if job["out"].exists():load_result(job["out"],job)
            jobs.append(job)
    print(f"Preflight: {len(jobs)} segments, {6*len(jobs)} registrations, zero MVS",flush=True)
    if a.dry_run:
        for j in jobs:print(j["seq"],j["seg"],j["c0"],"REUSE" if j["out"].exists() else "RUN")
        return
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for k,j in enumerate(jobs,1):
        print(f"[{k}/{len(jobs)}] Seq {j['seq']} seg {j['seg']:02d}",flush=True)
        if not j["out"].exists():
            subprocess.run([sys.executable,str(HERE/"run_mvs8_constrained.py"),
                            "--run",str(j["run"]),"--b4",str(j["b4"]),"--c0",str(j["c0"]),
                            "--baseline-reg",str(j["baseline"]),"--calib",str(j["calib"]),
                            "--out",str(j["out"]),"--starts","B4c"],check=True)
        else:print("Reuse completed result",flush=True)
        rows.extend(compact(load_result(j["out"],j),j["seq"]))
        replay_fail=[dict(sequence=r["sequence"],segment=r["segment"],direction=r["direction"],**r["baseline_replay"])
                     for r in rows if r["baseline_replay"] is not None and not r["baseline_replay"]["within_1mm_0p01deg"]]
        write(a.out/"summary.json",dict(status="ok" if k==len(jobs) and all(r["status"]=="ok" for r in rows) else ("incomplete" if k==len(jobs) else "running"),
            segments_expected=len(jobs),segments_completed=k,registrations_expected=6*len(jobs),
            registrations_completed=len(rows),RA_replay_failures=replay_fail,
            warning="GT used for scoring only. Paired statistics exclude incomplete solver runs, but all rows are retained. Max-iteration returns are not convergence guarantees. Segment 00 of Seq07 is development data; other segments are not an independent real-sensor test.",
            aggregates=summarize(rows),rows=rows))
    fields=[x for x in rows[0] if x not in ("initial_T_camera_lidar","final_T_camera_lidar","baseline_replay","stage_statuses")]
    with (a.out/"results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
    print(a.out/"summary.json",flush=True)

if __name__=="__main__":
    main()
