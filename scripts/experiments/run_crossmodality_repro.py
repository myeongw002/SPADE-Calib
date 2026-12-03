#!/usr/bin/env python3
"""Staged reproduction of gitouni/Spatial-Temporal-LiDAR-camera-Calibration.

Use full KITTI Camera0 + HDL64. Upstream runtime parameters are unchanged.
Local IO/build fixes and a diagnostic F-LOAM quaternion normalization variant; preserve and log source
diff. No SPADE pose or extrinsic injection. GT is used only for evaluation:
the required upstream diagnostic "gt_sim3" file is populated with the HE
initializer (not KITTI GT). Original upstream NOMAD code remains unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

UPSTREAM = "https://github.com/gitouni/Spatial-Temporal-LiDAR-camera-Calibration.git"
SEQ = "07"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def replace_once(s, old, new, label):
    if s.count(old) != 1:
        raise RuntimeError(f"{label}: source mismatch; inspect upstream revision before patching")
    return s.replace(old, new, 1)


def patch(a):
    repo = a.repo.resolve()
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Use a clean separate upstream clone (tracked files must be clean)")
    changes = {}
    def read(p):
        return (repo / p).read_text()
    p = "include/kitti_tools.h"
    s = read(p)
    start = s.index("    while(ifs.peek()!=EOF){")
    end = s.index("    ifs.close();", start)
    s = s[:start] + """    std::string line;
    while(std::getline(ifs, line)){
        if(line.find_first_not_of(" \\t\\r\\n")==std::string::npos) continue;
        std::istringstream row(line);
        Eigen::Isometry3d mat=Eigen::Isometry3d::Identity();
        for(int r=0;r<3;++r)
            for(int c=0;c<4;++c)
                if(!(row >> mat.matrix()(r,c)))
                    throw std::runtime_error("Expected exactly 12 pose entries: "+fileName);
        std::string extra;
        if(row >> extra)
            throw std::runtime_error("Unexpected extra pose entries: "+fileName);
        if(!mat.matrix().allFinite())
            throw std::runtime_error("Nonfinite pose: "+fileName);
        vPose.push_back(mat);
    }
""" + s[end:]
    s = replace_once(s, "#include <fstream>", "#include <fstream>\n#include <sstream>\n#include <stdexcept>", p)
    changes[p] = s
    p = "src/examples/orb_kitti_store.cpp"
    s = read(p)
    s = replace_once(s, "ri<Tlist[i].rows()", "ri<3", p)
    s = replace_once(s, "ri==Tlist[i].rows()-1", "ri==2", p)
    changes[p] = s
    p = "CMakeLists.txt"
    s = read(p)
    # Allow -D overrides rather than author workstation paths.
    s = replace_once(s, 'set(g2o_DIR "/usr/local/lib")',
                     'set(g2o_DIR "/usr/local/lib" CACHE PATH "g2o library directory")', p)
    s = replace_once(s, '"/data/Pacakge/nomad/src")',
                     '"/data/Pacakge/nomad/src" CACHE STRING "NOMAD library directories")', p)
    s = replace_once(s, 'set(NOMAD_INCLUDE_DIR "/data/Pacakge/nomad/build/release/include/nomad")',
                     'set(NOMAD_INCLUDE_DIR "/data/Pacakge/nomad/build/release/include/nomad" CACHE PATH "NOMAD header directory")', p)
    s = replace_once(s, 'set(GLOG_LIB /usr/local/lib/libglog.so)', 'find_library(GLOG_LIB NAMES glog REQUIRED)', p)
    s = replace_once(s, 'set(YAML_CPP_LIB /usr/local/lib/libyaml-cpp.so)', 'find_library(YAML_CPP_LIB NAMES yaml-cpp REQUIRED)', p)
    s = replace_once(s, 'find_package(Open3D HINTS REQUIRD)', 'find_package(Open3D REQUIRED)', p)
    s = replace_once(s, 'find_package(PCL REQUIRED)', 'find_package(PCL REQUIRED)\ninclude_directories(${PCL_INCLUDE_DIRS})'.replace("\\$", "$"), p)
    s = replace_once(s, '${PROJECT_SOURCE_DIR}/lib/libfloam.so'.replace("\\$", "$"), 'floam', p)
    changes[p] = s
    p = "src/orb_slam/CMakeLists.txt"
    s = read(p)
    # The pinned g2o 20230223_git does not build these legacy GUI/CLI
    # support libraries. ORB-SLAM uses the graph/solver/type libraries.
    s = replace_once(s, "g2o_interface g2o_parser ", "", p)
    changes[p] = s
    p = "src/examples/iba_global.cpp"
    s = read(p)
    # Match the actual KeyFrame API and the upstream iba_global_stable.cpp.
    # Both containers map the same reference keypoint IDs to covisible IDs.
    s = replace_once(s, "#include <unordered_map>", "#include <unordered_map>\n#include <map>", p)
    s = replace_once(s, "std::vector<std::unordered_map<int, int>> KptMapList;",
                     "std::vector<std::map<int, int>> KptMapList;", p)
    s = replace_once(s, "pKF->GetUordMatchedKptIds(pKFConv)",
                     "pKF->GetMatchedKptIds(pKFConv)", p)
    # Guard invalid output if no feasible solution was found.
    s = replace_once(s, "    g2o::Vector7 res_log;\n",
                     '    if(nbFeas==0){ std::cerr << "No feasible NOMAD solution" << std::endl; return 2; }\n    g2o::Vector7 res_log;\n', p)
    changes[p] = s
    # Diagnostic variant: enforce unit quaternions during F-LOAM, not
    # merely on the exported trajectory. Keep scan matching settings fixed.
    p = "src/floam/src/odomEstimationClass.cpp"
    s = read(p)
    s = replace_once(s, "q_w_curr = Eigen::Quaterniond(odom.rotation());",
                     "q_w_curr = Eigen::Quaterniond(odom.rotation());\n    q_w_curr.normalize();", p)
    s = replace_once(s, "            ceres::Solve(options, &problem, &summary);",
                     "            ceres::Solve(options, &problem, &summary);\n            q_w_curr.normalize();", p)
    changes[p] = s
    p = "src/floam/src/lidarOptimization.cpp"
    s = read(p)
    s = replace_once(s, "    quater_plus = delta_q * quater;",
                     "    quater_plus = delta_q * quater;\n    quater_plus.normalize();", p)
    changes[p] = s
    # Restore only actual KeyFrame file pairs, excluding the ID manifest.
    # readdir order is not guaranteed to match between suffixes.
    p = "src/orb_slam/src/System.cc"
    s = read(p)
    s = replace_once(s,
        '        if(suffix=="yml" || suffix=="yaml")\n            InfoFile.push_back(kFdirname+filename);',
        '        if((suffix=="yml" || suffix=="yaml") && filename!="FrameId.yml")\n            InfoFile.push_back(kFdirname+filename);', p)
    s = replace_once(s, "    assert(FeatFile.size()==InfoFile.size());",
        """    std::sort(FeatFile.begin(), FeatFile.end());
    std::sort(InfoFile.begin(), InfoFile.end());
    if(FeatFile.size()!=InfoFile.size() || FeatFile.empty())
        throw std::runtime_error("KeyFrame feature/info file count mismatch");
    for(std::size_t i=0; i<FeatFile.size(); ++i){
        if(FeatFile[i].substr(0,FeatFile[i].find_last_of('.')) !=
           InfoFile[i].substr(0,InfoFile[i].find_last_of('.')))
            throw std::runtime_error("KeyFrame feature/info basename mismatch");
    }""", p)
    changes[p] = s
    # Validate all replacements before any write.
    for p, s in changes.items():
        (repo / p).write_text(s)
    print(git(repo, "diff", "--stat"))
    print("Local source patched. Inspect git diff before building. Includes F-LOAM quaternion normalization diagnostic variant.")


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def files_in(path, suffix):
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = sorted(p for p in path.iterdir() if p.is_file())
    if any(p.suffix != suffix or not p.stem.isdigit() for p in files):
        raise ValueError(f"Unexpected files in {path}; upstream reads every regular file")
    return files


def set_field(s, key, value):
    pattern = rf"(?m)^(\s*{re.escape(key)}:\s*).*$"
    s, n = re.subn(pattern, lambda m: m.group(1) + value, s)
    if n != 1:
        raise ValueError(f"Config field {key}: expected one match, got {n}")
    return s


def prepare(a):
    repo, out = a.repo.resolve(), a.out.resolve()
    if any(c in str(out) for c in " \t\n;|&$'\""):
        raise ValueError("Use simple workspace path; upstream contains unsafe shell deletion")
    img = a.image0_dir.resolve()
    velo = a.raw64_dir.resolve()
    times = a.times.resolve()
    calib = a.calib.resolve()
    voc = a.vocabulary.resolve()
    if not voc.is_file() or voc.stat().st_size < 100_000_000:
        raise ValueError("Supply extracted ORBvoc.txt (not archive)")
    imgs, scans = files_in(img, ".png"), files_in(velo, ".bin")
    t = np.loadtxt(times, ndmin=1)
    if t.shape != (1101,) or not np.isfinite(t).all() or not (np.diff(t)>0).all():
        raise ValueError("Expected full 1101-frame KITTI07 timestamps")
    expected = [f"{i:06d}" for i in range(len(t))]
    if [p.stem for p in imgs] != expected or [p.stem for p in scans] != expected:
        raise ValueError("Image0 and original64 files must cover every original KITTI07 frame")
    if any(p.stat().st_size == 0 or p.stat().st_size % 16 for p in scans):
        raise ValueError("Invalid raw XYZI file sizes")
    if np.median([p.stat().st_size/16 for p in scans]) < 60000:
        raise ValueError("Input does not look like full HDL64 scans")
    from spade_calib.evaluation.kitti import parse_kitti_odom_calib
    K = parse_kitti_odom_calib(calib, require_tr=False)["P0"][:, :3]
    out.mkdir(parents=True, exist_ok=False)
    for n in ("data", "slam_res", "calib_res", "cache", "logs", "config"):
        (out/n).mkdir()
    # Symlink directories, not files: upstream listdir ignores DT_LNK entries.
    (out/"data/image_0").symlink_to(img, target_is_directory=True)
    (out/"data/velodyne").symlink_to(velo, target_is_directory=True)
    shutil.copyfile(times, out/"data/times.txt")
    orb = (repo/"config/orb_ori/KITTI04-12.yaml").read_text()
    for key,val in zip(("Camera.fx","Camera.fy","Camera.cx","Camera.cy"),(K[0,0],K[1,1],K[0,2],K[1,2])):
        orb = set_field(orb, key, str(float(val)))
    (out/"config/orb.yaml").write_text(orb)
    backend = (repo/"config/loam/backend.yml").read_text()
    for key,relative in (("isam_poses","slam_res/floam_isam_07.txt"),
                         ("mr_graph","slam_res/floam_pg.json"),("mr_poses","slam_res/floam_mr_07.txt"),
                         ("map_path","slam_res/floam_map_07.pcd")):
        backend = set_field(backend,key,str(out/relative))
    (out/"config/backend.yml").write_text(backend)
    he = set_field((repo/"config/calib/07/he_calib.yml").read_text(),"BaseDir",str(out)+"/")
    (out/"config/he.yml").write_text(he)
    glob = (repo/"config/calib/07/iba_calib_global.yml").read_text()
    for key,val in (("BaseDir",str(out)+"/"),("PointCloudDir",str(velo)),
                    ("Vocabulary",str(voc)),("Config",str(out/"config/orb.yaml")),
                    ("KeyFrameDir",str(out/"KeyFrames")+"/"),("MapFile",str(out/"Map.yml")),
                    ("cacheFile",str(out/"cache/nomad.txt")),
                    ("gt_sim3","calib_res/he_diagnostic_placeholder_07.txt")):
        glob = set_field(glob,key,val)
    (out/"config/global.yml").write_text(glob)
    (out/"source.diff").write_text(git(repo,"diff"))
    dump(out/"manifest.json",dict(repo=str(repo),commit=git(repo,"rev-parse","HEAD"),
         sequence=SEQ,frames=len(t),camera_index=0,vocabulary=str(voc),
         calib=str(calib),raw64=str(velo),image0=str(img),
         diagnostic="Required upstream gt_sim3 is a duplicate HE initializer, not GT. GT only in evaluate.",
         warning="Local IO/build fixes and diagnostic F-LOAM quaternion normalization documented in source.diff. Runtime hyperparameters from author KITTI07 config."))
    print(out)


def poses(p, n=None):
    x=np.loadtxt(p,ndmin=2)
    if x.shape[1]!=12 or len(x)<2 or (n is not None and len(x)!=n) or not np.isfinite(x).all():
        raise ValueError(f"Invalid 12-column pose file: {p} shape={x.shape}")
    R=x.reshape(-1,3,4)[:,:,:3]
    if np.max(np.abs(R@R.transpose(0,2,1)-np.eye(3)))>1e-3 or np.max(np.abs(np.linalg.det(R)-1))>1e-3:
        raise ValueError(f"Nonrigid pose matrices: {p}")
    return x


def sim3(p):
    v=np.loadtxt(p).reshape(-1)
    if v.shape!=(13,) or not np.isfinite(v).all() or v[-1]<=0:
        raise ValueError(f"Invalid 13-entry Sim3 file: {p}")
    X=np.eye(4);X[:3,:]=v[:12].reshape(3,4)
    R=X[:3,:3]
    if np.max(np.abs(R@R.T-np.eye(3)))>1e-3 or abs(np.linalg.det(R)-1)>1e-3:
        raise ValueError(f"Nonrigid extrinsic: {p}")
    return X,float(v[-1])


def frameids(out):
    import cv2
    fs=cv2.FileStorage(str(out/"FrameId.yml"),cv2.FILE_STORAGE_READ)
    if not fs.isOpened():raise ValueError("Cannot open FrameId.yml")
    try:
        node=fs.getNode("mnFrameId")
        ids=[int(node.at(i).real()) for i in range(node.size())]
    finally:fs.release()
    if len(ids)<3 or len(set(ids))!=len(ids) or min(ids)<0 or max(ids)>=1101:
        raise ValueError("Invalid KeyFrame IDs")
    poses(out/"slam_res/Twc.txt",len(ids))
    return ids


def run(a):
    out=a.out.resolve()
    m=json.loads((out/"manifest.json").read_text())
    repo=Path(m["repo"])
    if git(repo,"rev-parse","HEAD")!=m["commit"] or git(repo,"diff")!=(out/"source.diff").read_text():
        raise ValueError("Source changed since prepare; use a new workspace")
    build=a.build.resolve()
    # The caller must build from the recorded source after patching.
    def execute(name,args):
        exe=build/name
        if not exe.is_file() or not os.access(exe,os.X_OK):
            raise FileNotFoundError(f"Build executable first: {exe}")
        log=out/"logs"/(name+".log")
        if log.exists():raise FileExistsError(f"Refusing to overwrite prior run: {log}")
        print(f"Running {name}; log: {log}",flush=True)
        with log.open("w") as f:
            subprocess.run([str(exe),*map(str,args)],cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
    stages=("orb","floam","backend","he","global")
    selected=stages if a.stage=="all" else (a.stage,)
    for stage in selected:
        if stage=="orb":
            if (out/"KeyFrames").exists() or (out/"Map.yml").exists():
                raise FileExistsError("Use a new workspace; ORB store may delete old KeyFrames")
            execute("orb_store",[out/"data",out/"config/orb.yaml",m["vocabulary"],
                                  out/"slam_res/Twc.txt",out/"KeyFrames",out/"Map.yml","--slow_rate","1.5"])
            if not (out/"Map.yml").is_file():raise ValueError("Missing ORB map")
            shutil.copyfile(out/"KeyFrames/FrameId.yml",out/"FrameId.yml")
            print("KeyFrames:",len(frameids(out)))
        elif stage=="floam":
            execute("floam_run",[out/"data/velodyne",out/"slam_res/floam_raw_07.txt"])
            poses(out/"slam_res/floam_raw_07.txt",1101)
        elif stage=="backend":
            poses(out/"slam_res/floam_raw_07.txt",1101)
            execute("floam_backend",[out/"config/backend.yml",out/"slam_res/floam_raw_07.txt",out/"data/velodyne"])
            poses(out/"slam_res/floam_isam_07.txt",1101)
        elif stage=="he":
            frameids(out);poses(out/"slam_res/floam_isam_07.txt",1101)
            execute("he_calib",[out/"config/he.yml"])
            for name in ("he_calib_07","he_rb_calib_07","he_lp_calib_07"):
                print(name,sim3(out/"calib_res"/(name+".txt")))
        elif stage=="global":
            frameids(out);poses(out/"slam_res/floam_isam_07.txt",1101)
            init=out/"calib_res/he_rb_calib_07.txt";sim3(init)
            shutil.copyfile(init,out/"calib_res/he_diagnostic_placeholder_07.txt")
            execute("iba_global",[out/"config/global.yml"])
            print("Final",sim3(out/"calib_res/iba_global_pl_07.txt"))


def evaluate(a):
    from spade_calib.evaluation.kitti import kitti_gt_camera_lidar
    out=a.out.resolve();m=json.loads((out/"manifest.json").read_text())
    G=kitti_gt_camera_lidar(Path(m["calib"]),0)
    rows=[]
    for name in ("he_calib_07","he_rb_calib_07","he_lp_calib_07","iba_global_pl_07"):
        p=out/"calib_res"/(name+".txt")
        if not p.is_file():continue
        X,s=sim3(p)
        e=X[:3,3]-G[:3,3]
        r=Rotation.from_matrix(X[:3,:3]@G[:3,:3].T).magnitude()
        rows.append(dict(name=name,scale=s,t_error_cm=float(np.linalg.norm(e)*100),
                         t_error_xyz_cm=(e*100).tolist(),r_error_deg=float(np.rad2deg(r)),
                         T_camera0_lidar=X.tolist()))
    if not rows:raise ValueError("No calibration result")
    dump(out/"evaluation.json",dict(sequence=SEQ,reference="KITTI Camera0 from LiDAR",
        metric="Translation vector norm; SO(3) geodesic rotation angle",results=rows))
    print(json.dumps(rows,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    q=sub.add_parser("patch");q.add_argument("--repo",type=Path,required=True);q.set_defaults(func=patch)
    q=sub.add_parser("prepare")
    for n in ("repo","out","image0-dir","raw64-dir","times","calib","vocabulary"):
        q.add_argument("--"+n,type=Path,required=True)
    q.set_defaults(func=prepare)
    q=sub.add_parser("run");q.add_argument("--out",type=Path,required=True);q.add_argument("--build",type=Path,required=True)
    q.add_argument("--stage",choices=("orb","floam","backend","he","global","all"),required=True);q.set_defaults(func=run)
    q=sub.add_parser("evaluate");q.add_argument("--out",type=Path,required=True);q.set_defaults(func=evaluate)
    a=p.parse_args();a.func(a)


if __name__=="__main__":
    main()
