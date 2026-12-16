#!/usr/bin/env python3
"""Patch only the input interface of the already working iba_global target."""
from pathlib import Path
import subprocess

repo=Path('/opt/crossmodality')
p=repo/'src/examples/iba_global.cpp'
s=p.read_text()
def rep(old,new):
    global s
    if s.count(old)!=1: raise RuntimeError('Unexpected baseline source: '+old[:150])
    s=s.replace(old,new,1)
rep('#include "orb_slam/include/System.h"\n#include "orb_slam/include/KeyFrame.h"', '#include "orb_slam/include/System.h"\n#include "orb_slam/include/KeyFrame.h"\n#include "colmap_iba_adapter.hpp"')
s=s.replace('ORB_SLAM2::KeyFrame','ColmapFrame').replace('ORB_SLAM2::MapPoint','ColmapPoint')
start=s.index('    // ORB Config\n');end=s.index('    // runtime config\n',start)
s=s[:start]+'    const std::string colmap_file = config["colmap"]["File"].as<std::string>();\n'+s[end:]
start=s.index('    ORB_SLAM2::System orb_slam(');end=s.index('    std::unordered_map<int, int> KFIdMap;',start)
s=s[:start]+'    ColmapMap colmap;\n    colmap.load(colmap_file, vKFFrameId, KeyFrames);\n'+s[end:]
# COLMAP intrinsics can have fx != fy. Correct the upstream vertical projection typo.
rep('double v = (fx * point.y() + cy * point.z())/point.z();','double v = (fy * point.y() + cy * point.z())/point.z();')
# Avoid out-of-range access on degenerate neighborhoods (unchanged for normal cases).
rep('    if(sq_dist[k-1] < min_diff_dist * min_diff_dist)','    if(k == 0 || sq_dist[k-1] < min_diff_dist * min_diff_dist)')
# Make diagnostic evaluations match the serial optimization objective.
rep('*iba_params, true, true);','*iba_params, false, true);')
# Avoid NaN on a candidate with no HE support.
rep('    Cval /= Ccnt;','    Cval = Ccnt > 0 ? Cval / Ccnt : 1e6;')
# Reject unsupported candidates rather than passing infinities to NOMAD.
rep('        NOMAD::Double f = f1val * iba_params->err_weight[0] + f2val * iba_params->err_weight[1];',
    '''        if(!std::isfinite(f1val) || !std::isfinite(f2val) || !std::isfinite(Cval) ||
           f1val==std::numeric_limits<double>::max() || f2val==std::numeric_limits<double>::max() || edge_cnt==0) {
            countEval=true; return false;
        }
        NOMAD::Double f = f1val * iba_params->err_weight[0] + f2val * iba_params->err_weight[1];''')
# Option to audit the four special points without starting NOMAD.
rep('    NOMAD::MainStep nomad_main_step;','    if(runtime_config["audit_only"] && runtime_config["audit_only"].as<bool>()) return 0;\n    NOMAD::MainStep nomad_main_step;')
if 'GetUordMatchedKptIds' in s or 'ORB_SLAM2::' in s or 'if(nbFeas==0)' not in s:
    raise RuntimeError('Expected successful jammy-restore baseline with existing fixes')
p.write_text(s)
cpp = repo / 'src/examples/iba_global.cpp'
cpp.write_text(
    '\n'.join(line.rstrip() for line in cpp.read_text().splitlines()) + '\n'
)

subprocess.run(['git','-C',str(repo),'diff','--check'],check=True)
