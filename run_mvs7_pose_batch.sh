#!/usr/bin/env bash
# MVS7-POSE: sequential C0-C3 reconstruction/registration, resume completed outputs.
set -euo pipefail
cd "${REPO:-$HOME/PROJECT/SPADE-Calib}"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
KITTI="${KITTI:-/media/myungw00/256GB_SSD/kitti}"
MVS_PY="${MVS_PY:-python}"
REG_PY="${REG_PY:-$MVS_PY}"
if (( $# == 0 )); then set -- 09 10; fi

# Fail fast on an incomplete output rather than overwrite research data.
fail() { echo "ERROR: $*" >&2; exit 1; }
require_fresh() { [[ ! -e "$1" ]] || fail "Incomplete/existing output: $1 (inspect and move aside before retrying)"; }
cloud_ok() {
    "$MVS_PY" - "$1" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
try:
    d=json.loads((p/'report.json').read_text())
    ok=(d['status']=='ok' and d['backends']['pycolmap']['status']=='ok'
        and (p/'pycolmap/cloud_anchor_camera_m.ply').stat().st_size>0)
except (OSError, ValueError, KeyError, TypeError):
    ok=False
sys.exit(0 if ok else 1)
PY
}
pose_ok() {
    "$MVS_PY" - "$1" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
try:
    d=json.loads((p/'summary.json').read_text())
    ok=(float(d['oracle_scale_multiplier'])>0 and all(
        d[a]['sparse']['points']>0 and all((p/a/'sparse'/f).is_file()
        for f in ('cameras.txt','images.txt','points3D.txt','pose_ablation.json'))
        for a in ('C2','C3')))
except (OSError, ValueError, KeyError, TypeError):
    ok=False
sys.exit(0 if ok else 1)
PY
}
reg_ok() {
    "$REG_PY" - "$1" <<'PY'
import json, sys
from pathlib import Path
try:
    d=json.loads((Path(sys.argv[1])/'summary.json').read_text())
    keys={f'{a}_{s}_o3d_point' for a in ('R0','R1') for s in ('HE','B4c','GT_oracle')}
    ok=all(keys<=set(d['source_results'][k]['runs']) for k in ('gt64','A0'))
except (OSError, ValueError, KeyError, TypeError):
    ok=False
sys.exit(0 if ok else 1)
PY
}

for seq in "$@"; do
    [[ "$seq" =~ ^[0-9]{2}$ ]] || fail "Sequence must be two digits: $seq"
    run="outputs/segment${seq}_trial1"
    b4="outputs/ground${seq}_B4c"
    calib="$KITTI/data_odometry_calib/sequences/$seq/calib.txt"
    gt="$KITTI/data_odometry_poses/poses/$seq.txt"
    rgb="$KITTI/data_odometry_color/sequences/$seq/image_2"
    raw="$KITTI/data_odometry_velodyne/sequences/$seq/velodyne"
    for p in "$run/config.json" "$run/summary.json" "$run/segmented_handeye.json" "$b4/summary.json" "$calib" "$gt"; do
        [[ -s "$p" ]] || fail "Missing file: $p"
    done
    for p in "$rgb" "$raw"; do [[ -d "$p" ]] || fail "Missing directory: $p"; done
    # Do not assume there are exactly eight segments.
    ids=$("$MVS_PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("\n".join(str(int(x["segment_id"])) for x in d["fit"]["segments"]))' "$run/segmented_handeye.json")
    [[ -n "$ids" ]] || fail "No segments: $run"
    while IFS= read -r sid; do
        printf -v seg '%02d' "$sid"
        echo "=== Sequence $seq / Segment $seg ==="
        # Reuse either historical layout, including single-segment output roots.
        c0=""
        for p in "outputs/mvs${seq}_pycolmap/segment_${seg}" "outputs/mvs${seq}_pycolmap_seg${seg}/segment_${seg}"; do
            if cloud_ok "$p"; then c0="$p"; break; fi
        done
        if [[ -z "$c0" ]]; then
            root="outputs/mvs${seq}_pycolmap_seg${seg}"
            require_fresh "$root"
            "$MVS_PY" scripts/experiments/run_segment_mvs.py \
                --run "$run" --image-dir "$rgb" --segment-id "$sid" \
                --backend pycolmap --image-stride 1 --max-image-size 1600 \
                --number-views 8 --fusion-views 3 --gpu-index 0 --out "$root"
            c0="$root/segment_${seg}"
            cloud_ok "$c0" || fail "C0 incomplete: $c0"
        fi
        pose="outputs/mvs${seq}_POSE_seg${seg}"
        if ! pose_ok "$pose"; then
            require_fresh "$pose"
            "$MVS_PY" scripts/experiments/prepare_mvs_pose_ablation.py \
                --run "$run" --mvs "$c0" --calib "$calib" --gt-poses "$gt" --out "$pose"
            pose_ok "$pose" || fail "Pose preparation incomplete: $pose"
        fi
        scale=$("$MVS_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["oracle_scale_multiplier"])' "$pose/summary.json")
        for arm in C0 C1 C2 C3; do
            mvs="$c0"; k=1.0
            case "$arm" in
                C1) k="$scale" ;;
                C2|C3)
                    root="outputs/mvs${seq}_POSE_${arm}_seg${seg}"
                    # Original single-segment command used this shorter name.
                    legacy="outputs/mvs${seq}_POSE_${arm}"
                    if [[ "$seg" == 00 ]] && cloud_ok "$legacy/segment_${seg}"; then root="$legacy"; fi
                    mvs="$root/segment_${seg}"
                    if ! cloud_ok "$mvs"; then
                        require_fresh "$root"
                        "$MVS_PY" scripts/experiments/run_segment_mvs.py \
                            --run "$run" --sfm "$pose/$arm/sparse" --image-dir "$rgb" \
                            --segment-id "$sid" --backend pycolmap --image-stride 1 \
                            --max-image-size 1600 --number-views 8 --fusion-views 3 \
                            --gpu-index 0 --out "$root"
                        cloud_ok "$mvs" || fail "$arm incomplete: $mvs"
                    fi
                    ;;
            esac
            reg="outputs/mvs${seq}_POSE_REG_${arm}_seg${seg}"
            if reg_ok "$reg"; then echo "SKIP completed $reg"; continue; fi
            require_fresh "$reg"
            "$REG_PY" scripts/experiments/run_mvs_registration.py \
                --run "$run" --mvs "$mvs" --roi-mvs "$c0" --mvs-scale-multiplier "$k" \
                --b4 "$b4" --calib "$calib" --gt-poses "$gt" --raw64-dir "$raw" \
                --sources gt64 A0 --methods o3d_point --arms R0 R1 --out "$reg"
            reg_ok "$reg" || fail "Registration incomplete: $reg"
        done
    done <<< "$ids"
done
echo 'MVS7-POSE batch complete.'
