#!/usr/bin/env python3
"""KITTI physical 16ch -> SQLite ROS2 bag -> GLIM16 batch runner (KITTI times.txt + 1s).

Modeled directly on /home/myungw00/PROJECT/glim/kitti64/batch.py without modifying it.
Run after sourcing ROS 2 Jazzy:
  source /opt/ros/jazzy/setup.bash
  /usr/bin/python3 scripts/experiments/run_glim16_batch.py --seq 04
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/myungw00/PROJECT/glim/kitti64")
from kitti_bin_to_rosbag2 import load_timestamps

CONVERTER = Path("/home/myungw00/PROJECT/glim/kitti64/kitti_bin_to_rosbag2.py")
DEFAULT_WORK = Path.home() / "PROJECT/glim"
TOPIC = "/kitti/points"


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def select(spec: str, root: Path) -> list[str]:
    if spec == "all":
        seq = sorted(p.name for p in root.glob("[0-9][0-9]") if (p / "velodyne").is_dir())
    else:
        seq = []
        for item in spec.split(","):
            require(bool(re.fullmatch(r"\d{1,2}(-\d{1,2})?", item)), "Use 00-10 or all")
            lo, hi = int(item.split("-")[0]), int(item.split("-")[-1])
            seq.extend(f"{i:02}" for i in range(lo, hi + 1))
    require(bool(seq), f"No matching sequences under {root}")
    return list(dict.fromkeys(seq))


def read_config(cfg: Path) -> dict[str, str]:
    def field(name: str, key: str, optional: bool = False):
        data = (cfg / name).read_text()
        data = re.sub(r"/\*.*?\*/", "", data, flags=re.S)
        data = re.sub(r"//[^\n]*", "", data)
        m = re.search(r'"' + key + r'"\s*:\s*("[^"]*"|true|false)', data)
        if not m and optional:
            return None
        require(bool(m), f"Check {cfg / name}: {key}")
        return json.loads(m.group(1))

    ros = field("config.json", "config_ros")
    require(field(ros, "points_topic") == TOPIC, "Expected /kitti/points in " + ros)
    require(field("config.json", "config_odometry") == "config_odometry_ct.json", "Expected CT odometry")
    for key in ("config_odometry", "config_sub_mapping", "config_global_mapping"):
        filename = field("config.json", key, True)
        if filename and field(filename, "enable_imu", True) is True:
            raise ValueError(f"Set enable_imu=false in {filename}")
    return {str(p.relative_to(cfg)): digest(p) for p in sorted(cfg.rglob("*.json"))}


def inspect_bag(bag: Path, stamps: list[int]) -> None:
    require((bag / "metadata.yaml").is_file(), f"Incomplete bag: {bag}")
    actual = []
    for db in bag.glob("*.db3"):
        with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as con:
            actual.extend(
                t[0]
                for t in con.execute(
                    "SELECT timestamp FROM messages JOIN topics ON messages.topic_id=topics.id "
                    "WHERE topics.name=? AND topics.type=?",
                    (TOPIC, "sensor_msgs/msg/PointCloud2"),
                )
            )
    require(sorted(actual) == stamps, "Bag scan count or timestamps differ from input")


def check_poses(p: Path, stamps: list[int], tail: int) -> int:
    v = np.loadtxt(p, ndmin=2)
    require(v.shape[1] == 8 and 0 < len(v) <= len(stamps) and np.isfinite(v).all(), f"Bad TUM: {p}")
    require(np.max(np.abs(np.linalg.norm(v[:, 4:], axis=1) - 1.0)) < 0.01, f"Bad quaternion: {p}")
    require(
        np.all(np.diff(v[:, 0]) > 0)
        and np.allclose(v[:, 0], np.asarray(stamps[: len(v)]) / 1e9, atol=0.0001, rtol=0),
        f"Timestamp mismatch: {p}",
    )
    require(len(stamps) - len(v) <= tail, f"Unexpected tail loss: {len(stamps) - len(v)} frames in {p}")
    return len(v)


def run_cmd(cmd: list, log: Path, timeout: int) -> None:
    with log.open("w") as f:
        print(" ".join(map(str, cmd)), file=f, flush=True)
        subprocess.run(
            list(map(str, cmd)),
            stdout=f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            check=True,
            timeout=timeout or None,
        )


def process_seq(a, s: str, cfg: Path, hashes: dict, exe_hash: str) -> tuple[str, int | str, int | str]:
    scans = a.scans / s / "velodyne"
    files = sorted(scans.glob("*.bin"))
    require(bool(files) and all(p.name == f"{i:06d}.bin" for i, p in enumerate(files)), f"Missing scans: {scans}")
    stats = [p.stat() for p in files]
    sizes = [v.st_size for v in stats]
    # 16ch threshold: >= 10,000 pts * 16 bytes
    require(
        all(n > 0 and n % 16 == 0 for n in sizes) and np.median(sizes) >= 10000 * 16,
        f"Invalid XYZI or unexpectedly sparse 16ch input: {scans} (med_bytes={np.median(sizes)})",
    )
    times = a.kitti / "data_odometry_calib/sequences" / s / "times.txt"
    require(np.loadtxt(times, ndmin=1).shape == (len(files),), "times.txt length mismatch")
    stamps = load_timestamps(files, times, 0.1, 1.0)
    key = dict(
        path=str(scans),
        scans=len(files),
        clock="times",
        source=hashlib.sha256(str([(v.st_size, v.st_mtime_ns) for v in stats]).encode()).hexdigest(),
        stamps=hashlib.sha256(str(stamps).encode()).hexdigest(),
        converter=digest(CONVERTER),
    )
    sig = dict(input=key, config=hashes, glim=exe_hash)
    result = a.out / f"result_kitti{s}_16"
    cache = a.out / ".bags" / s
    bag = cache / "bag"
    print(f"[{s}] {len(files)} 16ch scans, {sum(sizes)/1e9:.2f} GB -> {result}", flush=True)
    if result.exists():
        meta = json.loads((result / "batch.json").read_text()) if (result / "batch.json").is_file() else {}
        if meta.get("signature") == sig:
            for name, h in meta["checksums"].items():
                require(digest(result / name) == h, "Changed output: " + name)
            return "SKIP", meta["odom"], meta["tail"]
        raise ValueError(f"Existing output protected: {result}")
    if cache.exists():
        require(json.loads((cache / "input.json").read_text()) == key, "Bag cache mismatch")
        inspect_bag(bag, stamps)
    logs = a.out / "logs" / s
    logs.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix="run_", dir=logs))
    if not cache.exists():
        require(shutil.disk_usage(a.out).free > sum(sizes) * 1.2 + 512 * 1024**2, "Insufficient disk space")
        cache.parent.mkdir(exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix=s + "_", dir=cache.parent))
        try:
            run_cmd(
                [sys.executable, CONVERTER, "--input", scans, "--output", temp / "bag", "--storage", "sqlite3", "--times", times],
                job / "convert.log",
                a.timeout,
            )
            inspect_bag(temp / "bag", stamps)
            (temp / "input.json").write_text(json.dumps(key))
            temp.rename(cache)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    print(f"[{s}] GLIM16 running (log: {job}/glim.log)", flush=True)
    dump = job / "dump"
    shutil.copytree(cfg, job / "config")
    run_cmd(
        [a.executable, bag, "--ros-args", "-p", f"config_path:={cfg}", "-p", "auto_quit:=true", "-p", f"dump_path:={dump}"],
        job / "glim.log",
        a.timeout,
    )
    odom = dump / "odom_lidar.txt"
    n = check_poses(odom, stamps, a.max_tail)
    checks = {odom.name: digest(odom)}
    traj = dump / "traj_lidar.txt"
    if traj.exists():
        require(check_poses(traj, stamps, a.max_tail) == n, "Pose counts differ")
        checks[traj.name] = digest(traj)
    meta = dict(signature=sig, odom=n, tail=len(files) - n, checksums=checks, logs=str(job))
    (dump / "batch.json").write_text(json.dumps(meta, indent=2))
    with (dump / "frame_index.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "bag_ns", "odom_row_zero_based"])
        w.writerows((i, t, i if i < n else "") for i, t in enumerate(stamps))
    dump.rename(result)
    if not a.keep_bags:
        if set(cache.iterdir()) == {bag, cache / "input.json"} and not cache.is_symlink():
            shutil.rmtree(cache)
    return "DONE", n, len(files) - n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", default="all")
    p.add_argument("--kitti", type=Path, default=Path("/media/myungw00/256GB_SSD/kitti"))
    p.add_argument("--scans", type=Path, default=DEFAULT_WORK / "kitti16_scans/sequences")
    p.add_argument("--config", type=Path, default=DEFAULT_WORK / "config_kitti_16")
    p.add_argument("--out", type=Path, default=DEFAULT_WORK / "batch16_times")
    p.add_argument("--keep-bags", action="store_true")
    p.add_argument("--max-tail", type=int, default=15)
    p.add_argument("--timeout", type=int, default=3600)
    a = p.parse_args()

    a.scans = a.scans.expanduser().resolve()
    a.config = a.config.expanduser().resolve()
    a.out = a.out.expanduser().resolve()
    seqs = select(a.seq, a.scans)
    hashes = read_config(a.config)
    prefix = subprocess.check_output(["ros2", "pkg", "prefix", "glim_ros"], text=True).strip()
    exe = Path(prefix) / "lib/glim_ros/glim_rosbag"
    a.executable = exe
    exe_hash = hashlib.sha256(exe.read_bytes()).hexdigest()

    a.out.mkdir(parents=True, exist_ok=True)
    lock = (a.out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    failed = []
    with (a.out / "summary.csv").open("a", newline="") as f:
        w = csv.writer(f)
        if not f.tell():
            w.writerow(["time", "sequence", "status", "odom_rows", "missing_tail", "error"])
        for s in seqs:
            t0 = time.time()
            err = ""
            try:
                status, n, tail = process_seq(a, s, a.config, hashes, exe_hash)
            except Exception as e:
                status, n, tail, err = "FAIL", "", "", str(e)
                failed.append(s)
            print(f"[{s}] {status} odom={n} missing_tail={tail} ({time.time()-t0:.1f}s) {err}", flush=True)
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), s, status, n, tail, err])
            f.flush()
    if failed:
        raise SystemExit("Failed: " + ",".join(failed))


if __name__ == "__main__":
    main()
