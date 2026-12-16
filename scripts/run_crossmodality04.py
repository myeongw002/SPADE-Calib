#!/usr/bin/env python3
"""Run KITTI04 using the existing jammy-restore image's reproduction driver.

No upstream C++ changes, no image rebuild. Reuse the existing driver while
selecting the author's actual sequence-04 configs and raw F-LOAM trajectory.
Run INSIDE the container, as an alternative entrypoint.
"""
from pathlib import Path
import hashlib
import sys

BASE = Path('/opt/run_crossmodality_repro.py')


def adapt(source: str) -> str:
    def replace(old: str, new: str, count: int | None = None) -> None:
        nonlocal source
        n = source.count(old)
        if n == 0 or (count is not None and n != count):
            raise RuntimeError(f'Unexpected base driver: {old!r}: {n} matches')
        source = source.replace(old, new)

    replace('SEQ = "07"', 'SEQ = "04"', 1)
    replace('1101', '271')
    replace('KITTI07', 'KITTI04')
    replace('config/calib/07/', 'config/calib/04/', 2)
    replace('_07', '_04')
    # The official sequence04 config already refers to floam_raw_04.txt.
    # Only the HE/global validation in the original driver requires adjustment.
    replace('frameids(out);poses(out/"slam_res/floam_isam_04.txt",271)',
            'frameids(out);poses(out/"slam_res/floam_raw_04.txt",271)', 2)
    replace('iba_global_pl_04', 'iba_global_pl2_04', 2)
    replace('stages=("orb","floam","backend","he","global")',
            'stages=("orb","floam","he","global")', 1)
    replace('choices=("orb","floam","backend","he","global","all")',
            'choices=("orb","floam","he","global","all")', 1)
    return source


def main() -> None:
    source = BASE.read_text()
    patched = adapt(source)
    code = compile(patched, str(BASE) + ' [KITTI04]', 'exec')
    print('KITTI04 adapter; base driver sha256=' +
          hashlib.sha256(source.encode()).hexdigest(), flush=True)
    print('Official config/calib/04; raw F-LOAM; no backend; slow_rate=1.5', flush=True)
    # Refuse a source tree whose sequence-specific config is not as expected.
    repo = Path('/opt/crossmodality')
    for name in ('he_calib.yml', 'iba_calib_global.yml'):
        config = (repo / 'config/calib/04' / name).read_text()
        if 'LOFile: slam_res/floam_raw_04.txt' not in config:
            raise RuntimeError(f'Unexpected upstream LOFile in {name}')
        if name == 'iba_calib_global.yml' and 'ResFile: calib_res/iba_global_pl2_04.txt' not in config:
            raise RuntimeError('Unexpected sequence04 result filename')
    sys.argv[0] = 'run_crossmodality04.py'
    exec(code, {'__name__': '__main__', '__file__': str(BASE)})


if __name__ == '__main__':
    main()
