#!/usr/bin/env python3
"""Move SPADE-Calib MVS output roots into a hierarchy, preserving contents.
Default is read-only dry run. Stop all experiment writers before --apply.
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path


def destination(name):
    m = re.fullmatch(r'mvs(\d{2})_POSE_REG_(C[0-3])_seg(\d+)', name)
    if m:
        seq, arm, seg = m.groups()
        return Path('mvs', seq, 'registration', arm, f'seg{seg}')
    m = re.fullmatch(r'mvs(\d{2})_POSE_(C[23])(?:_seg(\d+))?', name)
    if m:
        seq, arm, seg = m.groups()
        return Path('mvs', seq, 'reconstruction', arm, f'seg{seg}' if seg else 'legacy')
    m = re.fullmatch(r'mvs(\d{2})_POSE_seg(\d+)', name)
    if m:
        seq, seg = m.groups()
        return Path('mvs', seq, 'pose', f'seg{seg}')
    m = re.fullmatch(r'mvs(\d{2})_pycolmap(?:_seg(\d+))?', name)
    if m:
        seq, seg = m.groups()
        return Path('mvs', seq, 'reconstruction', 'C0', f'seg{seg}' if seg else 'all')
    m = re.fullmatch(r'mvs(\d{2})_(MVS\d+(?:_[A-Za-z0-9]+)*)_(seg\d+(?:_[A-Za-z0-9]+)*)', name)
    if m:
        seq, experiment, seg = m.groups()
        family, _, variant = experiment.partition('_')
        return Path('mvs', seq, 'history', family, variant or 'baseline', seg)
    return None


def exists(p):
    return p.exists() or p.is_symlink()


def check_parent(path, root):
    for p in path.parents:
        if p == root:
            break
        if p.is_symlink() or (p.exists() and not p.is_dir()):
            raise SystemExit(f'Unsafe parent: {p}')
        if p.exists() and p.stat().st_dev != root.stat().st_dev:
            raise SystemExit(f'Cross-filesystem parent: {p}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--outputs', type=Path, default=Path('outputs'))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true')
    mode.add_argument('--rollback', type=Path, metavar='MANIFEST')
    a = ap.parse_args()
    root = a.outputs.resolve(strict=True)
    if not root.is_dir():
        ap.error('--outputs must be a directory')
    if a.rollback:
        data = json.loads(a.rollback.read_text())
        if Path(data['outputs']) != root:
            ap.error('Manifest outputs root mismatch')
        pairs = []
        for row in reversed(data['moves']):
            src, dst = root / row['old'], root / row['new']
            if destination(src.name) != Path(row['new']) or src.parent != root:
                ap.error('Invalid manifest entry')
            if exists(src) and not exists(dst):
                continue  # not moved / already rolled back
            pairs.append((dst, src))
    else:
        pairs = []
        for p in sorted(root.iterdir()):
            rel = destination(p.name)
            if rel is not None:
                pairs.append((p, root / rel))
            elif re.match(r'mvs\d{2}_', p.name):
                print(f'UNRECOGNIZED (unchanged): {p.name}')
    if len({d for _, d in pairs}) != len(pairs):
        ap.error('Duplicate destination')
    for src, dst in pairs:
        if not src.is_dir() or src.is_symlink() or src.stat().st_dev != root.stat().st_dev:
            ap.error(f'Invalid or cross-filesystem source: {src}')
        if exists(dst):
            ap.error(f'Destination exists; nothing moved: {dst}')
        check_parent(dst, root)
        print(f'{src.relative_to(root)} -> {dst.relative_to(root)}')
    print(f'{len(pairs)} directories')
    if not pairs or not (a.apply or a.rollback):
        print('Dry run; no changes.' if pairs else 'Nothing to move.')
        return
    if a.apply:
        manifest = root / f'mvs_migration_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
        data = {'outputs': str(root), 'moves': [dict(old=str(s.relative_to(root)), new=str(d.relative_to(root))) for s,d in pairs]}
        with manifest.open('x') as f:
            json.dump(data, f, indent=2)
        print(f'Manifest: {manifest}', flush=True)
    for src, dst in pairs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if exists(dst):
            raise SystemExit(f'Destination appeared: {dst}')
        src.rename(dst)
    print('Completed. No result files deleted or rewritten.')


if __name__ == '__main__':
    main()
