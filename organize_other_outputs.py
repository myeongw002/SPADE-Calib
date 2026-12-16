#!/usr/bin/env python3
"""Organize non-MVS SPADE-Calib experiment roots; dry run by default.
Stop all experiment writers before applying or rolling back. Never delete data.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re


def destination(name):
    # Explicit families from the supplied outputs listing. Keep original leaf names.
    rules = (
        (r'segment(\d{2})_trial\d+', 'handeye'),
        (r'ground(\d{2})_.+', 'ground'),
        (r'local_ba(\d{2})_.+', 'local_ba'),
        (r'(?:scale|scale_coupling)(\d{2})_.+', 'scale'),
        (r'(?:motion_length|trajectory_oracle)(\d{2})(?:_.+)?', 'trajectory'),
        (r'pgo(\d{2})_.+', 'trajectory'),
        (r'(?:edge|edgeopt|edgepoints)(\d{2})_.+', 'edges'),
        (r'feature_reference(\d{2})_.+', 'features'),
        (r'lines(\d{2})_.+', 'lines'),
        (r'scene(\d{2})_.+', 'scene'),
        (r'p2l(\d{2})_.+', 'registration'),
        (r'kitti(\d{2})_.+', 'legacy'),
    )
    for pattern, family in rules:
        m = re.fullmatch(pattern, name)
        if m:
            return Path(family, m.group(1), name)
    if name in ('S0', 'S0_R'):
        return Path('legacy', 'unclassified', name)
    return None


def exists(p):
    return p.exists() or p.is_symlink()


def correct_link(old, new):
    return old.is_symlink() and old.resolve(strict=False) == new.resolve(strict=False)


def check_real_directory(p, root):
    if p.is_symlink() or not p.is_dir() or p.stat().st_dev != root.stat().st_dev:
        raise SystemExit(f'Unsafe or cross-filesystem directory: {p}')


def check_parents(p, root):
    for parent in p.parents:
        if parent == root:
            return
        if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
            raise SystemExit(f'Unsafe parent: {parent}')
        if parent.exists() and parent.stat().st_dev != root.stat().st_dev:
            raise SystemExit(f'Cross-filesystem parent: {parent}')
    raise SystemExit(f'Path outside outputs: {p}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--outputs', type=Path, default=Path('outputs'))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true')
    mode.add_argument('--rollback', type=Path, metavar='MANIFEST')
    ap.add_argument('--compat-links', action='store_true', help='Keep relative symlinks at old paths (root listing will still contain links).')
    a = ap.parse_args()
    if a.rollback and a.compat_links:
        ap.error('--compat-links is not used with rollback')
    root = a.outputs.resolve(strict=True)
    if not root.is_dir(): ap.error('Expected outputs directory')
    pairs = []
    if a.rollback:
        data = json.loads(a.rollback.read_text())
        if data.get('kind') != 'non_mvs_output_migration_v1' or Path(data['outputs']) != root:
            ap.error('Wrong manifest type or outputs root')
        for row in reversed(data['moves']):
            old = root / row['old']; new = root / row['new']
            if old.parent != root or destination(old.name) != Path(row['new']):
                ap.error(f'Invalid manifest entry: {row}')
            check_parents(new, root)
            if not exists(new):
                if old.is_dir() and not old.is_symlink():
                    continue  # not moved, or already restored
                ap.error(f'Missing both original and moved directory: {old}')
            check_real_directory(new, root)
            if exists(old) and not (data['compat_links'] and correct_link(old, new)):
                ap.error(f'Original path occupied: {old}')
            pairs.append((old, new))
    else:
        for p in sorted(root.iterdir()):
            rel = destination(p.name)
            if rel is None:
                if p.is_dir() and not p.is_symlink():
                    print(f'UNCHANGED: {p.name}')
                continue
            new = root / rel
            check_parents(new, root)
            if correct_link(p, new) and new.is_dir() and not new.is_symlink():
                print(f'ALREADY MOVED (link): {p.name}')
                continue
            if not p.is_dir() and not p.is_symlink():
                print(f'UNCHANGED (not directory): {p.name}')
                continue
            check_real_directory(p, root)
            if exists(new): ap.error(f'Destination exists; no moves made: {new}')
            pairs.append((p, new))
    if len({x for x,_ in pairs}) != len(pairs) or len({y for _,y in pairs}) != len(pairs):
        ap.error('Duplicate paths')
    for old,new in pairs:
        src,dst = (new,old) if a.rollback else (old,new)
        print(f'{src.relative_to(root)} -> {dst.relative_to(root)}')
    print(f'{len(pairs)} directories')
    if not pairs:
        print('Nothing to move.'); return
    if not (a.apply or a.rollback):
        print('Dry run; no changes.'); return
    if a.apply:
        manifest = root / f'other_migration_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
        with manifest.open('x') as f:
            json.dump(dict(kind='non_mvs_output_migration_v1', outputs=str(root),
                           compat_links=a.compat_links,
                           moves=[dict(old=str(o.relative_to(root)),new=str(n.relative_to(root))) for o,n in pairs]),f,indent=2)
            f.flush(); os.fsync(f.fileno())
        print(f'Manifest: {manifest}',flush=True)
    for old,new in pairs:
        if a.rollback:
            check_parents(new,root); check_real_directory(new,root)
            if exists(old):
                if not (data['compat_links'] and correct_link(old,new)):
                    raise SystemExit(f'Original path occupied: {old}')
                old.unlink()  # remove only our verified symlink, never data
            new.rename(old)
        else:
            check_real_directory(old,root); check_parents(new,root)
            new.parent.mkdir(parents=True,exist_ok=True)
            if exists(new): raise SystemExit(f'Destination appeared: {new}')
            old.rename(new)
            if a.compat_links:
                old.symlink_to(os.path.relpath(new,old.parent),target_is_directory=True)
    print('Completed. No result data deleted or rewritten. Empty category directories may remain after rollback.')


if __name__ == '__main__':
    main()
