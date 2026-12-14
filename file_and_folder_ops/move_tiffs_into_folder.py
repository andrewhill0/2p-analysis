#!/usr/bin/env python3
"""Move all .tif/.tiff files in each flyX-### folder into flyX-###-tifs inside it,
then rename the flyX-### folder to flyX-###-pv."""

import re
import shutil
from pathlib import Path

FLY_PATTERN = re.compile(r"^fly\d+-\d{3}$")
TIFF_EXTS = {".tif", ".tiff"}


def organize(root: Path, dry_run: bool = False) -> None:
    fly_dirs = sorted(p for p in root.iterdir() if p.is_dir() and FLY_PATTERN.match(p.name))

    if not fly_dirs:
        print(f"No flyX-### folders found in {root}")
        return

    for fly_dir in fly_dirs:
        name = fly_dir.name
        tif_dir = fly_dir / f"{name}-tifs"
        new_dir = fly_dir.with_name(f"{name}-pv")

        # Only look at files directly inside the fly folder (not Reference, not the tifs folder)
        tiffs = [f for f in fly_dir.iterdir() if f.is_file() and f.suffix.lower() in TIFF_EXTS]

        # Nothing to move and no tifs folder yet: leave this folder untouched
        if not tiffs and not tif_dir.exists():
            print(f"{name}: no tiffs found, skipping (not renamed)")
            continue

        moved = skipped = 0
        if tiffs:
            if not dry_run:
                tif_dir.mkdir(exist_ok=True)
            for f in tiffs:
                dest = tif_dir / f.name
                if dest.exists():
                    print(f"  SKIP (already exists): {dest}")
                    skipped += 1
                    continue
                if not dry_run:
                    shutil.move(str(f), str(dest))
                moved += 1

        # Don't rename if any tiffs were left behind
        if skipped:
            print(f"{name}: moved {moved}, skipped {skipped}; NOT renamed")
            continue

        if new_dir.exists():
            print(f"{name}: moved {moved} tiffs, but {new_dir.name} already exists; NOT renamed")
            continue

        if not dry_run:
            fly_dir.rename(new_dir)

        action = "would move" if dry_run else "moved"
        rename_action = "would rename" if dry_run else "renamed"
        print(f"{name}: {action} {moved} tiffs, {rename_action} to {new_dir.name}")


if __name__ == "__main__":
    root = Path(r"C:/Users/ah-pc/Documents/tmp-2p/ER3d-ASAP7-jRGECO-R80C07/261210/fly3")
    organize(root, dry_run=False)         # set to False when you're ready to actually move files