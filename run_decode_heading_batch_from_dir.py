"""
Alternative to run_decode_heading_batch.py: instead of reading session
identities from trial-list spreadsheets, this discovers them directly by
walking the experiment's own folder structure:

    superdir/expt/<date>/<fly#>/<fly#>-<scannum>-pv/

where <date> is a 6-digit folder name and <scannum> is a 3-digit scan number
embedded in the session folder's name. Every matching session folder found
gets run through decode_heading_core.process_session().

Same rig assumption as the xlsx-based version: a single rig applies to every
session discovered under this expt folder. If that ever stops being true,
this script would need a way to look up rig per-session (e.g. a small
date -> rig mapping) rather than a single constant.
"""

import re
import pathlib
import pandas as pd

from decode_heading_core import process_session

DATE_PATTERN = re.compile(r'^\d{6}$')
FLY_PATTERN = re.compile(r'^fly\d+$')
SCAN_DIR_PATTERN = re.compile(r'^(fly\d+)-(\d{3})-pv$')


def discover_sessions(superdir, expt, rig):
    """Walk superdir/expt/<date>/<fly#>/<fly#>-<scannum>-pv/ and return a
    flat list of session dicts. Folders that don't match the expected naming
    pattern are skipped (not errors -- e.g. stray non-session folders).
    Returns (sessions, skipped) so mismatches/skips are visible rather than silent."""
    root = pathlib.Path(superdir) / expt
    sessions = []
    skipped = []

    if not root.is_dir():
        raise FileNotFoundError(f"Experiment folder not found: {root}")

    for date_dir in sorted(root.iterdir()):
        if not date_dir.is_dir() or not DATE_PATTERN.match(date_dir.name):
            continue
        date = date_dir.name

        for fly_dir in sorted(date_dir.iterdir()):
            if not fly_dir.is_dir() or not FLY_PATTERN.match(fly_dir.name):
                continue
            fly = fly_dir.name

            for scan_dir in sorted(fly_dir.iterdir()):
                if not scan_dir.is_dir():
                    continue
                m = SCAN_DIR_PATTERN.match(scan_dir.name)
                if not m:
                    skipped.append(str(scan_dir))
                    continue

                fly_from_scan_name, scan_num = m.group(1), m.group(2)
                if fly_from_scan_name != fly:
                    # e.g. a fly2-002-pv folder sitting inside fly3's directory
                    skipped.append(f"{scan_dir} (fly mismatch: parent folder is "
                                    f"'{fly}', session folder name implies '{fly_from_scan_name}')")
                    continue

                sessions.append({
                    'date': date,
                    'fly': fly,
                    'scan_num': scan_num,
                    'rig': rig,
                })

    return sessions, skipped


def run_batch(superdir, expt, rig, get_arena_bar_pos=True, save_output=True):
    sessions, skipped = discover_sessions(superdir, expt, rig)

    print(f"Discovered {len(sessions)} session folders under {superdir}/{expt}")
    if skipped:
        print(f"Skipped {len(skipped)} folder(s) that didn't match the expected naming pattern:")
        for s in skipped:
            print(f"  {s}")

    results, failures = [], []

    for s in sessions:
        try:
            res = process_session(
                superdir, expt, s['date'], s['fly'], s['scan_num'], s['rig'],
                get_arena_bar_pos=get_arena_bar_pos,
                save_output=save_output,
            )
            results.append(res)
            print(f"OK   : {res['session']}")
        except Exception as e:
            failures.append({**s, 'error': str(e)})
            print(f"FAIL : {s['fly']}-{s['scan_num']} on {s['date']} -- {e}")

    print(f"\n{len(results)} sessions processed successfully, {len(failures)} failed.")

    if results:
        pd.DataFrame(results).to_csv('decode_heading_batch_results.csv', index=False)
        print("Results saved to decode_heading_batch_results.csv")
    if failures:
        pd.DataFrame(failures).to_csv('decode_heading_batch_failures.csv', index=False)
        print("Failures saved to decode_heading_batch_failures.csv -- review before treating this batch as complete.")

    return results, failures


if __name__ == '__main__':
    superdir = 'C:/Users/ah-pc/Fisher Lab Dropbox/Andrew Hill/2p-data-processed'
    expt = 'ExR3-P2X2-SS82773-R27F02-jGC8s'
    rig = 'G'  # single rig assumption, same as run_decode_heading_batch.py

    run_batch(
        superdir, expt, rig,
        get_arena_bar_pos=True,
        save_output=True,
    )