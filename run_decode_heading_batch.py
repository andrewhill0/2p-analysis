"""
Iterates decode_heading_core.process_session() over every scan listed in one
or more trial-list spreadsheets (same format as getTrialList.m reads: columns
'date', 'fly', 'pre_scan', 'ATP_scan', 'washout_scan'). Every scan number in
every one of those three columns gets processed.

A failure on one session (missing file, bad data, etc.) is logged and does
NOT stop the batch -- mirrors the missing-trial-file handling already used
on the MATLAB side, rather than letting one bad session take down the run.
"""

import pathlib
import pandas as pd

from decode_heading_core import process_session

SCAN_TYPE_COLUMNS = ('pre_scan', 'ATP_scan', 'washout_scan')


def build_session_list(xlsx_path, rig):
    """Read one trial-list spreadsheet into a flat list of session dicts,
    one entry per (row, scan_type_column) combination."""
    df = pd.read_excel(xlsx_path)
    sessions = []
    for _, row in df.iterrows():
        for scan_type in SCAN_TYPE_COLUMNS:
            sessions.append({
                'date': row['date'],
                'fly': row['fly'],
                'scan_num': row[scan_type],
                'scan_type': scan_type,
                'rig': rig,
                'source_file': pathlib.Path(xlsx_path).name,
            })
    return sessions


def run_batch(xlsx_paths, superdir, expt, rig,
              get_arena_bar_pos=True, save_output=True):
    """Process every session from every given spreadsheet. Returns
    (results, failures) -- both lists of dicts."""
    all_sessions = []
    for path in xlsx_paths:
        all_sessions.extend(build_session_list(path, rig))

    results, failures = [], []

    for s in all_sessions:
        try:
            res = process_session(
                superdir, expt, s['date'], s['fly'], s['scan_num'], s['rig'],
                get_arena_bar_pos=get_arena_bar_pos,
                save_output=save_output,
            )
            res['scan_type'] = s['scan_type']
            res['source_file'] = s['source_file']
            results.append(res)
            print(f"OK   : {res['session']:14s} ({s['scan_type']:14s}, {s['source_file']})")
        except Exception as e:
            failures.append({**s, 'error': str(e)})
            print(f"FAIL : {s['fly']}-{int(s['scan_num']):03d} on {s['date']} "
                  f"({s['scan_type']:14s}, {s['source_file']}) -- {e}")

    print(f"\n{len(results)} sessions processed successfully, {len(failures)} failed.")

    if results:
        pd.DataFrame(results).to_csv('decode_heading_batch_results.csv', index=False)
        print("Results saved to decode_heading_batch_results.csv")
    if failures:
        pd.DataFrame(failures).to_csv('decode_heading_batch_failures.csv', index=False)
        print("Failures saved to decode_heading_batch_failures.csv -- review before treating this batch as complete.")

    return results, failures


if __name__ == '__main__':
    # --- Edit these for your setup ---
    superdir = 'C:/Users/ah-pc/Fisher Lab Dropbox/Andrew Hill/2p-data-processed'
    expt = 'ExR3-P2X2-SS82773-R27F02-jGC8s'
    rig = 'G'  # confirmed: every session in both spreadsheets used this rig
    xlsx_paths = [
        pathlib.Path(superdir) / expt / 'exptl-fly-list.xlsx',
        pathlib.Path(superdir) / expt / 'ctrl-fly-list.xlsx',
    ]

    run_batch(
        xlsx_paths, superdir, expt, rig,
        get_arena_bar_pos=True,
        save_output=True,
    )