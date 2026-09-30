"""
Core single-session processing logic, refactored out of decode_heading.ipynb
so it can be called in a loop by run_decode_heading_batch.py.

This preserves the notebook's logic exactly (same formulas, same rig-dependent
heading conversion, same unwrap-before-filter ordering, same PVA_calc/merge_gloms
calls) -- it does NOT fix or change any of the items already tracked as
deferred in the pipeline review-status report (50000 Hz hardcoded sample rate,
co-termination assumption, bar_pos's rig-independent formula, etc.). Those
still apply exactly the same way here as in the interactive notebook.
"""

import pathlib
import tifffile
import numpy as np
import pandas as pd
from scipy import signal
from scipy import stats
from scipy import io

import hd_functions as hd


def process_session(superdir, expt, date, fly, scan_num, rig,
                     get_arena_bar_pos=True, save_output=True):
    """
    Run one session through the same steps as decode_heading.ipynb.

    date      : int or str, e.g. 260514 or '260514'
    fly       : str, e.g. 'fly4'
    scan_num  : int or str, e.g. 2 or '002' -- zero-padded to 3 digits internally
    rig       : 'S' or 'G'

    No figures are generated or saved -- this is a headless, batch-only version
    of the notebook's logic.

    Returns a dict of summary values (not the full per-frame arrays) so batch
    runs can build a lightweight results table without holding everything in memory.
    """
    date_str = f'{int(date):06d}'
    scan_str = f'{int(scan_num):03d}'
    session = f'{fly}-{scan_str}'
    exptdir = pathlib.PurePath(f'{superdir}/{expt}/{date_str}/{fly}/{session}-pv')

    # --- Load raw fluorescence ---
    rawF = np.load(exptdir.joinpath(f'{session}-F-array.npy'))
    num_cycles, num_rois = rawF.shape

    # --- dF/F0, normalized to 95th percentile per glomerulus ---
    Fo_cutoff = 0.05
    Fo = np.quantile(rawF, Fo_cutoff, axis=0)
    dFF = (rawF - Fo) / Fo

    normF_cutoff = 0.95
    normF_factor = np.quantile(dFF, normF_cutoff, axis=0)
    normF = dFF / normF_factor

    for r in range(num_rois):
        normF[:, r] = signal.medfilt(normF[:, r], kernel_size=3)

    # --- Merge into 8 bridge wedges, compute PVA ---
    roi_mask = tifffile.imread(exptdir.joinpath(f'{session}-ROI-mask.tif'))
    roi_mask = np.squeeze(roi_mask)

    num_merged_rois = int(num_rois / 2)
    normF_merged_bridges = hd.merge_gloms(normF, roi_mask, num_merged_rois)

    PVA_rad, PVA_str = hd.PVA_calc(normF_merged_bridges)

    # --- Load voltage recording, convert heading (rig-dependent) ---
    rawV = pd.read_csv(exptdir.joinpath(f'{session}_Cycle00001_VoltageRecording_001.csv'))

    if rig == 'G':
        raw_heading = rawV[' Input 4']
        heading_rads = np.unwrap(((raw_heading / 10) * 2 * np.pi) - np.pi)
    elif rig == 'S':
        raw_heading = rawV[' Heading']
        heading_rads = np.unwrap(((raw_heading / 10) * -2 * np.pi) + np.pi)
    else:
        raise ValueError(f"Unrecognized rig '{rig}' for session {session} -- expected 'S' or 'G'.")

    filt_heading = hd.low_pass_filter(heading_rads, 25, 50000)
    heading = hd.downsample_to_vols(filt_heading, num_cycles)
    heading = np.mod(heading + np.pi, 2 * np.pi) - np.pi

    # --- Bar position (rig-independent formula, same as notebook) ---
    bar_pos = None
    if get_arena_bar_pos:
        raw_bar_pos = rawV[' Arena DAC']
        bar_pos_rads = np.unwrap(((raw_bar_pos / 10) * 2 * np.pi) - np.pi)
        filt_bar_pos = hd.low_pass_filter(bar_pos_rads, 25, 50000)
        bar_pos = hd.downsample_to_vols(filt_bar_pos, num_cycles)
        bar_pos = np.mod(bar_pos + np.pi, 2 * np.pi) - np.pi

    # --- Offset (heading - PVA_rad), wrapped to (-pi, pi] ---
    heading2PVA_offset = heading - PVA_rad
    heading2PVA_offset = np.where(heading2PVA_offset <= -np.pi,
                                   heading2PVA_offset + 2 * np.pi, heading2PVA_offset)
    heading2PVA_offset = np.where(heading2PVA_offset >= np.pi,
                                   heading2PVA_offset - 2 * np.pi, heading2PVA_offset)

    offset_var = stats.circvar(heading2PVA_offset)

    # --- Save outputs (same filenames/format as the notebook) ---
    if save_output:
        np.save(exptdir.joinpath(f'{session}-normF-8ROI-array.npy'), normF_merged_bridges)
        np.save(exptdir.joinpath(f'{session}-PVA-rad-array.npy'), PVA_rad)
        np.save(exptdir.joinpath(f'{session}-PVA-str-array.npy'), PVA_str)
        np.save(exptdir.joinpath(f'{session}-heading-array.npy'), heading)
        if get_arena_bar_pos:
            np.save(exptdir.joinpath(f'{session}-bar-pos-array.npy'), bar_pos)

        io.savemat(exptdir.joinpath(f'{session}-normF-8ROI-array.mat'), {'normF_8ROI': normF_merged_bridges})
        io.savemat(exptdir.joinpath(f'{session}-PVA-rad-array.mat'), {'PVA_rad': PVA_rad})
        io.savemat(exptdir.joinpath(f'{session}-PVA-str-array.mat'), {'PVA_str': PVA_str})
        io.savemat(exptdir.joinpath(f'{session}-heading-array.mat'), {'heading': heading})
        if get_arena_bar_pos:
            io.savemat(exptdir.joinpath(f'{session}-bar-pos-array.mat'), {'bar_pos': bar_pos})

    return {
        'session': session,
        'exptdir': str(exptdir),
        'num_cycles': int(num_cycles),
        'offset_var': float(offset_var),
        'PVA_str_mean': float(np.nanmean(PVA_str)),
    }