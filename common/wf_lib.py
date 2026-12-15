#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reading and segmentation of engineering-seismograph waveforms — common lib
of the data chain (used by 1.Data/01.audit_mirroring.py, 1.Data/06.diagnose_untabulated_sequence.py, ...).

Formats supported by load_waveform():
  1. Beheaded CSV:  Time_s,Tran_mmps,Vert_mmps,Long_mmps[,Mic]
  2. Blastware IDFW.CSV export: metadata header ("EventType", ...)
     + "Tran","Vert","Long" block without a time column (fs from "SampleRate")
  3. "CSV-in-CSV" without metadata (whole lines quoted, CRLF);
     fs assumed 4096 sps (Micromate)

The published dataset ships only format 1 (beheaded); the other readers are
kept so the scripts run unchanged on complete Blastware exports.
"""
import re

import numpy as np

COMPS = ('Tran_mmps', 'Vert_mmps', 'Long_mmps')

# default segmentation parameters (same as auditor/extractor)
PRE_S, POS_S = 0.4, 1.6
MIN_SEP_S = 1.2
SMOOTH_S = 0.10
THRESHOLDS = (10.0, 5.0, 3.0)


def load_waveform(f):
    with open(f, errors='ignore') as fh:
        first = fh.readline()
    if first.startswith('Time_s'):
        d = np.genfromtxt(f, delimiter=',', names=True)
        out = {c: d[c] for c in ('Time_s',) + COMPS}
        # Beheaded CSVs store Time_s rounded to 6 decimals, so 1/(t1-t0)
        # misestimates fs (4098.4 instead of 4096). Recover the exact rate
        # from the record length and rebuild a clean time axis.
        t = out['Time_s']
        if len(t) > 1:
            fs = (len(t) - 1) / (t[-1] - t[0])
            fs_int = round(fs)
            if fs_int > 0 and abs(fs - fs_int) < 0.01 * fs_int:
                out['Time_s'] = t[0] + np.arange(len(t)) / fs_int
        return out
    if 'Tran' in first and 'EventType' not in first:
        rows = []
        for ln in open(f, errors='ignore').read().splitlines()[1:]:
            ln = ln.strip().strip('"').replace('""', '')
            if ln:
                rows.append(ln.split(','))
        vals = np.array(rows, dtype=float)
        fs = 4096.0
        return {'Time_s': np.arange(len(vals)) / fs,
                'Tran_mmps': vals[:, 0], 'Vert_mmps': vals[:, 1],
                'Long_mmps': vals[:, 2]}
    # Blastware export with metadata header
    fs = None
    data_start = None
    lines = open(f, errors='ignore').read().splitlines()
    meta = {}
    for i, ln in enumerate(lines):
        m = re.match(r'"([^"]+)","([^"]*)"', ln)
        if m and data_start is None:
            meta[m.group(1)] = m.group(2)
        if ln.startswith('"SampleRate"'):
            fs = float(re.search(r'([\d.]+)\s*sps', ln).group(1))
        if ln.startswith('"Tran"') and '"Vert"' in ln:
            data_start = i + 1
            break
    assert fs and data_start, f'{f}: unexpected IDFW.CSV format'
    vals = np.array([ln.replace('"', '').split(',')
                     for ln in lines[data_start:] if ln.strip()], dtype=float)
    out = {'Time_s': np.arange(len(vals)) / fs,
           'Tran_mmps': vals[:, 0], 'Vert_mmps': vals[:, 1],
           'Long_mmps': vals[:, 2]}
    out['_meta'] = meta
    return out


def envelope3c(d, fs, smooth_s=SMOOTH_S):
    v3 = np.zeros(len(d['Time_s']))
    for c in COMPS:
        v3 += np.abs(d[c] - np.mean(d[c]))
    k = max(1, int(smooth_s * fs))
    return np.convolve(v3, np.ones(k) / k, mode='same')


def detect_windows(d, thresholds=THRESHOLDS, min_sep_s=MIN_SEP_S,
                   pre_s=PRE_S, pos_s=POS_S):
    """Threshold cascade over the 3C envelope; window [peak-pre, peak+pos].
    Returns a list of dicts: t_on (envelope peak), ppv (T,V,L)."""
    t = d['Time_s']
    fs = 1.0 / (t[1] - t[0])
    env = envelope3c(d, fs)
    bursts = []
    for thr_mult in thresholds:
        thr = thr_mult * np.median(env)
        idx = np.where(env > thr)[0]
        cand = []
        for i in idx:
            if not cand or t[i] - t[cand[-1]] > min_sep_s:
                cand.append(i)
            elif env[i] > env[cand[-1]]:
                cand[-1] = i
        if len(cand) > len(bursts):
            bursts = cand
    wins = []
    for b in bursts:
        i0 = max(0, int(b - pre_s * fs))
        i1 = min(len(t), int(b + pos_s * fs))
        wins.append(dict(
            t_on=round(float(t[b]), 2),
            ppv=[float(np.max(np.abs(d[c][i0:i1] - np.mean(d[c]))))
                 for c in COMPS]))
    return wins
