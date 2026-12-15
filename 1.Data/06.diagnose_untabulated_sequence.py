#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
2021-11-19 — WHAT IS IN THE 17:08-09 SEQUENCE (extra waveform records)?
============================================================================

Hypothesis: Holes 1-4 of the test (not tabulated in blast_data.xlsx, which
only has Holes 5-10, matched to the 17:11-12 sequence). If 17:08-09 holds
N windows coherent across stations with the same ~2 s ladder, the 19 Nov
test was fired in TWO rounds — and the natural reading (ascending within
rounds) resolves the hole<->window ambiguity in favour of the spreadsheet.

Also classifies the day's isolated triggers (14:08, 14:22, 15:34, 15:59,
16:01).

Outputs: RESULTS/data/untabulated_sequence.json, RESULTS/figs/untabulated_sequence_envelopes.png
Run in the container, from inside 1.Data/:
  RUN_DIR=$PWD ../0.Environment/run_madagascar.sh --pip-openpyxl \
      'python3 06.diagnose_untabulated_sequence.py'
============================================================================
"""
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import openpyxl
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

from wf_lib import load_waveform, envelope3c, detect_windows

WFDIR = RP.WAVEFORMS
OUT_DADOS = os.path.join(RP.DATA, 'data')
OUT_FIGS = os.path.join(RP.DATA, 'figs')
os.makedirs(OUT_DADOS, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

# ─── 19 Nov files by time of day ────────────────────────────────────────────
files = sorted(glob.glob(os.path.join(WFDIR, '*20211119*.CSV'))
               + glob.glob(os.path.join(WFDIR, '*20211119*.csv')))
seqA, seqB, isolados = [], [], []
for f in files:
    m = re.search(r'_(\d{8})(\d{6})', os.path.basename(f))
    hms = m.group(2)
    sec = int(hms[:2]) * 3600 + int(hms[2:4]) * 60 + int(hms[4:])
    rec = os.path.basename(f).split('_')[0]
    item = (rec, hms, f)
    if abs(sec - (17 * 3600 + 8 * 60 + 40)) < 120:      # 17:06:40-17:10:40
        seqA.append(item)
    elif abs(sec - (17 * 3600 + 11 * 60 + 40)) < 100:   # 17:10-17:13
        seqB.append(item)
    else:
        isolados.append(item)
print(f'19 Nov: seqA (17:08-09): {len(seqA)} | seqB (17:11-12): {len(seqB)} '
      f'| isolated: {len(isolados)}')

# ─── stations (xlsx coordinates) and sources (Holes 1-4 extrapolation) ─────
wb = openpyxl.load_workbook(os.path.join(RP.DATA_INPUTS, 'blast_data.xlsx'),
                            data_only=True)
ws = wb['data']
hdr = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
st_xy, furo_src = {}, {}
for r in range(2, ws.max_row + 1):
    v = {hdr[c - 1] or f'col{c}': ws.cell(row=r, column=c).value
         for c in range(1, ws.max_column + 1)}
    if v.get('ID') is None or str(v['Data'].date()) != '2021-11-19':
        continue
    st_xy[v['REC']] = (float(v['Xm']), float(v['Ym']))
    n = int(str(v['Local']).split()[-1])
    furo_src[n] = (float(v['Xd']), float(v['Yd']))
# linear extrapolation of the hole line (mean step between 5..10)
xs = np.array([furo_src[n][0] for n in sorted(furo_src)])
ys = np.array([furo_src[n][1] for n in sorted(furo_src)])
dx_step = float(np.mean(np.diff(xs)))
dy_step = float(np.mean(np.diff(ys)))
for n in (4, 3, 2, 1):
    furo_src[n] = (furo_src[n + 1][0] - dx_step, furo_src[n + 1][1] - dy_step)
print(f'step between holes: ({dx_step:.2f},{dy_step:.2f}) m; '
      f'Hole1 extrapolated at ({furo_src[1][0]:.1f},{furo_src[1][1]:.1f})')

# ─── seqA segmentation ──────────────────────────────────────────────────────
segA = {}
for rec, hms, f in seqA:
    d = load_waveform(f)
    wins = detect_windows(d)
    segA.setdefault(rec, []).extend(
        dict(w, file=os.path.basename(f), hms=hms) for w in wins)
print('\n=== seqA 17:08-09: windows per station ===')
print('REC | dist to Hole 5 (m) | n windows | onsets (s) | max 3C PPV per window (mm/s)')
report = {}
for rec in sorted(segA, key=lambda r: np.hypot(st_xy[r][0] - furo_src[5][0],
                                               st_xy[r][1] - furo_src[5][1])):
    wins = segA[rec]
    dist5 = float(np.hypot(st_xy[rec][0] - furo_src[5][0],
                           st_xy[rec][1] - furo_src[5][1]))
    onsets = [w['t_on'] for w in wins]
    ppvmax = [round(max(w['ppv']), 2) for w in wins]
    print(f"{rec} | {dist5:5.0f} | {len(wins)} | {onsets} | {ppvmax}")
    report[rec] = dict(dist_furo5_m=round(dist5, 1), windows=wins)

# median ladder (stations with the modal number of windows)
counts = [len(v) for v in segA.values()]
modal = max(set(counts), key=counts.count)
ladders = [np.array([w['t_on'] for w in v]) - v[0]['t_on']
           for v in segA.values() if len(v) == modal]
ladder = np.median(ladders, axis=0) if ladders else []
print(f'\nmodal windows: {modal} | median ladder (s): '
      f'{np.round(ladder, 2).tolist()}')

# level comparison: max PPV of seqA 1st window vs seqB 1st window per station
print('\n=== level seqA vs seqB (max 3C PPV of the 1st window) ===')
levels = {}
for rec, hms, f in seqB:
    d = load_waveform(f)
    wins = detect_windows(d)
    if wins and rec in segA:
        a = max(segA[rec][0]['ppv'])
        b = max(wins[0]['ppv'])
        levels[rec] = (round(a, 2), round(b, 2), round(a / b, 2))
        print(f'{rec}: seqA={a:.2f} | seqB={b:.2f} | ratio={a/b:.2f}')

# isolated triggers
print('\n=== isolated triggers of 19 Nov ===')
iso_rep = []
for rec, hms, f in isolados:
    d = load_waveform(f)
    wins = detect_windows(d)
    dur = float(d['Time_s'][-1])
    pmax = max((max(w['ppv']) for w in wins), default=0.0)
    print(f'{rec} {hms}: dur={dur:.1f} s, {len(wins)} windows, '
          f'max PPV={pmax:.2f} mm/s')
    iso_rep.append(dict(rec=rec, hms=hms, dur_s=dur, n_win=len(wins),
                        ppv_max=round(pmax, 2)))

with open(os.path.join(OUT_DADOS, 'untabulated_sequence.json'), 'w') as fj:
    json.dump(dict(seqA=report, ladder=list(np.round(ladder, 3)),
                   modal_windows=modal, levels_AvsB=levels,
                   furo_sources_extrap={str(k): v for k, v in furo_src.items()},
                   isolados=iso_rep), fj, indent=2, ensure_ascii=False)

# ─── figure: seqA envelopes (and seqB reference) ───────────────────────────
sel = sorted(segA, key=lambda r: np.hypot(st_xy[r][0] - furo_src[5][0],
                                          st_xy[r][1] - furo_src[5][1]))[:6]
fig, axes = plt.subplots(len(sel), 1, figsize=(13, 2.1 * len(sel)), sharex=True)
for ax, rec in zip(np.atleast_1d(axes), sel):
    f = next(x[2] for x in seqA if x[0] == rec)
    d = load_waveform(f)
    fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
    env = envelope3c(d, fs)
    ax.plot(d['Time_s'], env, 'k', lw=0.9)
    for w in segA[rec]:
        if w['file'] == os.path.basename(f):
            ax.axvline(w['t_on'], color='tab:red', ls='--', lw=0.8)
    ax.set_yscale('log')
    ax.set_ylabel('env 3C')
    ax.set_title(f'{rec} — {os.path.basename(f)}', fontsize=8, loc='left')
    ax.grid(alpha=0.3)
np.atleast_1d(axes)[-1].set_xlabel('Time (s)')
fig.suptitle('2021-11-19 17:08-09 sequence — 3C envelopes and detected windows',
             y=0.995)
plt.tight_layout()
out = os.path.join(OUT_FIGS, 'untabulated_sequence_envelopes.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f'\n✓ {out}\n✓ {os.path.join(OUT_DADOS, "untabulated_sequence.json")}')
