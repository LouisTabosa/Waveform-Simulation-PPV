#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
SEGMENTATION OF THE 2021-06-22 CAMPAIGN WAVEFORMS (5 blasts/record)
============================================================================

Each CSV of 22 Jun 14:41 contains the full sequence of 5 blasts
(~2.1 s apart), in firing order (confirmed by the Hora column of the xlsx):

    Signature (=E2, single hole) -> Test_2 (=E3) -> Test_1 -> Test_3
    -> Test_4 (=E1)

This script:
  1. detects the 5 bursts by envelope at each station (decreasing threshold
     10x -> 5x -> 3x median; completed by a "ladder" of median delays when
     a distant station does not trip the threshold);
  2. cuts the window [onset-0.4 s, onset+1.6 s] of each blast;
  3. writes segments_signature/<REC>_<blast>.csv (t, Tran, Vert, Long in
     mm/s) + segments_signature/index.json (full metadata);
  4. GATE 1: compares each segment's PPV with vt/vv/vl of the matching
     row of blast_data.xlsx (matched by Local+REC).

Run in the container, from inside 1.Data/:
  RUN_DIR=$PWD ../0.Environment/run_madagascar.sh --pip-openpyxl \
      'python3 02.extract_signature.py'
============================================================================
"""
import glob
import json
import os

import numpy as np
import openpyxl
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

WFDIR = RP.WAVEFORMS
XLSX = os.path.join(RP.DATA_INPUTS, 'blast_data.xlsx')
SEGDIR = RP.SEGMENTS_SIGNATURE
os.makedirs(SEGDIR, exist_ok=True)

DATE_TAG = '_202106221441'          # files of the 22 Jun 14:41 campaign
DATA_STR = '2021-06-22'

# firing order (short label <- suffix of the Local column in the xlsx)
FIRE_ORDER = ['Signature', 'Test_2', 'Test_1', 'Test_3', 'Test_4']
EVENT_OF = {'Signature': 'E2', 'Test_2': 'E3', 'Test_4': 'E1'}

# FINDING: the vt/vv/vl/ft/fv/fl VALUES of this campaign in the
# xlsx are in MIRRORED order with respect to the Local labels (data-entry
# error in the spreadsheet): the "Signature" row carries the numbers of the
# Test_4 window and vice-versa (Test_1, in the middle, is the fixed point).
# The physics confirms the firing order above: window 5 has 176.8 mm/s at
# the station 18.6 m from the Test_4 source (monotonic decay with the
# Test_4 distances) and window 1 is the weakest at all stations (single
# 153 kg hole = Signature). To compare VALUES from the xlsx, use the row
# of the mirrored blast:
MIRROR_OF = dict(zip(FIRE_ORDER, FIRE_ORDER[::-1]))

PRE_S, POS_S = 0.4, 1.6             # window around the onset
MIN_SEP_S = 1.2                     # minimum separation between bursts
SMOOTH_S = 0.10                     # envelope smoothing
THRESHOLDS = (10.0, 5.0, 3.0)       # thresholds x median (attempts)

COMPS = ('Tran_mmps', 'Vert_mmps', 'Long_mmps')


# ─── xlsx: rows of the 22 Jun campaign ──────────────────────────────────────
def load_rows():
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    ws = wb['data']
    hdr = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
    rows = []
    for r in range(2, ws.max_row + 1):
        v = {hdr[c - 1] or f'col{c}': ws.cell(row=r, column=c).value
             for c in range(1, ws.max_column + 1)}
        if v.get('ID') is None or str(v['Data'].date()) != DATA_STR:
            continue
        v['_blast'] = next((b for b in FIRE_ORDER
                            if str(v['Local']).endswith(b)), None)
        rows.append(v)
    return rows


ROWS = load_rows()
print(f"xlsx: {len(ROWS)} rows of the {DATA_STR} campaign")


def row_for(rec, blast):
    m = [v for v in ROWS if v['REC'] == rec and v['_blast'] == blast]
    return m[0] if m else None


# ─── burst detection ────────────────────────────────────────────────────────
def detect_bursts(t, env, thr_mult):
    thr = thr_mult * np.median(env)
    idx = np.where(env > thr)[0]
    bursts = []
    for i in idx:
        if not bursts or t[i] - t[bursts[-1]] > MIN_SEP_S:
            bursts.append(i)
        elif env[i] > env[bursts[-1]]:
            bursts[-1] = i
    return bursts


def envelope(d, fs):
    v3 = np.zeros(len(d))
    for c in COMPS:
        v3 += np.abs(d[c] - np.mean(d[c]))
    k = max(1, int(SMOOTH_S * fs))
    return np.convolve(v3, np.ones(k) / k, mode='same')


# step 1: detect at all stations; keep the "complete" ones (5 bursts)
files = sorted(glob.glob(os.path.join(WFDIR, f'*{DATE_TAG}*.csv')))
assert files, 'no file of the 22 Jun campaign found'
station = {}
for f in files:
    rec = os.path.basename(f).split('_')[0]
    d = np.genfromtxt(f, delimiter=',', names=True)
    t = d['Time_s']
    fs = 1.0 / (t[1] - t[0])
    env = envelope(d, fs)
    onsets, thr_used = None, None
    for thr in THRESHOLDS:
        b = detect_bursts(t, env, thr)
        if len(b) == 5:
            onsets, thr_used = [t[i] for i in b], thr
            break
        if len(b) > 5:      # threshold too low fragmented — keep previous
            break
    station[rec] = dict(file=f, data=d, t=t, fs=fs, env=env,
                        onsets=onsets, thr=thr_used)

# median ladder of relative delays (from the complete stations)
complete = {r: s for r, s in station.items() if s['onsets']}
assert complete, 'no station with all 5 bursts detected'
ladder = np.median(np.array(
    [np.array(s['onsets']) - s['onsets'][0] for s in complete.values()]), axis=0)
print(f"median delay ladder (s): {np.round(ladder, 2).tolist()} "
      f"(from {len(complete)} complete stations)")

# step 2: anchoring by PPV FINGERPRINT at ALL stations: sweeps t0 and picks
# the one that best matches the PPVs of the 5 rigid windows (t0+ladder) with
# the xlsx values (mirrored rows — see MIRROR_OF). Threshold detection is
# only used to build the ladder; fingerprint anchoring resolves stations
# with no detectable burst (distant), spurious bursts (UM10382) and the
# one-step ladder shift (UM10458). The inter-station arrival jitter
# (<=0.15 s) is absorbed by the 0.4 s pre-window.
def window_ppvs(s, onsets):
    t, d, fs = s['t'], s['data'], s['fs']
    out = []
    for on in onsets:
        i0 = max(0, int((on - PRE_S) * fs))
        i1 = min(len(t), int((on + POS_S) * fs))
        if i1 - i0 < int(0.5 * fs):
            return None                      # window fell outside the record
        out.append([float(np.max(np.abs(d[c][i0:i1] - np.mean(d[c]))))
                    for c in COMPS])
    return np.array(out)                     # (5 windows, 3 comps)


for rec, s in station.items():
    xlsx_ppv = np.array([[row_for(rec, MIRROR_OF[b])[k]
                          for k in ('vt', 'vv', 'vl')] for b in FIRE_ORDER])
    best_t0, best_cost = None, np.inf
    for t0 in np.arange(0.0, 4.0, 0.01):
        ppv = window_ppvs(s, t0 + ladder)
        if ppv is None:
            break
        cost = float(np.mean(np.abs(np.log(ppv / xlsx_ppv))))
        if cost < best_cost:
            best_cost, best_t0 = cost, t0
    assert best_t0 is not None, f'{rec}: fingerprint anchoring failed'
    s['onsets'] = (best_t0 + ladder).tolist()
    s['anchor'] = f'fingerprint (t0={best_t0:.2f}s, cost={best_cost:.3f})'
    print(f"  {rec}: t0={best_t0:.2f}s, cost={best_cost:.3f}, "
          f"onsets {np.round(s['onsets'], 2).tolist()}")

# ─── step 3: cut + write + GATE 1 ──────────────────────────────────────────
# GEOMETRY (source, distances) comes from the row of the blast ITSELF; the
# measured VALUES (vt/vv/vl, ft/fv/fl) come from the MIRRORED row (see
# MIRROR_OF above).
index = []
print('\n=== GATE 1: segment PPV x xlsx (mirrored row) ===')
print('REC | blast | window (s) | PPV seg T/V/L (mm/s) | xlsx mirror vt/vv/vl | ratio T/V/L')
warn = 0
for rec in sorted(station):
    s = station[rec]
    t, d, fs = s['t'], s['data'], s['fs']
    for k, blast in enumerate(FIRE_ORDER):
        on = s['onsets'][k]
        i0 = max(0, int((on - PRE_S) * fs))
        i1 = min(len(t), int((on + POS_S) * fs))
        seg = {c: d[c][i0:i1] - np.mean(d[c]) for c in COMPS}
        ppv = {c: float(np.max(np.abs(seg[c]))) for c in COMPS}

        base = f'{rec}_{blast}'
        arr = np.column_stack([t[i0:i1] - t[i0]] + [seg[c] for c in COMPS])
        np.savetxt(os.path.join(SEGDIR, base + '.csv'), arr,
                   delimiter=',', comments='',
                   header='Time_s,Tran_mmps,Vert_mmps,Long_mmps', fmt='%.6g')

        row_geo = row_for(rec, blast)             # geometry: the blast's row
        row_val = row_for(rec, MIRROR_OF[blast])  # values: mirrored row
        meta = dict(rec=rec, blast=blast, event=EVENT_OF.get(blast),
                    file=os.path.basename(s['file']),
                    fs_hz=fs, onset_s=round(float(on), 3),
                    window_s=[round(t[i0], 3), round(t[i1 - 1], 3)],
                    ppv_seg=dict(T=ppv['Tran_mmps'], V=ppv['Vert_mmps'],
                                 L=ppv['Long_mmps']),
                    xlsx_note=('measured values taken from the row Local=%s '
                               '(mirror — see script header)'
                               % MIRROR_OF[blast]))
        line = (f"{rec} | {blast:<10} | {t[i0]:5.1f}-{t[i1-1]:5.1f} | "
                f"{ppv['Tran_mmps']:7.2f}/{ppv['Vert_mmps']:7.2f}/{ppv['Long_mmps']:7.2f}")
        if row_geo:
            meta.update(xlsx_geo=dict(
                ID=str(row_geo['ID']), local=row_geo['Local'],
                dist_m=round(float(row_geo['Distância']), 1),
                xd=float(row_geo['Xd']), yd=float(row_geo['Yd']),
                xm=float(row_geo['Xm']), ym=float(row_geo['Ym'])))
        if row_val:
            meta.update(xlsx_val=dict(
                local=row_val['Local'],
                vt=float(row_val['vt']), vv=float(row_val['vv']),
                vl=float(row_val['vl']),
                ft=float(row_val['ft']), fv=float(row_val['fv']),
                fl=float(row_val['fl'])))
            rz = [ppv['Tran_mmps'] / row_val['vt'],
                  ppv['Vert_mmps'] / row_val['vv'],
                  ppv['Long_mmps'] / row_val['vl']]
            flag = '' if all(0.7 < r < 1.4 for r in rz) else '  <-- CHECK'
            if flag:
                warn += 1
            line += (f" | {row_val['vt']:6.2f}/{row_val['vv']:6.2f}/{row_val['vl']:6.2f}"
                     f" | {rz[0]:.2f}/{rz[1]:.2f}/{rz[2]:.2f}{flag}")
        else:
            line += ' | (no row in the xlsx)'
        print(line)
        index.append(meta)

with open(os.path.join(SEGDIR, 'index.json'), 'w') as f:
    json.dump(index, f, indent=2, ensure_ascii=False)
print(f"\n{len(index)} segments written to segments_signature/ (+ index.json); "
      f"{warn} ratios outside [0.70, 1.40]")
print("REMINDER: the xlsx vt/vv/vl/ft/fv/fl values of the 22 Jun campaign are "
      "in mirrored order vs. the Local label (see the MIRROR_OF note in the "
      "script header).")
