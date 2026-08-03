#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
MIRRORING AUDIT — every campaign with waveforms (PPV fingerprint)
============================================================================

For each campaign day with files in waveforms/:
  1. segments each record by envelope (threshold cascade 10x/5x/3x of the
     median; window [peak-0.4 s, peak+1.6 s], minimum separation 1.2 s);
  2. computes the PPV (T/V/L) of each window;
  3. matches each xlsx row (REC+day) with the LOWEST-cost window,
     cost = mean |log(PPV_window / PPV_xlsx)| over the 3 components;
  4. verdict per day: identity / mirrored / permuted / inconclusive
     mapping (high cost = values not found in the record).

Positive control: 2021-06-22 must come out "mirrored".
Cost <= 0.10 ~ ratios within +-10%: safe match.

Note: the published dataset is the curated set of 49 beheaded CSVs; every
match used downstream (cost <= 0.10) is contained in it, so this audit
reproduces the published mapping exactly.

Run in the container, from inside 1.Data/:
  RUN_DIR=$PWD ../0.Environment/run_madagascar.sh --pip-openpyxl \
      'python3 audit_mirroring.py'
============================================================================
"""
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import openpyxl

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WFDIR = os.path.join(SCRIPT_DIR, 'inputs', 'waveforms')
XLSX = os.path.join(SCRIPT_DIR, 'inputs', 'blast_data.xlsx')
OUT = os.path.join(SCRIPT_DIR, 'RESULTS', 'mirror_audit.json')

PRE_S, POS_S = 0.4, 1.6
MIN_SEP_S = 1.2
SMOOTH_S = 0.10
THRESHOLDS = (10.0, 5.0, 3.0)
COMPS = ('Tran_mmps', 'Vert_mmps', 'Long_mmps')
COST_OK = 0.10          # safe match (ratios ~ +-10%)

# ─── xlsx ───────────────────────────────────────────────────────────────────
wb = openpyxl.load_workbook(XLSX, data_only=True)
ws = wb['data']
hdr = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
rows = []
for r in range(2, ws.max_row + 1):
    v = {hdr[c - 1] or f'col{c}': ws.cell(row=r, column=c).value
         for c in range(1, ws.max_column + 1)}
    if v.get('ID') is None:
        continue
    v['_day'] = str(v['Data'].date())
    v['_row'] = r
    rows.append(v)

# ─── segmentation of all files ──────────────────────────────────────────────
def parse_fname(f):
    m = re.match(r'([A-Z]{2}\d+)_(\d{8})(\d{6})', os.path.basename(f))
    rec, d, t = m.group(1), m.group(2), m.group(3)
    return rec, f'{d[:4]}-{d[4:6]}-{d[6:]}', f'{t[:2]}:{t[2:4]}:{t[4:]}'


def load_waveform(f):
    """Reads a beheaded CSV (Time_s,Tran,...) or a Blastware IDFW.CSV export
    (metadata header + "Tran","Vert","Long" block without a time column;
    fs from "SampleRate")."""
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
        # "CSV-in-CSV" export (whole lines quoted, CRLF, no metadata —
        # e.g. the 22 Oct session). fs assumed 4096 sps (Micromate).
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
    fs = None
    data_start = None
    lines = open(f, errors='ignore').read().splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith('"SampleRate"'):
            fs = float(re.search(r'([\d.]+)\s*sps', ln).group(1))
        if ln.startswith('"Tran"') and '"Vert"' in ln:
            data_start = i + 1
            break
    assert fs and data_start, f'{f}: unexpected IDFW.CSV format'
    vals = np.array([ln.replace('"', '').split(',')
                     for ln in lines[data_start:] if ln.strip()], dtype=float)
    n = len(vals)
    return {'Time_s': np.arange(n) / fs,
            'Tran_mmps': vals[:, 0], 'Vert_mmps': vals[:, 1],
            'Long_mmps': vals[:, 2]}


def segment_file(f):
    d = load_waveform(f)
    t = d['Time_s']
    fs = 1.0 / (t[1] - t[0])
    v3 = sum(np.abs(d[c] - np.mean(d[c])) for c in COMPS)
    k = max(1, int(SMOOTH_S * fs))
    env = np.convolve(v3, np.ones(k) / k, mode='same')
    bursts = []
    for thr_mult in THRESHOLDS:
        thr = thr_mult * np.median(env)
        idx = np.where(env > thr)[0]
        cand = []
        for i in idx:
            if not cand or t[i] - t[cand[-1]] > MIN_SEP_S:
                cand.append(i)
            elif env[i] > env[cand[-1]]:
                cand[-1] = i
        if len(cand) > len(bursts):
            bursts = cand
    wins = []
    for b in bursts:
        i0 = max(0, int(b - PRE_S * fs))
        i1 = min(len(t), int(b + POS_S * fs))
        wins.append(dict(
            t_on=round(float(t[b]), 2),
            ppv=[float(np.max(np.abs(d[c][i0:i1] - np.mean(d[c]))))
                 for c in COMPS]))
    return wins


files = defaultdict(list)      # (day, rec) -> [ {file, time, windows} ]
for f in sorted(glob.glob(os.path.join(WFDIR, '*.csv'))
                + glob.glob(os.path.join(WFDIR, '*.CSV'))):
    rec, day, tm = parse_fname(f)
    files[(day, rec)].append(dict(file=os.path.basename(f), time=tm,
                                  windows=segment_file(f)))

# ─── row -> window matching ─────────────────────────────────────────────────
def cost_of(row, ppv):
    try:
        vals = [float(row['vt']), float(row['vv']), float(row['vl'])]
    except (TypeError, ValueError):
        return None
    if min(vals) <= 0 or min(ppv) <= 0:
        return None
    return float(np.mean([abs(np.log(p / v)) for p, v in zip(ppv, vals)]))


report = {}
days = sorted({d for d, _ in files})
for day in days:
    print('=' * 78)
    print(f'CAMPAIGN {day}')
    day_rows = [v for v in rows if v['_day'] == day]
    entries = []
    for v in day_rows:
        cands = files.get((day, v['REC']), [])
        best = None
        for fd in cands:
            for wi, w in enumerate(fd['windows']):
                c = cost_of(v, w['ppv'])
                if c is not None and (best is None or c < best['cost']):
                    best = dict(file=fd['file'], win=wi, nwin=len(fd['windows']),
                                t_on=w['t_on'], cost=round(c, 3))
        e = dict(row=v['_row'], ID=str(v['ID']), local=str(v['Local']),
                 rec=v['REC'], hora=str(v['Hora']),
                 dist=round(float(v['Distância']), 1), match=best)
        entries.append(e)
        if best:
            flag = 'OK' if best['cost'] <= COST_OK else '??'
            print(f"  {e['ID']:<10} {e['local'][-22:]:<22} {e['rec']} "
                  f"dist={e['dist']:6.1f}  -> {best['file'][-19:-4]} "
                  f"window {best['win']+1}/{best['nwin']} (t={best['t_on']:5.1f}s) "
                  f"cost={best['cost']:.3f} {flag}")
        else:
            print(f"  {e['ID']:<10} {e['local'][-22:]:<22} {e['rec']} "
                  f"dist={e['dist']:6.1f}  -> (no file for this REC)")
    # verdict per multi-window file: label order vs window order
    verdict = {}
    for (dd, rec), fds in files.items():
        if dd != day:
            continue
        for fd in fds:
            if len(fd['windows']) < 2:
                continue
            ee = [e for e in entries
                  if e['match'] and e['match']['file'] == fd['file']
                  and e['match']['cost'] <= COST_OK]
            if len(ee) < 2:
                continue
            # expected order = order of the spreadsheet rows; observed = window
            expected = [e['row'] for e in ee]
            got = [e['match']['win'] for e in ee]
            order = [g for _, g in sorted(zip(expected, got))]
            if order == sorted(order):
                verdict[fd['file']] = 'IDENTIDADE (ordem da planilha = ordem no registro)'
            elif order == sorted(order, reverse=True):
                verdict[fd['file']] = 'ESPELHADO (ordem invertida)'
            else:
                verdict[fd['file']] = f'PERMUTADO: janelas {order}'
    for f, vd in sorted(verdict.items()):
        print(f'  VERDICT {f}: {vd}')
    n_ok = sum(1 for e in entries if e['match'] and e['match']['cost'] <= COST_OK)
    n_bad = sum(1 for e in entries if e['match'] and e['match']['cost'] > COST_OK)
    n_nof = sum(1 for e in entries if not e['match'])
    print(f'  SUMMARY: {len(entries)} rows | matched with cost<= {COST_OK}: '
          f'{n_ok} | high cost (not found in the record): {n_bad} | '
          f'no file: {n_nof}')
    report[day] = dict(rows=entries, verdicts=verdict,
                       n_ok=n_ok, n_high_cost=n_bad, n_no_file=n_nof)

os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)
with open(OUT, 'w') as fjs:
    json.dump(report, fjs, indent=2, ensure_ascii=False)
print(f'\n✓ {OUT}')
