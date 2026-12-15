#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Coda metric for model A/B testing: energy duration (t50/t90) and an
envelope figure (vertical), field × runs. Runs via argv (label=dir),
as in 01.compare_signature.py; with no arguments, uses the original
smooth×stochastic pair."""
import json
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, hilbert

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('variants')

SEGDIR = RP.SEGMENTS_SIGNATURE
RUNS_E2 = RP.SIGNATURE_VARIANTS
if len(sys.argv) > 1:
    RUNS = dict(a.split('=', 1) for a in sys.argv[1:])
else:
    RUNS = {'smooth (f0fit)': '2_f0fit', 'stochastic': '2_stoch'}


def band_filter(x, fs):
    b, a = butter(4, 40.0 / (0.5 * fs), btype='low')
    y = filtfilt(b, a, x)
    b, a = butter(2, 2.0 / (0.5 * fs), btype='high')
    return filtfilt(b, a, y)


def read_rsf(path):
    """-> (data (nt,ncomp,nrec), axis-3 dt); relative in= resolved."""
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    d3s = re.findall(r'\bd3=([-\d.eE+]+)', txt)
    dt = float(d3s[-1]) if d3s and 0 < float(d3s[-1]) < 0.01 else 1e-4
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return (np.fromfile(binf, dtype=np.float32)
            .reshape(g('3'), g('2'), g('1'))), dt


def dur_energy(v, fs, t_on):
    """t50/t90: time (s after onset) to 50%/90% of the cumulative energy."""
    i0 = int(t_on * fs)
    e = np.abs(hilbert(v[i0:])) ** 2
    cs = np.cumsum(e) / (np.sum(e) + 1e-30)
    return (float(np.searchsorted(cs, 0.5) / fs),
            float(np.searchsorted(cs, 0.9) / fs))


with open(os.path.join(SEGDIR, 'index.json')) as f:
    IDX = {m['rec']: m for m in json.load(f) if m['blast'] == 'Signature'}
_first_dir = os.path.join(RUNS_E2, next(iter(RUNS.values())))
with open(os.path.join(_first_dir, 'geometry_effective.json')) as f:
    GEO = json.load(f)

# field
field = {}
for rec, m in IDX.items():
    d = np.genfromtxt(os.path.join(SEGDIR, f'{rec}_Signature.csv'),
                      delimiter=',', names=True)
    fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
    field[rec] = (band_filter(d['Vert_mmps'] - d['Vert_mmps'].mean(), fs), fs, m)

# synthetics (vertical, by receiver index matched by coordinate)
syn = {}
for lab, sub in RUNS.items():
    rec3, dt_run = read_rsf(os.path.join(RUNS_E2, sub, 'rec_model.rsf'))
    syn[lab] = {}
    for r in GEO['receivers']:
        serial = next(s for s, (v, fs, m) in field.items()
                      if abs(m['xlsx_geo']['xm'] - r['x_m']) < 1.0
                      and abs(m['xlsx_geo']['ym'] - r['y_m']) < 1.0)
        v = band_filter(-np.gradient(rec3[:, 0, r['idx']], dt_run), 1.0 / dt_run)
        syn[lab][serial] = (v, r['dist3d_m'], dt_run)

print('Energy duration (vertical) — t50 / t90 in s after onset:')
print('station | dist | field | ' + ' | '.join(RUNS))
res = {}
first_lab = next(iter(RUNS))
order = sorted(field, key=lambda s: syn[first_lab][s][1])
for rec in order:
    vf, fsf, m = field[rec]
    # field onset ~0.4 s into the window; synthetic: first instant with
    # envelope > 2% of the maximum
    tf = dur_energy(vf, fsf, 0.4)
    line = [f'{tf[0]:.2f}/{tf[1]:.2f}']
    for lab in RUNS:
        v, dist, dtr = syn[lab][rec]
        env = np.abs(hilbert(v))
        i_on = int(np.argmax(env > 0.02 * env.max()))
        ts = dur_energy(v, 1.0 / dtr, i_on * dtr)
        line.append(f'{ts[0]:.2f}/{ts[1]:.2f}')
    print(f"{rec} | {syn[first_lab][rec][1]:5.0f} m | " + ' | '.join(line))
    res[rec] = line

# figure: normalized envelopes at the 4 most informative stations
sel = order[:5]
fig, axes = plt.subplots(len(sel), 1, figsize=(12, 2.2 * len(sel)), sharex=True)
for ax, rec in zip(axes, sel):
    vf, fsf, m = field[rec]
    ttf = np.arange(len(vf)) / fsf - 0.4
    envf = np.abs(hilbert(vf))
    ax.plot(ttf, envf / envf.max(), 'k', lw=1.4, label='Field')
    for (lab, sub), sty in zip(RUNS.items(), ('b-', 'r--', 'g-.', 'm:')):
        v, dist, dtr = syn[lab][rec]
        env = np.abs(hilbert(v))
        i_on = int(np.argmax(env > 0.02 * env.max()))
        tts = (np.arange(len(v)) - i_on) * dtr
        ax.plot(tts, env / env.max(), sty, lw=1.2, label=lab)
    ax.set_xlim(-0.2, 1.6)
    ax.set_yscale('log')
    ax.set_ylim(3e-3, 1.3)
    ax.set_ylabel('|env| (norm)')
    ax.set_title(f"{rec} — {syn[first_lab][rec][1]:.0f} m", fontsize=9,
                 loc='left')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
axes[-1].set_xlabel('Time after onset (s)')
fig.suptitle('Vertical envelopes (log): coda test — field vs smooth vs stochastic',
             y=0.995)
plt.tight_layout()
out = os.path.join(RP.ELASTIC_FIGS, 'coda_test.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f'✓ {out}')
