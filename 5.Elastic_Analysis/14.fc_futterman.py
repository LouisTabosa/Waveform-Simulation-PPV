#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
14.fc_futterman.py — spectral centroid of the elastic synthetics after the
Futterman filter of the global t*(d) law
============================================================================

Filters the elastic synthetics of the 1-m and L25/dx25 runs with the
minimum-phase operator of the global law t*(d) of 07.qef_filter.py and
computes their spectral centroid, pair by pair (77 pairs, vertical
component). These are the filtered curves of the figure of the centroid
against distance: attenuation ESTIMATED on the spectra, to be compared with
the attenuation MODELLED by the viscoelastic runs
(8.Viscoelastic_Analysis/27.spectral_centroid.py).

Check: the filtered 1-m centroids reproduce `fc_qef` of qef_filter.json.

Output: RESULTS/data/fc_futterman.json
Usage: 0.Environment/run_madagascar.sh \
       "python3 5.Elastic_Analysis/14.fc_futterman.py"
============================================================================
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('multires')
from loao_chain import band_filter  # noqa: E402
from stf_transfer import load_field, read_rsf  # noqa: E402

RESD = RP.ELASTIC_DATA
CONFIGS = ('1m', 'L25dx25')


def futterman_min_phase(nfft, fs, tstar):
    """Causal F_min(f) with |F| = exp(-pi f t*) (as in 07.qef_filter.py)."""
    f_full = np.fft.fftfreq(nfft, 1.0 / fs)
    cep = np.fft.ifft(-np.pi * np.abs(f_full) * tstar).real
    fold = np.zeros(nfft)
    fold[0] = cep[0]
    fold[1:nfft // 2] = 2 * cep[1:nfft // 2]
    fold[nfft // 2] = cep[nfft // 2]
    return np.exp(np.fft.fft(fold))[:nfft // 2 + 1]


def apply_filter(x, fs, tstar):
    n = int(2 ** np.ceil(np.log2(len(x) * 2)))
    fm = futterman_min_phase(n, fs, tstar)
    return np.fft.irfft(np.fft.rfft(x, n) * fm)[:len(x)]


def centroid(x, fs):
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    fr = np.fft.rfftfreq(len(x), 1.0 / fs)
    m = (fr >= 1) & (fr <= 60)
    return float(np.sum(fr[m] * p[m]) / (np.sum(p[m]) + 1e-30))


def main():
    metrics = list(csv.DictReader(open(os.path.join(RESD,
                                                    'metrics_batch.csv'))))
    qef = json.load(open(os.path.join(RESD, 'qef_filter.json')))
    law = qef['leis']['GLOBAL']
    events = json.load(open(RP.EVENTS_JSON))
    runs, field, pairs = {}, {}, []
    for r in metrics:
        if r['comp'] != 'V' or r['config'] not in CONFIGS:
            continue
        ev, serial, cfg = r['evkey'], r['serial'], r['config']
        if (ev, cfg) not in runs:
            d = (os.path.join(RP.BASELINE_1M, ev) if cfg == '1m' else
                 os.path.join(RP.MULTIRES, '%s__%s' % (ev, cfg)))
            runs[ev, cfg] = read_rsf(os.path.join(d, 'rec_model.rsf'))
        if ev not in field:
            field[ev] = load_field(ev, events)
        rec, dt = runs[ev, cfg]
        tf, fs = field[ev][serial]['t'], field[ev][serial]['fs']
        vz = np.gradient(rec[:, 0, int(r['station'][1:])], dt)
        s = np.interp(tf, np.arange(rec.shape[0]) * dt,
                      band_filter(-vz, 1.0 / dt), left=0.0, right=0.0)
        dist = float(r['dist_m'])
        ts = max(0.0, law['kappa_s'] + law['dtstar_dd'] * dist)
        pairs.append(dict(ev=ev, rec=serial, station=r['station'],
                          config=cfg, dist=round(dist, 1),
                          tstar_lei=round(ts, 5),
                          fc_raw=round(centroid(s, fs), 2),
                          fc_filt=round(centroid(
                              apply_filter(s, fs, ts), fs), 2)))
    out = dict(lei=law, pares=pairs,
               _comment='centroid frequency after the Futterman filter of '
                        'the global t*(d) law; same centroid recipe as '
                        'qef_filter')
    with open(os.path.join(RESD, 'fc_futterman.json'), 'w') as f:
        json.dump(out, f, indent=1)

    ref = {(p['ev'], p['rec']): p['fc_qef'] for p in qef['pares']}
    dif = [abs(p['fc_filt'] - ref[p['ev'], p['rec']]) for p in pairs
           if p['config'] == '1m' and (p['ev'], p['rec']) in ref]
    print('%d pairs; |fc_filt(1m) - fc_qef|: median %.2f Hz, max %.2f Hz'
          % (len(pairs), np.median(dif), np.max(dif)))
    for c in CONFIGS:
        raw, fil = (float(np.median([p[k] for p in pairs
                                     if p['config'] == c]))
                    for k in ('fc_raw', 'fc_filt'))
        print('%-8s median fc %.2f -> %.2f Hz' % (c, raw, fil))


if __name__ == '__main__':
    main()
