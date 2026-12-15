#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 8.Viscoelastic_Analysis/13.frequency.py (spectral centroid,
regulatory frequency and held-out baselines).

The method is documented in that script.
"""
import contextlib
import csv
import io
import json
import os
import sys

import numpy as np
import repo_paths as RP

import loao_chain as E0                                    # noqa
import dataset_metrics as ACV                                    # noqa
from event_statistics import analisa                                      # noqa

OUT = RP.ANALYSIS_DATA
CSV_E5 = os.path.join(RP.ANALYSIS_DATA, 'dataset_metrics.csv')
CLASSES = (15.0, 40.0)
TIERS = ('elast', 'visco')


def spec(x, fs):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    fr = np.fft.rfftfreq(len(x), 1.0 / fs)
    m = (fr >= 1.0) & (fr <= 60.0)
    P, F = X[m], fr[m]
    return float(F[np.argmax(P)]), float(np.sum(F * P) / np.sum(P))


def fzc(x, fs):
    """Zero crossings of the half cycle of the peak (linear interpolation)."""
    i = int(np.argmax(np.abs(x)))
    s = np.sign(x[i])
    a = i
    while a > 0 and np.sign(x[a - 1]) == s:
        a -= 1
    b = i
    while b < len(x) - 1 and np.sign(x[b + 1]) == s:
        b += 1
    if a == 0 or b == len(x) - 1:
        return np.nan
    t1 = (a - 1) + x[a - 1] / (x[a - 1] - x[a])
    t2 = b + x[b] / (x[b] - x[b + 1])
    return float(fs / (2.0 * (t2 - t1)))


def classe(f):
    return int(np.searchsorted(CLASSES, f, side='right'))


def janelas(rec, dt, geo, fd, r):
    """filtered field and synthetic traces, as in metricas_par."""
    fs_syn = 1.0 / dt
    nt = rec.shape[0]
    t_syn = np.arange(nt) * dt
    dur_syn = nt * dt
    sx, sy = geo['source']['x_m'], geo['source']['y_m']
    k = r['idx']
    az = np.arctan2(r['y_m'] - sy, r['x_m'] - sx)
    vz = np.gradient(rec[:, 0, k], dt)
    vx = np.gradient(rec[:, 1, k], dt)
    vy = np.gradient(rec[:, 2, k], dt)
    V = E0.band_filter(-vz, fs_syn)
    R = E0.band_filter(np.cos(az) * vx + np.sin(az) * vy, fs_syn)
    T = E0.band_filter(-np.sin(az) * vx + np.cos(az) * vy, fs_syn)
    tf, fs = fd['t'], fd['fs']
    interp = lambda x: np.interp(tf, t_syn, x, left=0.0, right=0.0)
    sV, sR, sT = interp(V), interp(R), interp(T)
    env_f = ACV.envelope3(fd['V'], fd['Lg'], fd['Tr'])
    env_s = ACV.envelope3(sV, sR, sT)
    xc = np.correlate(env_f - env_f.mean(), env_s - env_s.mean(), 'full')
    lags_all = np.arange(len(xc)) - (len(env_s) - 1)
    okm = (lags_all >= 0) & (lags_all <= int(0.8 * fs))
    lag = int(lags_all[okm][np.argmax(xc[okm])])
    xs_full = np.zeros_like(sV)
    xs_full[lag:] = sV[:len(sV) - lag]
    mwin = (tf >= lag / fs) & (tf <= lag / fs + dur_syn)
    xf, xs = fd['V'][mwin], xs_full[mwin]
    nref = int(0.06 * fs)
    xc2 = np.correlate(xf, xs, 'full')
    mid = len(xs) - 1
    k_rel = int(np.argmax(np.abs(xc2[mid - nref:mid + nref + 1]))) - nref
    xs = np.roll(xs, k_rel)
    if k_rel > 0:
        xs[:k_rel] = 0.0
    elif k_rel < 0:
        xs[k_rel:] = 0.0
    return xf, xs, fs


def coleta():
    ev_cfg = json.load(open(ACV.EVJSON))
    pub = {(r['evkey'], r['station'], r['tier']): r
           for r in csv.DictReader(open(CSV_E5))}
    filtro = E0.band_filter
    linhas = []
    for ev in ACV.EVENTOS:
        field = E0.load_field_for(ev, ev_cfg)
        E0.band_filter = lambda x, fs: x            # broadband
        try:
            bruto = E0.load_field_for(ev, ev_cfg)
        finally:
            E0.band_filter = filtro
        p_el, p_vi, geo = ACV.fontes_do_evento(ev)
        dados = {t: E0.read_rsf(p) for t, p in (('elast', p_el),
                                                ('visco', p_vi))}
        for r in geo['receivers']:
            serial = next((s for s, fd in field.items()
                           if abs(fd['xm'] - r['x_m']) < 1.0
                           and abs(fd['ym'] - r['y_m']) < 1.0), None)
            if serial is None:
                continue
            fd = field[serial]
            st = 'R%02d' % r['idx']
            L = dict(evkey=ev, area=ACV.AREA_SHORT[ACV.AREA_OF_EV[ev]],
                     station=st, serial=serial,
                     dist_m=float(pub[(ev, st, 'elast')]['dist_m']))
            for t in TIERS:
                xf, xs, fs = janelas(*dados[t], geo, fd, r)
                if t == 'elast':
                    L['fpk_campo'], L['fc_campo'] = spec(xf, fs)
                    L['fzc_campo'] = fzc(xf, fs)
                    vb = bruto[serial]['V']
                    L['fzc_campo_larga'] = fzc(vb, bruto[serial]['fs'])
                    L['fpk_campo_larga'], L['fc_campo_larga'] = spec(
                        vb, bruto[serial]['fs'])
                    L['ppv_larga'] = float(np.max(np.abs(vb)))
                    L['ppv_banda'] = float(np.max(np.abs(fd['V'])))
                L['fpk_' + t], L['fc_' + t] = spec(xs, fs)
                L['fzc_' + t] = fzc(xs, fs)
                L['_pub_' + t] = (float(pub[(ev, st, t)]['fc_field']),
                                  float(pub[(ev, st, t)]['fc_syn']))
            linhas.append(L)
        print('%s ok' % ev)
    return linhas


def loao_freq(linhas, chave, carga):
    """Held-out predictions per area for each baseline (evaluated on B-D)."""
    prev = {n: {} for n in ('B0', 'B1', 'B2', 'F', 'Fc')}
    areas = sorted(set(x['area'] for x in linhas))
    for a in areas:
        tr = [x for x in linhas if x['area'] != a]
        te = [x for x in linhas if x['area'] == a]
        y = np.log10([x[chave + '_campo'] for x in tr])
        ld = np.log10([x['dist_m'] for x in tr])
        lm = np.log10([carga[x['evkey']] for x in tr])
        b1 = np.linalg.lstsq(np.column_stack([np.ones(len(tr)), ld]), y,
                             rcond=None)[0]
        b2 = np.linalg.lstsq(np.column_stack([np.ones(len(tr)), ld, lm]),
                             y, rcond=None)[0]
        vies = np.median(y - np.log10([x[chave + '_visco'] for x in tr]))
        for x in te:
            k = (x['evkey'], x['station'])
            d, m = np.log10(x['dist_m']), np.log10(carga[x['evkey']])
            prev['B0'][k] = 10 ** np.median(y)
            prev['B1'][k] = 10 ** (b1[0] + b1[1] * d)
            prev['B2'][k] = 10 ** (b2[0] + b2[1] * d + b2[2] * m)
            prev['F'][k] = x[chave + '_visco']
            prev['Fc'][k] = x[chave + '_visco'] * 10 ** vies
    return prev
