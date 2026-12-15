#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 8.Viscoelastic_Analysis/05.alignment_sensitivity.py (waveform
similarity under three alignments).

The method is documented in that script.
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.signal import hilbert
import repo_paths as RP

from loao_chain import band_filter, read_rsf, load_field_for  # noqa
import dataset_metrics as ACV                                       # noqa

E5 = RP.ANALYSIS_DATA
OUT = RP.ANALYSIS_DATA
SMOOTH_S = 0.10          # = wf_lib.SMOOTH_S (field extractor)
DELTA_MAX_S = float(os.environ.get('DELTA_MAX_S', '0.25'))
TIERS = ('elast', 'visco')
SUF = '' if DELTA_MAX_S == 0.25 else '_dmax%g' % DELTA_MAX_S


def desloca(x, L):
    """y(t) = x(t - L) in samples, with L of either sign (zeros outside)."""
    y = np.zeros_like(x)
    n = len(x)
    if L >= 0:
        if L < n:
            y[L:] = x[:n - L]
    elif -L < n:
        y[:n + L] = x[-L:]
    return y


def pico_env(a, b, c, fs):
    """Peak of the smoothed 3C envelope (definition of wf_lib.envelope3c)."""
    v3 = np.abs(a) + np.abs(b) + np.abs(c)
    k = max(1, int(SMOOTH_S * fs))
    return int(np.argmax(np.convolve(v3, np.ones(k) / k, mode='same')))


def corr_jan(xf, xs):
    if len(xs) < 2 or np.max(np.abs(xs)) == 0:
        return np.nan
    return float(np.dot(xf, xs) / (np.linalg.norm(xf) * np.linalg.norm(xs)
                                   + 1e-30))


def env_jan(xf, xs):
    """Pearson correlation between Hilbert envelopes (definition of
    5.Elastic_Analysis/02.compare_batch.py). Insensitive to polarity and phase."""
    if len(xs) < 2 or np.max(np.abs(xs)) == 0:
        return np.nan
    ef = np.abs(hilbert(xf))
    es = np.abs(hilbert(xs))
    ef, es = ef - ef.mean(), es - es.mean()
    return float(np.dot(ef, es) / (np.linalg.norm(ef) * np.linalg.norm(es)
                                   + 1e-30))


def refina(xf, xs, fs, absoluto):
    """Refinement of +-60 ms (absoluto=True: |xcorr|)."""
    nref = int(0.06 * fs)
    xc2 = np.correlate(xf, xs, 'full')
    mid = len(xs) - 1
    seg = xc2[mid - nref:mid + nref + 1]
    k_rel = int(np.argmax(np.abs(seg) if absoluto else seg)) - nref
    y = np.roll(xs, k_rel)
    if k_rel > 0:
        y[:k_rel] = 0.0
    elif k_rel < 0:
        y[k_rel:] = 0.0
    return y


def tracos_sinteticos(rec, dt, geo, fd, r):
    """Synthetic V, R, T filtered and interpolated on the field clock
    (identical to the start of metricas_par in dataset_metrics)."""
    fs_syn = 1.0 / dt
    nt = rec.shape[0]
    t_syn = np.arange(nt) * dt
    sx, sy = geo['source']['x_m'], geo['source']['y_m']
    k = r['idx']
    az = np.arctan2(r['y_m'] - sy, r['x_m'] - sx)
    vz = np.gradient(rec[:, 0, k], dt)
    vx = np.gradient(rec[:, 1, k], dt)
    vy = np.gradient(rec[:, 2, k], dt)
    V = band_filter(-vz, fs_syn)
    R = band_filter(np.cos(az) * vx + np.sin(az) * vy, fs_syn)
    T = band_filter(-np.sin(az) * vx + np.cos(az) * vy, fs_syn)
    tf = fd['t']
    interp = lambda x: np.interp(tf, t_syn, x, left=0.0, right=0.0)
    return interp(V), interp(R), interp(T), nt * dt, (t_syn, V)


def janela(tf, lag_s, dur):
    return (tf >= lag_s) & (tf <= lag_s + dur)


def variantes_par(rec, dt, geo, fd, r):
    """Returns a dict with the quantities of A1 and B, and what C needs."""
    sV, sR, sT, dur, vraw = tracos_sinteticos(rec, dt, geo, fd, r)
    fs, tf = fd['fs'], fd['t']
    # A1: envelope lag (same rule as metricas_par)
    env_f = ACV.envelope3(fd['V'], fd['Lg'], fd['Tr'])
    env_s = ACV.envelope3(sV, sR, sT)
    xc = np.correlate(env_f - env_f.mean(), env_s - env_s.mean(), 'full')
    lags_all = np.arange(len(xc)) - (len(env_s) - 1)
    okm = (lags_all >= 0) & (lags_all <= int(0.8 * fs))
    lagA = int(lags_all[okm][np.argmax(xc[okm])])
    mA = janela(tf, lagA / fs, dur)
    xfA, xsA = fd['V'][mA], desloca(sV, lagA)[mA]
    cA1 = corr_jan(xfA, xsA)
    xs2 = refina(xfA, xsA, fs, absoluto=False)
    cA2 = corr_jan(xfA, xs2)
    eA = env_jan(xfA, refina(xfA, xsA, fs, absoluto=True))
    # B: independent peaks
    pf = pico_env(fd['V'], fd['Lg'], fd['Tr'], fs)
    ps = pico_env(sV, sR, sT, fs)
    lagB = pf - ps
    mB = janela(tf, lagB / fs, dur)
    cB = corr_jan(fd['V'][mB], desloca(sV, lagB)[mB])
    eB = env_jan(fd['V'][mB], desloca(sV, lagB)[mB])
    return dict(lagA_s=lagA / fs, corr_A1=cA1, corr_A2=cA2, lagB_s=lagB / fs,
                corr_B=cB, env_A=eA, env_A2=env_jan(xfA, xs2),
                env_A1=env_jan(xfA, xsA), env_B=eB, pico_campo_s=pf / fs, pico_sint_s=ps / fs,
                _sV=sV, _dur=dur, _lagB=lagB, _pf=pf, _ps_s=ps / fs, _vraw=vraw)


def delta_comum(itens, fd_de, metrica=corr_jan):
    """Common shift (samples) that maximises the mean metric of the event."""
    fs = fd_de[itens[0]['serial']]['fs']
    nmax = int(DELTA_MAX_S * fs)
    passo = max(1, int(0.001 * fs))
    melhor, dmelhor = -np.inf, 0
    for d in range(-nmax, nmax + 1, passo):
        cs = []
        for it in itens:
            fd = fd_de[it['serial']]
            L = it['_lagB'] + d
            m = janela(fd['t'], L / fs, it['_dur'])
            cs.append(metrica(fd['V'][m], desloca(it['_sV'], L)[m]))
        v = np.nanmean(cs)
        if v > melhor:
            melhor, dmelhor, cmelhor = v, d, cs
    return dmelhor / fs, cmelhor


def controle_troca(itens, fd_de):
    """Control: record i against the synthetic of station j != i of the
    same event and model, aligned by independent peaks (B). Returns, per
    item, the mean of the swapped env/corr."""
    out = []
    for i, a in enumerate(itens):
        fd = fd_de[a['serial']]
        es, cs = [], []
        for j, b in enumerate(itens):
            if j == i:
                continue
            t_syn, Vj = b['_vraw']
            sVj = np.interp(fd['t'], t_syn, Vj, left=0.0, right=0.0)
            L = a['_pf'] - int(round(b['_ps_s'] * fd['fs']))
            m = janela(fd['t'], L / fd['fs'], b['_dur'])
            xs = desloca(sVj, L)[m]
            es.append(env_jan(fd['V'][m], xs))
            cs.append(corr_jan(fd['V'][m], xs))
        out.append((np.nanmean(es), np.nanmean(cs)) if es else
                   (np.nan, np.nan))
    return out


def resumo(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    return dict(n=int(len(v)), mediana=round(float(np.median(v)), 3),
                media=round(float(v.mean()), 3),
                q25=round(float(np.percentile(v, 25)), 3),
                q75=round(float(np.percentile(v, 75)), 3),
                frac_negativa=round(float((v < 0).mean()), 3))
