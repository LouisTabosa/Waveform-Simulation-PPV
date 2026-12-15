#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 5.Elastic_Analysis/05.multires_analysis.py (the cost of
resolution: synthetic(config) x synthetic(1 m)).

The method is documented in that script.
"""
import argparse, csv, json, os, re

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import repo_paths as RP

MRL = RP.MULTIRES
RES_REMOTO = RP.BASELINE_1M
OUT_DADOS = RP.ELASTIC_DATA
OUT_FIGS = os.path.join(RP.ELASTIC_FIGS, 'batch')
os.makedirs(OUT_DADOS, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

LP_HZ, HP_HZ = 40.0, 2.0
CONFIGS = ['L10dx10', 'L25dx25', 'L50dx50', 'L25dx10', 'L50dx10', 'D10',
           'L25dx25_backus']
DX_OF = {'L10dx10': 10, 'L25dx25': 25, 'L50dx50': 50, 'L25dx10': 10,
         'L50dx10': 10, 'D10': 10, 'L25dx25_backus': 25}
EVENTS_ALL = ['2'] + ['1911_F%02d' % k for k in range(5, 11)] + \
    ['2023_F%d' % k for k in (1, 2, 3, 4, 5, 6, 8)]


def band_filter(x, fs):
    b, a = butter(4, LP_HZ / (0.5 * fs), btype='low')
    y = filtfilt(b, a, x)
    b, a = butter(2, HP_HZ / (0.5 * fs), btype='high')
    return filtfilt(b, a, y)


def read_rsf(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    d3 = float(re.findall(r'\bd3=([-\d.eE+]+)', txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    arr = np.fromfile(binf, dtype=np.float32)
    dt = d3 if 0 < d3 < 0.01 else 1e-4
    return arr.reshape(g('3'), g('2'), g('1')), dt


def velocity_3c(rec, dt, k):
    fs = 1.0 / dt
    return np.stack([band_filter(np.gradient(rec[:, c, k], dt), fs)
                     for c in range(3)])


def centroid(x, fs):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    fr = np.fft.rfftfreq(len(x), 1.0 / fs)
    m = (fr >= 1.0) & (fr <= 60.0)
    return float(np.sum(fr[m] * X[m]) / (np.sum(X[m]) + 1e-30))


def baseline_of(ev):
    remoto = os.path.join(RES_REMOTO, ev)
    if os.path.exists(os.path.join(remoto, 'rec_model.rsf')):
        return '1m', remoto
    if ev == '2':
        loc = os.path.join(RP.SIGNATURE_VARIANTS, '2_stf')
        if os.path.exists(os.path.join(loc, 'rec_model.rsf')):
            return '1m_local10', loc
    return None, None


def load_calib():
    for p, tag in ((os.path.join(RP.CALIB_STF, 'calib_factors_stf.json'), 'STF'),
                   (os.path.join(RP.CALIB_STF, 'calib_factors_legacy.json'), 'Ricker20')):
        if os.path.exists(p):
            with open(p) as f:
                c = json.load(f)
            return {int(k): v for k, v in c['factors'].items()}, tag
    return {1: 1.0, 10: 1.0, 25: 1.0, 50: 1.0}, 'NENHUM'
