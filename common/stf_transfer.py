#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 5.Elastic_Analysis/06.stf_transfer.py (transferability of the
E2 STF across areas).

The method is documented in that script.
"""
import json, os, re

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
from scipy.signal import butter, filtfilt, hilbert
import repo_paths as RP

RES = RP.BASELINE_1M
SEG_E2 = RP.SEGMENTS_SIGNATURE
SEG_LOTE = RP.SEGMENTS
EVJSON = RP.EVENTS_JSON
OUT = os.path.join(RP.ELASTIC_DATA, 'stf_transfer.json')

LP_HZ, HP_HZ = 40.0, 2.0
WL = 1e-2
BAND = (1.5, 2.5, 38.0, 42.0)          # cosine ramps

# area -> (events, estimation pair (event, station))
AREAS = {
    'E2_2106':  (['2'], ('2', 'UM10456')),
    'W_1911':   (['1911_F%02d' % k for k in range(5, 11)],
                 ('1911_F06', 'UM10457')),
    'N_2023':   (['2023_F1', '2023_F2', '2023_F3', '2023_F4', '2023_F8'],
                 ('2023_F1', 'BE20521')),
    'S_2023':   (['2023_F5', '2023_F6'], ('2023_F5', 'BE20521')),
}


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


def load_field(ev, ev_cfg):
    out = {}
    if ev == '2':
        idx = json.load(open(os.path.join(SEG_E2, 'index.json')))
        for m in idx:
            if m['blast'] != 'Signature':
                continue
            d = np.genfromtxt(os.path.join(SEG_E2,
                                           '%s_Signature.csv' % m['rec']),
                              delimiter=',', names=True)
            fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
            out[m['rec']] = dict(fs=fs, t=d['Time_s'],
                                 V=band_filter(d['Vert_mmps']
                                               - d['Vert_mmps'].mean(), fs),
                                 xm=m['xlsx_geo']['xm'],
                                 ym=m['xlsx_geo']['ym'])
        return out
    idx = json.load(open(os.path.join(SEG_LOTE, 'index.json')))['segmentos']
    evd = ev_cfg['events'][ev]
    for m in idx:
        if m['evkey'] != ev:
            continue
        d = np.genfromtxt(os.path.join(SEG_LOTE, m['csv']),
                          delimiter=',', names=True)
        fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
        xm, ym = evd['receivers_xy_m'][m['rec_idx']]
        out[m['rec']] = dict(fs=fs, t=d['Time_s'],
                             V=band_filter(d['Vert_mmps']
                                           - d['Vert_mmps'].mean(), fs),
                             xm=xm, ym=ym)
    return out


def syn_V_on_field(ev, serial, field):
    """Synthetic V (1 m) aligned to the field's time base + window."""
    rdir = os.path.join(RES, ev)
    geo = json.load(open(os.path.join(rdir, 'geometry_effective.json')))
    rec, dt = read_rsf(os.path.join(rdir, 'rec_model.rsf'))
    fd = field[serial]
    r = next(r for r in geo['receivers']
             if abs(r['x_m'] - fd['xm']) < 1.0
             and abs(r['y_m'] - fd['ym']) < 1.0)
    fs_syn = 1.0 / dt
    t_syn = np.arange(rec.shape[0]) * dt
    vz = np.gradient(rec[:, 0, r['idx']], dt)
    V = band_filter(-vz, fs_syn)
    sV = np.interp(fd['t'], t_syn, V, left=0.0, right=0.0)
    # simplified 3C lag for V (V-V envelope; sufficient for the filter)
    fs = fd['fs']
    ef = np.abs(hilbert(fd['V']))
    es = np.abs(hilbert(sV))
    xc = np.correlate(ef - ef.mean(), es - es.mean(), 'full')
    lags = np.arange(len(xc)) - (len(es) - 1)
    ok = (lags >= 0) & (lags <= int(0.8 * fs))
    lag = int(lags[ok][np.argmax(xc[ok])])
    sh = np.zeros_like(sV)
    sh[lag:] = sV[:len(sV) - lag]
    dur = rec.shape[0] * dt
    mwin = (fd['t'] >= lag / fs) & (fd['t'] <= lag / fs + dur)
    return fd['V'][mwin], sh[mwin], fs


def band_taper(freqs):
    lo0, lo1, hi0, hi1 = BAND
    w = np.zeros_like(freqs)
    w[(freqs >= lo1) & (freqs <= hi0)] = 1.0
    m = (freqs >= lo0) & (freqs < lo1)
    w[m] = 0.5 * (1 - np.cos(np.pi * (freqs[m] - lo0) / (lo1 - lo0)))
    m = (freqs > hi0) & (freqs <= hi1)
    w[m] = 0.5 * (1 + np.cos(np.pi * (freqs[m] - hi0) / (hi1 - hi0)))
    return w


def corr_frozen(xf, xs, fs):
    """corr of the standard chain: ±60 ms refinement + polarity."""
    if np.max(np.abs(xs)) == 0:
        return 0.0
    nref = int(0.06 * fs)
    xc = np.correlate(xf, xs, 'full')
    mid = len(xs) - 1
    sl = slice(mid - nref, mid + nref + 1)
    k = int(np.argmax(np.abs(xc[sl]))) - nref
    xs2 = np.roll(xs, k)
    if k > 0:
        xs2[:k] = 0.0
    elif k < 0:
        xs2[k:] = 0.0
    c = float(np.dot(xf, xs2) / (np.linalg.norm(xf)
                                 * np.linalg.norm(xs2) + 1e-30))
    return abs(c)
