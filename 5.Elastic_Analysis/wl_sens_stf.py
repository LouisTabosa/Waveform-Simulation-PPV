#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wl_sens_stf — sensitivity of the empirical STF to the water level ε.
Replicates the stf_deconvolution.py chain (f0fit run,
3 nearby stations, 2-40 Hz band, aligned stack + Tukey window) for
ε ∈ {1e-3, 1e-2, 1e-1} and reports the normalized maximum correlation
between the STFs of each ε and the reference one (1e-2). Pure
reprocessing: uses the already-simulated rec_model.rsf; nothing is
re-simulated or overwritten.
Self-contained (does not import stf_deconvolution.py to avoid its write
side effects).
Usage: ../0.Environment/run_madagascar.sh "python3 .../wl_sens_stf.py"
"""
import json
import os
import re

import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.signal.windows import tukey

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SEGDIR = os.path.join(SCRIPT_DIR, '..', '1.Data', 'RESULTS', 'segments_signature')
F0FIT = dict(dir=os.path.join(SCRIPT_DIR, '..', '4.Simulations', 'RESULTS', 'signature_variants',
                              '2_f0fit'),
             f0=10.05, kt=1194)
NEAR3 = ['UM10456', 'UM10459', 'UM10460']
DT_SIM = 1e-4
LP_HZ, HP_HZ = 40.0, 2.0
NFFT = 16384
BAND = (1.5, 2.5, 38.0, 42.0)
EPSILONS = (1e-3, 1e-2, 1e-1)
REF_W = 1e-2


def band_filter(x, fs):
    b, a = butter(4, LP_HZ / (0.5 * fs), btype='low')
    y = filtfilt(b, a, x)
    b, a = butter(2, HP_HZ / (0.5 * fs), btype='high')
    return filtfilt(b, a, y)


def band_mask(fr):
    m = np.zeros_like(fr)
    a, b, c, d = BAND
    m[(fr >= b) & (fr <= c)] = 1.0
    r = (fr > a) & (fr < b)
    m[r] = 0.5 * (1 - np.cos(np.pi * (fr[r] - a) / (b - a)))
    r = (fr > c) & (fr < d)
    m[r] = 0.5 * (1 + np.cos(np.pi * (fr[r] - c) / (d - c)))
    return m


def ricker(t, f0, t0):
    tau = t - t0
    return (1 - 2 * (np.pi * f0 * tau) ** 2) * np.exp(-(np.pi * f0 * tau) ** 2)


def read_rsf(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return np.fromfile(binf, dtype=np.float32), (g('1'), g('2'), g('3'))


def carrega():
    with open(os.path.join(SEGDIR, 'index.json')) as f:
        index = {m['rec']: m for m in json.load(f)
                 if m['blast'] == 'Signature'}
    field = {}
    for rec, m in index.items():
        d = np.genfromtxt(os.path.join(SEGDIR, f'{rec}_Signature.csv'),
                          delimiter=',', names=True)
        fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
        field[rec] = dict(fs=fs, t=d['Time_s'], m=m,
                          V=band_filter(d['Vert_mmps']
                                        - np.mean(d['Vert_mmps']), fs))
    with open(os.path.join(F0FIT['dir'], 'geometry_effective.json')) as f:
        geo = json.load(f)
    data, (n1, n2, n3) = read_rsf(os.path.join(F0FIT['dir'],
                                               'rec_model.rsf'))
    rec3 = data.reshape(n3, n2, n1)
    t_sim = np.arange(n3) * DT_SIM
    syn = {}
    for r in geo['receivers']:
        serial = next(s for s, fd in field.items()
                      if abs(fd['m']['xlsx_geo']['xm'] - r['x_m']) < 1.0
                      and abs(fd['m']['xlsx_geo']['ym'] - r['y_m']) < 1.0)
        vz_up = -np.gradient(rec3[:, 0, r['idx']], DT_SIM)
        fd = field[serial]
        v = np.interp(fd['t'], t_sim, band_filter(vz_up, 1.0 / DT_SIM),
                      left=0.0, right=0.0)
        syn[serial] = v
    return field, syn


def stf_stack(field, syn, water):
    stfs = {}
    for rec in NEAR3:
        fd = field[rec]
        fs = fd['fs']
        fr = np.fft.rfftfreq(NFFT, 1.0 / fs)
        mask = band_mask(fr)
        w_inj = ricker(fd['t'], F0FIT['f0'], F0FIT['kt'] * DT_SIM)
        D = np.fft.rfft(fd['V'], NFFT)
        V = np.fft.rfft(syn[rec], NFFT)
        W = np.fft.rfft(w_inj, NFFT)
        P = np.abs(V) ** 2
        X = D * np.conj(V) / (P + water * P.max()) * W * mask
        s = np.fft.irfft(X, NFFT)[:len(fd['t'])]
        stfs[rec] = s / np.max(np.abs(s))
    ref = stfs[NEAR3[0]]
    aligned = [ref]
    for rec in NEAR3[1:]:
        s = stfs[rec]
        xc = np.correlate(ref, s, 'full')
        k = int(np.argmax(np.abs(xc))) - (len(s) - 1)
        pol = np.sign(xc[k + len(s) - 1])
        s2 = pol * np.roll(s, k)
        if k > 0:
            s2[:k] = 0.0
        elif k < 0:
            s2[k:] = 0.0
        aligned.append(s2)
    stack = np.mean(aligned, axis=0)
    fs_f = field[NEAR3[0]]['fs']
    env = np.abs(hilbert(stack))
    ipk = int(np.argmax(env))
    i0 = max(0, ipk - int(0.25 * fs_f))
    i1 = min(len(stack), ipk + int(0.75 * fs_f))
    seg = np.zeros_like(stack)
    seg[i0:i1] = stack[i0:i1] * tukey(i1 - i0, 0.3)
    return stfs, seg


def xcorr_max(a, b):
    xc = np.correlate(a - a.mean(), b - b.mean(), 'full')
    return float(np.max(np.abs(xc)) / (np.linalg.norm(a - a.mean())
                                       * np.linalg.norm(b - b.mean())))


def main():
    field, syn = carrega()
    res = {w: stf_stack(field, syn, w) for w in EPSILONS}
    print("C7 — STF sensitivity to the water level ε (reference %g)"
          % REF_W)
    saida = {}
    for w in EPSILONS:
        if w == REF_W:
            continue
        cs = [xcorr_max(res[w][0][rec], res[REF_W][0][rec])
              for rec in NEAR3]
        cstack = xcorr_max(res[w][1], res[REF_W][1])
        saida['%g' % w] = dict(
            por_estacao=dict(zip(NEAR3, [round(c, 3) for c in cs])),
            stack=round(cstack, 3))
        print('  ε=%-5g: corr per station %s | corr of the windowed STACK '
              '= %.3f' % (w, ['%.3f' % c for c in cs], cstack))
    out = os.path.join(SCRIPT_DIR, 'RESULTS', 'data', 'wl_sens_stf.json')
    with open(out, 'w') as f:
        json.dump(dict(ref=REF_W, epsilons=list(EPSILONS),
                       corr_vs_ref=saida), f, indent=2)
    print('✓ %s' % out)


if __name__ == '__main__':
    main()
