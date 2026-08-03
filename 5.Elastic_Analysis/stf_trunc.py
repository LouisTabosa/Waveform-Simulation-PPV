#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stf_trunc — truncation test of the empirical STF: how much of the held-out correlation survives if the
~0.9 s STF is cut right after the initial pulse? If most of it
survives, the "source part" is the pulse and the tail is absorbed
path/coda (EGF reading, Hartzell 1978); otherwise, the transfer in
Fig. 8 needs to be qualified.

Method: linear prediction (same as the wavelet screening): for each
of the 77 pairs, the synthetic with the truncated STF is
    xs_Δ = IFFT( FFT(xs) · C_Δ(f)·conj(W(f))/(|W|²+ε·max|W|²) · mask )
with W = full STF and C_Δ = STF truncated at t_peak+Δ (20 ms cosine
taper), both interpolated onto the field's time base; corr via the
frozen chain (corr_frozen). Also: cumulative energy compactness of
the STF at t_peak+Δ.

Output: RESULTS/data/stf_trunc.json. Deterministic.
Usage: RUN_DIR=.../5.Elastic_Analysis ../0.Environment/run_madagascar.sh "python3 stf_trunc.py"
"""
import json
import os

import numpy as np

from stf_transfer import (AREAS, load_field, syn_V_on_field,       # noqa
                          corr_frozen, band_taper, read_rsf)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(SCRIPT_DIR, 'RESULTS', 'data')
EVJSON = os.path.join(SCRIPT_DIR, '..', '1.Data', 'RESULTS', 'events.json')
STF_RSF = os.path.join(SCRIPT_DIR, '..', '4.Simulations', 'RESULTS', 'signature_variants',
                       '2_stf', 'wav_stf.rsf')
DT = 1e-4
WATER = 1e-2
TAPER_S = 0.020
DELTAS = (0.05, 0.10, 0.20, 0.40)


def trunca(stf, ipk, delta_s):
    """cuts at t_peak+delta with a TAPER_S cosine taper."""
    icut = ipk + int(round(delta_s / DT))
    ntap = int(round(TAPER_S / DT))
    out = stf.copy()
    if icut >= len(stf):
        return out
    ramp = 0.5 * (1 + np.cos(np.pi * np.arange(ntap) / ntap))
    i1 = min(icut + ntap, len(stf))
    out[icut:i1] *= ramp[:i1 - icut]
    out[i1:] = 0.0
    return out


def main():
    stf, _ = read_rsf(STF_RSF)
    stf = np.asarray(stf, dtype=float).ravel()
    ipk = int(np.argmax(np.abs(stf)))
    e2 = stf ** 2
    etot = e2.sum()
    compac = {('%g' % d): round(float(e2[:ipk + int(round(d / DT))
                                        + 1].sum() / etot), 3)
              for d in DELTAS}
    print('Compactness (energy fraction up to t_peak+Δ):', compac)

    ev_cfg = json.load(open(EVJSON))
    t_fd = np.arange(len(stf)) * DT

    variantes = {'%g' % d: trunca(stf, ipk, d) for d in DELTAS}
    variantes['full'] = stf

    corrs = {k: [] for k in variantes}
    corr0 = []
    areas_of = []
    for area, (events, _) in AREAS.items():
        for ev in events:
            field = load_field(ev, ev_cfg)
            for serial in field:
                try:
                    xf, xs, fs = syn_V_on_field(ev, serial, field)
                except StopIteration:
                    continue
                if len(xf) < 32:
                    continue
                corr0.append(corr_frozen(xf, xs, fs))
                areas_of.append(area)
                n = int(2 ** np.ceil(np.log2(2 * len(xs))))
                fr = np.fft.rfftfreq(n, 1.0 / fs)
                mask = band_taper(fr)
                w_f = np.interp(np.arange(len(xs)) / fs, t_fd, stf,
                                left=0.0, right=0.0)
                W = np.fft.rfft(w_f, n)
                Pw = np.abs(W) ** 2
                X = np.fft.rfft(xs, n)
                for k, cand in variantes.items():
                    c_f = np.interp(np.arange(len(xs)) / fs, t_fd,
                                    cand, left=0.0, right=0.0)
                    C = np.fft.rfft(c_f, n)
                    xs_p = np.fft.irfft(
                        X * C * np.conj(W) / (Pw + WATER * Pw.max())
                        * mask, n)[:len(xs)]
                    corrs[k].append(corr_frozen(xf, xs_p, fs))

    print('%d pairs' % len(corr0))
    med = lambda v: round(float(np.median(v)), 3)
    out = dict(compacidade=compac, n_pares=len(corr0),
               corr_baseline_med=med(corr0), medianas={}, por_area={})
    print('  baseline (synthetic as-is): median %.3f' % med(corr0))
    for k in ['%g' % d for d in DELTAS] + ['full']:
        out['medianas'][k] = med(corrs[k])
        out['por_area'][k] = {
            a: med([c for c, aa in zip(corrs[k], areas_of) if aa == a])
            for a in AREAS}
        print('  Δ=%-5s median %.3f  per area %s'
              % (k, med(corrs[k]),
                 {a[:1]: out['por_area'][k][a] for a in AREAS}))

    with open(os.path.join(DADOS, 'stf_trunc.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print('✓ RESULTS/data/stf_trunc.json')


if __name__ == '__main__':
    main()
