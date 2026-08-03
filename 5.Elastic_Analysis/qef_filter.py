#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
qef_filter.py — Site effective Q via spectral ratio + Futterman filter
                (minimum phase) applied to the 1 m synthetics
============================================================================

1. t* per pair (1 m config, V component): the elastic synthetic is the
   attenuation-free reference (it already contains geometric spreading,
   free surface and radiation pattern), so
       ln[A_field(f)/A_syn(f)] ≈ a − π·t*·f      (4–30 Hz band)
   with smoothed spectra (~1 Hz) and bins where the synthetic has energy
   (≥5% of the maximum). Slope → t*.
2. Site law: t*(d) = κ + d/(v·Q_ef) per area and global (v_ref=2500 m/s
   declared only to convert to Q; the FILTER uses t*(d) directly).
3. MINIMUM-PHASE filter |F|=exp(−π f t*) (cepstral construction — causal,
   with the associated dispersion) applied to the 1 m synthetic of each
   pair via linear prediction (FD linearity, validated in R3); recomputes
   the frozen-chain corr and compares against L25/dx25.

Outputs: RESULTS/data/qef_filter.json + RESULTS/figs/artigo/fig_qeff.png
Usage: ../0.Environment/run_madagascar.sh "python3 .../qef_filter.py"
============================================================================
"""
import csv, json, os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stf_transfer import (AREAS, load_field, syn_V_on_field,  # noqa: E402
                          corr_frozen)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESD = os.path.join(SCRIPT_DIR, 'RESULTS', 'data')
OUTF = os.path.join(SCRIPT_DIR, 'RESULTS', 'figs', 'artigo')
EVJSON = os.path.join(SCRIPT_DIR, '..', '1.Data', 'RESULTS', 'events.json')
os.makedirs(OUTF, exist_ok=True)

def _savefig2(fig, outdir, name, dpi):
    import os
    fig.savefig(os.path.join(outdir, name + '.png'), dpi=dpi)
    fig.savefig(os.path.join(outdir, name + '.pdf'))


BAND_FIT = (4.0, 30.0)
SMOOTH_HZ = 1.0
V_REF = 2500.0            # m/s — only to convert t*(d) to Q_ef
AREA_OF_EV = {}
for area, (evs, _) in AREAS.items():
    for e in evs:
        AREA_OF_EV[e] = area
AREA_COLOR = {'E2_2106': 'tab:blue', 'W_1911': 'tab:orange',
              'N_2023': 'tab:green', 'S_2023': 'tab:red'}
AREA_SHORT = {'E2_2106': 'A', 'W_1911': 'B', 'N_2023': 'C',
              'S_2023': 'D'}


def smooth_spec(A, df):
    k = max(1, int(round(SMOOTH_HZ / df)))
    return np.convolve(A, np.ones(k) / k, mode='same')


def tstar_of_pair(xf, xs, fs):
    n = int(2 ** np.ceil(np.log2(len(xf))))
    F = np.abs(np.fft.rfft(xf * np.hanning(len(xf)), n))
    S = np.abs(np.fft.rfft(xs * np.hanning(len(xs)), n))
    fr = np.fft.rfftfreq(n, 1.0 / fs)
    df = fr[1] - fr[0]
    F, S = smooth_spec(F, df), smooth_spec(S, df)
    m = (fr >= BAND_FIT[0]) & (fr <= BAND_FIT[1]) & \
        (S > 0.05 * S.max()) & (F > 0)
    if m.sum() < 10:
        return None
    y = np.log(F[m] / S[m])
    x = fr[m]
    b, a = np.polyfit(x, y, 1)
    return float(-b / np.pi)          # t* (s); >0 = field more attenuated


def futterman_min_phase(nfft, fs, tstar):
    """Causal F_min(f) with |F| = exp(-pi f t*) (cepstral construction)."""
    f_full = np.fft.fftfreq(nfft, 1.0 / fs)
    lnA = -np.pi * np.abs(f_full) * tstar
    cep = np.fft.ifft(lnA).real
    fold = np.zeros(nfft)
    fold[0] = cep[0]
    fold[1:nfft // 2] = 2 * cep[1:nfft // 2]
    fold[nfft // 2] = cep[nfft // 2]
    return np.exp(np.fft.fft(fold))[:nfft // 2 + 1]


def apply_filter(x, fs, tstar):
    n = int(2 ** np.ceil(np.log2(len(x) * 2)))
    Fm = futterman_min_phase(n, fs, tstar)
    return np.fft.irfft(np.fft.rfft(x, n) * Fm)[:len(x)]


def centroid(x, fs):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    fr = np.fft.rfftfreq(len(x), 1.0 / fs)
    m = (fr >= 1) & (fr <= 60)
    return float(np.sum(fr[m] * X[m]) / (np.sum(X[m]) + 1e-30))


def main():
    ev_cfg = json.load(open(EVJSON))
    metrics = list(csv.DictReader(open(os.path.join(RESD,
                                                    'metrics_batch.csv'))))
    dist_of, corr_w25 = {}, {}
    for r in metrics:
        if r['comp'] != 'V':
            continue
        key = (r['evkey'], r['serial'])
        if r['config'] == '1m':
            dist_of[key] = float(r['dist_m'])
        elif r['config'] == 'L25dx25':
            corr_w25[key] = float(r['corr'])

    # ---- 1. t* per pair + trace cache
    pares = []
    cache = {}
    for area, (events, _) in AREAS.items():
        for ev in events:
            field = load_field(ev, ev_cfg)
            for serial in field:
                try:
                    xf, xs, fs = syn_V_on_field(ev, serial, field)
                except StopIteration:
                    continue
                ts = tstar_of_pair(xf, xs, fs)
                if ts is None:
                    continue
                d = dist_of.get((ev, serial))
                if d is None:
                    continue
                cache[(ev, serial)] = (xf, xs, fs)
                pares.append(dict(area=area, ev=ev, rec=serial,
                                  dist=d, tstar=round(ts, 5)))
    print('t* measured in %d pairs' % len(pares))

    # ---- 2. law t*(d) = kappa + d/(v*Q) per area and global
    leis = {}
    for scope in list(AREAS) + ['GLOBAL']:
        sub = [p for p in pares if scope == 'GLOBAL'
               or p['area'] == scope]
        if len(sub) < 4:
            continue
        dd = np.array([p['dist'] for p in sub])
        tt = np.array([p['tstar'] for p in sub])
        c1, c0 = np.polyfit(dd, tt, 1)
        Q = 1.0 / (c1 * V_REF) if c1 > 0 else float('inf')
        leis[scope] = dict(kappa_s=round(float(c0), 5),
                           dtstar_dd=float(c1),
                           Q_ef=round(float(Q), 1), n=len(sub))
        print('%-8s kappa=%.4f s, dt*/dd=%.2e s/m -> Q_ef=%.1f (v=%.0f), '
              'n=%d' % (scope, c0, c1, Q, V_REF, len(sub)))

    # ---- 3. filter (the area's own law) + recompute the frozen corr
    for p in pares:
        lei = leis.get(p['area'], leis['GLOBAL'])
        ts_lei = max(0.0, lei['kappa_s']
                     + lei['dtstar_dd'] * p['dist'])
        xf, xs, fs = cache[(p['ev'], p['rec'])]
        xs_q = apply_filter(xs, fs, ts_lei)
        # in-sample ceiling: t* measured on the SAME pair (best possible
        # spectral correction) — if even this doesn't raise the corr, the
        # residual is PHASE/complexity (scattering), not spectrum
        xs_qi = apply_filter(xs, fs, max(0.0, p['tstar']))
        p['tstar_lei'] = round(ts_lei, 5)
        p['corr_raw'] = round(corr_frozen(xf, xs, fs), 3)
        p['corr_qef'] = round(corr_frozen(xf, xs_q, fs), 3)
        p['corr_qef_ins'] = round(corr_frozen(xf, xs_qi, fs), 3)
        p['corr_w25'] = corr_w25.get((p['ev'], p['rec']))
        p['fc_raw'] = round(centroid(xs, fs), 2)
        p['fc_qef'] = round(centroid(xs_q, fs), 2)
        p['fc_field'] = round(centroid(xf, fs), 2)

    med = lambda k, sel: float(np.median([p[k] for p in sel
                                          if p.get(k) is not None]))
    resumo = {}
    print('\n%-8s %6s | median corr V: 1m -> 1m+Qef | L25 | n'
          % ('area', ''))
    for area in AREAS:
        sel = [p for p in pares if p['area'] == area]
        if not sel:
            continue
        resumo[area] = dict(n=len(sel),
                            corr_1m=round(med('corr_raw', sel), 3),
                            corr_1m_qef=round(med('corr_qef', sel), 3),
                            corr_1m_qef_ins=round(med('corr_qef_ins',
                                                      sel), 3),
                            corr_w25=round(med('corr_w25', sel), 3),
                            fc_1m=round(med('fc_raw', sel), 2),
                            fc_1m_qef=round(med('fc_qef', sel), 2),
                            fc_field=round(med('fc_field', sel), 2))
        r = resumo[area]
        print('%-8s        | %.2f -> %.2f | %.2f | %d'
              % (area, r['corr_1m'], r['corr_1m_qef'], r['corr_w25'],
                 len(sel)))
    sel = pares
    resumo['GLOBAL'] = dict(n=len(sel),
                            corr_1m=round(med('corr_raw', sel), 3),
                            corr_1m_qef=round(med('corr_qef', sel), 3),
                            corr_1m_qef_ins=round(med('corr_qef_ins',
                                                      sel), 3),
                            corr_w25=round(med('corr_w25', sel), 3),
                            fc_1m=round(med('fc_raw', sel), 2),
                            fc_1m_qef=round(med('fc_qef', sel), 2),
                            fc_field=round(med('fc_field', sel), 2))
    r = resumo['GLOBAL']
    print('%-8s        | %.2f -> %.2f | %.2f | %d'
          % ('GLOBAL', r['corr_1m'], r['corr_1m_qef'], r['corr_w25'],
             len(sel)))

    with open(os.path.join(RESD, 'qef_filter.json'), 'w') as f:
        json.dump(dict(v_ref=V_REF, banda_fit=BAND_FIT, leis=leis,
                       resumo=resumo, pares=pares), f, indent=2,
                  ensure_ascii=False)

    # ---- figura
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    for area in AREAS:
        sel = [p for p in pares if p['area'] == area]
        ax.plot([p['dist'] for p in sel], [1e3 * p['tstar'] for p in sel],
                'o', ms=5, color=AREA_COLOR[area],
                label='Area ' + AREA_SHORT[area])
    xx = np.linspace(0, 800, 50)
    g = leis['GLOBAL']
    ax.plot(xx, 1e3 * (g['kappa_s'] + g['dtstar_dd'] * xx), 'k-',
            label=r'global: $\kappa$=%.0f ms, $Q_{ef}$=%.0f'
                  % (1e3 * g['kappa_s'], g['Q_ef']))
    ax.set_xlabel('Distance (m)')
    ax.set_ylabel(r'$t^*$ from spectral ratio (ms)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title('Effective attenuation from field/synthetic'
                 ' spectral ratios')

    ax = axes[1]
    labels = [AREA_SHORT[a] for a in AREAS]
    x = np.arange(len(labels))
    for off, key, color, lab in ((-0.22, 'corr_1m', 'tab:red', '1 m'),
                                 (0.0, 'corr_1m_qef', 'tab:purple',
                                  r'1 m + $Q_{ef}$ filter'),
                                 (0.22, 'corr_w25', 'tab:green',
                                  'L25/dx25')):
        ax.bar(x + off, [resumo[a][key] for a in AREAS], 0.2,
               color=color, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(['Area ' + l for l in labels])
    ax.set_ylabel('Median waveform correlation (V)')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')
    ax.set_title('Does an empirical $Q_{ef}$ filter close the gap?')
    fig.tight_layout()
    _savefig2(fig, OUTF, 'fig_qeff', 160)
    print('✓ fig_qeff.png')


if __name__ == '__main__':
    main()
