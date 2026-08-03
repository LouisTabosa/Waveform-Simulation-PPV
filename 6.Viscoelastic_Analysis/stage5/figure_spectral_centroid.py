#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
figure_spectral_centroid.py — Stage 5: spectral centroid versus
distance, with attenuation MODELLED instead of estimated
============================================================================

The spectral centroid of the field decays with distance; the elastic
synthetic barely does. One way to close that gap is to filter the
elastic synthetic with a Futterman operator built from the fitted
t*(d) law, which is an ESTIMATE of the attenuation. The other is to
propagate the attenuation as physics. This figure shows both, so the
two routes can be compared on the same pairs.

Construction: same pairs and same binning as the printed figure
(logarithmic distance bins from 40 to 800 m, at least 3 pairs per bin).
The elastic series is checked against the published elastic metrics
before plotting.

Outputs:
  spectral_centroid.png                field, 1 m elastic, 1 m
                                       viscoelastic and the coarse
                                       averaged model
  spectral_centroid_vs_futterman.png   the same plus the filtered 1-m
                                       series, so the estimated and the
                                       modelled route sit side by side
  spectral_centroid_l25.png            the coarse averaged model under
                                       BOTH tiers, i.e. a 25-m average
                                       with and without modelled
                                       attenuation
  spectral_centroid_bins.json          the binned medians behind them

Usage: 0.Environment/run_madagascar.sh \
       "python3 6.Viscoelastic_Analysis/stage5/figure_spectral_centroid.py"
============================================================================
"""
import csv
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
RESD = os.path.join(PROJ, '5.Elastic_Analysis',
                    'RESULTS', 'data')
E5 = os.path.join(VE, 'RESULTS', 'stage5')
OUTF = os.path.join(E5, 'figs')

COR = dict(campo='k', um='tab:red', visco='tab:blue', l25='tab:green',
           l25v='tab:green')


def med_bins(d, f):
    """median per logarithmic distance bin (bins with >=3 pairs)."""
    bins = np.geomspace(40, 800, 9)
    bm, bf = [], []
    for i in range(len(bins) - 1):
        m = (d >= bins[i]) & (d < bins[i + 1])
        if m.sum() >= 3:
            bm.append(np.sqrt(bins[i] * bins[i + 1]))
            bf.append(np.median(f[m]))
    return np.array(bm), np.array(bf)


def carrega():
    met = list(csv.DictReader(open(os.path.join(RESD,
                                                'metrics_batch.csv'))))
    e5 = list(csv.DictReader(open(os.path.join(
        E5, 'data', 'corpus_visco_metrics.csv'))))
    ser = {}
    for cfg, col, tag in (('1m', 'fc_field', 'campo'),
                          ('1m', 'fc_syn', 'um'),
                          ('L25dx25', 'fc_syn', 'l25')):
        pts = sorted((float(r['dist_m']), float(r[col])) for r in met
                     if r['config'] == cfg and r['comp'] == 'V')
        ser[tag] = (np.array([p[0] for p in pts]),
                    np.array([p[1] for p in pts]))
    pts = sorted((float(r['dist_m']), float(r['fc_syn'])) for r in e5
                 if r['tier'] == 'visco')
    ser['visco'] = (np.array([p[0] for p in pts]),
                    np.array([p[1] for p in pts]))
    # sanity: the elastic tier here must equal the published 1-m one
    pts = sorted((float(r['dist_m']), float(r['fc_syn'])) for r in e5
                 if r['tier'] == 'elast')
    de = np.array([p[1] for p in pts])
    assert len(de) == len(ser['um'][1]), 'pair count 1 m vs stage 5'
    assert np.abs(de - ser['um'][1]).max() < 1e-6, 'fc_syn diverge'
    fcf = json.load(open(os.path.join(RESD, 'fc_futterman.json')))
    pts = sorted((p['dist'], p['fc_filt']) for p in fcf['pares']
                 if p['config'] == '1m')
    ser['um_futt'] = (np.array([p[0] for p in pts]),
                      np.array([p[1] for p in pts]))
    # the coarse VISCOELASTIC series, if the factorial has been run
    fat = os.path.join(E5, 'data', 'corpus_factorial_metrics.csv')
    if os.path.exists(fat):
        pts = sorted((float(r['dist_m']), float(r['fc_syn']))
                     for r in csv.DictReader(open(fat))
                     if r['tier'] == 'visco' and r['config'] == 'L25dx25'
                     and r.get('fc_syn'))
        ser['l25v'] = (np.array([p[0] for p in pts]),
                       np.array([p[1] for p in pts]))
    return ser


def desenha(ser, com_futterman, png):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ordem = [('um', 'Synthetic, 1 m elastic'),
             ('visco', 'Synthetic, 1 m viscoelastic'),
             ('l25', 'Synthetic, L25/dx25'),
             ('campo', 'Field')]
    for tag, label in ordem:
        d, f = ser[tag]
        ax.plot(d, f, '.', ms=4, alpha=0.30, color=COR[tag])
        bm, bf = med_bins(d, f)
        ax.plot(bm, bf, 'o-', color=COR[tag], lw=2,
                label='%s: %.1f Hz' % (label, np.median(f)))
    if com_futterman:
        d, f = ser['um_futt']
        bm, bf = med_bins(d, f)
        ax.plot(bm, bf, 'o--', color=COR['um'], lw=1.6, mfc='none',
                label='Synthetic, 1 m + fitted $t^{*}(d)$: %.1f Hz'
                      % np.median(f))
    ax.set_xscale('log')
    ax.set_xlabel('Source–receiver distance (m)', fontsize=11)
    ax.set_ylabel('Spectral centroid, vertical component (Hz)',
                  fontsize=11)
    ax.tick_params(labelsize=10.5)
    # short labels, no legend title; the value after the colon is the
    # median over all pairs
    ax.legend(fontsize=9.5, loc='upper left')
    ax.grid(alpha=0.3, which='both')
    ax.set_title('Spectral centroid versus distance: modelled '
                 'attenuation\n(viscoelastic tier) in place of the '
                 'fitted $t^{*}(d)$ filter', fontsize=12.5)
    fig.tight_layout()
    fig.savefig(png, dpi=160)
    plt.close(fig)
    print('✓ %s' % png)


def desenha_l25(ser, png):
    """the coarse averaged model under both tiers: a 25-m average with
    and without modelled attenuation."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ordem = [('um', 'Synthetic, 1 m elastic', '-'),
             ('visco', 'Synthetic, 1 m viscoelastic', '-'),
             ('l25v', 'Synthetic, L25/dx25 viscoelastic', '-'),
             ('campo', 'Field', '-')]
    for tag, label, ls in ordem:
        d, f = ser[tag]
        ax.plot(d, f, '.', ms=4, alpha=0.30, color=COR[tag])
        bm, bf = med_bins(d, f)
        ax.plot(bm, bf, 'o' + ls, color=COR[tag], lw=2,
                label='%s: %.1f Hz' % (label, np.median(f)))
    d, f = ser['l25']
    bm, bf = med_bins(d, f)
    ax.plot(bm, bf, 'o--', color=COR['l25'], lw=1.6, mfc='none',
            label='Synthetic, L25/dx25 elastic: %.1f Hz' % np.median(f))
    ax.set_xscale('log')
    ax.set_xlabel('Source–receiver distance (m)', fontsize=11)
    ax.set_ylabel('Spectral centroid, vertical component (Hz)',
                  fontsize=11)
    ax.tick_params(labelsize=10.5)
    ax.legend(fontsize=9.5, loc='upper left')
    ax.grid(alpha=0.3, which='both')
    ax.set_title('Spectral centroid versus distance: the 25 m '
                 'averaged model\nunder the viscoelastic and the '
                 'elastic tier', fontsize=12.5)
    fig.tight_layout()
    fig.savefig(png, dpi=160)
    plt.close(fig)
    print('✓ %s' % png)


def main():
    os.makedirs(OUTF, exist_ok=True)
    ser = carrega()
    desenha(ser, False, os.path.join(OUTF, 'spectral_centroid.png'))
    desenha(ser, True, os.path.join(OUTF, 'spectral_centroid_vs_futterman.png'))
    if 'l25v' in ser:
        desenha_l25(ser, os.path.join(OUTF, 'spectral_centroid_l25.png'))

    # table of binned medians, for numerical checking
    tags = ['campo', 'um', 'um_futt', 'visco', 'l25'] + \
        (['l25v'] if 'l25v' in ser else [])
    curvas = {t: med_bins(*ser[t]) for t in tags}
    ref = curvas['campo'][0]
    nomes = dict(campo='field', um='1 m', um_futt='1m+t*',
                 visco='visco', l25='L25el', l25v='L25vi')
    print('\nmedian centroid per logarithmic distance bin (Hz):')
    print('  %8s ' % 'd (m)'
          + ' '.join('%8s' % nomes[t] for t in tags))
    linhas = []
    for i, d in enumerate(ref):
        v = {}
        for t in tags:
            bm, bf = curvas[t]
            j = int(np.argmin(np.abs(bm - d)))
            v[t] = float(bf[j]) if abs(bm[j] - d) < 1e-6 else np.nan
        print('  %8.0f ' % d
              + ' '.join('%8.2f' % v[t] for t in tags))
        linhas.append(dict(dist_m=round(float(d), 1),
                           **{k: round(v[k], 2) for k in tags}))
    med = {t: round(float(np.median(ser[t][1])), 2) for t in tags}
    print('  global medians (all pairs):', med)
    pj = os.path.join(E5, 'data', 'spectral_centroid_bins.json')
    with open(pj, 'w') as f:
        json.dump(dict(_comment='Median spectral centroid per '
                                'logarithmic distance bin, with the '
                                'attenuation modelled rather than '
                                'estimated; same bins and same pairs '
                                'as the printed figure.',
                       bins=linhas, medianas_globais=med), f, indent=2,
                  ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
