#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
01.futterman_ceiling.py — correction of the elastic synthetics with the measured t*
============================================================================

Question: how much of the far-field deficit of the 1 m physics chain
(×4.8 at SD>=10) does the MEASURED inelastic attenuation t*(d) already
close, without any new FD?

Method: the metrics chain of the article
(5.Elastic_Analysis/02.compare_batch.py, process_event) with ONE insertion —
causal minimum-phase Futterman filter with t*_lei(d) applied to the
synthetic velocities BEFORE band_filter — and redoes the site law + LOAO
(5.Elastic_Analysis/11.heldout_baseline.py, c1_baseline) for each variant:

  none    t*=0 (elastic baseline; should reproduce metrics_batch 1m)
  global  t* = max(0, kappa_G + slope_G·d)         [GLOBAL law]
  area    t* = max(0, kappa_A + slope_A·d) of the area [relevant clamp:
          area B has kappa=-8.68 ms => t*>0 only for d>~338 m]
  slope   t* = slope_G·d (kappa==0; path term only)

Reads 5.Elastic_Analysis/ and 4.Elastic_Simulations/RESULTS/baseline_1m/;
writes to 7.Viscoelastic_Simulations/RESULTS/.

Usage (container):
  0.Environment/run_madagascar.sh "python3 7.Viscoelastic_Simulations/01.futterman_ceiling.py"
============================================================================
"""
import csv
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
from loao_chain import (  # noqa: E402
    AREAS, AREA_OF_EV, EVJSON, METRICS_ART, OUT_DADOS, OUT_FIGS, QEFJSON,
    VARIANTES, fisica, flat_bd, loao, ols, process_event, strat_sd, usbm)


def main():
    ev_cfg = json.load(open(EVJSON))
    leis = json.load(open(QEFJSON))['leis']
    charge = {k: v.get('charge_kg')
              for k, v in ev_cfg['events'].items()}
    charge['2'] = 153.0

    eventos = ['2'] + ['1911_F%02d' % k for k in range(5, 11)] + \
        ['2023_F%d' % k for k in (1, 2, 3, 4, 5, 6, 8)]
    rows = []
    for ev in eventos:
        process_event(ev, ev_cfg, leis, rows)
        print('%s ok (%d cumulative rows)' % (ev, len(rows)))

    csv_path = os.path.join(OUT_DADOS, 'futterman_ceiling_metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('✓ %s (%d rows)' % (csv_path, len(rows)))

    # ---- sanity check: variant none should reproduce metrics_batch (1m, V)
    art = {}
    for r in csv.DictReader(open(METRICS_ART)):
        if r['config'] == '1m' and r['comp'] == 'V':
            art[(r['evkey'], r['station'])] = (float(r['corr']),
                                               float(r['scale']))
    dcorr, dscale = [], []
    for r in rows:
        if r['variante'] != 'none':
            continue
        a0 = art.get((r['evkey'], r['station']))
        if a0 is None:
            continue
        dcorr.append(abs(r['corr'] - a0[0]))
        dscale.append(abs(float(r['scale']) / a0[1] - 1.0))
    print('sanity check vs metrics_batch: max|dcorr|=%.4f  '
          'max|dscale/scale|=%.4f  (n=%d)'
          % (max(dcorr), max(dscale), len(dcorr)))
    if max(dcorr) > 5e-3 or max(dscale) > 5e-3:
        print('!! WARNING: the chain does not reproduce metrics_batch.csv')

    # ---- site law + LOAO per variant
    resumo = {}
    for variante in VARIANTES:
        pares = []
        seen = set()
        for r in rows:
            if r['variante'] != variante:
                continue
            key = (r['evkey'], r['station'])
            if key in seen or charge.get(r['evkey']) is None:
                continue
            seen.add(key)
            area_full = AREA_OF_EV[r['evkey']]
            pares.append(dict(
                ev=r['evkey'], area=area_full, st=r['station'],
                d=float(r['dist_m']), m=float(charge[r['evkey']]),
                ppv=float(r['ppv_field']),
                syn_raw=float(r['syn_raw']), scale=float(r['scale'])))

        # global site law (all areas, just to report b,c)
        X = np.column_stack([np.ones(len(pares)),
                             [np.log(p['d']) for p in pares],
                             [np.log(p['m']) for p in pares]])
        beta = ols(X, np.log([p['scale'] for p in pares]))

        errs_u = loao(pares, usbm)
        errs_f = loao(pares, fisica(pares))
        s_u, s_f = strat_sd(errs_u), strat_sd(errs_f)
        pooled_bd = np.concatenate(
            [errs_f[a][0][~np.isnan(errs_f[a][0])]
             for a in AREAS if a != 'E2_2106' and a in errs_f])
        resumo[variante] = dict(
            n=len(pares), lei_sitio=dict(a=round(float(beta[0]), 3),
                                         b=round(float(beta[1]), 3),
                                         c=round(float(beta[2]), 3)),
            usbm=s_u, fisica=s_f,
            fisica_pooled_bd_factor=round(
                float(10 ** np.median(pooled_bd)), 2),
            flat=flat_bd(errs_f))
        print('%-6s law: b=%.2f c=%.2f | physics SD<10 x%.2f (n=%d) '
              'SD>=10 x%.2f (n=%d) | pooled B-D x%.2f | USBM x%.2f/x%.2f'
              % (variante, beta[1], beta[2],
                 s_f['near']['factor'], s_f['near']['n'],
                 s_f['far']['factor'], s_f['far']['n'],
                 resumo[variante]['fisica_pooled_bd_factor'],
                 s_u['near']['factor'], s_u['far']['factor']))
        print('       bias (signed dex): physics near %+.3f (over %d%%) '
              'far %+.3f (over %d%%)'
              % (s_f['near']['med_signed'],
                 int(100 * s_f['near']['frac_over']),
                 s_f['far']['med_signed'],
                 int(100 * s_f['far']['frac_over'])))

    # ---- paired by pair: variant − none (B–D, SD cuts)
    base = resumo['none']['flat']
    pareada = {}
    for variante in ('global', 'area', 'slope'):
        cur = resumo[variante]['flat']
        for tag, cond in (('near_sd', lambda d, m: d / np.sqrt(m) < 10),
                          ('far_sd', lambda d, m: d / np.sqrt(m) >= 10)):
            dif = np.array([cur[k][0] - base[k][0] for k in cur
                            if k in base and cond(cur[k][1], cur[k][2])])
            pareada.setdefault(variante, {})[tag] = dict(
                med_dex=round(float(np.median(dif)), 3),
                factor=round(float(10 ** np.median(dif)), 2),
                n=int(len(dif)),
                n_melhor=int(np.sum(dif < 0)))
        p = pareada[variante]
        print('paired %s−none: near %.3f dex (better %d/%d) | far %.3f '
              'dex (better %d/%d)'
              % (variante, p['near_sd']['med_dex'],
                 p['near_sd']['n_melhor'], p['near_sd']['n'],
                 p['far_sd']['med_dex'], p['far_sd']['n_melhor'],
                 p['far_sd']['n']))

    for v in resumo:
        del resumo[v]['flat']
    with open(os.path.join(OUT_DADOS, 'futterman_ceiling.json'), 'w') as f:
        json.dump(dict(variantes=resumo, pareada_vs_none=pareada,
                       leis_usadas=leis), f, indent=2, ensure_ascii=False)
    print('✓ futterman_ceiling.json')

    # ---- figure: near/far factors per variant (physics) + USBM ref
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(VARIANTES))
    near = [resumo[v]['fisica']['near']['factor'] for v in VARIANTES]
    far = [resumo[v]['fisica']['far']['factor'] for v in VARIANTES]
    ax.bar(x - 0.18, near, 0.34, color='tab:blue',
           label='physics chain, SD<10')
    ax.bar(x + 0.18, far, 0.34, color='tab:red',
           label='physics chain, SD>=10')
    ax.axhline(resumo['none']['usbm']['far']['factor'], color='k',
               ls='--', lw=1, label='USBM, SD>=10')
    ax.set_xticks(x)
    ax.set_xticklabels(['elastic\n(none)', 'Futterman\nglobal law',
                        'Futterman\narea law', 'Futterman\nslope only'])
    ax.set_ylabel('held-out median error factor (B–D)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')
    ax.set_title('the Futterman ceiling: how much of the far-field deficit does '
                 'measured t*(d) close?')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, 'futterman_ceiling.png'), dpi=150)
    print('✓ futterman_ceiling.png')


if __name__ == '__main__':
    main()
