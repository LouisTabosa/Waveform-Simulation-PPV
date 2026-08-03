#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
analyze_window_and_empirical_law.py — Stage 5: window vs grid at fixed
spacing, the empirical law written out, and the coarse-grid paradox
============================================================================

Three independent checks that share the corpus metrics.

A) At a fixed 10-m grid, the 25-m averaging window correlates BETTER
   with the unsmoothed 1-m reference than the 10-m window does. That is
   counter-intuitive and it is used in an argument in the paper, so it
   is measured rather than assumed: the two configurations are paired
   on the same synthetic-synthetic pairs and compared with a sign test.

B) The empirical scaled-distance law used as the baseline throughout,
   written out with its functional form and its number of free
   parameters, fitted globally over all pairs and refitted per
   leave-one-area-out fold so the spread of the exponent is visible.

C) The coarse-grid paradox, closed. The apparent t* of the coarse
   elastic model exceeds the REAL attenuation the longest path of the
   corpus carries, and its spectral centroid falls BELOW the field's.
   A model that overshoots the target cannot be matching the spectrum,
   so its higher correlation against the field has to come from
   simplifying the wave train.

Output: RESULTS/stage5/data/window_and_empirical_law.json
Usage: 0.Environment/run_madagascar.sh \
       "python3 6.Viscoelastic_Analysis/stage5/analyze_window_and_empirical_law.py"
============================================================================
"""
import csv
import json
import math
import os
from math import comb

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
VF = os.path.join(PROJ, '5.Elastic_Analysis')
E5 = os.path.join(VE, 'RESULTS', 'stage5')
METRICS = os.path.join(VF, 'RESULTS', 'data', 'metrics_batch.csv')
CSVFAT = os.path.join(E5, 'data', 'corpus_factorial_metrics.csv')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
QEF = os.path.join(VF, 'RESULTS', 'data', 'qef_filter.json')
OUT = os.path.join(E5, 'data', 'window_and_empirical_law.json')
AR4 = lambda ev: ('A' if ev == '2' else
                  'B' if ev.startswith('1911') else
                  'C' if ev in ('2023_F1', '2023_F2', '2023_F3',
                                '2023_F4', '2023_F8') else 'D')


def sign_p(k, n):
    """exact two-sided sign test."""
    m = min(k, n - k)
    return min(1.0, 2.0 * sum(comb(n, i)
                              for i in range(0, m + 1)) / 2.0 ** n)


def main():
    fat = list(csv.DictReader(open(CSVFAT)))
    met = list(csv.DictReader(open(METRICS)))
    out = {}

    # ---- A) L10/dx10 vs L25/dx10 against the 1-m reference ---------
    b1 = {}
    for tier in ('elast', 'visco'):
        col = {}
        for cfg in ('L10dx10', 'L25dx10'):
            col[cfg] = {(r['evkey'], r['station']): float(r['corr_vs1m'])
                        for r in fat
                        if r['tier'] == tier and r['config'] == cfg
                        and r.get('corr_vs1m')}
        com = sorted(set(col['L10dx10']) & set(col['L25dx10']))
        dl = np.array([col['L25dx10'][k] - col['L10dx10'][k]
                       for k in com])
        k = int((dl > 0).sum())
        b1[tier] = dict(
            n=len(com),
            med_L10dx10=round(float(np.median(
                [col['L10dx10'][x] for x in com])), 3),
            med_L25dx10=round(float(np.median(
                [col['L25dx10'][x] for x in com])), 3),
            delta_med=round(float(np.median(dl)), 3),
            delta_iqr=[round(float(np.percentile(dl, 25)), 3),
                       round(float(np.percentile(dl, 75)), 3)],
            wins_L25dx10=k, p_sinal=float('%.3g' % sign_p(k, len(dl))))
        print('A) %s: L10/dx10 %.3f vs L25/dx10 %.3f, median delta %+.3f, '
              'L25 better on %d/%d, p=%.4f'
              % (tier, b1[tier]['med_L10dx10'], b1[tier]['med_L25dx10'],
                 b1[tier]['delta_med'], k, len(dl), b1[tier]['p_sinal']))
    # sanity: medians must equal the ones published in the paper
    assert abs(b1['elast']['med_L10dx10'] - 0.38) < 0.006, b1['elast']
    assert abs(b1['elast']['med_L25dx10'] - 0.42) < 0.006, b1['elast']
    out['b1_janela_grade_fixa'] = b1

    # ---- B) the empirical law: form and free parameters -------------
    ev_cfg = json.load(open(EVJSON))['events']
    seen, pares = set(), []
    for r in met:
        if r['config'] != '1m' or r['comp'] != 'V':
            continue
        key = (r['evkey'], r['station'])
        if key in seen:
            continue
        seen.add(key)
        m = float(ev_cfg.get(r['evkey'], {}).get('charge_kg', 153.0))
        pares.append(dict(ev=r['evkey'], area=AR4(r['evkey']),
                          d=float(r['dist_m']), m=m,
                          sd=float(r['dist_m']) / math.sqrt(m),
                          ppv=float(r['ppv_field'])))
    assert len(pares) == 77, len(pares)

    def ajusta(ps):
        X = np.column_stack([np.ones(len(ps)),
                             np.log([p['sd'] for p in ps])])
        y = np.log([p['ppv'] for p in ps])
        c = np.linalg.lstsq(X, y, rcond=None)[0]
        res = y - X @ c
        r2 = 1.0 - float(res @ res) / float(((y - y.mean()) ** 2).sum())
        return float(c[0]), float(c[1]), r2

    a0, be, r2 = ajusta(pares)
    folds = {}
    for area in 'ABCD':
        tr = [p for p in pares if p['area'] != area]
        ca, cb, _ = ajusta(tr)
        folds[area] = dict(K=round(float(math.exp(ca)), 1),
                           beta=round(cb, 2), n_treino=len(tr))
    out['b2_lei_empirica'] = dict(
        forma='PPV = K * SD^(-beta), SD = d / sqrt(m)',
        n_parametros_livres=2, n_pares=len(pares),
        K=round(float(math.exp(a0)), 1), beta=round(be, 2), r2=round(r2, 3),
        folds_loao=folds,
        beta_folds_min=round(min(f['beta'] for f in folds.values()), 2),
        beta_folds_max=round(max(f['beta'] for f in folds.values()), 2),
        K_folds_min=round(min(f['K'] for f in folds.values()), 1),
        K_folds_max=round(max(f['K'] for f in folds.values()), 1))
    print('B) law: PPV = %.1f SD^(%.2f), R2=%.3f; fold beta %.2f to %.2f'
          % (math.exp(a0), be, r2,
             out['b2_lei_empirica']['beta_folds_min'],
             out['b2_lei_empirica']['beta_folds_max']))

    # ---- C) coarse readout vs real t* vs centroid -------------------
    fc_campo = np.median([float(r['fc_field']) for r in met
                          if r['config'] == '1m' and r['comp'] == 'V'])
    fc_l25 = np.median([float(r['fc_syn']) for r in met
                        if r['config'] == 'L25dx25' and r['comp'] == 'V'])
    ts_l25 = np.median([float(r['tstar_app_ms']) for r in fat
                        if r['tier'] == 'elast'
                        and r['config'] == 'L25dx25'
                        and r.get('tstar_app_ms')])
    g = json.load(open(QEF))['leis']['GLOBAL']
    dmax = max(p['d'] for p in pares)
    t_real = 1e3 * (g['kappa_s'] + g['dtstar_dd'] * dmax)
    out['b3_superatenuacao_grossa'] = dict(
        fc_campo_hz=round(float(fc_campo), 2),
        fc_l25dx25_elast_hz=round(float(fc_l25), 2),
        dfc_hz=round(float(fc_l25 - fc_campo), 2),
        tstar_app_l25dx25_ms=round(float(ts_l25), 1),
        tstar_real_dmax_ms=round(float(t_real), 1),
        d_max_m=round(dmax, 1),
        razao_readout_sobre_real=round(float(ts_l25 / t_real), 1))
    print('C) field centroid %.1f Hz, L25/dx25 %.1f Hz (%+.1f); '
          'readout %.0f ms vs t* real %.0f ms (x%.1f)'
          % (fc_campo, fc_l25, fc_l25 - fc_campo, ts_l25, t_real,
             ts_l25 / t_real))
    # sanity: matches the values published in the paper
    assert abs(ts_l25 - 101) < 1.0, ts_l25
    assert abs(t_real - 33) < 1.0, t_real

    json.dump(out, open(OUT, 'w'), indent=2, ensure_ascii=False)
    print('✓ %s' % OUT)


if __name__ == '__main__':
    main()
