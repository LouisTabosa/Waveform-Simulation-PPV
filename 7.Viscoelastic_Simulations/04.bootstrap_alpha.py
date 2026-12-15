#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
uncertainty of alpha per fold (bootstrap over events)
============================================================================

The quality factor of unit L04 varies from 7.8 to 57.6 between folds. How
much of that is sampling uncertainty within a fold?

Repeats the formula of 03.calibrate_alpha_per_fold.py: alpha =
median(S_pair/L) / (dt*/dd) over the far pairs (SD >= 10) of the training
areas. The training EVENTS are resampled with replacement (10 000 times,
fixed seed) and alpha is refitted each time. A slope <= 0 means no
measurable attenuation: QS = inf (counted apart and sorted at the top;
quantiles without interpolation).

GATE: without resampling, alpha of each fold reproduces
calibrate_alpha_per_fold.json to the digit.

Needs numpy only (host or container).
============================================================================
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

import alpha_calibration as C  # noqa: E402

NBOOT = 10000
SEED = 20261213


def alfa_de(qf, sf):
    s = C.slope_ols(qf) if len(qf) > 1 else 0.0
    if not np.isfinite(s) or s <= 0:
        return np.inf, s
    return float(np.median([r['S_por_m'] for r in sf])) / s, s


def main():
    q = json.load(open(C.QEF))
    cal = json.load(open(C.CAL))
    ev = json.load(open(RP.EVENTS_JSON))['events']
    carga = {k: v.get('charge_kg') for k, v in ev.items()}
    qp = [dict(p, A=C.AREA[p['area']]) for p in q['pares']]
    qfar = [p for p in qp if p['A'] in 'BCD'
            and p['dist'] / np.sqrt(carga[p['ev']]) >= C.SD_FAR]
    sfar = [dict(r, A=C.AREA[r['area']]) for r in cal['pares']
            if r['sd'] >= C.SD_FAR]
    ref = json.load(open(os.path.join(RP.VISCO_DATA, 'calibrate_alpha_per_fold.json')))
    rng = np.random.default_rng(SEED)
    vs_l04 = C.LITO['L04']
    out = dict(definicao=('bootstrap over events of the far training pairs '
                          '(%d resamples, seed %d); alpha = '
                          'median(S/L)/(dt*/dd); slope <= 0 -> '
                          'QS infinito' % (NBOOT, SEED)), folds={})
    for nome, treino in C.FOLDS.items():
        qf = [p for p in qfar if p['A'] in treino]
        sf = [r for r in sfar if r['A'] in treino]
        a0, _ = alfa_de(qf, sf)
        # GATE: without resampling, the published alpha of the fold
        assert a0 == ref['folds'][nome]['alfa'], (nome, a0)
        evs = sorted({p['ev'] for p in qf} | {r['ev'] for r in sf})
        por_ev_q = {e: [p for p in qf if p['ev'] == e] for e in evs}
        por_ev_s = {e: [r for r in sf if r['ev'] == e] for e in evs}
        al = np.empty(NBOOT)
        for b in range(NBOOT):
            pick = [evs[i] for i in rng.integers(0, len(evs), len(evs))]
            qb = [p for e in pick for p in por_ev_q[e]]
            sb = [r for e in pick for r in por_ev_s[e]]
            al[b] = alfa_de(qb, sb)[0] if sb else np.inf
        qs = al * vs_l04
        lo, me, hi = np.quantile(qs, [0.025, 0.5, 0.975],
                                 method='inverted_cdf')
        out['folds'][nome] = dict(
            treino=list(treino), n_eventos=len(evs), alfa=a0,
            Qs_L04=round(a0 * vs_l04, 2),
            Qs_L04_ic95=[round(float(lo), 2),
                        None if not np.isfinite(hi) else round(float(hi), 2)],
            Qs_L04_mediana_boot=round(float(me), 2),
            frac_sem_atenuacao=round(float(np.mean(~np.isfinite(al))), 4))
        print('%-6s n_ev=%2d  QS(L04)=%5.1f  CI95 [%s, %s]  no attenuation '
              '%.1f%%' % (nome, len(evs), a0 * vs_l04, '%.1f' % lo,
                         'inf' if not np.isfinite(hi) else '%.1f' % hi,
                         100 * np.mean(~np.isfinite(al))))
    path = os.path.join(RP.VISCO_DATA, 'bootstrap_alpha.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ gate ok ->', path)


if __name__ == '__main__':
    main()
