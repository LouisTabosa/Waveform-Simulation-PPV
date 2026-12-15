#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
alpha and F0 per fold, from the training areas only
============================================================================

The two field-derived scalars of the viscoelastic model (alpha and F0)
are estimated INSIDE each leave-one-area-out fold, from the training
areas only, so that the held-out area contributes nothing.

Definition: the same formula as 02.calibrate_alpha.py,
alpha = median(S_pair/L) / (dt*/dd), restricted to
  - far pairs (SD = d/sqrt(m) >= 10) of the training areas,
  - WITHOUT area A in any fold (the published global slope comes from all
    77 pairs, which include the 7 pairs of A, near and far),
  - dt*/dd by OLS with intercept over the far training pairs.
F0 = median field spectral centroid (vertical component, one value per
station-event pair) of the training pairs, the definition behind the
published F0 = 12.3 Hz.

Folds:
  sem_B, sem_C, sem_D  -> training = the other two areas of B-D
  BD                   -> the whole of B-D (to evaluate area A)

Inputs (read only):
  calibrate_alpha.json (S per metre and pair), qef_filter.json (t*, fc),
  metrics_batch.csv (field centroid), events.json (charge)

Gates (abort on mismatch):
  G1  published GLOBAL slope + all far B-D pairs -> published alpha
  G2  far slopes per fold == an independent routine of common/
      parity_and_nulls.py (4 significant digits)
  G3  median field centroid over B-D rounds to the published F0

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
from alpha_calibration import (  # noqa: E402
    AREA, CAL, F0_PUB, FOLDS, LITO, OUT, QEF, SD_FAR, aborta,
    fc_campo, slope_ols, tau_sls)
from parity_and_nulls import a24_alfa_loao  # noqa: E402


def main():
    q = json.load(open(QEF))
    cal = json.load(open(CAL))
    ev = json.load(open(RP.EVENTS_JSON))['events']
    carga = {k: v.get('charge_kg') for k, v in ev.items()}

    # t* pairs (qef) with the area letter
    qp = [dict(p, A=AREA[p['area']]) for p in q['pares']]
    qfar = [p for p in qp if p['A'] in 'BCD'
            and p['dist'] / np.sqrt(carga[p['ev']]) >= SD_FAR]
    # S pairs (calibrate_alpha), already without A
    sfar = [dict(r, A=AREA[r['area']]) for r in cal['pares']
            if r['sd'] >= SD_FAR]

    # ---- G1: the formula reproduces the published alpha with its slope
    slope_pub = cal['ancora']['slope_global']
    alfa_pub = cal['ancora']['alfa']
    alfa_g1 = float(np.median([r['S_por_m'] for r in sfar])) / slope_pub
    if alfa_g1 != alfa_pub:
        aborta('G1 alpha %.16e != published %.16e' % (alfa_g1, alfa_pub))
    print('G1 OK: published alpha reproduced to the digit (%.6e)' % alfa_pub)

    # ---- G2: far slopes per fold == the independent routine
    a24 = a24_alfa_loao(carga)
    s_all = slope_ols(qfar)
    if float('%.4g' % s_all) != a24['slope_all']:
        aborta('G2 slope B–D %.4g != %.4g' % (s_all, a24['slope_all']))
    for k in 'BCD':
        s = slope_ols([p for p in qfar if p['A'] != k])
        if float('%.4g' % s) != a24['loao'][k]['slope']:
            aborta('G2 slope without %s %.4g != %.4g'
                   % (k, s, a24['loao'][k]['slope']))
    print('G2 OK: far slopes (B-D and 3 folds) == parity_and_nulls')

    # ---- G3: published F0 = median field centroid over B-D
    fcs = fc_campo()
    fc_bd = float(np.median([p['fc'] for p in fcs if p['A'] in 'BCD']))
    if round(fc_bd, 1) != F0_PUB:
        aborta('G3 median field centroid B-D %.3f does not round to %.1f'
               % (fc_bd, F0_PUB))
    print('G3 OK: median field centroid B-D = %.3f Hz (published %.1f)'
          % (fc_bd, F0_PUB))

    folds = {}
    for nome, treino in FOLDS.items():
        qf = [p for p in qfar if p['A'] in treino]
        sf = [r for r in sfar if r['A'] in treino]
        s = slope_ols(qf)
        if s <= 0:
            aborta('%s: non-positive slope (%.3g)' % (nome, s))
        S = float(np.median([r['S_por_m'] for r in sf]))
        alfa = S / s
        f0 = float(np.median([p['fc'] for p in fcs
                              if p['A'] in treino]))
        qs = {l: alfa * vs for l, vs in LITO.items()}
        folds[nome] = dict(
            treino=list(treino), n_far_tstar=len(qf), n_far_S=len(sf),
            n_fc=len([p for p in fcs if p['A'] in treino]),
            dtstar_dd=s, S_mediana=S, alfa=alfa,
            alfa_sobre_publicado=alfa / alfa_pub, f0_hz=f0,
            Qs={l: round(v, 2) for l, v in qs.items()},
            Qp={l: round(2 * v, 2) for l, v in qs.items()},
            tau_por_lito={l: tau_sls(v, f0) for l, v in qs.items()})
        print('%-6s train=%-3s n_far=%2d/%2d slope=%.4g alpha=%.4e '
              '(%.2fx pub) Qs_L04=%5.1f F0=%.2f Hz'
              % (nome, treino, len(qf), len(sf), s, alfa,
                 alfa / alfa_pub, qs['L04'], f0))

    # the event of each area uses the fold that holds it out; A uses BD
    uso = {'B': 'sem_B', 'C': 'sem_C', 'D': 'sem_D', 'A': 'BD'}
    out = dict(
        definicao=('alpha = median(S_pair/L)/(dt*/dd), far pairs '
                   '(SD>=%g) of the training areas, without A; dt*/dd by OLS '
                   'with intercept; F0 = median field centroid of the training set'
                   % SD_FAR),
        publicado=dict(alfa=alfa_pub, slope=slope_pub, f0_hz=F0_PUB,
                       nota='slope of the GLOBAL law in qef_filter.json: '
                            '77 pairs, including the 7 of A'),
        portoes=dict(G1='ok', G2='ok', G3='ok', fc_mediana_BD=fc_bd),
        folds=folds, fold_heldout_por_area=uso)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(RP.VISCO_DATA, 'calibrate_alpha_per_fold.json'), 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ calibrate_alpha_per_fold.json')


if __name__ == '__main__':
    main()
