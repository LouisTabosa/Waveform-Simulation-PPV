#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
distance_vs_amplitude — mirror of 03.charge_vs_amplitude.py: in the
PPV(d, m) law, how strong is the distance side?
(a) bivariate OLS with standard errors for both; distance-only fit;
partial Spearman (residual|m × ln d). (b) groups of ~identical charge.
(c) WITHIN each event (charge exactly constant): Spearman and exponent
per event + pooled with event fixed effects.
Usage: ../0.Environment/run_madagascar.sh "python3 5.Elastic_Analysis/04.distance_vs_amplitude.py"
"""
import csv
import json
import os

import numpy as np
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

DADOS = os.path.join(RP.ELASTIC_DATA, 'metrics_batch.csv')
EVJSON = RP.EVENTS_JSON


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    cov = (r @ r) / dof * np.linalg.inv(X.T @ X)
    return beta, np.sqrt(np.diag(cov)), 1 - (r @ r) / ((y - y.mean()) ** 2).sum()


def main():
    ev = json.load(open(EVJSON))['events']
    charge = {k: v.get('charge_kg') for k, v in ev.items()}
    charge['2'] = 153.0

    seen, pares = set(), []
    for r in csv.DictReader(open(DADOS)):
        if r['config'] != '1m' or r['comp'] != 'V':
            continue
        key = (r['evkey'], r['station'])
        if key in seen or charge.get(r['evkey']) is None:
            continue
        seen.add(key)
        pares.append((r['evkey'], float(r['dist_m']),
                      float(charge[r['evkey']]), float(r['ppv_field'])))
    evk = np.array([p[0] for p in pares])
    d = np.array([p[1] for p in pares])
    m = np.array([p[2] for p in pares])
    y = np.log(np.array([p[3] for p in pares]))
    print(f'{len(pares)} unique pairs; d {d.min():.0f}-{d.max():.0f} m '
          f'({d.max()/d.min():.0f}x), m {m.min():.0f}-{m.max():.0f} kg '
          f'({m.max()/m.min():.1f}x)')

    # (a) bivariate + distance-only + partials
    X2 = np.column_stack([np.ones_like(d), np.log(d), np.log(m)])
    b2, se2, r22 = ols(X2, y)
    print(f'\n(a) bivariate: b_d = {b2[1]:.2f} ± {se2[1]:.2f} | '
          f'b_m = {b2[2]:.2f} ± {se2[2]:.2f}  (R2={r22:.2f})')
    Xd = np.column_stack([np.ones_like(d), np.log(d)])
    bd, sed, r2d = ols(Xd, y)
    print(f'    distance-only:  b_d = {bd[1]:.2f} ± {sed[1]:.2f}  '
          f'(R2={r2d:.2f})')
    Xm = np.column_stack([np.ones_like(d), np.log(m)])
    bm, sem, r2m = ols(Xm, y)
    print(f'    charge-only:    b_m = {bm[1]:.2f} ± {sem[1]:.2f}  '
          f'(R2={r2m:.2f})')
    resm = y - Xm @ np.linalg.lstsq(Xm, y, rcond=None)[0]
    print(f'    partial Spearman (residual|m vs ln d): '
          f'{spearman(resm, np.log(d)):+.2f}   '
          f'[charge: {spearman(y - Xd @ bd, np.log(m)):+.2f}]')

    # (b) groups of ~identical charge (same kg value)
    print('\n(b) groups of identical charge (n>=5):')
    for mv in sorted(set(m)):
        sel = m == mv
        if sel.sum() < 5:
            continue
        bg, seg, r2g = ols(np.column_stack(
            [np.ones(int(sel.sum())), np.log(d[sel])]), y[sel])
        print(f'  m={mv:5.0f} kg: n={int(sel.sum()):2d}  '
              f'rho(d,ppv)={spearman(d[sel], y[sel]):+.2f}  '
              f'b_d={bg[1]:.2f}±{seg[1]:.2f}  (R2={r2g:.2f})')

    # (c) within each event (charge exactly constant)
    print('\n(c) per event (fixed charge; only distance varies):')
    dm_y, dm_ld, nev = [], [], 0
    for k in sorted(set(evk)):
        sel = evk == k
        n = int(sel.sum())
        if n < 4:
            continue
        bg, seg, r2g = ols(np.column_stack(
            [np.ones(n), np.log(d[sel])]), y[sel])
        print(f'  {k:9s} (m={m[sel][0]:3.0f} kg): n={n}  '
              f'rho={spearman(d[sel], y[sel]):+.2f}  '
              f'b_d={bg[1]:.2f}±{seg[1]:.2f}')
        dm_y.append(y[sel] - y[sel].mean())
        dm_ld.append(np.log(d[sel]) - np.log(d[sel]).mean())
        nev += 1
    Y = np.concatenate(dm_y)
    LD = np.concatenate(dm_ld)
    bw = float((LD @ Y) / (LD @ LD))
    rw = Y - bw * LD
    sew = float(np.sqrt((rw @ rw) / max(len(Y) - 1 - nev, 1) / (LD @ LD)))
    print(f'  POOLED within-event: b_d = {bw:.2f} ± {sew:.2f} '
          f'(n={len(Y)}, {nev} events)')


if __name__ == '__main__':
    main()
