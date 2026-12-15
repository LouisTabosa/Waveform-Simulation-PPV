#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
charge_vs_amplitude — exploratory analysis:
is there a charge × RECORDED amplitude (field) correlation, controlling
for distance? (a) global OLS ln PPV = b0 + b1 ln d + b2 ln m; (b) Spearman
per distance bin; (c) fixed effects per station WITHIN each campaign
(fixed stations, charge varying hole to hole — the cleanest control).
Uses metrics_batch.csv (config=1m, comp=V, unique event×station pairs).
Usage: ../0.Environment/run_madagascar.sh "python3 5.Elastic_Analysis/03.charge_vs_amplitude.py"
"""
import csv
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

DADOS = os.path.join(RP.ELASTIC_DATA, 'metrics_batch.csv')
EVJSON = RP.EVENTS_JSON
OUTF = RP.ELASTIC_FIGS

BINS = [(40, 80), (80, 140), (140, 250), (250, 450), (450, 800)]


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def campanha(evkey):
    if evkey.startswith('1911'):
        return '2021-11 (B)'
    if evkey.startswith('2023'):
        return '2023-03 (C/D)'
    return '2021-06 (A, signature)'


def main():
    ev = json.load(open(EVJSON))['events']
    charge = {k: v.get('charge_kg') for k, v in ev.items()}
    charge['2'] = 153.0

    rows = [r for r in csv.DictReader(open(DADOS))
            if r['config'] == '1m' and r['comp'] == 'V']
    seen, pares = set(), []
    for r in rows:
        key = (r['evkey'], r['station'])
        if key in seen or charge.get(r['evkey']) is None:
            continue
        seen.add(key)
        pares.append(dict(ev=r['evkey'], st=r['station'], ser=r['serial'],
                          d=float(r['dist_m']), m=float(charge[r['evkey']]),
                          ppv=float(r['ppv_field'])))
    print(f'{len(pares)} unique pairs (config=1m, comp=V)')
    d = np.array([p['d'] for p in pares])
    m = np.array([p['m'] for p in pares])
    ppv = np.array([p['ppv'] for p in pares])
    camp = np.array([campanha(p['ev']) for p in pares])

    # (a) global OLS
    X = np.column_stack([np.ones_like(d), np.log(d), np.log(m)])
    yv = np.log(ppv)
    beta, res, *_ = np.linalg.lstsq(X, yv, rcond=None)
    yhat = X @ beta
    dof = len(yv) - 3
    s2 = float(((yv - yhat) ** 2).sum()) / dof
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    r2 = 1 - ((yv - yhat) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
    print(f'\n(a) global OLS (n={len(yv)}): ln PPV = {beta[0]:.2f} '
          f'{beta[1]:+.2f} ln d {beta[2]:+.2f} ln m   '
          f'(se_m={se[2]:.2f}, R2={r2:.2f})')
    # partial Spearman: residual of ln ppv | ln d  vs  ln m
    Xd = np.column_stack([np.ones_like(d), np.log(d)])
    resid = yv - Xd @ np.linalg.lstsq(Xd, yv, rcond=None)[0]
    print(f'    partial Spearman (residual|d vs m): '
          f'{spearman(resid, np.log(m)):.2f}')

    # (b) distance bins
    print('\n(b) per distance bin (Spearman m×PPV; areas in the bin):')
    for lo, hi in BINS:
        sel = (d >= lo) & (d < hi)
        n = int(sel.sum())
        if n < 4:
            print(f'  {lo:3d}-{hi:3d} m: n={n} (insufficient)')
            continue
        rho = spearman(m[sel], ppv[sel])
        mr = f'{m[sel].min():.0f}-{m[sel].max():.0f} kg'
        campos = ', '.join(sorted(set(camp[sel])))
        print(f'  {lo:3d}-{hi:3d} m: n={n:2d}  rho={rho:+.2f}  '
              f'charges {mr:11s}  [{campos}]')

    # (c) fixed effects per station within campaign (serial+campaign)
    print('\n(c) fixed effects per station (within campaign):')
    grp = {}
    for i, p in enumerate(pares):
        grp.setdefault((campanha(p['ev']), p['ser']), []).append(i)
    dm_y, dm_lm, dm_ld, per_st = [], [], [], []
    for (cp, ser), idx in sorted(grp.items()):
        if len(idx) < 3 or len({m[i] for i in idx}) < 2:
            continue
        ii = np.array(idx)
        rho = spearman(m[ii], ppv[ii])
        per_st.append((cp, ser, len(ii), rho,
                       d[ii].mean(), d[ii].std()))
        dm_y.append(yv[ii] - yv[ii].mean())
        dm_lm.append(np.log(m[ii]) - np.log(m[ii]).mean())
        dm_ld.append(np.log(d[ii]) - np.log(d[ii]).mean())
    for cp, ser, n, rho, dmn, dsd in per_st:
        print(f'  {cp:22s} {ser:8s} n={n}  rho(m,ppv)={rho:+.2f}  '
              f'd={dmn:.0f}±{dsd:.0f} m')
    if dm_y:
        Y = np.concatenate(dm_y)
        LM = np.concatenate(dm_lm)
        LD = np.concatenate(dm_ld)
        Xw = np.column_stack([LD, LM])
        bw, *_ = np.linalg.lstsq(Xw, Y, rcond=None)
        rw = Y - Xw @ bw
        dofw = len(Y) - 2 - len(per_st)
        s2w = float((rw ** 2).sum()) / max(dofw, 1)
        sew = np.sqrt(np.diag(s2w * np.linalg.inv(Xw.T @ Xw)))
        print(f'  POOLED within-station: charge exponent = {bw[1]:.2f} '
              f'± {sew[1]:.2f} (ln d jointly: {bw[0]:.2f}; '
              f'n={len(Y)}, {len(per_st)} stations)')

    # figure: panels per bin, PPV × charge (log-log), color per campaign
    cores = {'2021-06 (A, signature)': '#4477AA',
             '2021-11 (B)': '#EE7733', '2023-03 (C/D)': '#228833'}
    fig, axes = plt.subplots(1, len(BINS), figsize=(15, 3.1), sharey=True)
    for ax, (lo, hi) in zip(axes, BINS):
        sel = (d >= lo) & (d < hi)
        for cp, cor in cores.items():
            s2sel = sel & (camp == cp)
            ax.loglog(m[s2sel], ppv[s2sel], 'o', ms=5, color=cor,
                      mec='k', mew=0.3, label=cp)
        if sel.sum() >= 6:
            rho = spearman(m[sel], ppv[sel])
            ax.text(0.04, 0.92, f'n={int(sel.sum())}  '
                    r'$\rho_S$=' + f'{rho:+.2f}',
                    transform=ax.transAxes, fontsize=9)
        ax.set_title(f'{lo}–{hi} m', fontsize=10)
        ax.set_xlabel('charge (kg)', fontsize=9)
        ax.grid(alpha=0.25, which='both')
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel('Field PPV V (mm/s)', fontsize=9)
    axes[0].legend(fontsize=7, loc='lower left')
    fig.suptitle('Field PPV × charge, per distance bin (config 1m, '
                 'comp V)', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTF, 'charge_vs_amplitude.png'), dpi=160)
    print('\n✓ figure at RESULTS/figs/charge_vs_amplitude.png')


if __name__ == '__main__':
    main()
